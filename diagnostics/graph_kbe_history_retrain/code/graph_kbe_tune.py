"""Isolated Graph-KBE hyperparameter tuner. Never writes frozen G3 artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Reuse isolation + GPU helpers from the history retrain runner.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_kbe_history_retrain import (  # noqa: E402
    CANDIDATES,
    DEVICE,
    MODEL_CONFIG,
    RECOVERY_ROOT,
    SEEDS,
    TRAINING,
    _load_dataset,
    _scalar,
    _training_with_batch,
    apply_formal_environment,
    assert_isolated_output,
    configure_throughput_torch_runtime,
    frozen_lock,
    iter_loss_batches_parallel,
)

SCHEMA = "graph_kbe_tune_v1"


def _candidate_by_id(candidate_id: str) -> dict[str, Any]:
    for item in CANDIDATES:
        if item["id"] == candidate_id:
            return dict(item)
    raise KeyError(candidate_id)


def select_subset_paths(dataset: Any, n_paths: int, rng_seed: int) -> Any:
    import numpy as np

    all_paths = np.unique(np.asarray(dataset["path_ids"], dtype=np.int64))
    outcomes = np.asarray(dataset["path_outcomes"], dtype=np.float64)
    pos = all_paths[outcomes[all_paths] >= 0.5]
    neg = all_paths[outcomes[all_paths] < 0.5]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("subset must contain both endpoint outcomes")
    n_paths = min(int(n_paths), int(all_paths.size))
    n_pos = min(n_paths // 2, int(pos.size))
    n_neg = min(n_paths - n_pos, int(neg.size))
    rng = np.random.default_rng(rng_seed)
    chosen_pos = rng.choice(pos, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg, size=n_neg, replace=False)
    selected = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(selected)
    return np.unique(selected)


def append_jsonl(path: Path, record: dict[str, Any], *, fsync: bool = False) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def write_jsonl_records(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def train_tune(
    *,
    output_root: Path,
    candidate_id: str,
    seed: int,
    n_paths: int,
    epochs: int,
    batch_paths: int,
    learning_rate: float,
    cosine: bool,
    eval_every: int,
    min_epochs: int,
    plateau_window: int,
    plateau_delta: float,
    plateau_rounds: int,
    prefetch_workers: int,
    prefetch_depth: int,
    resume: bool,
) -> dict[str, Any]:
    apply_formal_environment()
    if str(RECOVERY_ROOT) not in sys.path:
        sys.path.insert(0, str(RECOVERY_ROOT))
    from src.full_state_graph_kbe import (
        _clip_finite_loss_and_gradients,
        _evaluate_graph_candidate_paths,
        _normalize_candidate,
        _normalize_training,
        _require_finite_model_state,
        full_state_graph_kbe_losses,
    )
    from src.full_state_graph_model import FullStateGraphCommittor
    import numpy as np
    import torch

    configure_throughput_torch_runtime()
    candidate = _candidate_by_id(candidate_id)
    training = _training_with_batch(batch_paths)
    training["learning_rate"] = float(learning_rate)
    training["maximum_epochs"] = max(int(TRAINING["maximum_epochs"]), int(epochs))
    candidate_value = _normalize_candidate({**candidate, "training": training})
    training_value = _normalize_training(candidate_value["training"])
    dataset, _all_paths = _load_dataset()
    train_paths = select_subset_paths(dataset, n_paths, rng_seed=int(seed) + 17)
    if int(train_paths.size) < 16:
        raise ValueError("subset is too small")

    fit_dir = output_root / candidate_id / f"seed={seed}"
    fit_dir.mkdir(parents=True, exist_ok=True)
    step_path = fit_dir / "step_history.jsonl"
    epoch_path = fit_dir / "epoch_history.jsonl"
    last_path = fit_dir / "last.pt"
    complete_path = fit_dir / "fit_complete.json"
    if complete_path.exists():
        return json.loads(complete_path.read_text(encoding="utf-8"))
    if (step_path.exists() or epoch_path.exists()) and not resume:
        raise ValueError(f"refusing to overwrite existing tune dir {fit_dir}")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = FullStateGraphCommittor(training_value["model_config"]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_value["learning_rate"],
        weight_decay=training_value["weight_decay"],
    )
    scheduler = None
    if cosine:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(epochs),
            eta_min=max(training_value["learning_rate"] * 0.05, 1e-6),
        )

    def subset_eval() -> dict[str, float]:
        model.eval()
        evaluation = _evaluate_graph_candidate_paths(
            model,
            dataset,
            train_paths,
            candidate=candidate_value,
            batch_paths=training_value["batch_paths"],
            device=DEVICE,
        )
        model.train()
        return {
            "eval_brier": float(evaluation["validation_brier"]),
            "eval_raw_kbe_mse": float(evaluation["raw_residual_mse"]),
            "eval_normalized_kbe_mse": float(evaluation["normalized_kbe_mse"]),
            "eval_interface_mse": float(evaluation["interface_mse"]),
            "eval_boundary_mse": float(evaluation["boundary_mse"]),
        }

    started = time.perf_counter()
    start_epoch = 0
    global_step = 0
    epoch_totals: list[float] = []
    if resume and last_path.exists():
        saved = torch.load(last_path, map_location=DEVICE, weights_only=False)
        if int(saved["seed"]) != seed or str(saved["candidate_id"]) != candidate_id:
            raise ValueError("resume checkpoint identity mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None and saved.get("scheduler") is not None:
            scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"])
        global_step = int(saved["global_step"])
        if epoch_path.exists():
            for row in (
                json.loads(line)
                for line in epoch_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ):
                if int(row.get("epoch", 0)) >= 1:
                    epoch_totals.append(float(row["train_total"]))
    else:
        init_metrics = subset_eval()
        append_jsonl(
            epoch_path,
            {
                "epoch": 0,
                "global_step": 0,
                "train_total": init_metrics["eval_brier"]
                + float(candidate_value["lambda_kbe"]) * init_metrics["eval_normalized_kbe_mse"]
                + float(candidate_value["lambda_interface"])
                * (init_metrics["eval_interface_mse"] + init_metrics["eval_boundary_mse"]),
                "lr": training_value["learning_rate"],
                "n_paths": int(train_paths.size),
                **init_metrics,
            },
        )
    stale_rounds = 0
    stopped_reason = "max_epochs"
    for epoch_index in range(start_epoch, int(epochs)):
        epoch_started = time.perf_counter()
        shuffled = train_paths.copy()
        np.random.default_rng(seed + epoch_index).shuffle(shuffled)
        model.train()
        weighted = {
            "total": 0.0,
            "brier": 0.0,
            "normalized_kbe_mse": 0.0,
            "interface_mse": 0.0,
            "boundary_mse": 0.0,
        }
        path_count = 0
        step_buffer: list[dict[str, Any]] = []
        for current_paths, batch, prepared in iter_loss_batches_parallel(
            dataset,
            shuffled,
            batch_paths=training_value["batch_paths"],
            prefetch_workers=prefetch_workers,
            prefetch_depth=prefetch_depth,
        ):
            optimizer.zero_grad(set_to_none=True)
            losses = full_state_graph_kbe_losses(
                model,
                batch,
                lambda_kbe=float(candidate_value["lambda_kbe"]),
                lambda_interface=float(candidate_value["lambda_interface"]),
                compute_diagnostics=bool(
                    candidate_value["lambda_kbe"] or candidate_value["lambda_interface"]
                ),
                _prepared_graph_arrays=prepared,
            )
            losses.total.backward()
            _clip_finite_loss_and_gradients(
                model,
                losses.total,
                training_value["gradient_clip_norm"],
                phase="tune",
                loss_error_message="tune loss is nonfinite",
            )
            optimizer.step()
            _require_finite_model_state(model, phase="tune")
            global_step += 1
            n_paths_batch = int(current_paths.size)
            path_count += n_paths_batch
            record = {
                "epoch": epoch_index + 1,
                "global_step": global_step,
                "n_paths_batch": n_paths_batch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_total": _scalar(losses.total),
                "train_brier": _scalar(losses.brier),
                "train_normalized_kbe_mse": _scalar(losses.normalized_kbe_mse),
                "train_interface_mse": _scalar(losses.interface_mse),
                "train_boundary_mse": _scalar(losses.boundary_mse),
            }
            step_buffer.append(record)
            weighted["total"] += n_paths_batch * record["train_total"]
            weighted["brier"] += n_paths_batch * record["train_brier"]
            weighted["normalized_kbe_mse"] += n_paths_batch * record["train_normalized_kbe_mse"]
            weighted["interface_mse"] += n_paths_batch * record["train_interface_mse"]
            weighted["boundary_mse"] += n_paths_batch * record["train_boundary_mse"]
        if path_count <= 0:
            raise RuntimeError("epoch produced no path exposures")
        write_jsonl_records(step_path, step_buffer)
        if scheduler is not None:
            scheduler.step()
        epoch_record = {
            "epoch": epoch_index + 1,
            "global_step": global_step,
            "train_total": weighted["total"] / path_count,
            "train_brier": weighted["brier"] / path_count,
            "train_normalized_kbe_mse": weighted["normalized_kbe_mse"] / path_count,
            "train_interface_mse": weighted["interface_mse"] / path_count,
            "train_boundary_mse": weighted["boundary_mse"] / path_count,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "n_paths": int(train_paths.size),
            "epoch_wall_seconds": time.perf_counter() - epoch_started,
            "gpu_memory_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        last_epoch = epoch_index + 1 == int(epochs)
        if eval_every > 0 and (last_epoch or (epoch_index + 1) % eval_every == 0):
            epoch_record.update(subset_eval())
        append_jsonl(epoch_path, epoch_record)
        epoch_totals.append(float(epoch_record["train_total"]))
        window = max(1, int(plateau_window))
        plateau_hit = False
        if epoch_index + 1 >= max(int(min_epochs), 2 * window):
            recent = sum(epoch_totals[-window:]) / window
            previous = sum(epoch_totals[-2 * window : -window]) / window
            drop = previous - recent
            if drop < float(plateau_delta):
                stale_rounds += 1
            else:
                stale_rounds = 0
            if stale_rounds >= max(1, int(plateau_rounds)):
                stopped_reason = (
                    f"plateau: last {window} epochs dropped {drop:.6f} "
                    f"< {float(plateau_delta):.6f} for {stale_rounds} rounds"
                )
                plateau_hit = True
        if plateau_hit or last_epoch or (epoch_index + 1) % 5 == 0:
            torch.save(
                {
                    "candidate_id": candidate_id,
                    "seed": seed,
                    "epoch": epoch_index + 1,
                    "global_step": global_step,
                    "n_paths": int(train_paths.size),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": None if scheduler is None else scheduler.state_dict(),
                },
                last_path,
            )
        if plateau_hit:
            break

    summary = {
        "schema": SCHEMA,
        "role": "plotting_only_not_paper_authority",
        "candidate_id": candidate_id,
        "seed": seed,
        "n_paths": int(train_paths.size),
        "epochs_requested": int(epochs),
        "epochs_run": len(epoch_totals),
        "stopped_reason": stopped_reason,
        "batch_paths": int(batch_paths),
        "learning_rate": float(learning_rate),
        "cosine": bool(cosine),
        "min_epochs": int(min_epochs),
        "plateau_window": int(plateau_window),
        "plateau_delta": float(plateau_delta),
        "global_steps": global_step,
        "training_wall_seconds": time.perf_counter() - started,
        "confirmation_outcomes_used": False,
    }
    (fit_dir / "fit_complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default="G2_KBE_1")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--n-paths", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-paths", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--min-epochs", type=int, default=0)
    parser.add_argument("--plateau-window", type=int, default=10)
    parser.add_argument("--plateau-delta", type=float, default=0.001)
    parser.add_argument("--plateau-rounds", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prefetch-workers", type=int, default=16)
    parser.add_argument("--prefetch-depth", type=int, default=16)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "event": "tune_start",
                "candidate": args.candidate,
                "seed": int(args.seed),
                "output_root": str(args.output_root),
                "pid": os.getpid(),
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )
    output_root = assert_isolated_output(args.output_root)
    frozen_lock()
    summary = train_tune(
        output_root=output_root,
        candidate_id=args.candidate,
        seed=int(args.seed),
        n_paths=int(args.n_paths),
        epochs=int(args.epochs),
        batch_paths=int(args.batch_paths),
        learning_rate=float(args.lr),
        cosine=bool(args.cosine),
        eval_every=int(args.eval_every),
        min_epochs=int(args.min_epochs),
        plateau_window=int(args.plateau_window),
        plateau_delta=float(args.plateau_delta),
        plateau_rounds=int(args.plateau_rounds),
        prefetch_workers=int(args.prefetch_workers),
        resume=bool(args.resume),
        prefetch_depth=int(args.prefetch_depth),
    )
    frozen_lock()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
