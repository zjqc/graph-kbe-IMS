"""Isolated Graph-KBE plotting retrain. Does not write frozen G3 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

FROZEN_DATASET_SHA256 = (
    "2d38052c3dc90858f8a88eb3fe5de45caa6c19cc6e7ec18cd17ef1bbfa3e6b13"
)
FROZEN_DATASET_MANIFEST_SHA256 = (
    "3b4f64741b98edc3ffdf4b31bd0d902f1e824c363156fd3ef3646d8631f2c274"
)
FROZEN_SELECTION_MANIFEST_SHA256 = (
    "e57f19276334a3603d32eeb4cb4cc446093881a442829ed157be96faabf95a38"
)
RECOVERY_ROOT = Path(r"<SOURCE_ROOT>\g3r2_recovery")
DATASET_DIR = (
    RECOVERY_ROOT
    / "artifacts"
    / "runs"
    / "main"
    / "full_state_graph_kbe"
    / "development"
    / "materialized_v3"
)
SELECTION_MANIFEST = (
    RECOVERY_ROOT
    / "artifacts"
    / "runs"
    / "main"
    / "full_state_graph_kbe"
    / "development"
    / "model_selection"
    / "sha256_manifest.json"
)
PYTHON = Path(r"<HOME>\.conda\envs\ADGenv\python.exe")
DEVICE = "cuda:0"
SEEDS = (2026109001, 2026109002, 2026109003)
CANDIDATES = (
    {"id": "G2_KBE_1", "lambda_kbe": 1.0, "lambda_interface": 1.0, "epochs": 44},
    {"id": "G0_ENDPOINT", "lambda_kbe": 0.0, "lambda_interface": 0.0, "epochs": 35},
    {"id": "G1_KBE_01", "lambda_kbe": 0.1, "lambda_interface": 1.0, "epochs": 44},
)
MODEL_CONFIG = {
    "hidden_dim": 96,
    "message_blocks": 3,
    "mlp_layers": 2,
    "activation": "silu",
    "dropout": 0.05,
}
TRAINING = {
    "optimizer": "adamw",
    "learning_rate": 0.0003,
    "weight_decay": 0.0001,
    "maximum_epochs": 80,
    "batch_paths": 8,
    "gradient_clip_norm": 1.0,
    "patience": 10,
    "minimum_epochs": 20,
    "model_config": MODEL_CONFIG,
}
FORBIDDEN_WRITE_MARKERS = (
    "model_selection",
    "model_selection",
    "materialized_v3",
    "materialized_v2",
    "bank_n1600_seed2026100001",
)
SCHEMA = "graph_kbe_history_retrain_v2"
PROBE_BATCHES = (8, 16, 32, 64, 128, 256, 384, 512)
VRAM_TOTAL_MIB = 16311.0
VRAM_HEADROOM_MIB = 2048.0
THREE_WORKER_CAP_MIB = 14000.0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_formal_environment() -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
        "NVIDIA_TF32_OVERRIDE",
        "CUDA_LAUNCH_BLOCKING",
    ):
        os.environ.pop(name, None)


def assert_isolated_output(output_root: Path) -> Path:
    root = output_root.resolve()
    text = str(root).replace("/", "\\").lower()
    for marker in FORBIDDEN_WRITE_MARKERS:
        if marker.lower() in text:
            raise ValueError(f"refusing to write into frozen path marker {marker}")
    if "full_state_graph_kbe\\development\\model_selection" in text:
        raise ValueError("refusing to write into frozen model selection")
    root.mkdir(parents=True, exist_ok=True)
    return root


def frozen_lock() -> dict[str, str]:
    dataset_manifest = DATASET_DIR / "dataset_manifest.json"
    lock = {
        "dataset_manifest_sha256": _sha256_file(dataset_manifest),
        "selection_manifest_sha256": _sha256_file(SELECTION_MANIFEST),
    }
    if lock["dataset_manifest_sha256"] != FROZEN_DATASET_MANIFEST_SHA256:
        raise ValueError("frozen dataset manifest hash mismatch")
    if lock["selection_manifest_sha256"] != FROZEN_SELECTION_MANIFEST_SHA256:
        raise ValueError("frozen selection manifest hash mismatch")
    return lock


def _fit_dir(output_root: Path, candidate_id: str, seed: int) -> Path:
    path = output_root / "fits" / candidate_id / f"seed={seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _scalar(value: Any) -> float:
    import torch

    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def configure_throughput_torch_runtime() -> None:
    import torch

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")


def iter_loss_batches_parallel(
    dataset: Any,
    shuffled_paths: Any,
    *,
    batch_paths: int,
    prefetch_workers: int,
    prefetch_depth: int,
) -> Iterator[tuple[Any, Any, Any]]:
    if str(RECOVERY_ROOT) not in sys.path:
        sys.path.insert(0, str(RECOVERY_ROOT))
    from src.full_state_graph_kbe import (
        _loss_batch_for_paths,
        _prepare_loss_batch_graph_arrays,
    )
    import numpy as np

    shuffled = np.asarray(shuffled_paths, dtype=np.int64)
    chunk_size = int(batch_paths)
    workers = max(1, int(prefetch_workers))
    depth = max(workers, int(prefetch_depth))
    chunks = [
        shuffled[start : start + chunk_size].copy()
        for start in range(0, shuffled.size, chunk_size)
    ]

    def prepare(current_paths: Any) -> tuple[Any, Any, Any]:
        batch = _loss_batch_for_paths(dataset, current_paths)
        prepared = _prepare_loss_batch_graph_arrays(batch)
        return current_paths, batch, prepared

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gkbe-prefetch") as pool:
        next_submit = 0
        next_yield = 0
        inflight: dict[int, Any] = {}
        while next_yield < len(chunks):
            while next_submit < len(chunks) and (next_submit - next_yield) < depth:
                inflight[next_submit] = pool.submit(prepare, chunks[next_submit])
                next_submit += 1
            yield inflight.pop(next_yield).result()
            next_yield += 1


def _training_with_batch(batch_paths: int) -> dict[str, Any]:
    training = dict(TRAINING)
    training["batch_paths"] = int(batch_paths)
    training["model_config"] = dict(MODEL_CONFIG)
    return training


def _load_dataset() -> tuple[Any, Any]:
    if str(RECOVERY_ROOT) not in sys.path:
        sys.path.insert(0, str(RECOVERY_ROOT))
    from src.full_state_graph_runner import load_verified_full_state_kbe_dataset
    import numpy as np

    dataset = load_verified_full_state_kbe_dataset(
        DATASET_DIR,
        expected_manifest_sha256=FROZEN_DATASET_MANIFEST_SHA256,
        graph_load_workers=8,
    )
    if dataset["dataset_sha256"] != FROZEN_DATASET_SHA256:
        raise ValueError("frozen dataset sha256 mismatch")
    all_paths = np.unique(np.asarray(dataset["path_ids"], dtype=np.int64))
    if int(all_paths.size) != 1600:
        raise ValueError("expected 1600 development paths")
    return dataset, all_paths


def train_one(
    *,
    candidate: dict[str, Any],
    seed: int,
    output_root: Path,
    batch_paths: int,
    prefetch_workers: int,
    prefetch_depth: int,
) -> dict[str, Any]:
    apply_formal_environment()
    if str(RECOVERY_ROOT) not in sys.path:
        sys.path.insert(0, str(RECOVERY_ROOT))

    from src.full_state_graph_kbe import (
        _clip_finite_loss_and_gradients,
        _normalize_candidate,
        _normalize_training,
        _require_finite_model_state,
        full_state_graph_kbe_losses,
    )
    from src.full_state_graph_model import FullStateGraphCommittor

    configure_throughput_torch_runtime()

    import numpy as np
    import torch

    candidate_value = _normalize_candidate(
        {**candidate, "training": _training_with_batch(batch_paths)}
    )
    training_value = _normalize_training(candidate_value["training"])
    epochs = int(candidate["epochs"])
    if epochs <= 0 or epochs > training_value["maximum_epochs"]:
        raise ValueError("epoch budget is outside the frozen maximum")

    dataset, all_paths = _load_dataset()
    fit_dir = _fit_dir(output_root, candidate_value["id"], seed)
    history_path = fit_dir / "epoch_history.jsonl"
    last_path = fit_dir / "last.pt"
    start_epoch = 0
    if history_path.exists():
        start_epoch = sum(
            1 for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = FullStateGraphCommittor(training_value["model_config"]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_value["learning_rate"],
        weight_decay=training_value["weight_decay"],
    )
    if start_epoch > 0:
        saved = torch.load(last_path, map_location=DEVICE, weights_only=False)
        if int(saved["seed"]) != seed or str(saved["candidate_id"]) != candidate_value["id"]:
            raise ValueError("resume checkpoint identity mismatch")
        if int(saved["epoch"]) != start_epoch:
            raise ValueError("resume checkpoint epoch mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])

    started = time.perf_counter()
    for epoch_index in range(start_epoch, epochs):
        epoch_started = time.perf_counter()
        shuffled = all_paths.copy()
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
        step_count = 0
        for current_paths, batch, prepared_graph_arrays in iter_loss_batches_parallel(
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
                    candidate_value["lambda_kbe"]
                    or candidate_value["lambda_interface"]
                ),
                _prepared_graph_arrays=prepared_graph_arrays,
            )
            losses.total.backward()
            _clip_finite_loss_and_gradients(
                model,
                losses.total,
                training_value["gradient_clip_norm"],
                phase="history-retrain",
                loss_error_message="Graph-KBE plotting-retrain loss is nonfinite",
            )
            optimizer.step()
            _require_finite_model_state(model, phase="history-retrain")
            n_paths = int(current_paths.size)
            path_count += n_paths
            step_count += 1
            weighted["total"] += n_paths * _scalar(losses.total)
            weighted["brier"] += n_paths * _scalar(losses.brier)
            weighted["normalized_kbe_mse"] += n_paths * _scalar(losses.normalized_kbe_mse)
            weighted["interface_mse"] += n_paths * _scalar(losses.interface_mse)
            weighted["boundary_mse"] += n_paths * _scalar(losses.boundary_mse)
        if path_count <= 0:
            raise RuntimeError("epoch produced no path exposures")
        record = {
            "epoch": epoch_index + 1,
            "train_total": weighted["total"] / path_count,
            "train_brier": weighted["brier"] / path_count,
            "train_normalized_kbe_mse": weighted["normalized_kbe_mse"] / path_count,
            "train_interface_mse": weighted["interface_mse"] / path_count,
            "train_boundary_mse": weighted["boundary_mse"] / path_count,
            "path_count": path_count,
            "optimizer_steps": step_count,
            "batch_paths": training_value["batch_paths"],
            "prefetch_workers": prefetch_workers,
            "epoch_wall_seconds": time.perf_counter() - epoch_started,
            "gpu_memory_allocated_bytes": int(torch.cuda.memory_allocated()),
            "gpu_memory_reserved_bytes": int(torch.cuda.memory_reserved()),
            "gpu_memory_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        torch.save(
            {
                "candidate_id": candidate_value["id"],
                "seed": seed,
                "epoch": epoch_index + 1,
                "batch_paths": training_value["batch_paths"],
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            last_path,
        )

    summary = {
        "schema": SCHEMA,
        "role": "plotting_only_not_paper_authority",
        "runtime": "throughput",
        "candidate_id": candidate_value["id"],
        "seed": seed,
        "epochs": epochs,
        "resumed_from_epoch": start_epoch,
        "dataset_sha256": dataset["dataset_sha256"],
        "dataset_manifest_sha256": dataset["dataset_manifest_sha256"],
        "device": DEVICE,
        "batch_paths": training_value["batch_paths"],
        "prefetch_workers": prefetch_workers,
        "prefetch_depth": prefetch_depth,
        "training_wall_seconds": time.perf_counter() - started,
        "history_path": str(history_path),
        "confirmation_outcomes_used": False,
    }
    (fit_dir / "fit_complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _run_probe_batch(
    *,
    dataset: Any,
    all_paths: Any,
    candidate: dict[str, Any],
    batch_paths: int,
    prefetch_workers: int,
    measured_steps: int,
) -> dict[str, Any]:
    if str(RECOVERY_ROOT) not in sys.path:
        sys.path.insert(0, str(RECOVERY_ROOT))
    from src.full_state_graph_kbe import (
        _clip_finite_loss_and_gradients,
        _normalize_candidate,
        _normalize_training,
        _require_finite_model_state,
        full_state_graph_kbe_losses,
    )
    from src.full_state_graph_model import FullStateGraphCommittor
    import numpy as np
    import torch

    candidate_value = _normalize_candidate(
        {**candidate, "training": _training_with_batch(batch_paths)}
    )
    training_value = _normalize_training(candidate_value["training"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEEDS[0])
    model = FullStateGraphCommittor(training_value["model_config"]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_value["learning_rate"],
        weight_decay=training_value["weight_decay"],
    )
    shuffled = all_paths.copy()
    np.random.default_rng(SEEDS[0]).shuffle(shuffled)
    iterator = iter_loss_batches_parallel(
        dataset,
        shuffled,
        batch_paths=batch_paths,
        prefetch_workers=prefetch_workers,
        prefetch_depth=max(prefetch_workers, 8),
    )
    model.train()
    # Warmup one step so kernels/caches exist, then measure.
    current_paths, batch, prepared = next(iterator)
    optimizer.zero_grad(set_to_none=True)
    losses = full_state_graph_kbe_losses(
        model,
        batch,
        lambda_kbe=float(candidate_value["lambda_kbe"]),
        lambda_interface=float(candidate_value["lambda_interface"]),
        compute_diagnostics=True,
        _prepared_graph_arrays=prepared,
    )
    losses.total.backward()
    _clip_finite_loss_and_gradients(
        model,
        losses.total,
        training_value["gradient_clip_norm"],
        phase="probe",
        loss_error_message="probe loss is nonfinite",
    )
    optimizer.step()
    _require_finite_model_state(model, phase="probe")
    torch.cuda.synchronize()

    path_count = 0
    step_count = 0
    started = time.perf_counter()
    for current_paths, batch, prepared in iterator:
        optimizer.zero_grad(set_to_none=True)
        losses = full_state_graph_kbe_losses(
            model,
            batch,
            lambda_kbe=float(candidate_value["lambda_kbe"]),
            lambda_interface=float(candidate_value["lambda_interface"]),
            compute_diagnostics=True,
            _prepared_graph_arrays=prepared,
        )
        losses.total.backward()
        _clip_finite_loss_and_gradients(
            model,
            losses.total,
            training_value["gradient_clip_norm"],
            phase="probe",
            loss_error_message="probe loss is nonfinite",
        )
        optimizer.step()
        path_count += int(current_paths.size)
        step_count += 1
        if step_count >= measured_steps:
            break
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if path_count <= 0 or elapsed <= 0:
        raise RuntimeError("probe produced no measured steps")
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
    del model, optimizer, losses
    torch.cuda.empty_cache()
    paths_per_sec = path_count / elapsed
    epoch_seconds = 1600.0 / paths_per_sec
    return {
        "batch_paths": batch_paths,
        "prefetch_workers": prefetch_workers,
        "measured_steps": step_count,
        "measured_paths": path_count,
        "elapsed_seconds": elapsed,
        "paths_per_sec": paths_per_sec,
        "epoch_seconds_estimate": epoch_seconds,
        "peak_allocated_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "fits_in_one_worker": peak_reserved_mib + VRAM_HEADROOM_MIB <= VRAM_TOTAL_MIB,
        "fits_in_three_workers": 3.0 * peak_reserved_mib + VRAM_HEADROOM_MIB
        <= THREE_WORKER_CAP_MIB,
    }


def probe(output_root: Path) -> dict[str, Any]:
    apply_formal_environment()
    configure_throughput_torch_runtime()
    dataset, all_paths = _load_dataset()
    candidate = dict(CANDIDATES[0])
    rows: list[dict[str, Any]] = []
    for batch_paths in PROBE_BATCHES:
        try:
            row = _run_probe_batch(
                dataset=dataset,
                all_paths=all_paths,
                candidate=candidate,
                batch_paths=batch_paths,
                prefetch_workers=8,
                measured_steps=4,
            )
        except Exception as error:
            message = str(error).lower()
            if "out of memory" in message:
                rows.append(
                    {
                        "batch_paths": batch_paths,
                        "oom": True,
                        "error": str(error)[:300],
                    }
                )
                break
            raise
        rows.append(row)
        if not row["fits_in_one_worker"]:
            break

    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for row in rows:
        if not row.get("fits_in_one_worker"):
            continue
        peak = float(row["peak_reserved_mib"])
        for worker_count in (1, 2, 3):
            cap = VRAM_TOTAL_MIB if worker_count == 1 else THREE_WORKER_CAP_MIB
            if worker_count * peak + VRAM_HEADROOM_MIB > cap:
                continue
            efficiency = 1.0 if worker_count == 1 else 0.80
            estimated = efficiency * worker_count * float(row["paths_per_sec"])
            ranked.append((estimated, worker_count, row))
    if not ranked:
        raise RuntimeError("no probe batch size fit in GPU memory")
    estimated_paths_per_sec, worker_count, best = max(ranked, key=lambda item: item[0])

    epoch_seconds = 1600.0 / estimated_paths_per_sec
    total_epochs = 44 + 35 + 44
    selected = {
        "schema": SCHEMA,
        "runtime": "throughput",
        "role": "plotting_only_not_paper_authority",
        "batch_paths": int(best["batch_paths"]),
        "worker_count": worker_count,
        "prefetch_workers": 8 if worker_count == 1 else 6,
        "prefetch_depth": 16 if worker_count == 1 else 12,
        "single_worker_paths_per_sec": float(best["paths_per_sec"]),
        "estimated_parallel_paths_per_sec": estimated_paths_per_sec,
        "estimated_epoch_seconds": epoch_seconds,
        "estimated_full_run_hours": total_epochs * epoch_seconds / 3600.0,
        "baseline_batch8_epoch_seconds": 205.79526609997265,
        "baseline_serial_hours": (3 * 44 + 3 * 35 + 3 * 44) * 205.79526609997265 / 3600.0,
        "baseline_three_wide_hours": (44 + 35 + 44) * 205.79526609997265 / 3600.0,
        "probe_rows": rows,
        "frozen_batch_paths": 8,
        "note": (
            "Throughput profile changes batch size, TF32, and prefetch depth. "
            "Curves are plotting-only and are not the frozen G3 optimizer path."
        ),
    }
    path = output_root / "selected_profile.json"
    path.write_text(json.dumps(selected, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(selected, ensure_ascii=False, indent=2, sort_keys=True))
    return selected


def _candidate_by_id(candidate_id: str) -> dict[str, Any]:
    for item in CANDIDATES:
        if item["id"] == candidate_id:
            return dict(item)
    raise KeyError(candidate_id)


def sample_gpu(output_root: Path, stop_path: Path) -> None:
    log_path = output_root / "gpu_telemetry.jsonl"
    while not stop_path.exists():
        query = (
            "timestamp,name,utilization.gpu,utilization.memory,"
            "memory.used,memory.total,power.draw,power.limit,temperature.gpu,pstate"
        )
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        line = completed.stdout.strip()
        if line:
            fields = [part.strip() for part in line.split(",")]
            record = {
                "unix_time": time.time(),
                "raw": line,
                "utilization_gpu_percent": fields[2] if len(fields) > 2 else None,
                "memory_used_mib": fields[4] if len(fields) > 4 else None,
                "power_draw_watts": fields[6] if len(fields) > 6 else None,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        time.sleep(1.0)


def _read_profile(output_root: Path) -> dict[str, Any]:
    path = output_root / "selected_profile.json"
    if not path.exists():
        return {
            "batch_paths": 8,
            "worker_count": 3,
            "prefetch_workers": 6,
            "prefetch_depth": 12,
        }
    return json.loads(path.read_text(encoding="utf-8"))


def launch_worker(
    *,
    script_path: Path,
    output_root: Path,
    candidate_id: str,
    seed: int,
    log_path: Path,
    batch_paths: int,
    prefetch_workers: int,
    prefetch_depth: int,
) -> subprocess.Popen[Any]:
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    for name in (
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_CUDA_ALLOC_CONF",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
        "NVIDIA_TF32_OVERRIDE",
        "CUDA_LAUNCH_BLOCKING",
    ):
        env.pop(name, None)
    handle = log_path.open("a", encoding="utf-8")
    return subprocess.Popen(
        [
            str(PYTHON),
            str(script_path),
            "--mode",
            "worker",
            "--output-root",
            str(output_root),
            "--candidate",
            candidate_id,
            "--seed",
            str(seed),
            "--batch-paths",
            str(batch_paths),
            "--prefetch-workers",
            str(prefetch_workers),
            "--prefetch-depth",
            str(prefetch_depth),
        ],
        cwd=str(RECOVERY_ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )


def orchestrate(output_root: Path, *, candidate_ids: list[str] | None = None) -> None:
    root = assert_isolated_output(output_root)
    pre = frozen_lock()
    profile = _read_profile(root)
    script_path = Path(__file__).resolve()
    chosen = [
        item for item in CANDIDATES if candidate_ids is None or item["id"] in candidate_ids
    ]
    worker_count = int(profile.get("worker_count", 3))
    batch_paths = int(profile.get("batch_paths", 8))
    prefetch_workers = int(profile.get("prefetch_workers", 6))
    prefetch_depth = int(profile.get("prefetch_depth", 12))
    manifest = {
        "schema": SCHEMA,
        "role": "plotting_only_not_paper_authority",
        "runtime": "throughput",
        "confirmation_outcomes_used": False,
        "pre_lock": pre,
        "profile": profile,
        "worker_count": worker_count,
        "batch_paths": batch_paths,
        "seeds": list(SEEDS),
        "candidates": chosen,
        "started_unix": time.time(),
    }
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    stop_path = root / "STOP_GPU_SAMPLER"
    if stop_path.exists():
        stop_path.unlink()
    sampler = subprocess.Popen(
        [
            str(PYTHON),
            str(script_path),
            "--mode",
            "gpu-sampler",
            "--output-root",
            str(root),
        ],
        cwd=str(RECOVERY_ROOT),
    )
    try:
        for candidate in chosen:
            seeds = list(SEEDS)
            for start in range(0, len(seeds), worker_count):
                chunk = seeds[start : start + worker_count]
                processes = []
                for seed in chunk:
                    log_path = _fit_dir(root, candidate["id"], seed) / "worker_stdout.log"
                    processes.append(
                        launch_worker(
                            script_path=script_path,
                            output_root=root,
                            candidate_id=candidate["id"],
                            seed=seed,
                            log_path=log_path,
                            batch_paths=batch_paths,
                            prefetch_workers=prefetch_workers,
                            prefetch_depth=prefetch_depth,
                        )
                    )
                codes = [proc.wait() for proc in processes]
                if any(code != 0 for code in codes):
                    raise RuntimeError(
                        f"{candidate['id']} workers failed with codes {codes}"
                    )
    finally:
        stop_path.write_text("stop\n", encoding="utf-8")
        try:
            sampler.wait(timeout=10)
        except Exception:
            sampler.kill()
    post = frozen_lock()
    if post != pre:
        raise RuntimeError("frozen Graph-KBE artifacts changed during plotting retrain")
    manifest["finished_unix"] = time.time()
    manifest["post_lock"] = post
    manifest["status"] = "completed"
    (root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("worker", "orchestrate", "smoke", "gpu-sampler", "probe"),
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--candidate", type=str, default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidates", type=str, default="")
    parser.add_argument("--batch-paths", type=int, default=0)
    parser.add_argument("--prefetch-workers", type=int, default=0)
    parser.add_argument("--prefetch-depth", type=int, default=0)
    args = parser.parse_args()
    output_root = assert_isolated_output(args.output_root)
    if args.mode == "gpu-sampler":
        sample_gpu(output_root, output_root / "STOP_GPU_SAMPLER")
        return 0
    if args.mode == "probe":
        probe(output_root)
        return 0
    profile = _read_profile(output_root)
    batch_paths = int(args.batch_paths or profile.get("batch_paths") or 8)
    prefetch_workers = int(args.prefetch_workers or profile.get("prefetch_workers") or 6)
    prefetch_depth = int(args.prefetch_depth or profile.get("prefetch_depth") or 12)
    if args.mode == "worker":
        candidate = _candidate_by_id(args.candidate)
        summary = train_one(
            candidate=candidate,
            seed=int(args.seed),
            output_root=output_root,
            batch_paths=batch_paths,
            prefetch_workers=prefetch_workers,
            prefetch_depth=prefetch_depth,
        )
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    if args.mode == "smoke":
        candidate = dict(_candidate_by_id(args.candidate or "G2_KBE_1"))
        candidate["epochs"] = 1
        summary = train_one(
            candidate=candidate,
            seed=int(args.seed or SEEDS[0]),
            output_root=output_root,
            batch_paths=batch_paths,
            prefetch_workers=prefetch_workers,
            prefetch_depth=prefetch_depth,
        )
        frozen_lock()
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0
    ids = [part for part in args.candidates.split(",") if part] or None
    orchestrate(output_root, candidate_ids=ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
