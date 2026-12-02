"""Fixed sample-size extension of the published Graph-KBE experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from src.full_state_graph_kbe import (
    _PREVALIDATED_GRAPH_BATCH_TOKEN,
    _fit_graph_ensemble_member,
    _normalize_candidate,
    _normalize_training,
    _predict_graph_rows,
)
from src.full_state_graph_model import (
    _coalesced_full_state_graph_transfer_mode,
    load_full_state_graph_checkpoint,
    save_full_state_graph_checkpoint,
)
from src.full_state_graph_runner import (
    _unpack_graph_chunk,
    load_verified_full_state_kbe_dataset,
    load_verified_graph_ensemble,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def authenticate(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def whole_path_subsets(path_ids, counts, seed):
    paths = np.unique(path_ids)
    if list(counts) != sorted(set(counts)) or not counts or counts[0] < 1 or len(paths) != counts[-1]:
        raise ValueError("Path counts must be increasing and span the development bank")
    permutation = np.random.default_rng(seed).permutation(paths)
    return {count: np.sort(permutation[:count]) for count in counts}


class FitLog:
    def __init__(self, path):
        self.path = path
        self.started = time.perf_counter()
        self.steps = self.paths = self.rows = self.epochs = 0

    def optimizer_step(self, fit_id, *, path_exposures, row_exposures):
        self.steps += 1
        self.paths += path_exposures
        self.rows += row_exposures

    def epoch_complete(self, fit_id):
        self.epochs += 1
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(self.snapshot()) + "\n")
        print(f"{fit_id} epoch {self.epochs} steps {self.steps} seconds {time.perf_counter() - self.started:.1f}", flush=True)

    def snapshot(self):
        return dict(epochs=self.epochs, optimizer_steps=self.steps, path_exposures=self.paths,
                    row_exposures=self.rows, elapsed_seconds=time.perf_counter() - self.started)


def training_parameters(protocol, design):
    model = {name: protocol["model"][name] for name in (
        "hidden_dim", "message_blocks", "mlp_layers", "activation", "dropout"
    )}
    candidate = next(row for row in protocol["candidates"] if row["id"] == design["candidate_id"])
    candidate = _normalize_candidate({
        **candidate, "training": {**protocol["training"], "model_config": model}
    })
    if design["model_seeds"] != protocol["model"]["model_seeds"]:
        raise ValueError("Initialization seeds differ from the published protocol")
    return candidate, _normalize_training(candidate["training"])


def requested_fits(design, *, smoke=False, counts=None, fit_pairs=None):
    allowed = {(count, seed) for count in design["path_counts"] for seed in design["model_seeds"]}
    if fit_pairs and (smoke or counts):
        raise ValueError("Explicit fit pairs cannot be combined with path-count or smoke mode")
    if fit_pairs:
        pairs = fit_pairs
    else:
        selected_counts = [400] if smoke else (counts or list(reversed(design["path_counts"])))
        seeds = design["model_seeds"][:1] if smoke else design["model_seeds"]
        pairs = [(count, seed) for count in selected_counts for seed in seeds]
    if len(pairs) != len(set(pairs)) or not set(pairs).issubset(allowed):
        raise ValueError("Fits must be unique path-count and seed pairs from the frozen design")
    return pairs


def parse_fit_pair(text):
    try:
        count, seed = text.split(":")
        return int(count), int(seed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fit must be PATH_COUNT:MODEL_SEED") from exc


def fit(args, design, protocol):
    candidate, training = training_parameters(protocol, design)
    pairs = requested_fits(design, smoke=args.smoke, counts=args.path_count, fit_pairs=args.fit_pair)
    dataset = load_verified_full_state_kbe_dataset(
        args.development, expected_manifest_sha256=design["development_manifest_sha256"],
        graph_load_workers=args.io_workers,
    )
    subsets = whole_path_subsets(dataset["path_ids"], design["path_counts"], design["subset_seed"])
    subset_receipt = {
        str(count): {"path_ids": paths.tolist(), "source_path_ids": dataset["source_path_id_by_path"][paths].tolist(),
                     "positive_paths": int(dataset["path_outcomes"][paths].sum())}
        for count, paths in subsets.items()
    }
    write_json(args.output / "whole_path_subsets.json", subset_receipt)
    if any(not 0 < subset_receipt[str(count)]["positive_paths"] < count for count in subsets):
        raise ValueError("Fixed nested subsets lack endpoint class support")
    for count, seed in pairs:
        paths = subsets[count]
        fit_id = f"n{count}_seed{seed}"
        folder = args.output / fit_id
        folder.mkdir()
        log = FitLog(folder / "epochs.jsonl")
        epochs = 1 if args.smoke else design["epochs"]
        with _coalesced_full_state_graph_transfer_mode(True):
            model = _fit_graph_ensemble_member(
                dataset, candidate_value=candidate, training_value=training, all_paths=paths,
                seed=seed, epochs=epochs, device=args.device, fit_tracker=log, fit_id=fit_id,
                phase="iise_revision_sensitivity", prefetch_batches=True,
            )
        receipt = log.snapshot()
        if (receipt["optimizer_steps"], receipt["path_exposures"], receipt["row_exposures"]) != (
            epochs * math.ceil(count / training["batch_paths"]), epochs * count,
            epochs * count * dataset["expected_rows_per_path"],
        ):
            raise RuntimeError(f"Training exposures differ from the frozen schedule for {fit_id}")
        metadata = save_full_state_graph_checkpoint(
            model, folder / "weights.pt", folder / "checkpoint.json",
            context_sha256=dataset["graph_context_sha256"], source_commit=args.source_commit, seed=seed,
        )
        write_json(folder / "complete.json", {
            **receipt, "path_count": count, "seed": seed, "candidate": candidate["id"],
            "weights_sha256": metadata["weights_sha256"], "dataset_sha256": dataset["dataset_sha256"],
            "subset_receipt_sha256": sha256(args.output / "whole_path_subsets.json"),
        })
        del model


def load_sensitivity_models(roots, design, device, *, counts=None):
    roots = [roots] if isinstance(roots, Path) else list(roots)
    models = {}
    for count in design["path_counts"] if counts is None else counts:
        for seed in design["model_seeds"]:
            name = f"n{count}_seed{seed}"
            locations = [root for root in roots if (root / name / "complete.json").is_file()]
            if len(locations) != 1:
                raise ValueError(f"Expected one authenticated fit receipt for {name}")
            root = locations[0]
            folder = root / name
            receipt = load_json(folder / "complete.json")
            authenticate(folder / "weights.pt", receipt["weights_sha256"])
            if (receipt["path_count"], receipt["seed"], receipt["epochs"]) != (count, seed, design["epochs"]):
                raise ValueError(f"Fit schedule binding changed: {folder}")
            authenticate(root / "whole_path_subsets.json", receipt["subset_receipt_sha256"])
            model, _ = load_full_state_graph_checkpoint(
                folder / "weights.pt", folder / "checkpoint.json", device=device,
            )
            models[name] = model.eval()
    return models


def load_published_models(root, design, device):
    manifest_path = root / "ensemble_manifest.json"
    manifest_hash = design["published_ensemble_manifest_sha256"]
    authenticate(manifest_path, manifest_hash)
    manifest = load_json(manifest_path)
    if (manifest["selected_candidate"], manifest["epoch_count"], manifest["model_seeds"]) != (
        design["candidate_id"], design["epochs"], design["model_seeds"],
    ):
        raise ValueError("Published ensemble differs from the sensitivity design")
    models = load_verified_graph_ensemble(
        root, {**manifest["files"], "ensemble_manifest.json": manifest_hash}, device=device,
        expected_training_data_provenance=manifest["training_data_provenance"],
    )
    return [model.eval() for model in models]


def path_mean(values, path_ids, path_count):
    return np.bincount(path_ids, weights=values, minlength=path_count) / np.bincount(path_ids, minlength=path_count)


def paired_bootstrap(values, seed, replications):
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, replications, 100):
        size = min(100, replications - start)
        means.extend(np.mean(values[rng.integers(0, len(values), size=(size, len(values)))], axis=1))
    return np.quantile(means, [0.025, 0.975]).tolist()


def validate(args, design):
    complete_counts = design["path_counts"][:-1] if args.published_full_control else design["path_counts"]
    models = load_sensitivity_models(args.fits, design, args.device, counts=complete_counts)
    for seed, model in zip(design["model_seeds"], load_published_models(args.published, design, args.device), strict=True):
        models[f"published_seed{seed}"] = model
    root = args.validation
    manifest_path = root / "dataset_manifest.json"
    authenticate(manifest_path, design["validation_manifest_sha256"])
    manifest = load_json(manifest_path)
    authenticate(root / "dataset_arrays.npz", manifest["files"]["dataset_arrays.npz"])
    with np.load(root / "dataset_arrays.npz", allow_pickle=False) as arrays:
        path_ids, row_times, outcomes = (arrays[name] for name in ("path_ids", "row_times", "outcomes"))
    paths = design["validation_paths"]
    if not np.array_equal(np.bincount(path_ids), np.full(paths, design["validation_rows_per_path"])):
        raise ValueError("Validation path coverage differs from the frozen design")
    predictions = {name: np.full(len(path_ids), np.nan) for name in models}
    next_row = 0
    for shard in manifest["collections"]["current_graphs"]:
        graph_file = root / shard["file"]
        authenticate(graph_file, manifest["files"][shard["file"]])
        graphs = _unpack_graph_chunk(graph_file, validate_graphs=False)
        start, stop = shard["start"], shard["stop"]
        if start != next_row or stop - start != len(graphs) or stop > len(path_ids):
            raise ValueError(f"Validation graph shard misaligned: {graph_file}")
        for offset in range(0, len(graphs), 96):
            batch = {"current_graphs": graphs[offset:offset + 96],
                     "row_times": row_times[start + offset:min(start + offset + 96, stop)],
                     "_prevalidated_graph_batch_token": _PREVALIDATED_GRAPH_BATCH_TOKEN}
            for name, model in models.items():
                result = _predict_graph_rows(model, batch, device=args.device)
                predictions[name][start + offset:start + offset + len(result)] = result
        next_row = stop
        print(f"Validated graphs through row {next_row}", flush=True)
    if not all(np.all(np.isfinite(p) & (p >= 0) & (p <= 1)) for p in predictions.values()):
        raise ValueError("Validation predictions are incomplete or invalid")
    for count in [*complete_counts, "published"]:
        prefix = f"n{count}" if isinstance(count, int) else count
        predictions[prefix] = np.mean([predictions[f"{prefix}_seed{seed}"] for seed in design["model_seeds"]], axis=0)
    authenticate(args.published_predictions, design["published_predictions_sha256"])
    with np.load(args.published_predictions, allow_pickle=False) as frozen:
        if not np.array_equal(frozen["path_ids"], path_ids) or not np.array_equal(frozen["outcomes"], outcomes):
            raise ValueError("Reconstructed validation rows differ from the published order")
        max_diff = float(np.max(np.abs(frozen["graph_kbe_predictions"] - predictions["published"])))
    if max_diff > design["published_prediction_absolute_tolerance"]:
        raise ValueError(f"Published checkpoint predictions differ by {max_diff:.6g}")
    losses = {key: path_mean((value - outcomes) ** 2, path_ids, paths) for key, value in predictions.items()}
    np.savez_compressed(args.output / "validation_predictions.npz", **predictions, outcomes=outcomes, path_ids=path_ids, row_times=row_times)
    np.savez_compressed(args.output / "validation_path_losses.npz", **losses)
    full_control = "published" if args.published_full_control else f"n{design['path_counts'][-1]}"
    full = losses[full_control]
    write_json(args.output / "validation_summary.json", {
        "validation_paths": paths, "validation_rows": len(path_ids), "published_max_abs_prediction_delta": max_diff,
        "brier": {key: float(value.mean()) for key, value in losses.items()},
        "full_control": full_control,
        "paired_whole_path_bootstrap_difference_vs_full": {
            f"n{count}": {"estimate": float((losses[f'n{count}'] - full).mean()),
                         "interval_95": paired_bootstrap(losses[f"n{count}"] - full, design["bootstrap_seed"], design["bootstrap_replications"])}
            for count in design["path_counts"][:-1]
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "validate"])
    for name in ("design", "protocol", "output", "development", "validation", "published", "published-predictions"):
        parser.add_argument(f"--{name}", type=Path, required=name in {"design", "protocol", "output"})
    parser.add_argument("--fits", type=Path, action="append")
    parser.add_argument("--path-count", type=int, action="append")
    parser.add_argument("--fit-pair", type=parse_fit_pair, action="append", metavar="PATH_COUNT:MODEL_SEED")
    parser.add_argument("--published-full-control", action="store_true")
    parser.add_argument("--source-commit")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--io-workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    design, protocol = load_json(args.design), load_json(args.protocol)
    from src.graph_kbe_runtime import configure_formal_torch_runtime

    configure_formal_torch_runtime(protocol["formal_runtime_evidence"])
    args.output.mkdir(parents=True, exist_ok=False)
    if args.phase == "fit":
        fit(args, design, protocol)
    else:
        validate(args, design)


if __name__ == "__main__":
    main()
