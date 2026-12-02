"""Representative T0 aliasing data generation, artifacting, and profile pilots."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .case_3x4_delta5 import build_case_from_config
from .unified_path_bank import collect_unified_path_bank
from .compute_profile import select_cpu_worker_budget
from .main_state_aliasing import (
    cross_fitted_brier_aliasing,
    evaluate_projection_aliasing_gate,
    extract_high_resolution_aliasing_rows,
    hash_aliasing_dataset,
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_dataset_atomic(path: Path, dataset: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            projected_features=np.asarray(dataset["projected_features"]),
            projected_feature_names=np.asarray(
                dataset["projected_feature_names"], dtype=np.str_
            ),
            high_resolution_features=np.asarray(
                dataset["high_resolution_features"]
            ),
            high_resolution_feature_names=np.asarray(
                dataset["high_resolution_feature_names"], dtype=np.str_
            ),
            outcomes=np.asarray(dataset["outcomes"]),
            cluster_ids=np.asarray(dataset["cluster_ids"], dtype=np.str_),
            source_path_ids=np.asarray(dataset["source_path_ids"]),
            source_row_indices=np.asarray(dataset["source_row_indices"]),
        )
    os.replace(temporary, path)


def build_raw_path_tape_manifest(
    path_tapes: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Hash every raw NPZ shard in deterministic simulation-chunk order."""

    if str(path_tapes.get("storage", "")).lower() != "npz_shards":
        raise ValueError("raw path-tape evidence must use npz_shards storage")
    output = Path(output_dir).resolve()
    shards = [dict(shard) for shard in path_tapes.get("shards", [])]
    if not shards:
        raise ValueError("raw path-tape evidence contains no shards")
    if not all("shard_index" in shard for shard in shards):
        raise ValueError("every raw path-tape shard requires shard_index")
    shards.sort(key=lambda shard: int(shard["shard_index"]))
    indices = [int(shard["shard_index"]) for shard in shards]
    if indices != list(range(len(shards))):
        raise ValueError("raw path-tape shard indices must be contiguous from zero")

    rows: list[dict[str, Any]] = []
    for shard in shards:
        shard_path = Path(str(shard["path"])).resolve()
        try:
            relative_path = shard_path.relative_to(output)
        except ValueError as exc:
            raise ValueError("raw path-tape shard lies outside its output directory") from exc
        if not shard_path.is_file():
            raise FileNotFoundError(shard_path)
        rows.append(
            {
                "shard_index": int(shard["shard_index"]),
                "relative_path": relative_path.as_posix(),
                "sha256": _file_sha256(shard_path),
                "size_bytes": int(shard_path.stat().st_size),
                "n_paths": int(shard.get("n_paths", 0)),
                "n_slices": int(shard.get("n_slices", 0)),
                "doob_recorded_slices": int(
                    shard.get("doob_recorded_slices", 0)
                ),
            }
        )
    declared_paths = int(path_tapes.get("n_paths", 0))
    observed_paths = int(sum(row["n_paths"] for row in rows))
    if observed_paths != declared_paths:
        raise ValueError(
            "raw path-tape manifest path count does not match collection metadata"
        )
    manifest = {
        "schema_version": "main_raw_path_tape_manifest_v1",
        "storage": "npz_shards",
        "n_shards": int(len(rows)),
        "n_paths": observed_paths,
        "n_slices": int(sum(row["n_slices"] for row in rows)),
        "total_size_bytes": int(sum(row["size_bytes"] for row in rows)),
        "shards": rows,
    }
    _write_json_atomic(output / "raw_path_tape_manifest.json", manifest)
    return manifest


def build_seed_manifest(
    output_dir: str | Path,
    *,
    case_id: str,
    replicate: int,
    base_seed: int,
    n_rep: int,
) -> dict[str, Any]:
    """Persist the exact ordered path-seed namespace used by one run."""

    if int(n_rep) <= 0:
        raise ValueError("seed manifest n_rep must be positive")
    seed_values = [int(base_seed) + index for index in range(int(n_rep))]
    manifest = {
        "schema_version": "main_seed_manifest_v1",
        "case_id": str(case_id),
        "replicate": int(replicate),
        "base_seed": int(base_seed),
        "n_rep": int(n_rep),
        "seed_values": seed_values,
        "seed_values_sha256": _canonical_sha256(seed_values),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / "seed_manifest.json", manifest)
    return manifest


def materialize_aliasing_artifacts(
    dataset: Mapping[str, Any],
    policy: Mapping[str, Any],
    output_dir: str | Path,
    *,
    metadata: Mapping[str, Any],
    additional_manifest_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Write raw rows, diagnostic, claim gate, metadata, and a file manifest."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if str(metadata.get("evidence_partition", "")) != "calibration_only":
        raise ValueError("aliasing artifacts must use calibration_only evidence")
    if bool(metadata.get("confirmation_outcomes_used", True)):
        raise ValueError("confirmation outcomes are forbidden for aliasing artifacts")
    diagnostic = cross_fitted_brier_aliasing(
        outcomes=dataset["outcomes"],
        projected_features=dataset["projected_features"],
        high_resolution_features=dataset["high_resolution_features"],
        cluster_ids=dataset["cluster_ids"],
        n_folds=int(policy["cross_fit_folds"]),
        seed=int(metadata.get("cross_fit_seed", 20260710)),
        ridge_penalty=float(policy["ridge_penalty"]),
        confidence_level=float(policy["confidence_level"]),
    )
    gate = evaluate_projection_aliasing_gate(diagnostic, policy)
    dataset_sha256 = hash_aliasing_dataset(dataset)
    resolved_metadata = {
        **dict(metadata),
        "dataset_sha256": dataset_sha256,
        "n_rows": int(dataset["n_rows"]),
        "n_paths_with_rows": int(dataset["n_paths_with_rows"]),
        "state_schema": str(dataset["state_schema"]),
        "projected_feature_names": list(dataset["projected_feature_names"]),
        "high_resolution_feature_count": int(
            len(dataset["high_resolution_feature_names"])
        ),
        "row_sampling_seed": int(dataset["row_sampling_seed"]),
        "max_rows_per_path": int(dataset["max_rows_per_path"]),
    }
    rows_path = output / "aliasing_rows.npz"
    diagnostic_path = output / "aliasing_diagnostic.json"
    gate_path = output / "aliasing_gate.json"
    metadata_path = output / "run_metadata.json"
    _write_dataset_atomic(rows_path, dataset)
    _write_json_atomic(diagnostic_path, diagnostic)
    _write_json_atomic(gate_path, gate)
    _write_json_atomic(metadata_path, resolved_metadata)
    files = {
        path.name: _file_sha256(path)
        for path in (rows_path, diagnostic_path, gate_path, metadata_path)
    }
    resolved_output = output.resolve()
    for extra_path_like in additional_manifest_paths:
        extra_path = Path(extra_path_like).resolve()
        try:
            relative_path = extra_path.relative_to(resolved_output).as_posix()
        except ValueError as exc:
            raise ValueError("additional manifest file lies outside output directory") from exc
        if not extra_path.is_file():
            raise FileNotFoundError(extra_path)
        files[relative_path] = _file_sha256(extra_path)
    manifest = {
        "schema_version": "main_aliasing_manifest_v1",
        "dataset_sha256": dataset_sha256,
        "files": files,
    }
    _write_json_atomic(output / "sha256_manifest.json", manifest)
    return {
        "dataset_sha256": dataset_sha256,
        "diagnostic": diagnostic,
        "gate": gate,
        "metadata": resolved_metadata,
        "manifest": manifest,
        "output_dir": str(output),
    }


def build_performance_measurement(
    *,
    worker_slots: int,
    repeat_index: int,
    completed_replications: int,
    elapsed_seconds: float,
    peak_ram_gib: float,
    workload_sha256: str,
    seed_manifest_sha256: str,
    result_sha256: str,
    worker_failures: int = 0,
    fallback_to_serial: bool = False,
) -> dict[str, Any]:
    """Build one machine-readable measured-repeat row for profile selection."""

    return {
        "worker_slots": int(worker_slots),
        "repeat_index": int(repeat_index),
        "completed_replications": int(completed_replications),
        "elapsed_seconds": float(elapsed_seconds),
        "peak_ram_gib": float(peak_ram_gib),
        "worker_failures": int(worker_failures),
        "fallback_to_serial": bool(fallback_to_serial),
        "workload_sha256": str(workload_sha256),
        "seed_manifest_sha256": str(seed_manifest_sha256),
        "result_sha256": str(result_sha256),
    }


def select_performance_profile(
    measurements: Iterable[Mapping[str, Any]],
    runtime_contract: Mapping[str, Any],
) -> dict[str, Any]:
    hardware = dict(runtime_contract["hardware"])
    policy = dict(runtime_contract["performance_utilization_policy"])
    return select_cpu_worker_budget(
        list(measurements),
        policy,
        logical_cpu_count=int(hardware["logical_cpu_count"]),
        ram_total_gib=float(hardware["ram_total_gib"]),
    )


class _PeakProcessTreeMemory:
    def __init__(self, interval_seconds: float = 0.05):
        self.interval_seconds = float(interval_seconds)
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_loop(self) -> None:
        import psutil

        process = psutil.Process()
        while not self._stop.is_set():
            total = 0
            candidates = [process, *process.children(recursive=True)]
            for candidate in candidates:
                try:
                    total += int(candidate.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            self.peak_bytes = max(self.peak_bytes, total)
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> "_PeakProcessTreeMemory":
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @property
    def peak_gib(self) -> float:
        return float(self.peak_bytes / (1024.0**3))


def resolve_git_identity(
    repo_root: str | Path,
    *,
    require_clean: bool,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    head_result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    status_result = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    status_lines = [line for line in status_result.stdout.splitlines() if line]
    if require_clean and status_lines:
        preview = "; ".join(status_lines[:5])
        raise RuntimeError(f"source wt must be clean before evidence run: {preview}")
    return {
        "source_commit": head_result.stdout.strip(),
        "source_tree_clean": not status_lines,
        "source_status_entry_count": int(len(status_lines)),
        "source_status_sha256": _canonical_sha256(status_lines),
    }


def run_aliasing_case(
    *,
    repo_root: str | Path,
    case_id: str,
    replicate: int,
    n_rep: int,
    worker_slots: int,
    repeat_index: int,
    output_dir: str | Path,
    policy: Mapping[str, Any],
    max_rows_per_path: int = 2,
    row_sampling_seed: int = 20260710,
    successor_record_probability: float = 0.20,
    successor_rows_per_path: int = 4,
    measured: bool = True,
    require_clean_wt: bool = True,
) -> dict[str, Any]:
    """Generate one representative T0 path bank and materialize its diagnostic."""

    from configs.small_case_common import build_small_case

    if int(n_rep) <= 0:
        raise ValueError("n_rep must be positive")
    declared_waves = [
        int(value) for value in policy.get("diagnostic_replication_waves", [])
    ]
    if (
        bool(require_clean_wt)
        and declared_waves
        and int(n_rep) not in declared_waves
    ):
        raise ValueError("formal aliasing n_rep must be a declared diagnostic wave")
    if int(worker_slots) <= 0:
        raise ValueError("worker_slots must be positive")
    if int(max_rows_per_path) <= 0 or int(successor_rows_per_path) <= 0:
        raise ValueError("row caps must be positive")
    if not 0.0 < float(successor_record_probability) <= 1.0:
        raise ValueError("successor_record_probability must lie in (0, 1]")
    root = Path(repo_root).resolve()
    git_identity = resolve_git_identity(
        root,
        require_clean=bool(require_clean_wt),
    )
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"aliasing output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = build_small_case(
        str(case_id),
        profile="validation",
        replicate=int(replicate),
    )
    params = build_case_from_config(config)
    pathspace = deepcopy(config["pathspace_variational"])
    pathspace.update(
        {
            "record_doob_successors": True,
            "record_doob_transition_tape": True,
            "record_doob_compact_action_state": True,
            "doob_successor_record_prob": float(successor_record_probability),
            "doob_max_successor_slices_per_path": int(successor_rows_per_path),
        }
    )
    execution = {
        **dict(params.execution),
        "n_jobs": int(worker_slots),
        "chunk_size": 1,
        "path_tape_max_workers": int(worker_slots),
        "path_tape_chunk_size": 1,
        "path_tape_max_inflight_rep": int(worker_slots) * 2,
        "max_pending_chunks": int(worker_slots) * 2,
        "offload_path_tapes_to_disk": True,
        "path_tape_temp_dir": str(output / "raw_tapes"),
        "fallback_to_serial": False,
        "show_progress": True,
    }
    base_seed = int(pathspace["seed"])
    seed_manifest = build_seed_manifest(
        output,
        case_id=str(case_id),
        replicate=int(replicate),
        base_seed=base_seed,
        n_rep=int(n_rep),
    )
    seed_manifest_path = output / "seed_manifest.json"
    workload_contract = {
        "case_id": str(case_id),
        "replicate": int(replicate),
        "n_rep": int(n_rep),
        "base_seed": base_seed,
        "max_rows_per_path": int(max_rows_per_path),
        "row_sampling_seed": int(row_sampling_seed),
        "successor_record_probability": float(successor_record_probability),
        "successor_rows_per_path": int(successor_rows_per_path),
        "state_schema": "compact_markov_v2_t0",
    }
    with _PeakProcessTreeMemory() as memory:
        started = time.perf_counter()
        bank = collect_unified_path_bank(
            params,
            pathspace,
            n_rep=int(n_rep),
            tau_min=0.0,
            seed=base_seed,
            execution_cfg=execution,
            section_name=(
                f"T0 aliasing {case_id} workers={int(worker_slots)} "
                f"repeat={int(repeat_index)}"
            ),
        )
        elapsed = float(time.perf_counter() - started)
    if int(np.asarray(bank["succ"]).size) != int(n_rep):
        raise RuntimeError("aliasing path bank did not complete every replication")
    dataset = extract_high_resolution_aliasing_rows(
        bank["path_tapes"],
        max_rows_per_path=int(max_rows_per_path),
        seed=int(row_sampling_seed),
    )
    raw_manifest = build_raw_path_tape_manifest(bank["path_tapes"], output)
    raw_manifest_path = output / "raw_path_tape_manifest.json"
    dataset_sha256 = hash_aliasing_dataset(dataset)
    workload_sha256 = _canonical_sha256(workload_contract)
    measurement = build_performance_measurement(
        worker_slots=int(worker_slots),
        repeat_index=int(repeat_index),
        completed_replications=int(n_rep),
        elapsed_seconds=elapsed,
        peak_ram_gib=memory.peak_gib,
        workload_sha256=workload_sha256,
        seed_manifest_sha256=str(seed_manifest["seed_values_sha256"]),
        result_sha256=dataset_sha256,
    )
    additional_manifest_paths = [raw_manifest_path, seed_manifest_path]
    performance_path = output / "performance_measurement.json"
    if bool(measured):
        _write_json_atomic(performance_path, measurement)
        additional_manifest_paths.append(performance_path)
    metadata = {
        "case_id": str(case_id),
        "replicate": int(replicate),
        **git_identity,
        "evidence_partition": "calibration_only",
        "confirmation_outcomes_used": False,
        "cross_fit_seed": int(row_sampling_seed) + 1,
        "worker_slots": int(worker_slots),
        "repeat_index": int(repeat_index),
        "n_rep": int(n_rep),
        "path_bank_seed": base_seed,
        "workload_contract": workload_contract,
        "workload_sha256": workload_sha256,
        "seed_manifest": seed_manifest_path.name,
        "seed_manifest_sha256": str(seed_manifest["seed_values_sha256"]),
        "seed_manifest_file_sha256": _file_sha256(seed_manifest_path),
        "path_bank_timing": dict(bank.get("timing", {})),
        "peak_process_tree_ram_gib": memory.peak_gib,
        "raw_path_tape_manifest": raw_manifest_path.name,
        "raw_path_tape_manifest_sha256": _file_sha256(raw_manifest_path),
        "raw_path_tape_shard_count": int(raw_manifest["n_shards"]),
        "performance_measurement": performance_path.name if measured else None,
        "performance_measurement_sha256": (
            _file_sha256(performance_path) if measured else None
        ),
    }
    artifacts = materialize_aliasing_artifacts(
        dataset,
        policy,
        output,
        metadata=metadata,
        additional_manifest_paths=additional_manifest_paths,
    )
    if artifacts["dataset_sha256"] != dataset_sha256:
        raise RuntimeError("materialized aliasing dataset hash changed unexpectedly")
    return {**artifacts, "performance_measurement": measurement}


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run one representative aliasing bank")
    run.add_argument("--repo-root", type=Path, default=Path.cwd())
    run.add_argument("--case-id", default="mini_terminal_g")
    run.add_argument("--replicate", type=int, default=0)
    run.add_argument("--n-rep", type=int, required=True)
    run.add_argument("--worker-slots", type=int, required=True)
    run.add_argument("--repeat-index", type=int, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--max-rows-per-path", type=int, default=2)
    run.add_argument("--row-sampling-seed", type=int, default=20260710)
    run.add_argument("--successor-record-probability", type=float, default=0.20)
    run.add_argument("--successor-rows-per-path", type=int, default=4)
    run.add_argument("--warmup", action="store_true")
    run.add_argument(
        "--allow-dirty-source",
        action="store_true",
        help="development smoke only; formal evidence runs require a clean tree",
    )
    run.add_argument(
        "--preregistration",
        type=Path,
        default=Path("configs/preregistration.json"),
    )
    select = subparsers.add_parser("select", help="select from measured pilot rows")
    select.add_argument("--pilot-root", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument(
        "--preregistration",
        type=Path,
        default=Path("configs/preregistration.json"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    contract = _load_json(args.preregistration)
    if args.command == "run":
        result = run_aliasing_case(
            repo_root=args.repo_root,
            case_id=args.case_id,
            replicate=args.replicate,
            n_rep=args.n_rep,
            worker_slots=args.worker_slots,
            repeat_index=args.repeat_index,
            output_dir=args.output_dir,
            policy=contract["projection_aliasing_gate"],
            max_rows_per_path=args.max_rows_per_path,
            row_sampling_seed=args.row_sampling_seed,
            successor_record_probability=args.successor_record_probability,
            successor_rows_per_path=args.successor_rows_per_path,
            measured=not args.warmup,
            require_clean_wt=not args.allow_dirty_source,
        )
        print(json.dumps(result["gate"], ensure_ascii=False, sort_keys=True))
        return 0
    measurement_paths = sorted(args.pilot_root.rglob("performance_measurement.json"))
    if not measurement_paths:
        raise FileNotFoundError("no performance_measurement.json files found")
    measurements = [_load_json(path) for path in measurement_paths]
    selected = select_performance_profile(measurements, contract["runtime_environment"])
    _write_json_atomic(args.output, selected)
    print(json.dumps(selected, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
