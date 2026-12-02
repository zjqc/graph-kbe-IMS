"""Resumable parallel runners for the budgeted-action ranking study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from .budgeted_action_ranking import (
    EPSILON_COST_METHOD_ID,
    PARTITION_IDS,
    PILOT_PENDING_STATUS,
    SAFETY_GUARDED_METHOD_ID,
    action_matrix_scientific_sha256,
    build_budgeted_proposal_rankings,
    build_budgeted_ranking_freeze,
    build_budgeted_runtime_row,
    build_confirmation_method_freeze,
    build_epsilon_cost_budget_rankings,
    build_safety_guarded_budget_rankings,
    build_seeded_random_ranking,
    compile_budgeted_ranking_catalog,
    evaluate_budget_conditioned_context_rankings,
    evaluate_budgeted_context_rankings,
    evaluate_budgeted_partition_gate,
    select_budgeted_truth_worker_plan,
    summarize_budgeted_partition_metrics,
    validate_budgeted_ranking_protocol,
    validate_development_iteration_ledger,
    verify_budgeted_ranking_freeze,
    verify_confirmation_method_freeze,
)
from .engineering_action_catalog import canonical_sha256

ACTION_RESULT_SCHEMA_VERSION = "budgeted-action-result-v1"
ACTION_MATRIX_SCHEMA_VERSION = "budgeted-action-matrix-v1"
PROPOSAL_SCHEMA_VERSION = "budgeted-action-proposals-v1"
METHOD_PROPOSAL_SCHEMA_VERSION = "budgeted-action-method-proposal-v1"
DEVELOPMENT_REEVALUATION_SCHEMA_VERSION = (
    "budgeted-action-development-reevaluation-v1"
)
TRUTH_SCHEMA_VERSION = "budgeted-action-truth-v1"
RAW_METRICS = (
    "success",
    "shortfall",
    "lateness",
    "util_stage",
    "util_agv",
    "block_sum",
    "avg_W",
    "seeds",
)
_HEX = set("0123456789abcdef")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in _HEX for character in digest):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _safe_component(value: str, *, name: str) -> str:
    text = str(value).strip()
    if (
        not text
        or text in {".", ".."}
        or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in text)
    ):
        raise ValueError(f"{name} is not a safe artifact component")
    return text


def _normalized_array(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind in "iufcb":
        return np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    if array.dtype.kind == "U":
        return np.ascontiguousarray(array.astype(np.str_))
    raise ValueError("scientific arrays must be numeric, boolean, or Unicode")


def _action_metrics_sha256(values: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for field in (*RAW_METRICS, "stage_names"):
        if field not in values:
            raise ValueError(f"action result is missing {field}")
        array = _normalized_array(values[field])
        digest.update(field.encode())
        digest.update(array.dtype.str.encode())
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
        if array.dtype.kind == "U":
            digest.update("\u0000".join(array.reshape(-1).tolist()).encode())
        else:
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _validate_action_arrays(
    values: Mapping[str, Any],
    *,
    base_seed: int,
    n_pairs: int,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field in RAW_METRICS:
        if field not in values:
            raise ValueError(f"action result is missing {field}")
        array = _normalized_array(values[field])
        if array.ndim == 0 or int(array.shape[0]) != int(n_pairs):
            raise ValueError(f"action result {field} has the wrong pair count")
        normalized[field] = array
    seeds = np.asarray(normalized["seeds"], dtype=np.int64).reshape(-1)
    expected = np.arange(
        int(base_seed),
        int(base_seed) + int(n_pairs),
        dtype=np.int64,
    )
    if not np.array_equal(seeds, expected):
        raise ValueError("action result seed vector differs from the freeze")
    stage_names_raw = values.get("stage_names")
    if not isinstance(stage_names_raw, Sequence) or isinstance(
        stage_names_raw,
        (str, bytes),
    ):
        raise TypeError("action result stage names must be a sequence")
    stage_names = [str(value) for value in stage_names_raw]
    if not stage_names:
        raise ValueError("action result stage names must be nonempty")
    normalized["stage_names"] = stage_names
    normalized["timing"] = deepcopy(dict(values.get("timing", {})))
    return normalized


def _action_paths(
    raw_root: Path,
    physical_cell_id: str,
    action_id: str,
) -> tuple[Path, Path]:
    cell = _safe_component(physical_cell_id, name="physical cell ID")
    action = _safe_component(action_id, name="action ID")
    directory = raw_root / cell
    return directory / f"{action}.npz", directory / f"{action}.json"


def _save_action_result(
    raw_path: Path,
    metadata_path: Path,
    arrays: Mapping[str, Any],
    *,
    physical_cell_id: str,
    action_id: str,
    config_sha256: str,
    matrix_identity_sha256: str,
    base_seed: int,
    n_pairs: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        field: np.asarray(arrays[field])
        for field in RAW_METRICS
    }
    payload["stage_names"] = np.asarray(arrays["stage_names"], dtype=np.str_)
    temporary = raw_path.with_suffix(raw_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, raw_path)
    seeds = np.asarray(arrays["seeds"], dtype="<i8").reshape(-1)
    metadata = {
        "schema_version": ACTION_RESULT_SCHEMA_VERSION,
        "physical_cell_id": str(physical_cell_id),
        "action_id": str(action_id),
        "config_sha256": _require_sha256(config_sha256, name="cell config"),
        "matrix_identity_sha256": _require_sha256(
            matrix_identity_sha256,
            name="action matrix identity",
        ),
        "base_seed": int(base_seed),
        "n_pairs": int(n_pairs),
        "seed_vector_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(),
        "metrics_sha256": _action_metrics_sha256(arrays),
        "raw_npz_sha256": _file_sha256(raw_path),
        "elapsed_seconds": float(elapsed_seconds),
        "timer": "time.perf_counter",
    }
    _write_json_atomic(metadata_path, metadata)
    return metadata


def _load_action_result(
    raw_path: Path,
    metadata_path: Path,
    *,
    physical_cell_id: str,
    action_id: str,
    config_sha256: str,
    matrix_identity_sha256: str,
    base_seed: int,
    n_pairs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not raw_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(raw_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    required = {
        "schema_version": ACTION_RESULT_SCHEMA_VERSION,
        "physical_cell_id": str(physical_cell_id),
        "action_id": str(action_id),
        "config_sha256": _require_sha256(config_sha256, name="cell config"),
        "matrix_identity_sha256": _require_sha256(
            matrix_identity_sha256,
            name="action matrix identity",
        ),
        "base_seed": int(base_seed),
        "n_pairs": int(n_pairs),
        "timer": "time.perf_counter",
    }
    if any(metadata.get(key) != expected for key, expected in required.items()):
        raise ValueError("resumed action metadata differs from the frozen workload")
    if _file_sha256(raw_path) != _require_sha256(
        metadata.get("raw_npz_sha256"),
        name="raw action file",
    ):
        raise ValueError("resumed action raw file hash differs")
    with np.load(raw_path, allow_pickle=False) as payload:
        values = {
            field: np.asarray(payload[field])
            for field in RAW_METRICS
        }
        values["stage_names"] = [
            str(value) for value in np.asarray(payload["stage_names"], dtype=np.str_)
        ]
        values["timing"] = {"resumed_from_action_npz": True}
    arrays = _validate_action_arrays(
        values,
        base_seed=int(base_seed),
        n_pairs=int(n_pairs),
    )
    if _action_metrics_sha256(arrays) != _require_sha256(
        metadata.get("metrics_sha256"),
        name="action metrics",
    ):
        raise ValueError("resumed action scientific hash differs")
    observed_seed_hash = hashlib.sha256(
        np.asarray(arrays["seeds"], dtype="<i8").tobytes()
    ).hexdigest()
    if observed_seed_hash != _require_sha256(
        metadata.get("seed_vector_sha256"),
        name="action seed vector",
    ):
        raise ValueError("resumed action seed-vector hash differs")
    return arrays, metadata


def _worker_contract(worker_plan: Mapping[str, Any]) -> dict[str, int]:
    contract = {
        "worker_slots": int(worker_plan.get("worker_slots", 0)),
        "outer_action_units": int(worker_plan.get("outer_action_units", 0)),
        "inner_workers_per_unit": int(worker_plan.get("inner_workers_per_unit", 0)),
    }
    if (
        min(contract.values()) <= 0
        or contract["outer_action_units"] * contract["inner_workers_per_unit"]
        != contract["worker_slots"]
    ):
        raise ValueError("worker arithmetic differs from the frozen plan")
    return contract


def _default_action_apply(config: Mapping[str, Any], apply: Mapping[str, Any]) -> dict:
    if not apply:
        return deepcopy(dict(config))
    from .design_utils import apply_action

    return apply_action(deepcopy(dict(config)), dict(apply))


def _default_simulation(
    config: Mapping[str, Any],
    *,
    base_seed: int,
    n_pairs: int,
    worker_slots: int,
    section_name: str,
) -> dict[str, Any]:
    from .production_design_runner import _simulation_arrays

    return _simulation_arrays(
        config,
        base_seed=int(base_seed),
        n_pairs=int(n_pairs),
        worker_slots=int(worker_slots),
        section_name=str(section_name),
    )


def _normalized_workload(
    physical_cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    base_seed_by_cell: Mapping[str, int],
    n_pairs: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cells = []
    observed_cells: set[str] = set()
    for raw in physical_cells:
        cell = deepcopy(dict(raw))
        cell_id = _safe_component(
            str(cell.get("physical_cell_id", "")),
            name="physical cell ID",
        )
        if cell_id in observed_cells:
            raise ValueError("physical cell IDs must be unique")
        observed_cells.add(cell_id)
        if not isinstance(cell.get("config"), Mapping):
            raise TypeError("physical cell config must be a mapping")
        cell["physical_cell_id"] = cell_id
        cell["config_sha256"] = _require_sha256(
            cell.get("config_sha256"),
            name="physical cell config",
        )
        cells.append(cell)
    if not cells or set(base_seed_by_cell) != observed_cells:
        raise ValueError("base-seed map must cover every physical cell exactly")
    action_rows = []
    observed_actions: set[str] = set()
    for raw in actions:
        action = deepcopy(dict(raw))
        action_id = _safe_component(
            str(action.get("action_id", "")),
            name="action ID",
        )
        if action_id in observed_actions:
            raise ValueError("action IDs must be unique")
        observed_actions.add(action_id)
        if not isinstance(action.get("apply", {}), Mapping):
            raise TypeError("action apply must be a mapping")
        action["action_id"] = action_id
        action["apply"] = deepcopy(dict(action.get("apply", {})))
        action_rows.append(action)
    if not action_rows or int(n_pairs) <= 0:
        raise ValueError("action matrix requires actions and positive pair count")
    return cells, action_rows


def _matrix_workload_identity(
    cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    base_seed_by_cell: Mapping[str, int],
    n_pairs: int,
) -> str:
    return canonical_sha256(
        {
            "physical_cells": sorted(
                (
                    {
                        "physical_cell_id": str(cell["physical_cell_id"]),
                        "config_sha256": str(cell["config_sha256"]),
                        "base_seed": int(
                            base_seed_by_cell[str(cell["physical_cell_id"])]
                        ),
                    }
                    for cell in cells
                ),
                key=lambda row: row["physical_cell_id"],
            ),
            "actions": sorted(
                (
                    {
                        "action_id": str(action["action_id"]),
                        "cost": float(action.get("cost", 0.0)),
                        "apply": deepcopy(dict(action["apply"])),
                    }
                    for action in actions
                ),
                key=lambda row: row["action_id"],
            ),
            "n_pairs": int(n_pairs),
        }
    )


def _matrix_payload(
    *,
    cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    results: Mapping[tuple[str, str], tuple[dict[str, Any], dict[str, Any], bool]],
    worker_contract: Mapping[str, int] | None,
    matrix_identity_sha256: str,
    wall_seconds: float,
) -> dict[str, Any]:
    action_results = []
    arrays_by_cell: dict[str, dict[str, dict[str, Any]]] = {}
    resumed_count = 0
    for cell in cells:
        cell_id = str(cell["physical_cell_id"])
        arrays_by_cell[cell_id] = {}
        for action in actions:
            action_id = str(action["action_id"])
            arrays, metadata, resumed = results[(cell_id, action_id)]
            arrays_by_cell[cell_id][action_id] = arrays
            resumed_count += int(resumed)
            action_results.append(
                {
                    "physical_cell_id": cell_id,
                    "action_id": action_id,
                    "seed_vector_sha256": metadata["seed_vector_sha256"],
                    "metrics_sha256": metadata["metrics_sha256"],
                    "raw_npz_sha256": metadata["raw_npz_sha256"],
                    "elapsed_seconds": float(metadata["elapsed_seconds"]),
                    "resumed": bool(resumed),
                }
            )
    scientific_hash = action_matrix_scientific_sha256(action_results)
    n_pairs = int(next(iter(results.values()))[1]["n_pairs"])
    return {
        "schema_version": ACTION_MATRIX_SCHEMA_VERSION,
        "status": "complete",
        "physical_cell_count": len(cells),
        "action_count": len(actions),
        "n_pairs_per_action_cell": n_pairs,
        "completed_replications": len(cells) * len(actions) * n_pairs,
        "scientific_result_sha256": scientific_hash,
        "matrix_identity_sha256": _require_sha256(
            matrix_identity_sha256,
            name="action matrix identity",
        ),
        "action_results": action_results,
        "arrays_by_cell": arrays_by_cell,
        "worker_contract": (
            None if worker_contract is None else deepcopy(dict(worker_contract))
        ),
        "resumed_action_count": resumed_count,
        "wall_seconds": float(wall_seconds),
        "timer": "time.perf_counter",
    }


def run_paired_action_matrix(
    *,
    physical_cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    base_seed_by_cell: Mapping[str, int],
    n_pairs: int,
    worker_plan: Mapping[str, Any],
    raw_root: str | Path,
    matrix_identity_sha256: str | None = None,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
    action_apply_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], dict] = (
        _default_action_apply
    ),
) -> dict[str, Any]:
    """Run or resume a cell-by-action matrix under a bounded nested plan."""

    contract = _worker_contract(worker_plan)
    cells, action_rows = _normalized_workload(
        physical_cells,
        actions,
        base_seed_by_cell,
        int(n_pairs),
    )
    output = Path(raw_root)
    output.mkdir(parents=True, exist_ok=True)
    resolved_matrix_identity = (
        _matrix_workload_identity(
            cells,
            action_rows,
            base_seed_by_cell,
            int(n_pairs),
        )
        if matrix_identity_sha256 is None
        else _require_sha256(
            matrix_identity_sha256,
            name="action matrix identity",
        )
    )

    def run_unit(
        cell: Mapping[str, Any],
        action: Mapping[str, Any],
    ) -> tuple[tuple[str, str], dict[str, Any], dict[str, Any], bool]:
        cell_id = str(cell["physical_cell_id"])
        action_id = str(action["action_id"])
        base_seed = int(base_seed_by_cell[cell_id])
        raw_path, metadata_path = _action_paths(output, cell_id, action_id)
        if raw_path.is_file() or metadata_path.is_file():
            arrays, metadata = _load_action_result(
                raw_path,
                metadata_path,
                physical_cell_id=cell_id,
                action_id=action_id,
                config_sha256=str(cell["config_sha256"]),
                matrix_identity_sha256=resolved_matrix_identity,
                base_seed=base_seed,
                n_pairs=int(n_pairs),
            )
            return (cell_id, action_id), arrays, metadata, True
        candidate = action_apply_fn(cell["config"], action["apply"])
        started = time.perf_counter()
        raw_values = simulation_fn(
            candidate,
            base_seed=base_seed,
            n_pairs=int(n_pairs),
            worker_slots=contract["inner_workers_per_unit"],
            section_name=f"budgeted action matrix {cell_id} {action_id}",
        )
        elapsed = time.perf_counter() - started
        arrays = _validate_action_arrays(
            raw_values,
            base_seed=base_seed,
            n_pairs=int(n_pairs),
        )
        metadata = _save_action_result(
            raw_path,
            metadata_path,
            arrays,
            physical_cell_id=cell_id,
            action_id=action_id,
            config_sha256=str(cell["config_sha256"]),
            matrix_identity_sha256=resolved_matrix_identity,
            base_seed=base_seed,
            n_pairs=int(n_pairs),
            elapsed_seconds=elapsed,
        )
        return (cell_id, action_id), arrays, metadata, False

    started = time.perf_counter()
    results: dict[
        tuple[str, str],
        tuple[dict[str, Any], dict[str, Any], bool],
    ] = {}
    with ThreadPoolExecutor(
        max_workers=contract["outer_action_units"],
        thread_name_prefix="budgeted-action",
    ) as pool:
        futures = {
            pool.submit(run_unit, cell, action): (cell, action)
            for cell in cells
            for action in action_rows
        }
        for future in as_completed(futures):
            key, arrays, metadata, resumed = future.result()
            results[key] = (arrays, metadata, resumed)
    wall_seconds = time.perf_counter() - started
    return _matrix_payload(
        cells=cells,
        actions=action_rows,
        results=results,
        worker_contract=contract,
        matrix_identity_sha256=resolved_matrix_identity,
        wall_seconds=wall_seconds,
    )


def load_action_matrix(
    raw_root: str | Path,
    *,
    physical_cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    base_seed_by_cell: Mapping[str, int],
    n_pairs: int,
    matrix_identity_sha256: str | None = None,
) -> dict[str, Any]:
    """Load and authenticate a complete matrix without launching simulation."""

    cells, action_rows = _normalized_workload(
        physical_cells,
        actions,
        base_seed_by_cell,
        int(n_pairs),
    )
    output = Path(raw_root)
    resolved_matrix_identity = (
        _matrix_workload_identity(
            cells,
            action_rows,
            base_seed_by_cell,
            int(n_pairs),
        )
        if matrix_identity_sha256 is None
        else _require_sha256(
            matrix_identity_sha256,
            name="action matrix identity",
        )
    )
    results = {}
    for cell in cells:
        cell_id = str(cell["physical_cell_id"])
        for action in action_rows:
            action_id = str(action["action_id"])
            raw_path, metadata_path = _action_paths(output, cell_id, action_id)
            arrays, metadata = _load_action_result(
                raw_path,
                metadata_path,
                physical_cell_id=cell_id,
                action_id=action_id,
                config_sha256=str(cell["config_sha256"]),
                matrix_identity_sha256=resolved_matrix_identity,
                base_seed=int(base_seed_by_cell[cell_id]),
                n_pairs=int(n_pairs),
            )
            results[(cell_id, action_id)] = (arrays, metadata, True)
    return _matrix_payload(
        cells=cells,
        actions=action_rows,
        results=results,
        worker_contract=None,
        matrix_identity_sha256=resolved_matrix_identity,
        wall_seconds=0.0,
    )


def build_truth_pilot_measurement(
    matrix: Mapping[str, Any],
    *,
    worker_plan: Mapping[str, Any],
    repeat_index: int,
    peak_ram_gib: float,
    workload_sha256: str,
    seed_manifest_sha256: str,
) -> dict[str, Any]:
    """Build one selector-compatible measured truth-pilot row."""

    contract = _worker_contract(worker_plan)
    if dict(matrix.get("worker_contract", {})) != contract:
        raise ValueError("pilot matrix worker contract differs")
    completed = int(matrix.get("completed_replications", 0))
    elapsed = float(matrix.get("wall_seconds", 0.0))
    peak = float(peak_ram_gib)
    if completed <= 0 or elapsed <= 0.0 or peak < 0.0:
        raise ValueError("pilot measurement counts, time, and RAM are invalid")
    return {
        "worker_slots": contract["worker_slots"],
        "outer_action_units": contract["outer_action_units"],
        "inner_workers_per_unit": contract["inner_workers_per_unit"],
        "repeat_index": int(repeat_index),
        "completed_replications": completed,
        "elapsed_seconds": elapsed,
        "peak_ram_gib": peak,
        "worker_failures": 0,
        "fallback_to_serial": False,
        "workload_sha256": _require_sha256(
            workload_sha256,
            name="pilot workload",
        ),
        "seed_manifest_sha256": _require_sha256(
            seed_manifest_sha256,
            name="pilot seed manifest",
        ),
        "result_sha256": _require_sha256(
            matrix.get("scientific_result_sha256"),
            name="pilot scientific result",
        ),
    }


def _matrix_json_summary(matrix: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(value)
        for key, value in matrix.items()
        if key != "arrays_by_cell"
    }


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"JSON artifact must be a mapping: {path}")
    return dict(value)


def _require_head_tracked_exact(repo_root: Path, path: Path) -> None:
    import subprocess

    root = repo_root.resolve()
    target = path.resolve()
    try:
        relative = target.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("tracked budgeted artifact must stay inside the repository") from exc
    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", relative],
        capture_output=True,
        check=False,
    )
    if tracked.returncode != 0:
        raise ValueError(f"artifact is not committed at HEAD: {relative}")
    committed_oid = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", f"HEAD:{relative}"],
        text=True,
    ).strip()
    working_oid = subprocess.check_output(
        ["git", "-C", str(root), "hash-object", "--path", relative, str(target)],
        text=True,
    ).strip()
    if committed_oid.lower() != working_oid.lower():
        raise ValueError(f"working artifact differs from HEAD: {relative}")


def _load_protocol_and_freeze(
    *,
    repo_root: Path,
    protocol_path: Path,
    freeze_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = validate_budgeted_ranking_protocol(
        _load_json(protocol_path),
        repo_root=repo_root,
    )
    freeze = verify_budgeted_ranking_freeze(_load_json(freeze_path))
    expected = build_budgeted_ranking_freeze(protocol, repo_root=repo_root)
    if freeze != expected:
        raise ValueError("committed protocol freeze differs from current protocol inputs")
    _require_head_tracked_exact(repo_root, protocol_path)
    _require_head_tracked_exact(repo_root, freeze_path)
    return protocol, freeze


def verify_budgeted_proposal_artifact(
    proposals: Mapping[str, Any],
    *,
    partition_id: str,
    expected_context_ids: Sequence[str],
    expected_action_ids: Sequence[str],
    expected_freeze_identity: str,
    expected_method_freeze_identity: str | None = None,
    expected_budget_levels: Sequence[float] = (),
) -> dict[str, Any]:
    """Verify a proposal-only artifact before any partition truth is opened."""

    value = deepcopy(dict(proposals))
    contexts = [dict(row) for row in value.get("contexts", ())]
    expected_contexts = [str(value) for value in expected_context_ids]
    expected_actions = [str(value) for value in expected_action_ids]
    if (
        value.get("schema_version") != PROPOSAL_SCHEMA_VERSION
        or value.get("formal_truth_outcomes_opened") is not False
        or str(value.get("partition_id", "")) != str(partition_id)
        or str(value.get("protocol_freeze_identity_sha256", ""))
        != str(expected_freeze_identity)
        or [str(row.get("analysis_context_id", "")) for row in contexts]
        != expected_contexts
        or int(value.get("analysis_context_count", 0)) != len(expected_contexts)
    ):
        raise ValueError("budgeted proposals differ from the frozen partition")
    for row in contexts:
        proposal = row.get("proposal")
        rankings = row.get("rankings")
        if (
            not isinstance(proposal, Mapping)
            or proposal.get("exact_successor_gate_passed") is not True
            or not isinstance(rankings, Mapping)
        ):
            raise ValueError("budgeted proposal context is invalid")
        for order in rankings.values():
            action_ids = [str(value) for value in order]
            if len(action_ids) != len(expected_actions) or set(action_ids) != set(
                expected_actions
            ):
                raise ValueError("budgeted proposal ranking action support differs")
    if expected_method_freeze_identity is not None:
        expected_method_identity = _require_sha256(
            expected_method_freeze_identity,
            name="expected method freeze identity",
        )
        budgets = [float(value) for value in expected_budget_levels]
        budget_keys = [_budget_key(value) for value in budgets]
        if (
            str(value.get("method_freeze_identity_sha256", ""))
            != expected_method_identity
            or value.get("primary_method_id") != SAFETY_GUARDED_METHOD_ID
            or not budget_keys
        ):
            raise ValueError("budgeted proposal method freeze differs")
        expected_methods = [
            SAFETY_GUARDED_METHOD_ID,
            "G2_KBE_1_raw",
            "structural_bottleneck",
            "G2_score_per_cost",
            "projected_ridge",
            "seeded_random",
        ]
        for row in contexts:
            rankings_by_budget = row.get("budget_rankings")
            if (
                not isinstance(rankings_by_budget, Mapping)
                or set(rankings_by_budget) != set(budget_keys)
            ):
                raise ValueError("budgeted proposal budget ranking keys differ")
            for methods in rankings_by_budget.values():
                if not isinstance(methods, Mapping) or set(methods) != set(
                    expected_methods
                ):
                    raise ValueError("budgeted proposal frozen method order differs")
                for order in methods.values():
                    action_ids = [str(value) for value in order]
                    if len(action_ids) != len(expected_actions) or set(action_ids) != set(
                        expected_actions
                    ):
                        raise ValueError("budgeted proposal frozen action support differs")
    elif value.get("method_freeze_identity_sha256") is not None:
        raise ValueError("unexpected method freeze on base proposal")
    return value


def _budget_key(value: float) -> str:
    return format(float(value), ".12g")


def build_budgeted_method_proposal_artifact(
    *,
    source_proposals: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    budget_levels: Sequence[float],
    source_proposal_sha256: str,
    epsilon_fraction: float,
    iteration_id: str = "iteration1",
    parent_method_proposal_sha256: str | None = None,
    parent_development_evaluation_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the single post-i0 development candidate without truth inputs."""

    source = deepcopy(dict(source_proposals))
    if str(source.get("partition_id", "")) != "development":
        raise ValueError("method proposal source must be the development partition")
    action_ids = [str(row.get("action_id", "")) for row in actions]
    if not action_ids or len(set(action_ids)) != len(action_ids):
        raise ValueError("method proposal actions require unique IDs")
    contexts = [dict(row) for row in source.get("contexts", ())]
    context_ids = [str(row.get("analysis_context_id", "")) for row in contexts]
    protocol_freeze_identity = _require_sha256(
        source.get("protocol_freeze_identity_sha256", ""),
        name="protocol freeze identity",
    )
    verify_budgeted_proposal_artifact(
        source,
        partition_id="development",
        expected_context_ids=context_ids,
        expected_action_ids=action_ids,
        expected_freeze_identity=protocol_freeze_identity,
    )
    source_sha = _require_sha256(
        source_proposal_sha256,
        name="source proposal artifact",
    )
    epsilon = float(epsilon_fraction)
    if not math.isclose(epsilon, 0.025, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("development method proposal epsilon must remain 0.025")
    iteration = str(iteration_id)
    if iteration == "iteration1":
        primary_method_id = EPSILON_COST_METHOD_ID
        status = "development_i1_method_candidate_built_after_i0_truth"
        if (
            parent_method_proposal_sha256 is not None
            or parent_development_evaluation_sha256 is not None
        ):
            raise ValueError("i1 method proposal cannot have an iteration parent")
    elif iteration == "iteration2":
        primary_method_id = SAFETY_GUARDED_METHOD_ID
        status = "development_i2_safety_candidate_built_after_i1_diagnostics"
        parent_method_proposal_sha256 = _require_sha256(
            parent_method_proposal_sha256,
            name="parent i1 method proposal",
        )
        parent_development_evaluation_sha256 = _require_sha256(
            parent_development_evaluation_sha256,
            name="parent i1 development evaluation",
        )
    else:
        raise ValueError("method proposal iteration must be iteration1 or iteration2")
    budgets = [float(value) for value in budget_levels]
    budget_keys = [_budget_key(value) for value in budgets]
    if not budgets or budgets != sorted(set(budgets)):
        raise ValueError("method proposal budgets must be unique and increasing")
    original_method_ids = [
        "G2_KBE_1",
        "structural_bottleneck",
        "G2_score_per_cost",
        "projected_ridge",
        "seeded_random",
    ]
    output_contexts = []
    for context in contexts:
        raw_rankings = context["rankings"]
        if set(raw_rankings) != set(original_method_ids):
            raise ValueError("source proposal method order differs")
        epsilon_orders = build_epsilon_cost_budget_rankings(
            actions=actions,
            proposal_rows=context["proposal"]["actions"],
            budget_levels=budgets,
            epsilon_fraction=epsilon,
        )
        primary_orders = epsilon_orders
        if iteration == "iteration2":
            primary_orders = build_safety_guarded_budget_rankings(
                context=context,
                actions=actions,
                proposal_rows=context["proposal"]["actions"],
                budget_levels=budgets,
                epsilon_fraction=epsilon,
                shortlist_size=10,
            )
        budget_rankings = {}
        for key in budget_keys:
            budget_rankings[key] = {
                primary_method_id: list(primary_orders[key]),
                "G2_KBE_1_raw": list(raw_rankings["G2_KBE_1"]),
                "structural_bottleneck": list(raw_rankings["structural_bottleneck"]),
                "G2_score_per_cost": list(raw_rankings["G2_score_per_cost"]),
                "projected_ridge": list(raw_rankings["projected_ridge"]),
                "seeded_random": list(raw_rankings["seeded_random"]),
            }
        output_context = {
                "analysis_context_id": str(context["analysis_context_id"]),
                "budget_rankings": budget_rankings,
                "raw_G2_top1_by_budget": {
                    key: next(
                        action_id
                        for action_id in raw_rankings["G2_KBE_1"]
                        if float(
                            next(
                                action["cost"]
                                for action in actions
                                if str(action["action_id"]) == action_id
                            )
                        )
                        <= float(budget) + 1e-12
                    )
                    for key, budget in zip(budget_keys, budgets, strict=True)
                },
                "epsilon_top1_preserved_by_budget": {
                    key: epsilon_orders[key][0]
                    for key in budget_keys
                },
            }
        if iteration == "iteration2":
            output_context["safety_top1_by_budget"] = {
                key: primary_orders[key][0]
                for key in budget_keys
            }
            output_context["safety_abstention_budget_keys"] = [
                key
                for key in budget_keys
                if primary_orders[key][0] == "no_action"
                and epsilon_orders[key][0] != "no_action"
            ]
        output_contexts.append(output_context)
    payload: dict[str, Any] = {
        "schema_version": METHOD_PROPOSAL_SCHEMA_VERSION,
        "status": status,
        "partition_id": "development",
        "primary_method_id": primary_method_id,
        "source_score_id": "G2_KBE_1",
        "epsilon_fraction": epsilon,
        "epsilon_scale": "within_budget_G2_score_range",
        "top_action_policy": "preserve_raw_G2_top1_within_each_budget",
        "near_tie_policy": "greedy_lowest_cost_then_action_id_within_current_epsilon_band",
        "method_axis_change_count": 1,
        "source_proposal_id": str(source.get("proposal_id", "")),
        "source_proposal_sha256": source_sha,
        "protocol_freeze_identity_sha256": protocol_freeze_identity,
        "budget_levels": budgets,
        "action_count": len(action_ids),
        "action_ids": action_ids,
        "analysis_context_count": len(output_contexts),
        "contexts": output_contexts,
        "proposal_construction_truth_outcome_read_count": 0,
        "development_truth_used_for_method_selection": True,
        "new_training_fit_count": 0,
        "new_truth_simulation_count": 0,
        "confirmation_truth_outcome_read_count": 0,
        "confirmation_post_truth_retuning_allowed": False,
    }
    if iteration == "iteration2":
        payload.update(
            {
                "iteration_id": iteration,
                "top_action_policy": (
                    "OOD_tight_deadline_abstention_else_preserve_epsilon_cost_top1"
                ),
                "parent_method_proposal_sha256": parent_method_proposal_sha256,
                "parent_development_evaluation_sha256": (
                    parent_development_evaluation_sha256
                ),
                "safety_guard": {
                    "active_only_when_due_shift_is_negative": True,
                    "active_only_when_admissible_actions_are_all_ood": True,
                    "low_budget_ceiling": "maximum_atomic_machine_or_AGV_cost",
                    "abstain_when_no_capacity_action_is_affordable": "no_action",
                    "abstention_followups": "lower_cost_D_side_atomic_buffers",
                    "capacity_affordable_shortlist_anchors": [
                        "no_action",
                        "D_side_atomic_buffers",
                        "atomic_machine_actions",
                        "atomic_AGV_actions",
                    ],
                    "proposal_top_k": 10,
                },
                "cumulative_method_axis_change_count": 2,
            }
        )
    payload["method_proposal_identity_sha256"] = canonical_sha256(payload)
    return payload


def verify_budgeted_method_proposal_artifact(
    method_proposal: Mapping[str, Any],
    *,
    expected_action_ids: Sequence[str],
    expected_context_ids: Sequence[str],
    expected_protocol_freeze_identity: str,
    expected_source_proposal_sha256: str,
    expected_budget_levels: Sequence[float],
    expected_iteration_id: str | None = None,
    expected_parent_method_proposal_sha256: str | None = None,
    expected_parent_development_evaluation_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail closed on any development-method proposal provenance drift."""

    value = deepcopy(dict(method_proposal))
    observed_identity = _require_sha256(
        value.pop("method_proposal_identity_sha256", ""),
        name="method proposal identity",
    )
    if canonical_sha256(value) != observed_identity:
        raise ValueError("method proposal identity differs")
    value["method_proposal_identity_sha256"] = observed_identity
    action_ids = [str(value) for value in expected_action_ids]
    context_ids = [str(value) for value in expected_context_ids]
    budgets = [float(value) for value in expected_budget_levels]
    budget_keys = [_budget_key(value) for value in budgets]
    contexts = [dict(row) for row in value.get("contexts", ())]
    iteration = (
        str(expected_iteration_id)
        if expected_iteration_id is not None
        else (
            "iteration2"
            if value.get("primary_method_id") == SAFETY_GUARDED_METHOD_ID
            else "iteration1"
        )
    )
    if iteration == "iteration1":
        expected_status = "development_i1_method_candidate_built_after_i0_truth"
        expected_primary = EPSILON_COST_METHOD_ID
    elif iteration == "iteration2":
        expected_status = "development_i2_safety_candidate_built_after_i1_diagnostics"
        expected_primary = SAFETY_GUARDED_METHOD_ID
    else:
        raise ValueError("expected method proposal iteration is invalid")
    if (
        value.get("schema_version") != METHOD_PROPOSAL_SCHEMA_VERSION
        or value.get("status") != expected_status
        or value.get("partition_id") != "development"
        or value.get("primary_method_id") != expected_primary
        or not math.isclose(
            float(value.get("epsilon_fraction", math.nan)),
            0.025,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        or int(value.get("method_axis_change_count", -1)) != 1
        or value.get("development_truth_used_for_method_selection") is not True
        or int(value.get("proposal_construction_truth_outcome_read_count", -1)) != 0
        or int(value.get("new_training_fit_count", -1)) != 0
        or int(value.get("new_truth_simulation_count", -1)) != 0
        or int(value.get("confirmation_truth_outcome_read_count", -1)) != 0
        or value.get("confirmation_post_truth_retuning_allowed") is not False
        or str(value.get("protocol_freeze_identity_sha256", ""))
        != str(expected_protocol_freeze_identity)
        or str(value.get("source_proposal_sha256", ""))
        != str(expected_source_proposal_sha256)
        or [str(value) for value in value.get("action_ids", ())] != action_ids
        or [float(value) for value in value.get("budget_levels", ())] != budgets
        or [str(row.get("analysis_context_id", "")) for row in contexts]
        != context_ids
    ):
        raise ValueError("development method proposal semantics differ")
    if iteration == "iteration2":
        if (
            value.get("iteration_id") != "iteration2"
            or int(value.get("cumulative_method_axis_change_count", -1)) != 2
            or str(value.get("parent_method_proposal_sha256", ""))
            != str(expected_parent_method_proposal_sha256)
            or str(value.get("parent_development_evaluation_sha256", ""))
            != str(expected_parent_development_evaluation_sha256)
            or not isinstance(value.get("safety_guard"), Mapping)
        ):
            raise ValueError("i2 safety method proposal parent or guard differs")
        _require_sha256(
            value.get("parent_method_proposal_sha256", ""),
            name="i2 parent method proposal",
        )
        _require_sha256(
            value.get("parent_development_evaluation_sha256", ""),
            name="i2 parent development evaluation",
        )
    expected_methods = [
        expected_primary,
        "G2_KBE_1_raw",
        "structural_bottleneck",
        "G2_score_per_cost",
        "projected_ridge",
        "seeded_random",
    ]
    for context in contexts:
        rankings_by_budget = context.get("budget_rankings")
        if not isinstance(rankings_by_budget, Mapping) or set(
            rankings_by_budget
        ) != set(budget_keys):
            raise ValueError("method proposal budget ranking keys differ")
        for methods in rankings_by_budget.values():
            if not isinstance(methods, Mapping) or set(methods) != set(
                expected_methods
            ):
                raise ValueError("method proposal method order differs")
            for order in methods.values():
                ids = [str(value) for value in order]
                if len(ids) != len(action_ids) or set(ids) != set(action_ids):
                    raise ValueError("method proposal action support differs")
        if iteration == "iteration1":
            if context.get("raw_G2_top1_by_budget") != context.get(
                "epsilon_top1_preserved_by_budget"
            ):
                raise ValueError("method proposal did not preserve raw G2 top1")
        else:
            safety_top1 = context.get("safety_top1_by_budget")
            abstention_keys = context.get("safety_abstention_budget_keys")
            if (
                not isinstance(safety_top1, Mapping)
                or set(safety_top1) != set(budget_keys)
                or not isinstance(abstention_keys, Sequence)
                or isinstance(abstention_keys, (str, bytes))
                or not {str(value) for value in abstention_keys}.issubset(
                    set(budget_keys)
                )
                or any(
                    str(safety_top1[key])
                    != str(rankings_by_budget[key][expected_primary][0])
                    for key in budget_keys
                )
            ):
                raise ValueError("i2 safety top-action audit differs")
    return value


def build_budgeted_development_reevaluation_artifact(
    *,
    source_truth: Mapping[str, Any],
    method_proposal: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    source_truth_sha256: str,
    method_proposal_sha256: str,
    gate_contract: Mapping[str, Any],
    seeded_random_95_percentiles: Mapping[str, float],
    oracle_top_k: int,
    proposal_top_k: int,
) -> dict[str, Any]:
    """Re-evaluate immutable i0 truth with zero new DES simulations."""

    truth = deepcopy(dict(source_truth))
    truth_sha = _require_sha256(source_truth_sha256, name="source development truth")
    proposal_sha = _require_sha256(
        method_proposal_sha256,
        name="development method proposal",
    )
    action_ids = [str(row.get("action_id", "")) for row in actions]
    contexts = [dict(row) for row in truth.get("contexts", ())]
    context_ids = [str(row.get("analysis_context_id", "")) for row in contexts]
    protocol_freeze_identity = _require_sha256(
        truth.get("protocol_freeze_identity_sha256", ""),
        name="protocol freeze identity",
    )
    source_proposal_sha = _require_sha256(
        truth.get("proposal_artifact_sha256", ""),
        name="source proposal artifact",
    )
    if (
        truth.get("schema_version") != TRUTH_SCHEMA_VERSION
        or truth.get("partition_id") != "development"
        or dict(truth.get("gate", {})).get("status") != "fail"
        or truth.get("post_truth_retuning_allowed") is not True
        or int(truth.get("confirmation_fixed_look_count", -1)) != 0
        or not contexts
    ):
        raise ValueError("source truth is not an immutable failed development look")
    budgets = [float(value) for value in method_proposal.get("budget_levels", ())]
    primary_method_id = str(method_proposal.get("primary_method_id", ""))
    iteration_id = (
        "iteration2"
        if primary_method_id == SAFETY_GUARDED_METHOD_ID
        else "iteration1"
    )
    verified_method = verify_budgeted_method_proposal_artifact(
        method_proposal,
        expected_action_ids=action_ids,
        expected_context_ids=context_ids,
        expected_protocol_freeze_identity=protocol_freeze_identity,
        expected_source_proposal_sha256=source_proposal_sha,
        expected_budget_levels=budgets,
        expected_iteration_id=iteration_id,
        expected_parent_method_proposal_sha256=(
            None
            if iteration_id == "iteration1"
            else str(method_proposal.get("parent_method_proposal_sha256", ""))
        ),
        expected_parent_development_evaluation_sha256=(
            None
            if iteration_id == "iteration1"
            else str(
                method_proposal.get("parent_development_evaluation_sha256", "")
            )
        ),
    )
    method_contexts = {
        str(row["analysis_context_id"]): dict(row)
        for row in verified_method["contexts"]
    }
    context_budget_rows = []
    output_contexts = []
    for context in contexts:
        context_id = str(context["analysis_context_id"])
        evaluated = evaluate_budget_conditioned_context_rankings(
            actions=actions,
            truth_rows=context["paired_truth_rows"],
            rankings_by_budget=method_contexts[context_id]["budget_rankings"],
            budget_levels=budgets,
            oracle_top_k=int(oracle_top_k),
            proposal_top_k=int(proposal_top_k),
        )
        budget_results = []
        for row in evaluated:
            output_row = {
                **row,
                "analysis_context_id": context_id,
                "physical_cell_id": str(context.get("physical_cell_id", "")),
                "due_shift_min": float(context.get("due_shift_min", 0.0)),
            }
            budget_results.append(output_row)
            context_budget_rows.append(output_row)
        output_contexts.append(
            {
                "analysis_context_id": context_id,
                "physical_cell_id": str(context.get("physical_cell_id", "")),
                "due_shift_min": float(context.get("due_shift_min", 0.0)),
                "budget_results": budget_results,
            }
        )
    summary = summarize_budgeted_partition_metrics(context_budget_rows)
    gate = evaluate_budgeted_partition_gate(
        summary,
        primary_method_id=primary_method_id,
        gate_contract=gate_contract,
        seeded_random_95_percentiles=seeded_random_95_percentiles,
    )
    payload: dict[str, Any] = {
        "schema_version": DEVELOPMENT_REEVALUATION_SCHEMA_VERSION,
        "status": (
            "development_i2_immutable_truth_reevaluated_without_new_simulation"
            if iteration_id == "iteration2"
            else "development_i1_immutable_truth_reevaluated_without_new_simulation"
        ),
        "iteration_id": iteration_id,
        "partition_id": "development",
        "primary_method_id": primary_method_id,
        "method_axis_change_count": 1,
        "protocol_freeze_identity_sha256": protocol_freeze_identity,
        "source_truth_artifact_sha256": truth_sha,
        "source_method_proposal_sha256": proposal_sha,
        "source_proposal_artifact_sha256": source_proposal_sha,
        "source_matrix_scientific_result_sha256": _require_sha256(
            truth.get("matrix_scientific_result_sha256", ""),
            name="source matrix scientific result",
        ),
        "source_failed_gate": deepcopy(dict(truth["gate"])),
        "source_truth_action_path_count": int(truth.get("truth_action_path_count", 0)),
        "source_truth_pairs_per_action_cell": int(
            truth.get("truth_pairs_per_action_cell", 0)
        ),
        "budget_levels": budgets,
        "analysis_context_count": len(output_contexts),
        "contexts": output_contexts,
        "partition_summary": summary,
        "seeded_random_95_percentiles_reused": {
            str(key): float(value)
            for key, value in seeded_random_95_percentiles.items()
        },
        "gate": gate,
        "truth_matrix_reused": True,
        "new_truth_simulation_count": 0,
        "adaptive_sample_size_count": 0,
        "cell_replacement_count": 0,
        "new_training_fit_count": 0,
        "development_truth_used_for_method_selection": True,
        "all_negative_and_unresolved_results_retained": True,
        "confirmation_truth_outcome_read_count": 0,
        "confirmation_post_truth_retuning_allowed": False,
    }
    if iteration_id == "iteration2":
        payload["parent_method_proposal_sha256"] = verified_method[
            "parent_method_proposal_sha256"
        ]
        payload["parent_development_evaluation_sha256"] = verified_method[
            "parent_development_evaluation_sha256"
        ]
        payload["cumulative_method_axis_change_count"] = 2
    payload["development_evaluation_identity_sha256"] = canonical_sha256(payload)
    return payload


def run_budgeted_method_proposal_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    source_proposal_path: str | Path,
    tracked_output_path: str | Path,
    iteration_id: str = "iteration1",
    parent_method_proposal_path: str | Path | None = None,
    parent_development_evaluation_path: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze one selected development rule as a proposal-only artifact."""

    from .full_state_graph_bank_runner import resolve_git_identity

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path)
    freeze_file = Path(freeze_path)
    source_file = Path(source_proposal_path)
    for name, path in (
        ("protocol", protocol_file),
        ("freeze", freeze_file),
        ("source", source_file),
    ):
        if not path.is_absolute():
            resolved = root / path
            if name == "protocol":
                protocol_file = resolved
            elif name == "freeze":
                freeze_file = resolved
            else:
                source_file = resolved
    protocol, freeze = _load_protocol_and_freeze(
        repo_root=root,
        protocol_path=protocol_file,
        freeze_path=freeze_file,
    )
    _require_head_tracked_exact(root, source_file)
    partition = freeze["partitions"]["development"]
    context_ids = [
        str(row["analysis_context_id"])
        for row in partition["analysis_contexts"]
    ]
    source = verify_budgeted_proposal_artifact(
        _load_json(source_file),
        partition_id="development",
        expected_context_ids=context_ids,
        expected_action_ids=freeze["action_ids"],
        expected_freeze_identity=freeze["freeze_identity_sha256"],
    )
    iteration = str(iteration_id)
    parent_method_sha = None
    parent_evaluation_sha = None
    if iteration == "iteration2":
        if (
            parent_method_proposal_path is None
            or parent_development_evaluation_path is None
        ):
            raise ValueError("i2 method proposal requires committed i1 parents")
        parent_method_file = Path(parent_method_proposal_path)
        parent_evaluation_file = Path(parent_development_evaluation_path)
        if not parent_method_file.is_absolute():
            parent_method_file = root / parent_method_file
        if not parent_evaluation_file.is_absolute():
            parent_evaluation_file = root / parent_evaluation_file
        _require_head_tracked_exact(root, parent_method_file)
        _require_head_tracked_exact(root, parent_evaluation_file)
        parent_method = _load_json(parent_method_file)
        parent_evaluation = _load_json(parent_evaluation_file)
        verify_budgeted_method_proposal_artifact(
            parent_method,
            expected_action_ids=freeze["action_ids"],
            expected_context_ids=context_ids,
            expected_protocol_freeze_identity=freeze["freeze_identity_sha256"],
            expected_source_proposal_sha256=_file_sha256(source_file),
            expected_budget_levels=protocol["catalog"]["budget_levels"],
            expected_iteration_id="iteration1",
        )
        if (
            parent_evaluation.get("schema_version")
            != DEVELOPMENT_REEVALUATION_SCHEMA_VERSION
            or parent_evaluation.get("iteration_id") != "iteration1"
            or dict(parent_evaluation.get("gate", {})).get("passed") is not True
            or str(parent_evaluation.get("source_method_proposal_sha256", ""))
            != _file_sha256(parent_method_file)
            or int(parent_evaluation.get("confirmation_truth_outcome_read_count", -1))
            != 0
        ):
            raise ValueError("i2 parent evaluation is not the committed passing i1")
        parent_method_sha = _file_sha256(parent_method_file)
        parent_evaluation_sha = _file_sha256(parent_evaluation_file)
    elif iteration != "iteration1":
        raise ValueError("method proposal iteration must be iteration1 or iteration2")
    elif (
        parent_method_proposal_path is not None
        or parent_development_evaluation_path is not None
    ):
        raise ValueError("i1 method proposal cannot consume parent artifacts")
    identity = resolve_git_identity(root, require_clean=True)
    started = time.perf_counter()
    payload = build_budgeted_method_proposal_artifact(
        source_proposals=source,
        actions=freeze["actions"],
        budget_levels=protocol["catalog"]["budget_levels"],
        source_proposal_sha256=_file_sha256(source_file),
        epsilon_fraction=0.025,
        iteration_id=iteration,
        parent_method_proposal_sha256=parent_method_sha,
        parent_development_evaluation_sha256=parent_evaluation_sha,
    )
    elapsed = time.perf_counter() - started
    payload.pop("method_proposal_identity_sha256")
    payload["source_identity"] = identity
    payload["construction_wall_seconds"] = float(elapsed)
    payload["timer"] = "time.perf_counter"
    payload["method_proposal_identity_sha256"] = canonical_sha256(payload)
    verify_budgeted_method_proposal_artifact(
        payload,
        expected_action_ids=freeze["action_ids"],
        expected_context_ids=context_ids,
        expected_protocol_freeze_identity=freeze["freeze_identity_sha256"],
        expected_source_proposal_sha256=_file_sha256(source_file),
        expected_budget_levels=protocol["catalog"]["budget_levels"],
        expected_iteration_id=iteration,
        expected_parent_method_proposal_sha256=parent_method_sha,
        expected_parent_development_evaluation_sha256=parent_evaluation_sha,
    )
    _write_json_atomic(Path(tracked_output_path), payload)
    return payload


def run_budgeted_development_reevaluation_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    source_truth_path: str | Path,
    method_proposal_path: str | Path,
    tracked_output_path: str | Path,
) -> dict[str, Any]:
    """Apply the committed i1 proposal to committed i0 development truth."""

    from .full_state_graph_bank_runner import resolve_git_identity

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path)
    freeze_file = Path(freeze_path)
    truth_file = Path(source_truth_path)
    method_file = Path(method_proposal_path)
    resolved_paths = []
    for path in (protocol_file, freeze_file, truth_file, method_file):
        resolved_paths.append(path if path.is_absolute() else root / path)
    protocol_file, freeze_file, truth_file, method_file = resolved_paths
    protocol, freeze = _load_protocol_and_freeze(
        repo_root=root,
        protocol_path=protocol_file,
        freeze_path=freeze_file,
    )
    _require_head_tracked_exact(root, truth_file)
    _require_head_tracked_exact(root, method_file)
    source_truth = _load_json(truth_file)
    method_proposal = _load_json(method_file)
    required_random_metrics = protocol["metrics"]["development_gate"][
        "must_exceed_seeded_random_95_percentile_for"
    ]
    random_distribution = dict(source_truth["seeded_random_distribution"])
    random_p95 = {
        str(metric_id): float(random_distribution["metrics"][metric_id]["p95"])
        for metric_id in required_random_metrics
    }
    identity = resolve_git_identity(root, require_clean=True)
    started = time.perf_counter()
    payload = build_budgeted_development_reevaluation_artifact(
        source_truth=source_truth,
        method_proposal=method_proposal,
        actions=freeze["actions"],
        source_truth_sha256=_file_sha256(truth_file),
        method_proposal_sha256=_file_sha256(method_file),
        gate_contract=protocol["metrics"]["development_gate"],
        seeded_random_95_percentiles=random_p95,
        oracle_top_k=int(protocol["metrics"]["oracle_top_k"]),
        proposal_top_k=int(protocol["metrics"]["proposal_top_k"]),
    )
    elapsed = time.perf_counter() - started
    payload.pop("development_evaluation_identity_sha256")
    payload["source_identity"] = identity
    payload["reevaluation_wall_seconds"] = float(elapsed)
    payload["timer"] = "time.perf_counter"
    payload["development_evaluation_identity_sha256"] = canonical_sha256(payload)
    _write_json_atomic(Path(tracked_output_path), payload)
    return payload


def run_confirmation_method_freeze_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    development_truth_path: str | Path,
    method_proposal_path: str | Path,
    development_evaluation_path: str | Path,
    tracked_output_path: str | Path,
) -> dict[str, Any]:
    """Freeze the passing development method before confirmation proposal work."""

    from .full_state_graph_bank_runner import resolve_git_identity

    root = Path(repo_root).resolve()
    paths = [
        Path(value)
        for value in (
            protocol_path,
            freeze_path,
            development_truth_path,
            method_proposal_path,
            development_evaluation_path,
        )
    ]
    paths = [path if path.is_absolute() else root / path for path in paths]
    protocol_file, freeze_file, truth_file, proposal_file, evaluation_file = paths
    protocol, freeze = _load_protocol_and_freeze(
        repo_root=root,
        protocol_path=protocol_file,
        freeze_path=freeze_file,
    )
    del protocol
    for path in (truth_file, proposal_file, evaluation_file):
        _require_head_tracked_exact(root, path)
    truth = _load_json(truth_file)
    method_proposal = _load_json(proposal_file)
    evaluation = _load_json(evaluation_file)
    context_ids = [
        str(row["analysis_context_id"])
        for row in freeze["partitions"]["development"]["analysis_contexts"]
    ]
    verify_budgeted_method_proposal_artifact(
        method_proposal,
        expected_action_ids=freeze["action_ids"],
        expected_context_ids=context_ids,
        expected_protocol_freeze_identity=freeze["freeze_identity_sha256"],
        expected_source_proposal_sha256=str(truth["proposal_artifact_sha256"]),
        expected_budget_levels=method_proposal["budget_levels"],
        expected_iteration_id="iteration2",
        expected_parent_method_proposal_sha256=str(
            method_proposal.get("parent_method_proposal_sha256", "")
        ),
        expected_parent_development_evaluation_sha256=str(
            method_proposal.get("parent_development_evaluation_sha256", "")
        ),
    )
    if (
        evaluation.get("schema_version") != DEVELOPMENT_REEVALUATION_SCHEMA_VERSION
        or evaluation.get("status")
        != "development_i2_immutable_truth_reevaluated_without_new_simulation"
        or dict(evaluation.get("gate", {})).get("passed") is not True
        or evaluation.get("primary_method_id") != SAFETY_GUARDED_METHOD_ID
        or str(evaluation.get("protocol_freeze_identity_sha256", ""))
        != str(freeze["freeze_identity_sha256"])
        or str(evaluation.get("source_truth_artifact_sha256", ""))
        != _file_sha256(truth_file)
        or str(evaluation.get("source_method_proposal_sha256", ""))
        != _file_sha256(proposal_file)
        or int(evaluation.get("new_truth_simulation_count", -1)) != 0
        or int(evaluation.get("confirmation_truth_outcome_read_count", -1)) != 0
    ):
        raise ValueError("development evaluation is not eligible for confirmation freeze")
    if (
        truth.get("partition_id") != "development"
        or dict(truth.get("gate", {})).get("status") != "fail"
    ):
        raise ValueError("confirmation freeze must retain the failed i0 truth")
    identity = resolve_git_identity(root, require_clean=True)
    payload = build_confirmation_method_freeze(
        protocol_freeze_identity_sha256=freeze["freeze_identity_sha256"],
        development_truth_artifact_sha256=_file_sha256(truth_file),
        development_method_proposal_sha256=_file_sha256(proposal_file),
        development_evaluation_sha256=_file_sha256(evaluation_file),
        epsilon_fraction=float(method_proposal["epsilon_fraction"]),
    )
    payload.pop("method_freeze_identity_sha256")
    payload["source_identity"] = identity
    payload["method_freeze_identity_sha256"] = canonical_sha256(payload)
    verify_confirmation_method_freeze(payload)
    _write_json_atomic(Path(tracked_output_path), payload)
    return payload


def run_budgeted_proposal_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    partition_id: str,
    proposal_id: str,
    runtime_root: str | Path,
    tracked_output_path: str | Path,
    development_model_dir: str | Path,
    device: str = "cuda:0",
    method_freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate and score all 52 actions without opening paired truth."""

    from .full_state_graph_bank_runner import (
        generate_graph_kbe_bank,
        inspect_formal_process_exclusivity,
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_bridge import (
        build_exact_action_graph_state_bank,
        score_actions_with_frozen_predictors,
    )
    from .production_design_runner import (
        _build_params_from_frozen_config,
        _load_graph_bank_path_tapes,
        _load_risk_action_bridge_frozen_predictors,
    )
    from .prospective_design_runner import _validate_predictor_audit

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path)
    freeze_file = Path(freeze_path)
    if not protocol_file.is_absolute():
        protocol_file = root / protocol_file
    if not freeze_file.is_absolute():
        freeze_file = root / freeze_file
    protocol, freeze = _load_protocol_and_freeze(
        repo_root=root,
        protocol_path=protocol_file,
        freeze_path=freeze_file,
    )
    if freeze.get("formal_proposal_authorized") is not True:
        raise ValueError("protocol runtime selection must be frozen before proposals")
    partition = str(partition_id)
    if partition not in freeze["partitions"]:
        raise ValueError("unknown budgeted proposal partition")
    method_freeze = None
    method_file = None
    if method_freeze_path is not None:
        method_file = Path(method_freeze_path)
        if not method_file.is_absolute():
            method_file = root / method_file
        _require_head_tracked_exact(root, method_file)
        method_freeze = verify_confirmation_method_freeze(_load_json(method_file))
        if (
            str(method_freeze["protocol_freeze_identity_sha256"])
            != str(freeze["freeze_identity_sha256"])
        ):
            raise ValueError("confirmation method freeze uses another protocol freeze")
    if partition == "confirmation" and method_freeze is None:
        raise ValueError("confirmation proposal requires the committed final method freeze")
    if partition == "development" and method_freeze is not None:
        raise ValueError("development proposal cannot use the confirmation method freeze")
    proposal_identity = _safe_component(proposal_id, name="proposal ID")
    identity = resolve_git_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("budgeted proposals require exclusive execution")
    state_bank_workers = int(protocol["runtime"]["proposal"]["state_bank_worker_slots"])
    if state_bank_workers != 42:
        raise ValueError("protocol proposal state-bank worker contract differs")
    graph_protocol_path = root / protocol["sources"]["graph_protocol_path"]
    predictors, model_audit = _load_risk_action_bridge_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=graph_protocol_path,
        device=str(device),
    )
    _validate_predictor_audit(model_audit, protocol["frozen_predictor"])
    catalog_started = time.perf_counter()
    catalog = compile_budgeted_ranking_catalog(protocol, repo_root=root)
    catalog_seconds = time.perf_counter() - catalog_started
    actions = [deepcopy(dict(row)) for row in freeze["actions"]]
    if [row["action_id"] for row in actions] != catalog["action_ids"]:
        raise ValueError("proposal action order differs from the protocol freeze")
    partition_contract = freeze["partitions"][partition]
    contexts = [deepcopy(dict(row)) for row in partition_contract["analysis_contexts"]]
    seed_by_context = {
        str(row["analysis_context_id"]): list(row["seeds"])
        for row in partition_contract["proposal_seed_vectors"]
    }
    output_root = Path(runtime_root) / proposal_identity
    results = []
    runtime_rows = [
        build_budgeted_runtime_row(
            stage_id="catalog_compile",
            partition_id=partition,
            context_id="catalog",
            budget_level=2.5,
            catalog_action_count=52,
            evaluated_action_count=52,
            proposal_path_count=0,
            truth_pair_count=0,
            action_state_count=0,
            worker_contract={"worker_slots": 1, "native_threads_per_worker": 1},
            wall_seconds=catalog_seconds,
        )
    ]
    stage_started = time.perf_counter()
    for context in contexts:
        context_id = str(context["analysis_context_id"])
        seeds = seed_by_context[context_id]
        proposal_count = int(partition_contract["proposal_paths_per_context"])
        if len(seeds) != proposal_count:
            raise ValueError("proposal seed-vector length differs")
        bank_dir = output_root / "state_banks" / context_id
        bank_started = time.perf_counter()
        if (bank_dir / "sha256_manifest.json").is_file():
            bank_verification = verify_graph_kbe_bank_artifacts(bank_dir)
            metadata = _load_json(bank_dir / "run_metadata.json")
        else:
            generated = generate_graph_kbe_bank(
                repo_root=root,
                output_dir=bank_dir,
                case_id=context_id,
                replicate=-1,
                n_rep=proposal_count,
                base_seed=int(seeds[0]),
                worker_slots=state_bank_workers,
                target_fractions=(0.2, 0.5, 0.8),
                block_length=4,
                require_clean_wt=True,
                phase=f"budgeted_action_proposal_{partition}",
                evidence_partition=f"{partition}_proposal_before_truth",
                tau_min=0.0,
                doob_successor_mode="exact_event_csr",
                config_override=context["proposal_config"],
            )
            bank_verification = dict(generated["verification"])
            metadata = dict(generated["metadata"])
        bank_seconds = time.perf_counter() - bank_started
        if (
            int(metadata["path_count"]) != proposal_count
            or int(metadata["worker_slots"]) != state_bank_workers
            or str(metadata["source_commit"]) != str(identity["source_commit"])
            or str(dict(metadata["workload_contract"])["source_config_sha256"])
            != str(context["proposal_config_sha256"])
            or int(metadata["seed_range"][0]) != int(seeds[0])
        ):
            raise ValueError("budgeted proposal state-bank identity differs")
        scoring_started = time.perf_counter()
        params = _build_params_from_frozen_config(
            context["proposal_config"],
            source_commit=str(identity["source_commit"]),
        )
        state_bank = build_exact_action_graph_state_bank(
            _load_graph_bank_path_tapes(bank_dir),
            params=params,
            actions=actions,
            max_paths=proposal_count,
            max_states_per_path=12,
        )
        proposal = score_actions_with_frozen_predictors(
            state_bank,
            actions,
            predictors,
        )
        scoring_seconds = time.perf_counter() - scoring_started
        if proposal.get("exact_successor_gate_passed") is not True:
            raise RuntimeError("budgeted exact-successor proposal gate failed")
        rankings = build_budgeted_proposal_rankings(
            context=context,
            actions=actions,
            proposal_rows=proposal["actions"],
            protocol=protocol,
        )
        budget_rankings = None
        if method_freeze is not None:
            safety_orders = build_safety_guarded_budget_rankings(
                context=context,
                actions=actions,
                proposal_rows=proposal["actions"],
                budget_levels=protocol["catalog"]["budget_levels"],
                epsilon_fraction=float(method_freeze["epsilon_fraction"]),
                shortlist_size=int(protocol["metrics"]["proposal_top_k"]),
            )
            budget_rankings = {
                key: {
                    SAFETY_GUARDED_METHOD_ID: list(order),
                    "G2_KBE_1_raw": list(rankings["G2_KBE_1"]),
                    "structural_bottleneck": list(
                        rankings["structural_bottleneck"]
                    ),
                    "G2_score_per_cost": list(rankings["G2_score_per_cost"]),
                    "projected_ridge": list(rankings["projected_ridge"]),
                    "seeded_random": list(rankings["seeded_random"]),
                }
                for key, order in safety_orders.items()
            }
        action_state_count = int(state_bank["state_count"]) * len(actions)
        runtime_rows.extend(
            (
                build_budgeted_runtime_row(
                    stage_id="state_bank",
                    partition_id=partition,
                    context_id=context_id,
                    budget_level=2.5,
                    catalog_action_count=52,
                    evaluated_action_count=52,
                    proposal_path_count=proposal_count,
                    truth_pair_count=0,
                    action_state_count=0,
                    worker_contract={
                        "worker_slots": state_bank_workers,
                        "outer_action_units": 1,
                        "inner_workers_per_unit": state_bank_workers,
                        "native_threads_per_worker": 1,
                    },
                    wall_seconds=bank_seconds,
                ),
                build_budgeted_runtime_row(
                    stage_id="action_scoring",
                    partition_id=partition,
                    context_id=context_id,
                    budget_level=2.5,
                    catalog_action_count=52,
                    evaluated_action_count=52,
                    proposal_path_count=proposal_count,
                    truth_pair_count=0,
                    action_state_count=action_state_count,
                    worker_contract={
                        "worker_slots": 1,
                        "gpu_owner_process_count": 1,
                        "gpu_device": str(device),
                    },
                    wall_seconds=scoring_seconds,
                ),
            )
        )
        context_result = {
                "analysis_context_id": context_id,
                "analysis_context_index": int(context["analysis_context_index"]),
                "physical_cell_id": str(context["physical_cell_id"]),
                "g_process_time_multiplier": float(
                    context["g_process_time_multiplier"]
                ),
                "transport_time_multiplier": float(
                    context["transport_time_multiplier"]
                ),
                "due_shift_min": float(context["due_shift_min"]),
                "proposal_config_sha256": context["proposal_config_sha256"],
                "proposal_seed_vector_sha256": next(
                    row["seed_vector_sha256"]
                    for row in partition_contract["proposal_seed_vectors"]
                    if row["analysis_context_id"] == context_id
                ),
                "proposal_state_bank_manifest_sha256": bank_verification[
                    "manifest_sha256"
                ],
                "proposal": proposal,
                "rankings": rankings,
                "timing": {
                    "state_bank_generation_seconds": bank_seconds,
                    "action_state_scoring_seconds": scoring_seconds,
                    "total_screening_seconds": bank_seconds + scoring_seconds,
                },
                "formal_truth_outcomes_opened": False,
            }
        if budget_rankings is not None:
            context_result["budget_rankings"] = budget_rankings
        results.append(context_result)
    payload = {
        "schema_version": PROPOSAL_SCHEMA_VERSION,
        "status": "all_52_action_proposals_frozen_before_partition_truth",
        "proposal_id": proposal_identity,
        "partition_id": partition,
        "formal_truth_outcomes_opened": False,
        "source_identity": identity,
        "process_exclusivity_audit": process,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "analysis_context_count": len(results),
        "action_count": len(actions),
        "action_ids": list(freeze["action_ids"]),
        "contexts": results,
        "model_preflight": model_audit,
        "runtime_contract": {
            "state_bank_worker_slots": state_bank_workers,
            "gpu_device": str(device),
            "cpu_truth_concurrency_allowed": False,
        },
        "runtime_rows": runtime_rows,
        "timing": {
            "catalog_compile_seconds": catalog_seconds,
            "total_wall_seconds": time.perf_counter() - stage_started,
            "training_time_included": False,
        },
        "fit_reexecution_count": 0,
        "weight_retune_count": 0,
        "truth_outcome_read_count": 0,
    }
    if method_freeze is not None and method_file is not None:
        payload["method_freeze_identity_sha256"] = method_freeze[
            "method_freeze_identity_sha256"
        ]
        payload["method_freeze_artifact_sha256"] = _file_sha256(method_file)
        payload["primary_method_id"] = SAFETY_GUARDED_METHOD_ID
    verify_budgeted_proposal_artifact(
        payload,
        partition_id=partition,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_action_ids=freeze["action_ids"],
        expected_freeze_identity=freeze["freeze_identity_sha256"],
        expected_method_freeze_identity=(
            None
            if method_freeze is None
            else str(method_freeze["method_freeze_identity_sha256"])
        ),
        expected_budget_levels=(
            ()
            if method_freeze is None
            else protocol["catalog"]["budget_levels"]
        ),
    )
    _write_json_atomic(Path(tracked_output_path), payload)
    return payload


def _random_baseline_distribution(
    *,
    context_truth_rows: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    methods = dict(protocol["methods"])
    metrics = dict(protocol["metrics"])
    replicate_count = int(methods["random_permutation_replicates"])
    seed_root = int(methods["random_seed_root"])
    values = {metric_id: [] for metric_id in metrics["primary_metric_ids"]}
    identity_rows = []
    for replicate in range(replicate_count):
        unit_rows = []
        for context_row in context_truth_rows:
            context_id = str(context_row["analysis_context_id"])
            order = build_seeded_random_ranking(
                actions,
                context_id=context_id,
                seed=seed_root + replicate,
            )
            evaluated = evaluate_budgeted_context_rankings(
                actions=actions,
                truth_rows=context_row["paired_truth_rows"],
                rankings={"seeded_random": order},
                budget_levels=protocol["catalog"]["budget_levels"],
                oracle_top_k=int(metrics["oracle_top_k"]),
                proposal_top_k=int(metrics["proposal_top_k"]),
            )
            for row in evaluated:
                unit_rows.append(
                    {
                        **row,
                        "analysis_context_id": context_id,
                    }
                )
        summary = summarize_budgeted_partition_metrics(unit_rows)
        random_summary = summary["methods"]["seeded_random"]
        for metric_id, metric_values in values.items():
            metric_values.append(float(random_summary[f"mean_{metric_id}"]))
        identity_rows.append(
            {
                "replicate": replicate,
                **{
                    metric_id: values[metric_id][-1]
                    for metric_id in values
                },
            }
        )
    return {
        "schema_version": "budgeted-random-baseline-distribution-v1",
        "replicate_count": replicate_count,
        "seed_root": seed_root,
        "distribution_sha256": canonical_sha256(identity_rows),
        "metrics": {
            metric_id: {
                "mean": float(np.mean(metric_values)),
                "standard_deviation": float(np.std(metric_values)),
                "p05": float(np.quantile(metric_values, 0.05)),
                "p50": float(np.quantile(metric_values, 0.50)),
                "p95": float(np.quantile(metric_values, 0.95)),
            }
            for metric_id, metric_values in values.items()
        },
    }


def run_budgeted_truth_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    proposal_path: str | Path,
    partition_id: str,
    truth_id: str,
    iteration_id: str,
    method_axis_change_count: int,
    runtime_root: str | Path,
    tracked_output_path: str | Path,
    method_freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one exhaustive 52-action truth wave for one frozen partition."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity,
        resolve_git_identity,
    )
    from .prospective_design_runner import (
        build_paired_truth_rows,
        recensor_action_success,
    )

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path)
    freeze_file = Path(freeze_path)
    proposal_file = Path(proposal_path)
    for name, path in (
        ("protocol", protocol_file),
        ("freeze", freeze_file),
        ("proposal", proposal_file),
    ):
        if not path.is_absolute():
            resolved = root / path
            if name == "protocol":
                protocol_file = resolved
            elif name == "freeze":
                freeze_file = resolved
            else:
                proposal_file = resolved
    protocol, freeze = _load_protocol_and_freeze(
        repo_root=root,
        protocol_path=protocol_file,
        freeze_path=freeze_file,
    )
    partition = str(partition_id)
    if partition not in PARTITION_IDS:
        raise ValueError("unknown budgeted truth partition")
    method_freeze = None
    method_file = None
    if method_freeze_path is not None:
        method_file = Path(method_freeze_path)
        if not method_file.is_absolute():
            method_file = root / method_file
        _require_head_tracked_exact(root, method_file)
        method_freeze = verify_confirmation_method_freeze(_load_json(method_file))
        if (
            str(method_freeze["protocol_freeze_identity_sha256"])
            != str(freeze["freeze_identity_sha256"])
        ):
            raise ValueError("confirmation truth method freeze differs from protocol")
    if partition == "confirmation" and method_freeze is None:
        raise ValueError("confirmation truth requires the committed final method freeze")
    if partition == "development" and method_freeze is not None:
        raise ValueError("development truth cannot consume the confirmation method freeze")
    partition_contract = freeze["partitions"][partition]
    expected_context_ids = [
        str(row["analysis_context_id"])
        for row in partition_contract["analysis_contexts"]
    ]
    _require_head_tracked_exact(root, proposal_file)
    proposals = verify_budgeted_proposal_artifact(
        _load_json(proposal_file),
        partition_id=partition,
        expected_context_ids=expected_context_ids,
        expected_action_ids=freeze["action_ids"],
        expected_freeze_identity=freeze["freeze_identity_sha256"],
        expected_method_freeze_identity=(
            None
            if method_freeze is None
            else str(method_freeze["method_freeze_identity_sha256"])
        ),
        expected_budget_levels=(
            ()
            if method_freeze is None
            else protocol["catalog"]["budget_levels"]
        ),
    )
    selected_plan = freeze.get("selected_truth_worker_plan")
    if not isinstance(selected_plan, Mapping):
        raise TypeError("truth requires a committed selected worker plan")
    truth_identity = _safe_component(truth_id, name="truth ID")
    iteration = {
        "iteration_id": _safe_component(iteration_id, name="iteration ID"),
        "partition_id": partition,
        "immutable": True,
        "method_axis_change_count": int(method_axis_change_count),
    }
    if partition == "development":
        validate_development_iteration_ledger([iteration])
    elif int(method_axis_change_count) != 0:
        raise ValueError("confirmation truth cannot change a method axis")
    identity = resolve_git_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("budgeted truth requires exclusive execution")
    actions = [deepcopy(dict(row)) for row in freeze["actions"]]
    cells = [deepcopy(dict(row)) for row in partition_contract["physical_cells"]]
    base_seed_by_cell = {
        str(row["physical_cell_id"]): int(row["seeds"][0])
        for row in partition_contract["truth_seed_vectors"]
    }
    pair_count = int(partition_contract["truth_pairs_per_action_cell"])
    matrix = run_paired_action_matrix(
        physical_cells=cells,
        actions=actions,
        base_seed_by_cell=base_seed_by_cell,
        n_pairs=pair_count,
        worker_plan=selected_plan,
        raw_root=Path(runtime_root) / truth_identity / "raw_action_matrix",
        matrix_identity_sha256=canonical_sha256(
            {
                "source_commit": identity["source_commit"],
                "protocol_freeze_identity_sha256": freeze[
                    "freeze_identity_sha256"
                ],
                "proposal_artifact_sha256": _file_sha256(proposal_file),
                "method_freeze_identity_sha256": (
                    None
                    if method_freeze is None
                    else method_freeze["method_freeze_identity_sha256"]
                ),
                "partition_id": partition,
                "truth_id": truth_identity,
            }
        ),
    )
    runtime_rows = [
        build_budgeted_runtime_row(
            stage_id="paired_truth",
            partition_id=partition,
            context_id="all_partition_physical_cells",
            budget_level=2.5,
            catalog_action_count=52,
            evaluated_action_count=52,
            proposal_path_count=0,
            truth_pair_count=pair_count,
            action_state_count=0,
            worker_contract=selected_plan,
            wall_seconds=float(matrix["wall_seconds"]),
        )
    ]
    proposals_by_context = {
        str(row["analysis_context_id"]): dict(row)
        for row in proposals["contexts"]
    }
    truth_seed_hash_by_cell = {
        str(row["physical_cell_id"]): str(row["seed_vector_sha256"])
        for row in partition_contract["truth_seed_vectors"]
    }
    context_truth_rows = []
    context_budget_rows = []
    for context in partition_contract["analysis_contexts"]:
        context_id = str(context["analysis_context_id"])
        cell_id = str(context["physical_cell_id"])
        truth_arrays = matrix["arrays_by_cell"][cell_id]
        success = recensor_action_success(
            truth_arrays,
            due_shift_min=float(context["due_shift_min"]),
        )
        paired_rows = build_paired_truth_rows(
            success,
            actions=actions,
            seed_vector_sha256=truth_seed_hash_by_cell[cell_id],
        )
        proposal_context = proposals_by_context[context_id]
        budget_results = []
        for budget in protocol["catalog"]["budget_levels"]:
            analysis_started = time.perf_counter()
            rankings_for_budget = (
                proposal_context["rankings"]
                if method_freeze is None
                else proposal_context["budget_rankings"][_budget_key(float(budget))]
            )
            evaluated = evaluate_budgeted_context_rankings(
                actions=actions,
                truth_rows=paired_rows,
                rankings=rankings_for_budget,
                budget_levels=[float(budget)],
                oracle_top_k=int(protocol["metrics"]["oracle_top_k"]),
                proposal_top_k=int(protocol["metrics"]["proposal_top_k"]),
            )[0]
            analysis_seconds = time.perf_counter() - analysis_started
            row = {
                **evaluated,
                "analysis_context_id": context_id,
                "physical_cell_id": cell_id,
                "due_shift_min": float(context["due_shift_min"]),
            }
            budget_results.append(row)
            context_budget_rows.append(row)
            runtime_rows.append(
                build_budgeted_runtime_row(
                    stage_id="analysis",
                    partition_id=partition,
                    context_id=context_id,
                    budget_level=float(budget),
                    catalog_action_count=52,
                    evaluated_action_count=int(row["evaluated_action_count"]),
                    proposal_path_count=int(
                        partition_contract["proposal_paths_per_context"]
                    ),
                    truth_pair_count=pair_count,
                    action_state_count=0,
                    worker_contract={"worker_slots": 1},
                    wall_seconds=analysis_seconds,
                )
            )
        context_truth_rows.append(
            {
                "analysis_context_id": context_id,
                "physical_cell_id": cell_id,
                "due_shift_min": float(context["due_shift_min"]),
                "truth_seed_vector_sha256": truth_seed_hash_by_cell[cell_id],
                "paired_truth_rows": paired_rows,
                "budget_results": budget_results,
            }
        )
    summary = summarize_budgeted_partition_metrics(context_budget_rows)
    random_distribution = _random_baseline_distribution(
        context_truth_rows=context_truth_rows,
        actions=actions,
        protocol=protocol,
    )
    random_p95 = {
        metric_id: float(random_distribution["metrics"][metric_id]["p95"])
        for metric_id in protocol["metrics"][
            f"{partition}_gate"
        ]["must_exceed_seeded_random_95_percentile_for"]
    }
    gate = evaluate_budgeted_partition_gate(
        summary,
        primary_method_id=(
            str(protocol["methods"]["primary_method_id"])
            if method_freeze is None
            else SAFETY_GUARDED_METHOD_ID
        ),
        gate_contract=protocol["metrics"][f"{partition}_gate"],
        seeded_random_95_percentiles=random_p95,
    )
    payload = {
        "schema_version": TRUTH_SCHEMA_VERSION,
        "status": f"{partition}_52_action_truth_complete",
        "truth_id": truth_identity,
        "partition_id": partition,
        "iteration": iteration,
        "source_identity": identity,
        "process_exclusivity_audit": process,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "proposal_artifact_sha256": _file_sha256(proposal_file),
        "proposal_id": proposals["proposal_id"],
        "selected_truth_worker_plan": deepcopy(dict(selected_plan)),
        "action_count": len(actions),
        "physical_cell_count": len(cells),
        "analysis_context_count": len(context_truth_rows),
        "truth_pairs_per_action_cell": pair_count,
        "truth_action_path_count": len(cells) * len(actions) * pair_count,
        "matrix_scientific_result_sha256": matrix[
            "scientific_result_sha256"
        ],
        "matrix_action_results": matrix["action_results"],
        "contexts": context_truth_rows,
        "partition_summary": summary,
        "seeded_random_distribution": random_distribution,
        "gate": gate,
        "runtime_rows": runtime_rows,
        "truth_parallel_wall_seconds": float(matrix["wall_seconds"]),
        "fit_reexecution_count": 0,
        "adaptive_sample_size_count": 0,
        "cell_replacement_count": 0,
        "all_negative_and_unresolved_results_retained": True,
        "confirmation_fixed_look_count": 1 if partition == "confirmation" else 0,
        "post_truth_retuning_allowed": partition == "development",
        "claim_boundary": deepcopy(freeze["claim_boundary"]),
    }
    if method_freeze is not None and method_file is not None:
        payload["method_freeze_identity_sha256"] = method_freeze[
            "method_freeze_identity_sha256"
        ]
        payload["method_freeze_artifact_sha256"] = _file_sha256(method_file)
        payload["primary_method_id"] = SAFETY_GUARDED_METHOD_ID
    _write_json_atomic(Path(tracked_output_path), payload)
    return payload


def run_truth_performance_pilot(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    output_root: str | Path,
) -> dict[str, Any]:
    """Run the frozen 16-run calibration-only nested-worker pilot."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity,
        resolve_git_identity,
    )
    from .main_aliasing_runner import _PeakProcessTreeMemory

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path)
    if not protocol_file.is_absolute():
        protocol_file = root / protocol_file
    protocol = validate_budgeted_ranking_protocol(
        _load_json(protocol_file),
        repo_root=root,
    )
    if protocol["status"] != PILOT_PENDING_STATUS:
        raise ValueError("truth pilot requires the pilot-pending protocol protocol")
    identity = resolve_git_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("truth performance pilot requires exclusive execution")
    freeze = build_budgeted_ranking_freeze(protocol, repo_root=root)
    catalog = compile_budgeted_ranking_catalog(protocol, repo_root=root)
    pilot = dict(protocol["runtime"]["truth_pilot"])
    pilot_action_ids = [str(value) for value in pilot["pilot_action_ids"]]
    action_by_id = {
        str(row["action_id"]): deepcopy(dict(row)) for row in catalog["actions"]
    }
    if any(action_id not in action_by_id for action_id in pilot_action_ids):
        raise ValueError("truth pilot action is absent from the catalog")
    actions = [action_by_id[action_id] for action_id in pilot_action_ids]
    cell = deepcopy(freeze["partitions"]["development"]["physical_cells"][0])
    cell_id = str(cell["physical_cell_id"])
    n_pairs = int(pilot["pilot_pairs_per_action"])
    base_seed = int(pilot["pilot_seed_root"]) + 1
    seeds = np.arange(base_seed, base_seed + n_pairs, dtype="<i8")
    seed_manifest_sha256 = hashlib.sha256(seeds.tobytes()).hexdigest()
    workload = {
        "schema_version": "budgeted-truth-pilot-workload-v1",
        "evidence_partition": "calibration_only",
        "confirmation_outcomes_used": False,
        "physical_cell_id": cell_id,
        "config_sha256": cell["config_sha256"],
        "actions": [
            {
                "action_id": row["action_id"],
                "cost": float(row["cost"]),
                "apply": deepcopy(row["apply"]),
            }
            for row in actions
        ],
        "base_seed": base_seed,
        "n_pairs_per_action": n_pairs,
    }
    workload_sha256 = canonical_sha256(workload)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    measurements = []
    run_rows = []
    plans = [dict(row) for row in pilot["candidate_plans"]]
    warmups = int(pilot["warmup_repeats_per_candidate"])
    repeats = int(pilot["measured_repeats_per_candidate"])
    for plan in plans:
        worker_slots = int(plan["worker_slots"])
        schedule = [
            *(('warmup', index) for index in range(warmups)),
            *(('measured', index) for index in range(repeats)),
        ]
        for role, repeat_index in schedule:
            run_dir = (
                output
                / f"workers_{worker_slots}"
                / f"{role}_{int(repeat_index)}"
            )
            result_path = run_dir / "run_result.json"
            if result_path.is_file():
                run_result = _load_json(result_path)
                measurement = run_result.get("measurement")
                if role == "measured":
                    if not isinstance(measurement, Mapping):
                        raise ValueError("completed measured pilot lacks measurement")
                    measurements.append(dict(measurement))
                run_rows.append(run_result)
                continue
            if run_dir.exists() and any(run_dir.iterdir()):
                raise RuntimeError(
                    "partial pilot run cannot be used for throughput; preserve it "
                    f"and rerun under a new empty directory: {run_dir}"
                )
            run_dir.mkdir(parents=True, exist_ok=True)
            with _PeakProcessTreeMemory() as memory:
                matrix = run_paired_action_matrix(
                    physical_cells=[cell],
                    actions=actions,
                    base_seed_by_cell={cell_id: base_seed},
                    n_pairs=n_pairs,
                    worker_plan=plan,
                    raw_root=run_dir / "raw_action_matrix",
                )
            measurement = None
            if role == "measured":
                measurement = build_truth_pilot_measurement(
                    matrix,
                    worker_plan=plan,
                    repeat_index=int(repeat_index),
                    peak_ram_gib=float(memory.peak_gib),
                    workload_sha256=workload_sha256,
                    seed_manifest_sha256=seed_manifest_sha256,
                )
                measurements.append(measurement)
            run_result = {
                "schema_version": "budgeted-truth-pilot-run-v1",
                "role": role,
                "repeat_index": int(repeat_index),
                "source_identity": identity,
                "process_exclusivity_audit": process,
                "workload": workload,
                "workload_sha256": workload_sha256,
                "seed_manifest_sha256": seed_manifest_sha256,
                "worker_plan": deepcopy(plan),
                "peak_process_tree_ram_gib": float(memory.peak_gib),
                "matrix": _matrix_json_summary(matrix),
                "measurement": measurement,
            }
            _write_json_atomic(result_path, run_result)
            run_rows.append(run_result)
    selection = select_budgeted_truth_worker_plan(measurements, protocol)
    profile_path = output / "selected_cpu_profile.json"
    _write_json_atomic(profile_path, selection)
    profile_sha256 = _file_sha256(profile_path)
    summary = {
        "schema_version": "budgeted-truth-pilot-summary-v1",
        "status": "selected_before_52_action_outcomes",
        "source_identity": identity,
        "process_exclusivity_audit": process,
        "workload": workload,
        "workload_sha256": workload_sha256,
        "seed_manifest_sha256": seed_manifest_sha256,
        "candidate_run_count": len(run_rows),
        "measured_run_count": len(measurements),
        "warmup_run_count": len(run_rows) - len(measurements),
        "selection": selection,
        "selected_profile_path": str(profile_path),
        "selected_profile_sha256": profile_sha256,
        "confirmation_outcomes_used": False,
        "all_result_identities_equal": bool(
            len({row["result_sha256"] for row in measurements}) == 1
        ),
    }
    _write_json_atomic(output / "pilot_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    pilot_parser = subparsers.add_parser("pilot")
    pilot_parser.add_argument("--repo-root", required=True)
    pilot_parser.add_argument("--protocol", required=True)
    pilot_parser.add_argument("--output-root", required=True)
    proposal_parser = subparsers.add_parser("proposal")
    proposal_parser.add_argument("--repo-root", required=True)
    proposal_parser.add_argument("--protocol", required=True)
    proposal_parser.add_argument("--freeze", required=True)
    proposal_parser.add_argument("--partition", choices=PARTITION_IDS, required=True)
    proposal_parser.add_argument("--proposal-id", required=True)
    proposal_parser.add_argument("--runtime-root", required=True)
    proposal_parser.add_argument("--tracked-output", required=True)
    proposal_parser.add_argument("--development-model-dir", required=True)
    proposal_parser.add_argument("--device", default="cuda:0")
    proposal_parser.add_argument("--method-freeze")
    method_proposal_parser = subparsers.add_parser("rerank-development")
    method_proposal_parser.add_argument("--repo-root", required=True)
    method_proposal_parser.add_argument("--protocol", required=True)
    method_proposal_parser.add_argument("--freeze", required=True)
    method_proposal_parser.add_argument("--source-proposal", required=True)
    method_proposal_parser.add_argument("--tracked-output", required=True)
    method_proposal_parser.add_argument(
        "--iteration-id",
        choices=("iteration1", "iteration2"),
        default="iteration1",
    )
    method_proposal_parser.add_argument("--parent-method-proposal")
    method_proposal_parser.add_argument("--parent-development-evaluation")
    reevaluation_parser = subparsers.add_parser("reevaluate-development")
    reevaluation_parser.add_argument("--repo-root", required=True)
    reevaluation_parser.add_argument("--protocol", required=True)
    reevaluation_parser.add_argument("--freeze", required=True)
    reevaluation_parser.add_argument("--source-truth", required=True)
    reevaluation_parser.add_argument("--method-proposal", required=True)
    reevaluation_parser.add_argument("--tracked-output", required=True)
    method_freeze_parser = subparsers.add_parser("freeze-confirmation-method")
    method_freeze_parser.add_argument("--repo-root", required=True)
    method_freeze_parser.add_argument("--protocol", required=True)
    method_freeze_parser.add_argument("--freeze", required=True)
    method_freeze_parser.add_argument("--development-truth", required=True)
    method_freeze_parser.add_argument("--method-proposal", required=True)
    method_freeze_parser.add_argument("--development-evaluation", required=True)
    method_freeze_parser.add_argument("--tracked-output", required=True)
    truth_parser = subparsers.add_parser("truth")
    truth_parser.add_argument("--repo-root", required=True)
    truth_parser.add_argument("--protocol", required=True)
    truth_parser.add_argument("--freeze", required=True)
    truth_parser.add_argument("--proposal-results", required=True)
    truth_parser.add_argument("--partition", choices=PARTITION_IDS, required=True)
    truth_parser.add_argument("--truth-id", required=True)
    truth_parser.add_argument("--iteration-id", required=True)
    truth_parser.add_argument("--method-axis-change-count", type=int, default=0)
    truth_parser.add_argument("--runtime-root", required=True)
    truth_parser.add_argument("--tracked-output", required=True)
    truth_parser.add_argument("--method-freeze")
    args = parser.parse_args(argv)
    if args.stage == "pilot":
        result = run_truth_performance_pilot(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            output_root=args.output_root,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "selected_plan": result["selection"]["selected_plan"],
                    "selected_profile_sha256": result[
                        "selected_profile_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.stage == "truth":
        result = run_budgeted_truth_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            proposal_path=args.proposal_results,
            partition_id=args.partition,
            truth_id=args.truth_id,
            iteration_id=args.iteration_id,
            method_axis_change_count=args.method_axis_change_count,
            runtime_root=args.runtime_root,
            tracked_output_path=args.tracked_output,
            method_freeze_path=args.method_freeze,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "truth_id": result["truth_id"],
                    "partition_id": result["partition_id"],
                    "gate": result["gate"]["status"],
                    "matrix_scientific_result_sha256": result[
                        "matrix_scientific_result_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.stage == "rerank-development":
        result = run_budgeted_method_proposal_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            source_proposal_path=args.source_proposal,
            tracked_output_path=args.tracked_output,
            iteration_id=args.iteration_id,
            parent_method_proposal_path=args.parent_method_proposal,
            parent_development_evaluation_path=args.parent_development_evaluation,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "primary_method_id": result["primary_method_id"],
                    "method_proposal_identity_sha256": result[
                        "method_proposal_identity_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.stage == "reevaluate-development":
        result = run_budgeted_development_reevaluation_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            source_truth_path=args.source_truth,
            method_proposal_path=args.method_proposal,
            tracked_output_path=args.tracked_output,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "gate": result["gate"]["status"],
                    "development_evaluation_identity_sha256": result[
                        "development_evaluation_identity_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.stage == "freeze-confirmation-method":
        result = run_confirmation_method_freeze_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            development_truth_path=args.development_truth,
            method_proposal_path=args.method_proposal,
            development_evaluation_path=args.development_evaluation,
            tracked_output_path=args.tracked_output,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "primary_method_id": result["primary_method_id"],
                    "method_freeze_identity_sha256": result[
                        "method_freeze_identity_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.stage == "proposal":
        result = run_budgeted_proposal_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            partition_id=args.partition,
            proposal_id=args.proposal_id,
            runtime_root=args.runtime_root,
            tracked_output_path=args.tracked_output,
            development_model_dir=args.development_model_dir,
            device=args.device,
            method_freeze_path=args.method_freeze,
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "proposal_id": result["proposal_id"],
                    "partition_id": result["partition_id"],
                    "analysis_context_count": result["analysis_context_count"],
                    "action_count": result["action_count"],
                },
                sort_keys=True,
            )
        )
        return 0
    raise RuntimeError("unsupported budgeted runner stage")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
