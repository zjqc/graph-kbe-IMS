"""Torch-free strict T0 state-row materialization and dataset identity."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np

from .doob_tape import DOOB_INTERFACE_KIND
from .path_tape import iter_path_tape_records
from .main_short_trajectory import (
    _COMPACT_ROW_FIELDS,
    _TIME_TOLERANCE,
    _compact_state_at,
    _encode_high_resolution_state,
    _terminal_and_interface_times,
    _validate_strict_state_tape,
)


STRICT_STATE_DATASET_SCHEMA = "t0_strict_state_rows_v1"
STRICT_STATE_ARRAY_FIELDS = (
    "times",
    "terminal_times",
    "projected_features",
    "strict_features",
    "outcomes",
    "cluster_ids",
    "source_path_ids",
    "path_record_indices",
    "source_row_indices",
    "interface_segment_ids",
)


def _hash_array(digest: Any, field: str, values: Any) -> None:
    array = np.ascontiguousarray(np.asarray(values))
    digest.update(field.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.dtype.kind in {"U", "S", "O"}:
        for value in array.reshape(-1).tolist():
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    else:
        digest.update(array.tobytes())


def _strict_feature_names(
    maximum_job_count: int,
    subclass_dimension: int,
) -> list[str]:
    job_fields = ("present", *_COMPACT_ROW_FIELDS[1:])
    names = [
        f"job_{job_id}_{field}"
        for job_id in range(int(maximum_job_count))
        for field in job_fields
    ]
    names.extend(f"n_done_{index}" for index in range(int(subclass_dimension)))
    names.extend(
        f"deadline_snapshot_{index}" for index in range(int(subclass_dimension))
    )
    names.extend(
        f"deadline_processed_{index}" for index in range(int(subclass_dimension))
    )
    names.append("absorbing_failure")
    return names


def _path_job_count(tape: Mapping[str, Any]) -> int:
    state_ids = np.asarray(
        tape.get("doob_state_job_id", []), dtype=np.int64
    ).reshape(-1)
    interface_kind = np.asarray(
        tape.get("doob_interface_kind", []), dtype=np.int8
    ).reshape(-1)
    interface_entity = np.asarray(
        tape.get("doob_interface_entity_id", []), dtype=np.int64
    ).reshape(-1)
    release_ids = interface_entity[
        interface_kind == int(DOOB_INTERFACE_KIND["release"])
    ]
    observed = np.concatenate([state_ids, release_ids])
    if observed.size == 0 or np.any(observed < 0):
        raise ValueError("strict T0 path has no valid job identities")
    identity_set = set(observed.tolist())
    maximum = int(np.max(observed))
    if identity_set != set(range(maximum + 1)):
        raise ValueError("strict T0 job identities must be contiguous from zero")
    return maximum + 1


def hash_strict_state_dataset(dataset: Mapping[str, Any]) -> str:
    """Hash ordered strict rows, configuration, and source identity."""

    digest = hashlib.sha256()
    for field in STRICT_STATE_ARRAY_FIELDS:
        _hash_array(digest, field, dataset[field])
    scalar_payload = {
        "schema": str(dataset["schema"]),
        "feature_names": [str(value) for value in dataset["feature_names"]],
        "strict_feature_names": [
            str(value) for value in dataset["strict_feature_names"]
        ],
        "maximum_job_id_plus_one": int(dataset["maximum_job_id_plus_one"]),
        "subclass_dimension": int(dataset["subclass_dimension"]),
        "expected_rows_per_path": int(dataset["expected_rows_per_path"]),
        "source_commit": str(dataset.get("source_commit", "")),
        "source_data_identity": str(dataset.get("source_data_identity", "")),
        "claim_contract": dict(dataset["claim_contract"]),
        "diagnostics": dict(dataset["diagnostics"]),
    }
    digest.update(
        json.dumps(
            scalar_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return digest.hexdigest()


def validate_strict_state_dataset(dataset: Mapping[str, Any]) -> None:
    """Reject a malformed or content-mutated strict-state dataset."""

    if str(dataset.get("schema", "")) != STRICT_STATE_DATASET_SCHEMA:
        raise ValueError("unsupported strict-state dataset schema")
    expected_hash = str(dataset.get("dataset_sha256", ""))
    observed_hash = hash_strict_state_dataset(dataset)
    if not expected_hash or observed_hash != expected_hash:
        raise ValueError("strict-state dataset_sha256 is absent or does not match content")
    row_count = int(np.asarray(dataset["outcomes"]).reshape(-1).size)
    for field in STRICT_STATE_ARRAY_FIELDS:
        values = np.asarray(dataset[field])
        if values.shape[0] != row_count:
            raise ValueError(f"strict-state field {field} is row-misaligned")
    projected = np.asarray(dataset["projected_features"], dtype=np.float64)
    strict = np.asarray(dataset["strict_features"], dtype=np.float64)
    times = np.asarray(dataset["times"], dtype=np.float64).reshape(-1)
    terminals = np.asarray(dataset["terminal_times"], dtype=np.float64).reshape(-1)
    outcomes = np.asarray(dataset["outcomes"], dtype=np.float64).reshape(-1)
    if projected.ndim != 2 or strict.ndim != 2:
        raise ValueError("strict-state feature arrays must be matrices")
    if not (
        np.all(np.isfinite(projected))
        and np.all(np.isfinite(strict))
        and np.all(np.isfinite(times))
        and np.all(np.isfinite(terminals))
    ):
        raise ValueError("strict-state dataset contains nonfinite values")
    if np.any(times >= terminals - _TIME_TOLERANCE):
        raise ValueError("strict-state rows must lie strictly before the terminal")
    if np.any((outcomes < 0.0) | (outcomes > 1.0)):
        raise ValueError("strict-state outcomes must be binary probabilities")
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)
    expected_rows = int(dataset["expected_rows_per_path"])
    for cluster in np.unique(clusters):
        mask = clusters == cluster
        if int(np.sum(mask)) != expected_rows:
            raise ValueError("strict-state path row count changed after materialization")
        if np.unique(outcomes[mask]).size != 1:
            raise ValueError("terminal outcome must be constant within one path")


def materialize_strict_state_rows(
    path_tapes: Any,
    *,
    expected_rows_per_path: int,
    source_commit: str,
    source_data_identity: str,
) -> dict[str, Any]:
    """Materialize every recorded preterminal strict T0 state point."""

    expected_rows = int(expected_rows_per_path)
    if expected_rows <= 0:
        raise ValueError("expected_rows_per_path must be positive")
    feature_names: list[str] | None = None
    maximum_job_count: int | None = None
    subclass_dimension: int | None = None
    projected_rows: list[np.ndarray] = []
    strict_rows: list[np.ndarray] = []
    times_out: list[float] = []
    terminals_out: list[float] = []
    outcomes_out: list[float] = []
    clusters_out: list[str] = []
    source_paths_out: list[int] = []
    path_indices_out: list[int] = []
    row_indices_out: list[int] = []
    segment_ids_out: list[int] = []
    rows_per_path: list[int] = []
    paths_seen = 0
    interfaces_seen = 0

    for path_index, tape in iter_path_tape_records(path_tapes):
        paths_seen += 1
        names = [str(value) for value in tape.get("feature_names", [])]
        if not names:
            raise ValueError("path tape has no projected feature names")
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise ValueError("projected feature order changed across path tapes")
        projected = np.asarray(
            tape.get("slice_features", np.zeros((0, len(names)))),
            dtype=np.float64,
        ).reshape(-1, len(names))
        slice_count = int(projected.shape[0])
        if slice_count == 0:
            raise ValueError("strict T0 path tape has no stochastic slices")
        path_subclass_dimension = _validate_strict_state_tape(tape, slice_count)
        if subclass_dimension is None:
            subclass_dimension = path_subclass_dimension
        elif subclass_dimension != path_subclass_dimension:
            raise ValueError("T0 subclass dimension changed across path tapes")
        path_job_count = _path_job_count(tape)
        if maximum_job_count is None:
            maximum_job_count = path_job_count
        elif maximum_job_count != path_job_count:
            raise ValueError("T0 job count changed across path tapes")
        times = np.asarray(
            tape.get("doob_slice_t", np.zeros(slice_count)), dtype=np.float64
        ).reshape(-1)
        state_mask = np.asarray(
            tape.get("doob_state_recorded_mask", np.zeros(slice_count)),
            dtype=np.uint8,
        ).reshape(-1)
        if times.size != slice_count or state_mask.size != slice_count:
            raise ValueError("strict T0 slice/state arrays are not aligned")
        if not np.all(np.isfinite(projected)) or not np.all(np.isfinite(times)):
            raise ValueError("strict T0 projected features and times must be finite")
        if np.any(np.diff(times) < -_TIME_TOLERANCE):
            raise ValueError("strict T0 slice times must be nondecreasing")
        terminal_time, interface_times = _terminal_and_interface_times(tape)
        interfaces_seen += int(interface_times.size)
        recorded = np.flatnonzero(state_mask == 1)
        if np.any(times[recorded] >= terminal_time - _TIME_TOLERANCE):
            raise ValueError("recorded strict state must lie strictly before the terminal")
        if int(recorded.size) != expected_rows:
            raise ValueError(
                f"each path must contribute exactly {expected_rows} strict state rows"
            )
        segment_ids = np.searchsorted(
            interface_times,
            times + _TIME_TOLERANCE,
            side="right",
        )
        design_id = str(tape.get("resource_design_id", ""))
        source_path_id = int(tape.get("split_group_id", path_index))
        cluster_id = (
            f"{design_id}:{source_path_id}" if design_id else str(source_path_id)
        )
        outcome = float(bool(tape.get("success", 0.0)))
        for row_index in recorded.tolist():
            state = _compact_state_at(tape, int(row_index))
            projected_rows.append(projected[row_index].copy())
            strict_rows.append(
                _encode_high_resolution_state(
                    state,
                    maximum_job_count=int(maximum_job_count),
                )
            )
            times_out.append(float(times[row_index]))
            terminals_out.append(float(terminal_time))
            outcomes_out.append(outcome)
            clusters_out.append(cluster_id)
            source_paths_out.append(source_path_id)
            path_indices_out.append(int(path_index))
            row_indices_out.append(int(row_index))
            segment_ids_out.append(int(segment_ids[row_index]))
        rows_per_path.append(int(recorded.size))

    if not projected_rows or feature_names is None:
        raise ValueError("no strict T0 state rows were available")
    assert maximum_job_count is not None
    assert subclass_dimension is not None
    strict_names = _strict_feature_names(maximum_job_count, subclass_dimension)
    strict_matrix = np.vstack(strict_rows).astype(np.float64)
    if strict_matrix.shape[1] != len(strict_names):
        raise ValueError("strict-state encoded dimension disagrees with feature names")
    dataset: dict[str, Any] = {
        "schema": STRICT_STATE_DATASET_SCHEMA,
        "feature_names": list(feature_names),
        "strict_feature_names": strict_names,
        "maximum_job_id_plus_one": int(maximum_job_count),
        "subclass_dimension": int(subclass_dimension),
        "expected_rows_per_path": expected_rows,
        "times": np.asarray(times_out, dtype=np.float64),
        "terminal_times": np.asarray(terminals_out, dtype=np.float64),
        "projected_features": np.vstack(projected_rows).astype(np.float64),
        "strict_features": strict_matrix,
        "outcomes": np.asarray(outcomes_out, dtype=np.float64),
        "cluster_ids": np.asarray(clusters_out, dtype=np.str_),
        "source_path_ids": np.asarray(source_paths_out, dtype=np.int64),
        "path_record_indices": np.asarray(path_indices_out, dtype=np.int64),
        "source_row_indices": np.asarray(row_indices_out, dtype=np.int64),
        "interface_segment_ids": np.asarray(segment_ids_out, dtype=np.int64),
        "source_commit": str(source_commit),
        "source_data_identity": str(source_data_identity),
        "claim_contract": {
            "endpoint_value_proposal_only": True,
            "exact_generator_claim_allowed": False,
            "projected_kbe_claim_allowed": False,
            "strict_generator_claim_allowed": False,
            "cross_case_generalization_claim_allowed": False,
            "confirmation_outcomes_used": False,
        },
        "diagnostics": {
            "paths_seen": int(paths_seen),
            "independent_path_clusters": int(len(set(clusters_out))),
            "strict_row_count": int(len(outcomes_out)),
            "rows_per_path_min": int(min(rows_per_path)),
            "rows_per_path_max": int(max(rows_per_path)),
            "interfaces_seen": int(interfaces_seen),
            "rows_at_or_after_terminal": 0,
            "torch_imported_by_materializer": False,
        },
    }
    dataset["dataset_sha256"] = hash_strict_state_dataset(dataset)
    validate_strict_state_dataset(dataset)
    return dataset
