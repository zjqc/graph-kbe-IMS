"""History-aware finite-lag windows for the non-Markov T0 fallback.

The public compatibility label ``short_trajectory_semigroup`` is intentionally
not used as a mathematical claim here.  This module materializes pairs of
explicit source/future history windows and treats their relation as one
finite-lag conditional prediction problem.  It neither composes projected
one-step kernels nor assumes that projected information sets are nested.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np

from .doob_tape import DOOB_COMPACT_STATE_SCHEMA
from .path_tape import iter_path_tape_records


SHORT_TRAJECTORY_SCHEMA = "t0_history_finite_lag_v1"
INTERFACE_POLICY = "exclude_crossings"
_TIME_TOLERANCE = 1e-7
_COMPACT_ROW_FIELDS = (
    "job_id",
    "class_idx",
    "stage_pos",
    "loc_kind",
    "stage_idx",
    "aux_idx",
    "slot_idx",
    "phase_left",
    "flag",
    "ready_time",
)


def _terminal_and_interface_times(tape: Mapping[str, Any]) -> tuple[float, np.ndarray]:
    times = np.asarray(tape.get("doob_interface_t", []), dtype=np.float64).reshape(-1)
    kinds = np.asarray(tape.get("doob_interface_kind", []), dtype=np.int8).reshape(-1)
    metadata = np.asarray(
        tape.get("doob_interface_mapping_metadata", []),
        dtype=np.str_,
    ).reshape(-1)
    if times.size == 0:
        raise ValueError("strict T0 short trajectories require explicit interfaces")
    if kinds.size != times.size or metadata.size != times.size:
        raise ValueError("T0 interface arrays are not aligned")
    if not np.all(np.isfinite(times)):
        raise ValueError("T0 interface times must be finite")
    if np.any(np.diff(times) < -_TIME_TOLERANCE):
        raise ValueError("T0 interface times must be nondecreasing")
    terminal_indices: list[int] = []
    parsed_metadata: list[dict[str, Any]] = []
    for index, raw in enumerate(metadata.tolist()):
        try:
            value = json.loads(str(raw) or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("invalid T0 interface metadata JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("T0 interface metadata must be a JSON object")
        parsed_metadata.append(value)
        if bool(value.get("terminal_interface", False)):
            terminal_indices.append(index)
    if len(terminal_indices) != 1:
        raise ValueError(
            "strict T0 short trajectories require exactly one terminal interface"
        )
    terminal_index = terminal_indices[0]
    if int(kinds[terminal_index]) != 2:
        raise ValueError("the T0 terminal interface must be a deadline interface")
    terminal_time = float(times[terminal_index])
    terminal_metadata = parsed_metadata[terminal_index]
    if "terminal_success" not in terminal_metadata:
        raise ValueError("the T0 terminal interface must record terminal_success")
    if bool(terminal_metadata["terminal_success"]) != bool(tape.get("success", 0.0)):
        raise ValueError("T0 terminal_success disagrees with the path outcome")
    if np.any(times > terminal_time + _TIME_TOLERANCE):
        raise ValueError("T0 interfaces cannot occur after the terminal interface")
    return terminal_time, times


def _validate_strict_state_tape(tape: Mapping[str, Any], slice_count: int) -> int:
    encoding = str(np.asarray(tape.get("doob_state_encoding", "")).reshape(()).item())
    if encoding != DOOB_COMPACT_STATE_SCHEMA:
        raise ValueError(
            "short trajectories require full compact_markov_v2_t0 state tapes"
        )
    offsets = np.asarray(
        tape.get("doob_state_offsets", np.zeros(slice_count + 1)),
        dtype=np.int64,
    ).reshape(-1)
    state_mask = np.asarray(
        tape.get("doob_state_recorded_mask", np.zeros(slice_count)),
        dtype=np.uint8,
    ).reshape(-1)
    n_done = np.asarray(tape.get("doob_state_n_done", np.zeros((0, 0))))
    snapshots = np.asarray(
        tape.get("doob_state_deadline_snapshot", np.zeros((0, 0)))
    )
    processed = np.asarray(
        tape.get("doob_state_deadline_processed", np.zeros((0, 0)))
    )
    absorbing = np.asarray(
        tape.get("doob_state_absorbing_failure", np.zeros(0)),
        dtype=np.uint8,
    ).reshape(-1)
    if offsets.size != slice_count + 1 or state_mask.size != slice_count:
        raise ValueError("T0 compact-state offsets/mask are not aligned with slices")
    if int(offsets[0]) != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError("T0 compact-state offsets must be nondecreasing")
    if n_done.ndim != 2 or n_done.shape[0] != slice_count:
        raise ValueError("T0 n_done history is absent or misaligned")
    if snapshots.shape != n_done.shape or processed.shape != n_done.shape:
        raise ValueError("T0 deadline history is absent or misaligned")
    if absorbing.size != slice_count:
        raise ValueError("T0 absorbing-failure history is absent or misaligned")
    total_state_rows = int(offsets[-1])
    if any(
        np.asarray(tape.get(f"doob_state_{field}", [])).reshape(-1).size
        != total_state_rows
        for field in _COMPACT_ROW_FIELDS
    ):
        raise ValueError("T0 compact-state row columns are absent or misaligned")
    return int(n_done.shape[1])


def _compact_state_at(tape: Mapping[str, Any], row_index: int) -> dict[str, Any]:
    offsets = np.asarray(tape["doob_state_offsets"], dtype=np.int64).reshape(-1)
    low, high = int(offsets[row_index]), int(offsets[row_index + 1])
    columns = [
        np.asarray(tape[f"doob_state_{field}"])[low:high]
        for field in _COMPACT_ROW_FIELDS
    ]
    rows = np.column_stack(columns).astype(np.float64).reshape(
        -1, len(_COMPACT_ROW_FIELDS)
    )
    if rows.size:
        job_ids = rows[:, 0].astype(np.int64)
        if np.any(job_ids < 0) or np.unique(job_ids).size != job_ids.size:
            raise ValueError("T0 compact state has negative or duplicate job_id values")
    return {
        "rows": rows,
        "n_done": np.asarray(tape["doob_state_n_done"], dtype=np.float64)[
            row_index
        ].copy(),
        "deadline_snapshot": np.asarray(
            tape["doob_state_deadline_snapshot"], dtype=np.float64
        )[row_index].copy(),
        "deadline_processed": np.asarray(
            tape["doob_state_deadline_processed"], dtype=np.float64
        )[row_index].copy(),
        "absorbing_failure": float(
            np.asarray(tape["doob_state_absorbing_failure"], dtype=np.uint8)[
                row_index
            ]
        ),
    }


def _encode_high_resolution_state(
    state: Mapping[str, Any],
    *,
    maximum_job_count: int,
) -> np.ndarray:
    job_fields = ("present", *_COMPACT_ROW_FIELDS[1:])
    job_block = np.zeros((maximum_job_count, len(job_fields)), dtype=np.float64)
    for row in np.asarray(state["rows"], dtype=np.float64):
        job_id = int(row[0])
        job_block[job_id, 0] = 1.0
        job_block[job_id, 1:] = row[1:]
    return np.concatenate(
        [
            job_block.reshape(-1),
            np.asarray(state["n_done"], dtype=np.float64),
            np.asarray(state["deadline_snapshot"], dtype=np.float64),
            np.asarray(state["deadline_processed"], dtype=np.float64),
            [float(state["absorbing_failure"])],
        ]
    )


def _stable_subset(
    candidates: np.ndarray,
    *,
    limit: int,
    seed: int,
    cluster_id: str,
) -> np.ndarray:
    if limit <= 0 or candidates.size <= limit:
        return np.sort(candidates)
    digest = hashlib.sha256(f"{int(seed)}:{cluster_id}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(local_seed)
    return np.sort(rng.choice(candidates, size=limit, replace=False))


def _path_grouped_split(
    cluster_ids: np.ndarray,
    *,
    train_fraction: float,
    seed: int,
) -> np.ndarray:
    unique = np.unique(np.asarray(cluster_ids, dtype=np.str_))
    if unique.size == 0:
        return np.zeros(0, dtype="<U10")
    rng = np.random.default_rng(int(seed))
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    if shuffled.size == 1:
        train_count = 1
    else:
        train_count = min(
            shuffled.size - 1,
            max(1, int(math.floor(float(train_fraction) * shuffled.size))),
        )
    train_clusters = set(shuffled[:train_count].tolist())
    return np.asarray(
        ["train" if str(value) in train_clusters else "validation" for value in cluster_ids],
        dtype=np.str_,
    )


def materialize_short_trajectory_windows(
    path_tapes: Any,
    *,
    history_steps: int,
    lag_steps: int,
    interface_policy: str = INTERFACE_POLICY,
    max_windows_per_path: int = 0,
    sampling_seed: int = 20260710,
    split_seed: int = 20260710,
    train_fraction: float = 0.8,
    include_high_resolution: bool = False,
    source_commit: str = "",
    source_data_identity: str = "",
) -> dict[str, Any]:
    """Materialize source/future history pairs without crossing interfaces."""

    history = int(history_steps)
    lag = int(lag_steps)
    maximum = int(max_windows_per_path)
    fraction = float(train_fraction)
    if history < 1:
        raise ValueError("history_steps must be positive")
    if lag < 1:
        raise ValueError("lag_steps must be positive")
    if maximum < 0:
        raise ValueError("max_windows_per_path must be nonnegative")
    if not math.isfinite(fraction) or fraction <= 0.0 or fraction >= 1.0:
        raise ValueError("train_fraction must lie strictly between zero and one")
    if str(interface_policy) != INTERFACE_POLICY:
        raise ValueError(
            "interface_policy must be 'exclude_crossings'; projected semigroup "
            "composition is not permitted"
        )

    records: list[dict[str, Any]] = []
    feature_names: list[str] | None = None
    paths_seen = 0
    paths_with_windows = 0
    candidates_before_interface = 0
    excluded_interface = 0
    excluded_invalid_span = 0
    excluded_nonpositive_lag = 0
    selected_before_cap = 0
    successor_recorded_rows_seen = 0
    state_recorded_rows_seen = 0
    subclass_dimension: int | None = None
    maximum_job_id = -1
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
            continue
        path_subclass_dimension = _validate_strict_state_tape(tape, slice_count)
        if subclass_dimension is None:
            subclass_dimension = path_subclass_dimension
        elif subclass_dimension != path_subclass_dimension:
            raise ValueError("T0 subclass dimension changed across path tapes")
        times = np.asarray(
            tape.get("doob_slice_t", np.zeros(slice_count)),
            dtype=np.float64,
        ).reshape(-1)
        durations = np.asarray(
            tape.get("slice_dt", np.zeros(slice_count)),
            dtype=np.float64,
        ).reshape(-1)
        recorded_mask = np.asarray(
            tape.get("doob_recorded_mask", np.zeros(slice_count)),
            dtype=np.uint8,
        ).reshape(-1)
        state_mask = np.asarray(
            tape.get("doob_state_recorded_mask", np.zeros(slice_count)),
            dtype=np.uint8,
        ).reshape(-1)
        if (
            times.size != slice_count
            or durations.size != slice_count
            or recorded_mask.size != slice_count
            or state_mask.size != slice_count
        ):
            raise ValueError("T0 short-trajectory slice arrays are not aligned")
        if not (
            np.all(np.isfinite(projected))
            and np.all(np.isfinite(times))
            and np.all(np.isfinite(durations))
        ):
            raise ValueError("T0 short-trajectory arrays must be finite")
        if np.any(np.diff(times) < -_TIME_TOLERANCE):
            raise ValueError("T0 stochastic slice times must be nondecreasing")
        if np.any(durations < 0.0):
            raise ValueError("T0 stochastic slice durations must be nonnegative")
        successor_recorded_rows_seen += int(np.sum(recorded_mask == 1))
        state_recorded_rows_seen += int(np.sum(state_mask == 1))
        terminal_time, interface_times = _terminal_and_interface_times(tape)
        valid_row = (
            (state_mask == 1)
            & (durations > 0.0)
            & (times < terminal_time - _TIME_TOLERANCE)
        )
        segment_ids = np.searchsorted(
            interface_times,
            times + _TIME_TOLERANCE,
            side="right",
        )
        allowed_sources: list[int] = []
        start_source = history - 1
        stop_source = slice_count - lag
        for source_row in range(start_source, max(start_source, stop_source)):
            future_row = source_row + lag
            history_start = source_row - history + 1
            full_span = slice(history_start, future_row + 1)
            if not np.all(valid_row[full_span]):
                excluded_invalid_span += 1
                continue
            candidates_before_interface += 1
            if int(segment_ids[history_start]) != int(segment_ids[future_row]):
                excluded_interface += 1
                continue
            if float(times[future_row] - times[source_row]) <= _TIME_TOLERANCE:
                excluded_nonpositive_lag += 1
                continue
            allowed_sources.append(source_row)
        if not allowed_sources:
            continue
        selected_before_cap += len(allowed_sources)
        design_id = str(tape.get("resource_design_id", ""))
        source_path_id = int(tape.get("split_group_id", path_index))
        cluster_id = (
            f"{design_id}:{source_path_id}" if design_id else str(source_path_id)
        )
        selected_sources = _stable_subset(
            np.asarray(allowed_sources, dtype=np.int64),
            limit=maximum,
            seed=int(sampling_seed),
            cluster_id=cluster_id,
        )
        for source_row in selected_sources.tolist():
            future_row = source_row + lag
            source_start = source_row - history + 1
            future_start = future_row - history + 1
            source_rows = np.arange(source_start, source_row + 1, dtype=np.int64)
            future_rows = np.arange(future_start, future_row + 1, dtype=np.int64)
            record = {
                    "source_history_features": projected[source_rows].copy(),
                    "future_history_features": projected[future_rows].copy(),
                    "source_history_time_offsets": (
                        times[source_rows] - times[source_row]
                    ).copy(),
                    "future_history_time_offsets": (
                        times[future_rows] - times[future_row]
                    ).copy(),
                    "source_history_durations": durations[source_rows].copy(),
                    "future_history_durations": durations[future_rows].copy(),
                    "source_time": float(times[source_row]),
                    "future_time": float(times[future_row]),
                    "lag_duration": float(times[future_row] - times[source_row]),
                    "outcome": float(bool(tape.get("success", 0.0))),
                    "cluster_id": cluster_id,
                    "source_path_id": source_path_id,
                    "path_record_index": int(path_index),
                    "source_row_index": int(source_row),
                    "future_row_index": int(future_row),
                    "source_history_row_indices": source_rows,
                    "future_history_row_indices": future_rows,
                    "interface_segment_id": int(segment_ids[source_row]),
                }
            if bool(include_high_resolution):
                source_state = _compact_state_at(tape, source_row)
                future_state = _compact_state_at(tape, future_row)
                record["source_compact_state"] = source_state
                record["future_compact_state"] = future_state
                for state in (source_state, future_state):
                    rows = np.asarray(state["rows"], dtype=np.float64)
                    if rows.size:
                        maximum_job_id = max(
                            maximum_job_id,
                            int(np.max(rows[:, 0].astype(np.int64))),
                        )
            records.append(record)
        paths_with_windows += 1
    if not records or feature_names is None:
        raise ValueError("no valid strict T0 short-trajectory windows were available")

    cluster_ids = np.asarray([record["cluster_id"] for record in records], dtype=np.str_)
    split_labels = _path_grouped_split(
        cluster_ids,
        train_fraction=fraction,
        seed=int(split_seed),
    )
    dataset: dict[str, Any] = {
        "schema": SHORT_TRAJECTORY_SCHEMA,
        "feature_names": list(feature_names),
        "history_steps": history,
        "lag_steps": lag,
        "interface_policy": INTERFACE_POLICY,
        "interface_mapping_in_model": False,
        "include_high_resolution": bool(include_high_resolution),
        "source_history_features": np.stack(
            [record["source_history_features"] for record in records]
        ).astype(np.float64),
        "future_history_features": np.stack(
            [record["future_history_features"] for record in records]
        ).astype(np.float64),
        "source_history_time_offsets": np.stack(
            [record["source_history_time_offsets"] for record in records]
        ).astype(np.float64),
        "future_history_time_offsets": np.stack(
            [record["future_history_time_offsets"] for record in records]
        ).astype(np.float64),
        "source_history_durations": np.stack(
            [record["source_history_durations"] for record in records]
        ).astype(np.float64),
        "future_history_durations": np.stack(
            [record["future_history_durations"] for record in records]
        ).astype(np.float64),
        "source_times": np.asarray(
            [record["source_time"] for record in records], dtype=np.float64
        ),
        "future_times": np.asarray(
            [record["future_time"] for record in records], dtype=np.float64
        ),
        "lag_durations": np.asarray(
            [record["lag_duration"] for record in records], dtype=np.float64
        ),
        "outcomes": np.asarray(
            [record["outcome"] for record in records], dtype=np.float64
        ),
        "cluster_ids": cluster_ids,
        "split_labels": split_labels,
        "source_path_ids": np.asarray(
            [record["source_path_id"] for record in records], dtype=np.int64
        ),
        "path_record_indices": np.asarray(
            [record["path_record_index"] for record in records], dtype=np.int64
        ),
        "source_row_indices": np.asarray(
            [record["source_row_index"] for record in records], dtype=np.int64
        ),
        "future_row_indices": np.asarray(
            [record["future_row_index"] for record in records], dtype=np.int64
        ),
        "source_history_row_indices": np.stack(
            [record["source_history_row_indices"] for record in records]
        ).astype(np.int64),
        "future_history_row_indices": np.stack(
            [record["future_history_row_indices"] for record in records]
        ).astype(np.int64),
        "interface_segment_ids": np.asarray(
            [record["interface_segment_id"] for record in records], dtype=np.int64
        ),
        "sampling_seed": int(sampling_seed),
        "split_seed": int(split_seed),
        "train_fraction": fraction,
        "max_windows_per_path": maximum,
        "source_commit": str(source_commit),
        "source_data_identity": str(source_data_identity),
        "claim_contract": {
            "conditional_object": (
                "finite_lag_conditional_propagator_on_explicit_history_windows"
            ),
            "compatibility_identifier": "short_trajectory_semigroup",
            "chapman_kolmogorov_claim_allowed": False,
            "exact_projected_generator_claim_allowed": False,
            "exact_projected_kbe_claim_allowed": False,
            "projected_information_sets_assumed_nested": False,
            "proposal_only_until_independent_paired_simulation": True,
        },
        "diagnostics": {
            "paths_seen": int(paths_seen),
            "paths_with_windows": int(paths_with_windows),
            "candidate_windows_before_interface_filter": int(
                candidates_before_interface
            ),
            "windows_excluded_for_interface_crossing": int(excluded_interface),
            "windows_excluded_for_invalid_span": int(excluded_invalid_span),
            "windows_excluded_for_nonpositive_lag": int(
                excluded_nonpositive_lag
            ),
            "valid_windows_before_per_path_cap": int(selected_before_cap),
            "windows_after_per_path_cap": int(len(records)),
            "windows_crossing_interfaces": 0,
            "independent_path_clusters": int(np.unique(cluster_ids).size),
            "successor_recorded_rows_required": False,
            "successor_recorded_rows_seen": int(successor_recorded_rows_seen),
            "state_recorded_rows_seen": int(state_recorded_rows_seen),
        },
    }
    if bool(include_high_resolution):
        maximum_job_count = maximum_job_id + 1
        job_fields = ("present", *_COMPACT_ROW_FIELDS[1:])
        high_resolution_names = [
            f"job_{job_id}_{field}"
            for job_id in range(maximum_job_count)
            for field in job_fields
        ]
        dimension = int(subclass_dimension or 0)
        high_resolution_names.extend(
            f"n_done_{index}" for index in range(dimension)
        )
        high_resolution_names.extend(
            f"deadline_snapshot_{index}" for index in range(dimension)
        )
        high_resolution_names.extend(
            f"deadline_processed_{index}" for index in range(dimension)
        )
        high_resolution_names.append("absorbing_failure")
        dataset.update(
            {
                "source_high_resolution_features": np.vstack(
                    [
                        _encode_high_resolution_state(
                            record["source_compact_state"],
                            maximum_job_count=maximum_job_count,
                        )
                        for record in records
                    ]
                ).astype(np.float64),
                "future_high_resolution_features": np.vstack(
                    [
                        _encode_high_resolution_state(
                            record["future_compact_state"],
                            maximum_job_count=maximum_job_count,
                        )
                        for record in records
                    ]
                ).astype(np.float64),
                "high_resolution_feature_names": high_resolution_names,
                "maximum_job_id_plus_one": int(maximum_job_count),
                "subclass_dimension": dimension,
            }
        )
        dataset["diagnostics"]["high_resolution_feature_count"] = int(
            len(high_resolution_names)
        )
    dataset["dataset_sha256"] = hash_short_trajectory_dataset(dataset)
    return dataset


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


def hash_short_trajectory_dataset(dataset: Mapping[str, Any]) -> str:
    """Return an ordered content/config/source identity for a window dataset."""

    digest = hashlib.sha256()
    array_fields = (
        "source_history_features",
        "future_history_features",
        "source_history_time_offsets",
        "future_history_time_offsets",
        "source_history_durations",
        "future_history_durations",
        "source_times",
        "future_times",
        "lag_durations",
        "outcomes",
        "cluster_ids",
        "split_labels",
        "source_path_ids",
        "path_record_indices",
        "source_row_indices",
        "future_row_indices",
        "source_history_row_indices",
        "future_history_row_indices",
        "interface_segment_ids",
    )
    for field in array_fields:
        _hash_array(digest, field, dataset[field])
    if bool(dataset.get("include_high_resolution", False)):
        for field in (
            "source_high_resolution_features",
            "future_high_resolution_features",
        ):
            _hash_array(digest, field, dataset[field])
    scalar_payload = {
        "schema": str(dataset["schema"]),
        "feature_names": [str(value) for value in dataset["feature_names"]],
        "history_steps": int(dataset["history_steps"]),
        "lag_steps": int(dataset["lag_steps"]),
        "interface_policy": str(dataset["interface_policy"]),
        "interface_mapping_in_model": bool(dataset["interface_mapping_in_model"]),
        "include_high_resolution": bool(dataset.get("include_high_resolution", False)),
        "sampling_seed": int(dataset["sampling_seed"]),
        "split_seed": int(dataset["split_seed"]),
        "train_fraction": float(dataset["train_fraction"]),
        "max_windows_per_path": int(dataset["max_windows_per_path"]),
        "source_commit": str(dataset.get("source_commit", "")),
        "source_data_identity": str(dataset.get("source_data_identity", "")),
        "claim_contract": dict(dataset["claim_contract"]),
        "diagnostics": dict(dataset["diagnostics"]),
    }
    if bool(dataset.get("include_high_resolution", False)):
        scalar_payload.update(
            {
                "high_resolution_feature_names": [
                    str(value) for value in dataset["high_resolution_feature_names"]
                ],
                "maximum_job_id_plus_one": int(dataset["maximum_job_id_plus_one"]),
                "subclass_dimension": int(dataset["subclass_dimension"]),
            }
        )
    digest.update(
        json.dumps(
            scalar_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _history_design(dataset: Mapping[str, Any], side: str) -> np.ndarray:
    if side not in {"source", "future"}:
        raise ValueError("history design side must be 'source' or 'future'")
    features = np.asarray(
        dataset[f"{side}_history_features"], dtype=np.float64
    )
    offsets = np.asarray(
        dataset[f"{side}_history_time_offsets"], dtype=np.float64
    )
    durations = np.asarray(
        dataset[f"{side}_history_durations"], dtype=np.float64
    )
    times = np.asarray(dataset[f"{side}_times"], dtype=np.float64).reshape(-1, 1)
    if features.ndim != 3 or offsets.shape != features.shape[:2]:
        raise ValueError("history feature/time-offset arrays are misaligned")
    if durations.shape != offsets.shape or times.shape[0] != features.shape[0]:
        raise ValueError("history feature/duration/time arrays are misaligned")
    return np.column_stack(
        [
            times,
            features.reshape(features.shape[0], -1),
            offsets,
            durations,
        ]
    ).astype(np.float64)


def _projected_design(dataset: Mapping[str, Any], side: str) -> np.ndarray:
    features = np.asarray(
        dataset[f"{side}_history_features"], dtype=np.float64
    )
    times = np.asarray(dataset[f"{side}_times"], dtype=np.float64).reshape(-1, 1)
    return np.column_stack([times, features[:, -1, :]]).astype(np.float64)


def _strict_state_design(dataset: Mapping[str, Any], side: str) -> np.ndarray | None:
    field = f"{side}_high_resolution_features"
    if field not in dataset:
        return None
    values = np.asarray(dataset[field], dtype=np.float64)
    times = np.asarray(dataset[f"{side}_times"], dtype=np.float64).reshape(-1, 1)
    if values.ndim != 2 or values.shape[0] != times.shape[0]:
        raise ValueError("strict-state feature/time arrays are misaligned")
    return np.column_stack([times, values]).astype(np.float64)


def _unique_value_rows(dataset: Mapping[str, Any]) -> dict[str, Any]:
    outcomes = np.asarray(dataset["outcomes"], dtype=np.float64).reshape(-1)
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)
    splits = np.asarray(dataset["split_labels"], dtype=np.str_).reshape(-1)
    path_records = np.asarray(dataset["path_record_indices"], dtype=np.int64).reshape(-1)
    history_by_side = {side: _history_design(dataset, side) for side in ("source", "future")}
    projected_by_side = {
        side: _projected_design(dataset, side) for side in ("source", "future")
    }
    strict_by_side = {
        side: _strict_state_design(dataset, side) for side in ("source", "future")
    }
    records: dict[tuple[int, int], dict[str, Any]] = {}
    for side in ("source", "future"):
        row_indices = np.asarray(
            dataset[f"{side}_row_indices"], dtype=np.int64
        ).reshape(-1)
        for index, row_index in enumerate(row_indices.tolist()):
            key = (int(path_records[index]), int(row_index))
            candidate = {
                "history": history_by_side[side][index],
                "projected": projected_by_side[side][index],
                "strict": (
                    None
                    if strict_by_side[side] is None
                    else strict_by_side[side][index]
                ),
                "outcome": float(outcomes[index]),
                "cluster": str(clusters[index]),
                "split": str(splits[index]),
                "key": key,
            }
            existing = records.get(key)
            if existing is None:
                records[key] = candidate
                continue
            invariant_equal = (
                existing["outcome"] == candidate["outcome"]
                and existing["cluster"] == candidate["cluster"]
                and existing["split"] == candidate["split"]
                and np.array_equal(existing["history"], candidate["history"])
                and np.array_equal(existing["projected"], candidate["projected"])
            )
            if existing["strict"] is None:
                invariant_equal &= candidate["strict"] is None
            else:
                invariant_equal &= candidate["strict"] is not None and np.array_equal(
                    existing["strict"], candidate["strict"]
                )
            if not invariant_equal:
                raise ValueError("duplicate path/row history records disagree")
    ordered = list(records.values())
    return {
        "history": np.vstack([record["history"] for record in ordered]),
        "projected": np.vstack([record["projected"] for record in ordered]),
        "strict": (
            None
            if ordered[0]["strict"] is None
            else np.vstack([record["strict"] for record in ordered])
        ),
        "outcomes": np.asarray(
            [record["outcome"] for record in ordered], dtype=np.float64
        ),
        "cluster_ids": np.asarray(
            [record["cluster"] for record in ordered], dtype=np.str_
        ),
        "split_labels": np.asarray(
            [record["split"] for record in ordered], dtype=np.str_
        ),
        "keys": np.asarray([record["key"] for record in ordered], dtype=np.int64),
    }


def _cluster_balanced_weights(cluster_ids: np.ndarray) -> np.ndarray:
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    if clusters.size == 0:
        return np.zeros(0, dtype=np.float64)
    unique, counts = np.unique(clusters, return_counts=True)
    count_by_cluster = dict(zip(unique.tolist(), counts.tolist()))
    weights = np.asarray(
        [1.0 / float(count_by_cluster[str(cluster)]) for cluster in clusters],
        dtype=np.float64,
    )
    return weights / float(np.sum(weights))


def _weighted_binary_metrics(
    outcomes: np.ndarray,
    predictions: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    reference_probability: float,
    calibration_bins: int,
) -> dict[str, Any]:
    y = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(predictions, dtype=np.float64).reshape(-1), 1e-7, 1 - 1e-7)
    if y.size != p.size:
        raise ValueError("outcome/prediction lengths differ")
    weights = _cluster_balanced_weights(cluster_ids)
    brier = float(np.sum(weights * (y - p) ** 2))
    calibration_gap = float(np.sum(weights * (p - y)))
    log_loss = float(-np.sum(weights * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
    ece = 0.0
    bin_count = max(2, int(calibration_bins))
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    for index in range(bin_count):
        if index == bin_count - 1:
            mask = (p >= edges[index]) & (p <= edges[index + 1])
        else:
            mask = (p >= edges[index]) & (p < edges[index + 1])
        if not np.any(mask):
            continue
        bin_weight = float(np.sum(weights[mask]))
        mean_prediction = float(np.sum(weights[mask] * p[mask]) / bin_weight)
        mean_outcome = float(np.sum(weights[mask] * y[mask]) / bin_weight)
        ece += bin_weight * abs(mean_prediction - mean_outcome)
    reference = float(np.clip(reference_probability, 1e-7, 1 - 1e-7))
    reference_brier = float(np.sum(weights * (y - reference) ** 2))
    skill = None if reference_brier <= 1e-15 else float(1.0 - brier / reference_brier)
    return {
        "n_rows": int(y.size),
        "n_independent_clusters": int(np.unique(cluster_ids).size),
        "brier": brier,
        "ece": float(ece),
        "calibration_gap": calibration_gap,
        "log_loss": log_loss,
        "reference_probability_from_training": reference,
        "reference_brier": reference_brier,
        "brier_skill_vs_training_climatology": skill,
        "predictive_checkpoint_metric": float(
            brier + 0.5 * ece + 0.5 * abs(calibration_gap)
        ),
    }


def _cluster_mean_interval(
    contributions: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    confidence_level: float,
) -> dict[str, Any]:
    from scipy.stats import t as student_t

    values = np.asarray(contributions, dtype=np.float64).reshape(-1)
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    unique = np.unique(clusters)
    cluster_means = np.asarray(
        [float(np.mean(values[clusters == cluster])) for cluster in unique],
        dtype=np.float64,
    )
    estimate = float(np.mean(cluster_means))
    if unique.size <= 1:
        return {
            "estimate": estimate,
            "cluster_standard_error": None,
            "ci_lower": None,
            "ci_upper": None,
            "confidence_level": float(confidence_level),
            "n_independent_clusters": int(unique.size),
        }
    standard_error = float(np.std(cluster_means, ddof=1) / math.sqrt(unique.size))
    alpha = 1.0 - float(confidence_level)
    critical = float(student_t.ppf(1.0 - alpha / 2.0, df=unique.size - 1))
    return {
        "estimate": estimate,
        "cluster_standard_error": standard_error,
        "ci_lower": float(estimate - critical * standard_error),
        "ci_upper": float(estimate + critical * standard_error),
        "confidence_level": float(confidence_level),
        "n_independent_clusters": int(unique.size),
    }


def _fit_probability_network(
    design: np.ndarray,
    targets: np.ndarray,
    cluster_ids: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    *,
    cfg: Mapping[str, Any],
    device: str,
    seed: int,
    objective: str,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    X = np.asarray(design, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32).reshape(-1)
    train = np.asarray(train_mask, dtype=bool).reshape(-1)
    validation = np.asarray(validation_mask, dtype=bool).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or train.size != y.size:
        raise ValueError("network design/target/split arrays are misaligned")
    if not np.any(train) or not np.any(validation):
        raise ValueError("network fitting requires nonempty train and validation rows")
    mean = np.mean(X[train], axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(X[train], axis=0, dtype=np.float64).astype(np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale).astype(np.float32)
    standardized = ((X - mean) / scale).astype(np.float32)
    hidden = max(1, int(cfg.get("hidden_dim", 64)))
    layers = max(0, int(cfg.get("n_layers", 2)))

    class ProbabilityNetwork(nn.Module):
        def __init__(self, input_dim: int):
            super().__init__()
            blocks: list[nn.Module] = []
            width = input_dim
            for _ in range(layers):
                blocks.extend([nn.Linear(width, hidden), nn.SiLU()])
                width = hidden
            blocks.append(nn.Linear(width, 1))
            self.network = nn.Sequential(*blocks)

        def forward(self, values):
            return torch.sigmoid(self.network(values).squeeze(-1))

    torch.manual_seed(int(seed))
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    model = ProbabilityNetwork(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = max(1, int(cfg.get("epochs", 100)))
    minimum_epochs = min(epochs, max(1, int(cfg.get("min_epochs", 20))))
    patience = max(1, int(cfg.get("patience", 20)))
    batch_size = max(1, int(cfg.get("batch_size", 512)))
    bins = max(2, int(cfg.get("calibration_bins", 10)))
    train_indices = np.where(train)[0]
    validation_indices = np.where(validation)[0]
    validation_index_tensor = torch.as_tensor(
        validation_indices, dtype=torch.long, device=device
    )
    train_cluster_weights = _cluster_balanced_weights(cluster_ids[train])
    train_weight_lookup = np.zeros(y.size, dtype=np.float32)
    train_weight_lookup[train_indices] = (
        train_cluster_weights * float(train_indices.size)
    ).astype(np.float32)
    validation_weights = _cluster_balanced_weights(cluster_ids[validation])
    reference_probability = float(
        np.sum(train_cluster_weights * y[train].astype(np.float64))
    )
    X_tensor = torch.as_tensor(standardized, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
    weight_tensor = torch.as_tensor(
        train_weight_lookup, dtype=torch.float32, device=device
    )
    rng = np.random.default_rng(int(seed) + 991)
    best_metric = float("inf")
    best_epoch = -1
    best_state: dict[str, Any] | None = None
    stale = 0
    history_tail: list[dict[str, Any]] = []
    for epoch in range(epochs):
        model.train()
        shuffled = train_indices.copy()
        rng.shuffle(shuffled)
        total_loss = 0.0
        total_weight = 0.0
        for start in range(0, shuffled.size, batch_size):
            batch = shuffled[start : start + batch_size]
            index_tensor = torch.as_tensor(batch, dtype=torch.long, device=device)
            prediction = model(X_tensor[index_tensor])
            if objective == "binary":
                raw_loss = F.binary_cross_entropy(
                    prediction, y_tensor[index_tensor], reduction="none"
                )
            elif objective == "probability_regression":
                raw_loss = (prediction - y_tensor[index_tensor]) ** 2
            else:
                raise ValueError(f"unsupported probability-network objective: {objective}")
            weights = weight_tensor[index_tensor]
            loss = torch.sum(weights * raw_loss) / torch.clamp(
                torch.sum(weights), min=1e-12
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_weight = float(torch.sum(weights).detach().cpu())
            total_loss += float(loss.detach().cpu()) * batch_weight
            total_weight += batch_weight
        model.eval()
        with torch.no_grad():
            validation_prediction = (
                model(X_tensor[validation_index_tensor]).detach().cpu().numpy()
            )
        if objective == "binary":
            metrics = _weighted_binary_metrics(
                y[validation],
                validation_prediction,
                cluster_ids[validation],
                reference_probability=reference_probability,
                calibration_bins=bins,
            )
            selection_metric = float(metrics["predictive_checkpoint_metric"])
        else:
            residual = y[validation] - validation_prediction
            selection_metric = float(np.sum(validation_weights * residual**2))
            metrics = {"brier_to_target": selection_metric}
        history_tail.append(
            {
                "epoch": int(epoch),
                "train_loss": float(total_loss / max(total_weight, 1e-12)),
                "validation_selection_metric": selection_metric,
            }
        )
        if epoch + 1 >= minimum_epochs:
            if selection_metric < best_metric - 1e-12:
                best_metric = selection_metric
                best_epoch = int(epoch)
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    if best_state is None:
        best_epoch = int(len(history_tail) - 1)
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
    model.load_state_dict(best_state)

    def predict(values: np.ndarray) -> np.ndarray:
        standardized_values = (
            (np.asarray(values, dtype=np.float32) - mean) / scale
        ).astype(np.float32)
        model.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                standardized_values, dtype=torch.float32, device=device
            )
            return model(tensor).detach().cpu().numpy().astype(np.float64)

    return {
        "model": model,
        "state_dict": best_state,
        "feature_mean": mean,
        "feature_scale": scale,
        "predict": predict,
        "best_epoch": int(best_epoch),
        "epochs_ran": int(len(history_tail)),
        "best_selection_metric": float(best_metric),
        "history_tail": history_tail[-10:],
        "input_dim": int(X.shape[1]),
        "reference_probability": reference_probability,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_history_fallback_validation_gate(
    training_report: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the preregistered calibration-only gate to one fitted window design."""

    validation = dict(training_report.get("validation", {}))
    history = validation.get("history_value")
    strict = validation.get("strict_state_value")
    improvement = validation.get("history_minus_projected_brier_improvement")
    propagator = validation.get("finite_lag_propagator")
    reasons: list[str] = []
    minimum_strict_skill = float(policy["minimum_strict_state_brier_skill"])
    minimum_improvement_lower = float(
        policy["minimum_history_vs_projected_ci_lower"]
    )
    maximum_history_excess = float(
        policy["maximum_history_brier_excess_over_strict_state"]
    )
    minimum_propagator_skill = float(
        policy["minimum_finite_lag_skill_vs_constant"]
    )
    strict_skill = None if strict is None else strict.get(
        "brier_skill_vs_training_climatology"
    )
    if strict_skill is None or float(strict_skill) < minimum_strict_skill:
        reasons.append("strict_state_brier_skill_below_minimum")
    improvement_lower = None if improvement is None else improvement.get("ci_lower")
    if improvement_lower is None or float(improvement_lower) <= minimum_improvement_lower:
        reasons.append("history_vs_projected_ci_lower_not_above_minimum")
    history_brier = None if history is None else history.get("brier")
    strict_brier = None if strict is None else strict.get("brier")
    history_excess = (
        None
        if history_brier is None or strict_brier is None
        else float(history_brier) - float(strict_brier)
    )
    if history_excess is None or history_excess > maximum_history_excess:
        reasons.append("history_brier_exceeds_strict_state_margin")
    propagator_skill = None if propagator is None else propagator.get("skill_vs_constant")
    if propagator_skill is None or float(propagator_skill) <= minimum_propagator_skill:
        reasons.append("finite_lag_skill_not_above_minimum")
    passed = not reasons
    return {
        "schema_version": "main_history_fallback_validation_gate_v1",
        "status": (
            "passed_calibration_validation_gate"
            if passed
            else "blocked_calibration_validation_gate"
        ),
        "allowed_for_case_calibration": bool(passed),
        "allowed_for_confirmation_claim": False,
        "evidence_partition": "calibration_only",
        "confirmation_outcomes_used": False,
        "observed": {
            "strict_state_brier_skill": (
                None if strict_skill is None else float(strict_skill)
            ),
            "history_vs_projected_ci_lower": (
                None if improvement_lower is None else float(improvement_lower)
            ),
            "history_brier_excess_over_strict_state": history_excess,
            "finite_lag_skill_vs_constant": (
                None if propagator_skill is None else float(propagator_skill)
            ),
        },
        "thresholds": {
            "minimum_strict_state_brier_skill": minimum_strict_skill,
            "minimum_history_vs_projected_ci_lower": minimum_improvement_lower,
            "maximum_history_brier_excess_over_strict_state": maximum_history_excess,
            "minimum_finite_lag_skill_vs_constant": minimum_propagator_skill,
        },
        "failure_reasons": reasons,
        "failure_action": str(policy["failure_action"]),
    }


def train_history_aware_finite_lag(
    dataset: Mapping[str, Any],
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit endpoint value baselines and a distinct finite-lag propagator.

    The value model uses a path-balanced Bernoulli proper score.  After that
    model is frozen, the propagator predicts its future-history probability
    from a source history and the observed lag.  No loss equates the source
    value with this propagated future score.
    """

    import torch

    config = dict(cfg or {})
    started = time.perf_counter()
    expected_hash = str(dataset.get("dataset_sha256", ""))
    observed_hash = hash_short_trajectory_dataset(dataset)
    if not expected_hash or expected_hash != observed_hash:
        raise ValueError(
            "short-trajectory dataset_sha256 is absent or does not match content"
        )
    if str(dataset.get("schema", "")) != SHORT_TRAJECTORY_SCHEMA:
        raise ValueError("unsupported short-trajectory dataset schema")
    outcomes = np.asarray(dataset["outcomes"], dtype=np.float64).reshape(-1)
    if outcomes.size == 0 or np.any((outcomes < 0.0) | (outcomes > 1.0)):
        raise ValueError("short-trajectory outcomes must be nonempty probabilities")
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)
    splits = np.asarray(dataset["split_labels"], dtype=np.str_).reshape(-1)
    if clusters.size != outcomes.size or splits.size != outcomes.size:
        raise ValueError("short-trajectory outcome/cluster/split arrays are misaligned")
    train_clusters = sorted(np.unique(clusters[splits == "train"]).tolist())
    validation_clusters = sorted(
        np.unique(clusters[splits == "validation"]).tolist()
    )
    if not train_clusters or not validation_clusters:
        raise ValueError("history training requires nonempty path-grouped splits")
    overlap = set(train_clusters).intersection(validation_clusters)
    if overlap:
        raise ValueError("path clusters appear in both train and validation splits")
    for cluster in np.unique(clusters):
        if np.unique(splits[clusters == cluster]).size != 1:
            raise ValueError("all windows from one path cluster must share one split")
    requested_device = str(config.get("device", "auto")).strip().lower()
    if requested_device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif requested_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        device = requested_device
    elif requested_device == "cpu":
        device = "cpu"
    else:
        raise ValueError("device must be 'auto', 'cpu', or a CUDA device")
    if device.startswith("cuda"):
        # PyTorch 2.10 on the remote Blackwell workstation requires a CUDA
        # context before allocator peak counters can be reset.
        torch.empty(1, dtype=torch.float32, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    unique = _unique_value_rows(dataset)
    unique_train = unique["split_labels"] == "train"
    unique_validation = unique["split_labels"] == "validation"
    if np.unique(unique["outcomes"][unique_train]).size < 2:
        raise ValueError("training path clusters do not contain both endpoint outcomes")
    seed = int(config.get("seed", 20260710))
    history_fit = _fit_probability_network(
        unique["history"],
        unique["outcomes"],
        unique["cluster_ids"],
        unique_train,
        unique_validation,
        cfg=config,
        device=device,
        seed=seed,
        objective="binary",
    )
    projected_fit = _fit_probability_network(
        unique["projected"],
        unique["outcomes"],
        unique["cluster_ids"],
        unique_train,
        unique_validation,
        cfg=config,
        device=device,
        seed=seed + 1,
        objective="binary",
    )
    strict_fit = None
    if unique["strict"] is not None:
        strict_fit = _fit_probability_network(
            unique["strict"],
            unique["outcomes"],
            unique["cluster_ids"],
            unique_train,
            unique_validation,
            cfg=config,
            device=device,
            seed=seed + 2,
            objective="binary",
        )

    source_history = _history_design(dataset, "source")
    future_history = _history_design(dataset, "future")
    source_projected = _projected_design(dataset, "source")
    source_strict = _strict_state_design(dataset, "source")
    source_history_prediction = history_fit["predict"](source_history)
    future_history_target = history_fit["predict"](future_history)
    source_projected_prediction = projected_fit["predict"](source_projected)
    source_strict_prediction = (
        None
        if strict_fit is None or source_strict is None
        else strict_fit["predict"](source_strict)
    )
    pair_train = splits == "train"
    pair_validation = splits == "validation"
    propagator_design = np.column_stack(
        [source_history, np.asarray(dataset["lag_durations"], dtype=np.float64)]
    )
    propagator_fit = _fit_probability_network(
        propagator_design,
        future_history_target,
        clusters,
        pair_train,
        pair_validation,
        cfg=config,
        device=device,
        seed=seed + 3,
        objective="probability_regression",
    )
    propagated_future_prediction = propagator_fit["predict"](propagator_design)
    train_pair_weights = _cluster_balanced_weights(clusters[pair_train])
    frozen_target_mean = float(
        np.sum(train_pair_weights * future_history_target[pair_train])
    )
    validation_pair_weights = _cluster_balanced_weights(clusters[pair_validation])
    propagator_mse = float(
        np.sum(
            validation_pair_weights
            * (
                future_history_target[pair_validation]
                - propagated_future_prediction[pair_validation]
            )
            ** 2
        )
    )
    constant_mse = float(
        np.sum(
            validation_pair_weights
            * (future_history_target[pair_validation] - frozen_target_mean) ** 2
        )
    )
    propagator_skill = (
        None if constant_mse <= 1e-15 else float(1.0 - propagator_mse / constant_mse)
    )
    validation_outcomes = outcomes[pair_validation]
    history_validation = source_history_prediction[pair_validation]
    projected_validation = source_projected_prediction[pair_validation]
    history_metrics = _weighted_binary_metrics(
        validation_outcomes,
        history_validation,
        clusters[pair_validation],
        reference_probability=history_fit["reference_probability"],
        calibration_bins=int(config.get("calibration_bins", 10)),
    )
    projected_metrics = _weighted_binary_metrics(
        validation_outcomes,
        projected_validation,
        clusters[pair_validation],
        reference_probability=projected_fit["reference_probability"],
        calibration_bins=int(config.get("calibration_bins", 10)),
    )
    strict_metrics = None
    if source_strict_prediction is not None and strict_fit is not None:
        strict_metrics = _weighted_binary_metrics(
            validation_outcomes,
            source_strict_prediction[pair_validation],
            clusters[pair_validation],
            reference_probability=strict_fit["reference_probability"],
            calibration_bins=int(config.get("calibration_bins", 10)),
        )
    confidence = float(config.get("confidence_level", 0.95))
    if not math.isfinite(confidence) or confidence <= 0.0 or confidence >= 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    history_improvement = _cluster_mean_interval(
        (validation_outcomes - projected_validation) ** 2
        - (validation_outcomes - history_validation) ** 2,
        clusters[pair_validation],
        confidence_level=confidence,
    )
    strict_improvement = None
    if source_strict_prediction is not None:
        strict_improvement = _cluster_mean_interval(
            (validation_outcomes - projected_validation) ** 2
            - (
                validation_outcomes
                - source_strict_prediction[pair_validation]
            )
            ** 2,
            clusters[pair_validation],
            confidence_level=confidence,
        )

    fit_summaries = {}
    for name, fit in (
        ("history_value", history_fit),
        ("projected_value", projected_fit),
        ("strict_state_value", strict_fit),
        ("finite_lag_propagator", propagator_fit),
    ):
        if fit is None:
            continue
        fit_summaries[name] = {
            "best_epoch": int(fit["best_epoch"]),
            "epochs_ran": int(fit["epochs_ran"]),
            "best_selection_metric": float(fit["best_selection_metric"]),
            "input_dim": int(fit["input_dim"]),
            "history_tail": list(fit["history_tail"]),
        }
    peak_cuda_memory_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.startswith("cuda")
        else 0.0
    )
    report: dict[str, Any] = {
        "schema": "t0_history_finite_lag_training_v1",
        "status": "fit_complete_calibration_only",
        "data_contract": {
            "dataset_sha256": observed_hash,
            "source_commit": str(dataset.get("source_commit", "")),
            "source_data_identity": str(dataset.get("source_data_identity", "")),
            "history_steps": int(dataset["history_steps"]),
            "lag_steps": int(dataset["lag_steps"]),
            "n_windows": int(outcomes.size),
            "n_unique_history_rows": int(unique["outcomes"].size),
            "train_clusters": train_clusters,
            "validation_clusters": validation_clusters,
            "split_unit": "independent_path_cluster",
            "interface_policy": str(dataset["interface_policy"]),
        },
        "objective_contract": {
            "endpoint_value_objective": "path_balanced_bernoulli_log_score",
            "finite_lag_objective": (
                "path_balanced_brier_to_frozen_future_history_value"
            ),
            "future_value_target_frozen_before_propagator_fit": True,
            "source_future_value_equality_enforced": False,
            "projected_generator_optimization_weight": 0.0,
            "projected_generator_residual_role": "diagnostic_only",
            "chapman_kolmogorov_claim_allowed": False,
            "exact_projected_generator_claim_allowed": False,
            "exact_projected_kbe_claim_allowed": False,
            "proposal_only_until_independent_paired_simulation": True,
        },
        "model_config": {
            "seed": seed,
            "device": device,
            "epochs": int(config.get("epochs", 100)),
            "min_epochs": int(config.get("min_epochs", 20)),
            "patience": int(config.get("patience", 20)),
            "hidden_dim": int(config.get("hidden_dim", 64)),
            "n_layers": int(config.get("n_layers", 2)),
            "batch_size": int(config.get("batch_size", 512)),
            "learning_rate": float(config.get("learning_rate", 1e-3)),
            "weight_decay": float(config.get("weight_decay", 1e-4)),
        },
        "fit_summaries": fit_summaries,
        "validation": {
            "history_value": history_metrics,
            "projected_value": projected_metrics,
            "strict_state_value": strict_metrics,
            "history_minus_projected_brier_improvement": history_improvement,
            "strict_state_minus_projected_brier_improvement": strict_improvement,
            "finite_lag_propagator": {
                "brier_to_frozen_future_value": propagator_mse,
                "constant_target_brier": constant_mse,
                "skill_vs_constant": propagator_skill,
                "frozen_future_value_training_mean": frozen_target_mean,
                "source_value_vs_propagator_mse_diagnostic": float(
                    np.sum(
                        validation_pair_weights
                        * (
                            source_history_prediction[pair_validation]
                            - propagated_future_prediction[pair_validation]
                        )
                        ** 2
                    )
                ),
                "source_value_equality_not_enforced": True,
            },
        },
        "runtime": {
            "device": device,
            "cuda_device_name": (
                str(torch.cuda.get_device_name(device))
                if device.startswith("cuda")
                else None
            ),
            "peak_cuda_memory_gb": peak_cuda_memory_gb,
            "elapsed_sec": float(time.perf_counter() - started),
        },
    }

    artifact_dir = Path(
        str(config.get("artifact_dir", "artifacts/runs/main/short_trajectory_model"))
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "history_finite_lag_models.pt"
    temporary_checkpoint = artifact_dir / ".history_finite_lag_models.pt.tmp"
    checkpoint_payload: dict[str, Any] = {}
    for prefix, fit in (
        ("history_value", history_fit),
        ("projected_value", projected_fit),
        ("strict_state_value", strict_fit),
        ("finite_lag_propagator", propagator_fit),
    ):
        if fit is None:
            continue
        checkpoint_payload[f"{prefix}.feature_mean"] = torch.as_tensor(
            fit["feature_mean"], dtype=torch.float32
        )
        checkpoint_payload[f"{prefix}.feature_scale"] = torch.as_tensor(
            fit["feature_scale"], dtype=torch.float32
        )
        for name, value in fit["state_dict"].items():
            checkpoint_payload[f"{prefix}.model.{name}"] = value.detach().cpu()
    checkpoint_payload["history_steps"] = torch.tensor(
        int(dataset["history_steps"]), dtype=torch.int64
    )
    checkpoint_payload["lag_steps"] = torch.tensor(
        int(dataset["lag_steps"]), dtype=torch.int64
    )
    torch.save(checkpoint_payload, temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint_path)
    report_path = artifact_dir / "history_finite_lag_training_report.json"
    temporary_report = artifact_dir / ".history_finite_lag_training_report.json.tmp"
    report["artifacts"] = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _file_sha256(checkpoint_path),
        "report_path": str(report_path),
    }
    temporary_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_report.replace(report_path)
    return report
