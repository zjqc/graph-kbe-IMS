"""Torch-free full-state Graph-KBE rows plus the lazily loaded KBE loss.

The materialization and identity boundary in this module deliberately imports
no torch symbols.  Training-only imports live inside
``full_state_graph_kbe_losses`` so raw path-tape validation can run in CPU
simulation workers without initializing a second numerical runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import inspect
import json
import math
import re
from types import MappingProxyType
from typing import Any

import numpy as np

from .doob_tape import (
    DOOB_GRAPH_KBE_STATE_SCHEMA,
    DOOB_GRAPH_KBE_TAPE_SCHEMA,
)
from .path_tape import iter_path_tape_records
from .full_state_graph_contract import (
    GRAPH_NUMERIC_FEATURES,
    NODE_CATEGORICAL_FEATURES,
    NODE_NUMERIC_FEATURES,
    NODE_TYPES,
    FullStateGraph,
    _validated_graph_encoding_inputs,
    canonical_sha256,
    encode_full_state_graph,
    normalize_graph_kbe_state,
    validate_full_state_graph,
)


FULL_STATE_KBE_DATASET_SCHEMA = "v15_full_state_graph_kbe_rows_v1"
FULL_STATE_KBE_IDENTITY_SCHEMA = "v15_full_state_graph_kbe_merkle_v2"
_TIME_TOLERANCE = 1e-12
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_PREVALIDATED_GRAPH_BATCH_TOKEN = object()
_LOSS_BATCH_INDEX_TOKEN = object()
_PREPARED_LOSS_GRAPH_ARRAYS_TOKEN = object()
_LOSS_BATCH_INDEX_KEY = "_loss_batch_runtime_index"
_LOSS_BATCH_NORMALIZED_ARRAY_FIELDS = (
    "path_ids",
    "event_offsets",
    "rates",
    "row_times",
    "terminal_times",
    "outcomes",
    "interface_path_ids",
    "interface_times",
    "interface_terminal_mask",
    "interface_targets",
)
_LOSS_BATCH_ARRAY_DTYPES = (
    np.int64,
    np.int64,
    np.float64,
    np.float64,
    np.float64,
    np.float64,
    np.int64,
    np.float64,
    np.uint8,
    np.float64,
)
_LOSS_BATCH_ARRAY_INDEX = {
    name: index
    for index, name in enumerate(_LOSS_BATCH_NORMALIZED_ARRAY_FIELDS)
}


@lru_cache(maxsize=None)
def _model_accepts_finite_time_validation_token(model_type: type) -> bool:
    forward = getattr(model_type, "forward", None)
    if forward is None:
        return False
    try:
        parameter = inspect.signature(forward).parameters.get(
            "_finite_time_validation_token"
        )
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }


def _finite_time_validation_kwargs(model: Any, token: object) -> dict[str, object]:
    if _model_accepts_finite_time_validation_token(type(model)):
        return {"_finite_time_validation_token": token}
    return {}
_STATE_ROW_FIELDS = (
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


@dataclass(frozen=True)
class GraphKbeLosses:
    total: Any
    brier: Any
    normalized_kbe_mse: Any
    raw_kbe_mse: Any
    interface_mse: Any
    boundary_mse: Any
    calibration_gap: Any
    raw_residual: Any


@dataclass(frozen=True)
class _ValidatedStateColumns:
    prefix: str
    record_count: int
    offsets: np.ndarray
    row_columns: tuple[np.ndarray, ...]
    n_done: np.ndarray
    deadline_snapshot: np.ndarray
    deadline_processed: np.ndarray
    absorbing_failure: np.ndarray


@dataclass(frozen=True)
class _LossBatchRuntimeIndex:
    guard: object
    dataset_id: int
    structure_binding: tuple[Any, ...]
    path_count: int
    row_indices_by_path: tuple[np.ndarray, ...]
    interface_indices_by_path: tuple[np.ndarray, ...]
    normalized_arrays: tuple[np.ndarray, ...]

    def array(self, name: str) -> np.ndarray:
        return self.normalized_arrays[_LOSS_BATCH_ARRAY_INDEX[name]]


@dataclass(frozen=True)
class _PreparedLossGraphArrays:
    """Validated loss data plus CPU-collated graph arrays for one exact batch."""

    guard: object
    batch_id: int
    batch_binding: tuple[Any, ...]
    validated_arrays: Mapping[str, Any]
    current: Any
    successor: Any | None
    interface_pre: Any | None
    interface_post: Any | None


_PREPARED_LOSS_BATCH_FIELDS = (
    "current_graphs",
    "successor_graphs",
    "row_times",
    "terminal_times",
    "path_ids",
    "outcomes",
    "event_offsets",
    "event_row",
    "rates",
    "interface_pre_graphs",
    "interface_post_graphs",
    "interface_times",
    "interface_path_ids",
    "interface_terminal_mask",
    "interface_targets",
)


def _prepared_loss_batch_binding(batch: Mapping[str, Any]) -> tuple[Any, ...]:
    """Bind field identity and layout without redoing scientific validation."""

    rows: list[tuple[Any, ...]] = []
    for name in _PREPARED_LOSS_BATCH_FIELDS:
        value = batch.get(name)
        if isinstance(value, np.ndarray):
            rows.append(
                (
                    name,
                    "ndarray",
                    id(value),
                    value.shape,
                    value.dtype.str,
                    value.strides,
                )
            )
        elif isinstance(value, (tuple, list)):
            rows.append((name, type(value).__name__, id(value), len(value)))
        else:
            rows.append((name, type(value).__name__, id(value)))
    return tuple(rows)


def _scalar_text(value: Any) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("expected one scalar text value")
    return str(array.reshape(-1)[0])


def _load_hashed_json(
    raw: Any,
    supplied_sha256: Any,
    *,
    label: str,
) -> dict[str, Any]:
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    supplied = str(supplied_sha256)
    embedded = str(value.get("sha256", ""))
    if not _HEX_64.fullmatch(supplied) or embedded != supplied:
        raise ValueError(f"{label} sha256 mismatch")
    payload = {key: child for key, child in value.items() if key != "sha256"}
    if canonical_sha256(payload) != supplied:
        raise ValueError(f"{label} sha256 mismatch")
    return value


def _require_array(
    tape: Mapping[str, Any],
    name: str,
    *,
    dtype: Any,
    size: int | None = None,
) -> np.ndarray:
    if name not in tape:
        raise ValueError(f"full-state Graph-KBE tape is missing {name}")
    array = np.asarray(tape[name], dtype=dtype).reshape(-1)
    if size is not None and array.size != int(size):
        raise ValueError(f"{name} is not aligned with the Graph-KBE tape")
    return array


def _require_matrix(
    tape: Mapping[str, Any],
    name: str,
    *,
    dtype: Any,
    rows: int,
) -> np.ndarray:
    if name not in tape:
        raise ValueError(f"full-state Graph-KBE tape is missing {name}")
    value = np.asarray(tape[name], dtype=dtype)
    if value.ndim != 2 or value.shape[0] != int(rows):
        raise ValueError(f"{name} is not aligned with the Graph-KBE tape")
    return value


def _validate_offsets(
    value: Any,
    *,
    expected_size: int,
    label: str,
) -> np.ndarray:
    offsets = np.asarray(value, dtype=np.int64).reshape(-1)
    if offsets.size != int(expected_size):
        raise ValueError(f"{label} offsets have the wrong length")
    if offsets.size == 0 or int(offsets[0]) != 0 or np.any(np.diff(offsets) < 0):
        raise ValueError(f"{label} offsets must start at zero and be nondecreasing")
    return offsets


def _validated_state_columns(
    tape: Mapping[str, Any],
    *,
    prefix: str,
    record_count: int,
) -> _ValidatedStateColumns:
    offsets = _validate_offsets(
        tape[f"{prefix}_offsets"],
        expected_size=record_count + 1,
        label=prefix,
    )
    total_rows = int(offsets[-1])
    columns: list[np.ndarray] = []
    for field in _STATE_ROW_FIELDS:
        dtype = np.float64 if field == "ready_time" else np.int64
        columns.append(
            _require_array(
                tape,
                f"{prefix}_{field}",
                dtype=dtype,
                size=total_rows,
            )
        )
    n_done = _require_matrix(
        tape,
        f"{prefix}_n_done",
        dtype=np.uint16,
        rows=record_count,
    )
    snapshot = _require_matrix(
        tape,
        f"{prefix}_deadline_snapshot",
        dtype=np.int32,
        rows=record_count,
    )
    processed = _require_matrix(
        tape,
        f"{prefix}_deadline_processed",
        dtype=np.uint8,
        rows=record_count,
    )
    if snapshot.shape != n_done.shape or processed.shape != n_done.shape:
        raise ValueError(f"{prefix} deadline history is misaligned")
    absorbing = _require_array(
        tape,
        f"{prefix}_absorbing_failure",
        dtype=np.uint8,
        size=record_count,
    )
    return _ValidatedStateColumns(
        prefix=prefix,
        record_count=int(record_count),
        offsets=offsets,
        row_columns=tuple(columns),
        n_done=n_done,
        deadline_snapshot=snapshot,
        deadline_processed=processed,
        absorbing_failure=absorbing,
    )


def _state_from_columns(
    columns: _ValidatedStateColumns,
    *,
    record_index: int,
    time_value: float,
    context: Mapping[str, Any],
    validation_token: Any,
) -> dict[str, Any]:
    index = int(record_index)
    if index < 0 or index >= columns.record_count:
        raise ValueError(f"{columns.prefix} record index is outside the carrier")
    low = int(columns.offsets[index])
    high = int(columns.offsets[index + 1])
    rows = (
        np.column_stack(
            [column[low:high] for column in columns.row_columns]
        ).astype(np.float64, copy=False)
        if high > low
        else np.zeros((0, len(_STATE_ROW_FIELDS)), dtype=np.float64)
    )
    state = {
        "schema_version": DOOB_GRAPH_KBE_STATE_SCHEMA,
        "t": float(time_value),
        "rows": rows,
        "n_done": columns.n_done[index].copy(),
        "deadline_snapshot": columns.deadline_snapshot[index].copy(),
        "deadline_processed": columns.deadline_processed[index].copy(),
        "absorbing_failure": bool(columns.absorbing_failure[index]),
    }
    return normalize_graph_kbe_state(
        state,
        context=context,
        _context_validation_token=validation_token,
    )


def _state_from_json(
    raw: Any,
    *,
    time_value: float,
    context: Mapping[str, Any],
    label: str,
    validation_token: Any,
) -> dict[str, Any]:
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {label} state JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} state must be a JSON object")
    state = normalize_graph_kbe_state(
        value,
        context=context,
        _context_validation_token=validation_token,
    )
    if not math.isclose(
        float(state["t"]), float(time_value), rel_tol=0.0, abs_tol=_TIME_TOLERANCE
    ):
        raise ValueError(f"{label} state time differs from its interface time")
    return state


def _metadata_rows(tape: Mapping[str, Any], count: int) -> list[dict[str, Any]]:
    raw_values = _require_array(
        tape,
        "doob_interface_mapping_metadata",
        dtype=np.str_,
        size=count,
    )
    result: list[dict[str, Any]] = []
    for raw in raw_values.tolist():
        try:
            value = json.loads(str(raw) or "{}")
        except json.JSONDecodeError as error:
            raise ValueError("invalid deterministic interface metadata JSON") from error
        if not isinstance(value, dict):
            raise ValueError("deterministic interface metadata must be a JSON object")
        result.append(value)
    return result


def materialize_full_state_kbe_dataset(
    path_tapes: Any,
    *,
    expected_rows_per_path: int,
    source_commit: str,
    source_data_identity: str,
) -> dict[str, Any]:
    """Validate v4/v3 path tapes and encode every retained hybrid state."""

    expected_rows = int(expected_rows_per_path)
    commit = str(source_commit).strip().lower()
    data_identity = str(source_data_identity).strip()
    if expected_rows <= 0:
        raise ValueError("expected_rows_per_path must be positive")
    if not _HEX_40.fullmatch(commit):
        raise ValueError("source_commit must be a lowercase 40-hex commit")
    if not data_identity:
        raise ValueError("source_data_identity must be nonempty")

    current_graphs: list[FullStateGraph] = []
    successor_graphs: list[FullStateGraph] = []
    row_times: list[float] = []
    terminal_times: list[float] = []
    path_ids: list[int] = []
    source_path_ids: list[int] = []
    source_rows: list[int] = []
    outcomes: list[float] = []
    event_offsets = [0]
    event_rows: list[int] = []
    rates: list[float] = []
    event_group_ids: list[int] = []
    event_kinds: list[int] = []
    event_entity_ids: list[int] = []
    interface_pre_graphs: list[FullStateGraph] = []
    interface_post_graphs: list[FullStateGraph] = []
    interface_times: list[float] = []
    interface_path_ids: list[int] = []
    interface_kinds: list[int] = []
    interface_entity_ids: list[int] = []
    interface_terminal_mask: list[int] = []
    interface_targets: list[float] = []
    interface_metadata_json: list[str] = []
    path_outcomes: list[float] = []
    source_path_id_by_path: list[int] = []
    calendar_sha256_by_path: list[str] = []
    common_context_sha256: str | None = None
    observed_paths = 0

    for emitted_path_id, tape in iter_path_tape_records(path_tapes):
        if not isinstance(tape, Mapping):
            raise ValueError("path-tape records must be mappings")
        path_id = int(observed_paths)
        if int(emitted_path_id) != path_id:
            raise ValueError("path-tape iterator produced a noncanonical path order")
        observed_paths += 1
        if str(tape.get("doob_schema", "")) != DOOB_GRAPH_KBE_TAPE_SCHEMA:
            raise ValueError("formal Graph-KBE materialization requires v4 tapes")
        if _scalar_text(tape.get("doob_state_encoding", "")) != DOOB_GRAPH_KBE_STATE_SCHEMA:
            raise ValueError("every retained row requires a full v3 current state")
        if _scalar_text(tape.get("doob_successor_state_encoding", "")) != DOOB_GRAPH_KBE_STATE_SCHEMA:
            raise ValueError("every enabled event requires a full v3 successor")

        context = _load_hashed_json(
            tape.get("doob_graph_context_json", ""),
            tape.get("doob_graph_context_sha256", ""),
            label="graph context",
        )
        calendar = _load_hashed_json(
            tape.get("doob_path_calendar_json", ""),
            tape.get("doob_path_calendar_sha256", ""),
            label="path calendar",
        )
        validation_token = _validated_graph_encoding_inputs(context, calendar)
        context_sha = str(context["sha256"])
        calendar_sha = str(calendar["sha256"])
        if common_context_sha256 is None:
            common_context_sha256 = context_sha
        elif common_context_sha256 != context_sha:
            raise ValueError("one Graph-KBE dataset cannot mix static contexts")
        calendar_sha256_by_path.append(calendar_sha)

        slice_count = int(tape.get("slice_count", -1))
        if slice_count < 0:
            raise ValueError("path tape is missing slice_count")
        slice_time_raw = np.asarray(tape.get("doob_slice_t", []))
        if slice_time_raw.dtype != np.float64:
            raise ValueError("v4 slice time must use float64")
        slice_times = slice_time_raw.reshape(-1)
        if slice_times.size != slice_count or not np.all(np.isfinite(slice_times)):
            raise ValueError("v4 slice times are absent, nonfinite, or misaligned")
        retained_mask = _require_array(
            tape, "doob_recorded_mask", dtype=np.uint8, size=slice_count
        )
        state_mask = _require_array(
            tape, "doob_state_recorded_mask", dtype=np.uint8, size=slice_count
        )
        if np.any((retained_mask != 0) & (retained_mask != 1)):
            raise ValueError("retained-row mask must contain zero or one")
        if not np.array_equal(retained_mask, state_mask):
            raise ValueError("current-state mask must equal the retained-row mask")

        enabled_offsets = _validate_offsets(
            tape.get("doob_enabled_offsets", []),
            expected_size=slice_count + 1,
            label="enabled-event",
        )
        event_count = int(enabled_offsets[-1])
        successor_state_columns = _validated_state_columns(
            tape,
            prefix="doob_successor_state",
            record_count=event_count,
        )
        successor_offsets = successor_state_columns.offsets
        successor_mask = _require_array(
            tape,
            "doob_successor_state_recorded_mask",
            dtype=np.uint8,
            size=event_count,
        )
        if not np.all(successor_mask == 1):
            raise ValueError("every enabled event requires one recorded successor")
        event_rate = _require_array(
            tape, "doob_enabled_rate", dtype=np.float64, size=event_count
        )
        if not np.all(np.isfinite(event_rate)) or np.any(event_rate <= 0.0):
            raise ValueError("enabled-event rates must be finite and positive")
        group_id = _require_array(
            tape, "doob_enabled_group_id", dtype=np.int16, size=event_count
        )
        event_kind = _require_array(
            tape, "doob_enabled_event_kind", dtype=np.int16, size=event_count
        )
        entity_id = _require_array(
            tape, "doob_enabled_entity_id", dtype=np.int32, size=event_count
        )
        current_state_columns = _validated_state_columns(
            tape,
            prefix="doob_state",
            record_count=slice_count,
        )
        current_offsets = current_state_columns.offsets

        interface_kind = _require_array(
            tape,
            "doob_interface_kind",
            dtype=np.int8,
        )
        interface_count = int(interface_kind.size)
        if interface_count == 0:
            raise ValueError("full-state Graph-KBE paths require explicit interfaces")
        interface_time_raw = np.asarray(tape.get("doob_interface_t", []))
        if interface_time_raw.dtype != np.float64:
            raise ValueError("deterministic interface time must use float64")
        local_interface_times = interface_time_raw.reshape(-1)
        if local_interface_times.size != interface_count or not np.all(
            np.isfinite(local_interface_times)
        ):
            raise ValueError("deterministic interface times are absent or misaligned")
        if np.any(np.diff(local_interface_times) < -_TIME_TOLERANCE):
            raise ValueError("deterministic interfaces must be time ordered")
        interface_entity = _require_array(
            tape,
            "doob_interface_entity_id",
            dtype=np.int32,
            size=interface_count,
        )
        pre_json = _require_array(
            tape,
            "doob_interface_pre_state",
            dtype=np.str_,
            size=interface_count,
        )
        post_json = _require_array(
            tape,
            "doob_interface_post_state",
            dtype=np.str_,
            size=interface_count,
        )
        metadata = _metadata_rows(tape, interface_count)
        terminal_indices = [
            index
            for index, value in enumerate(metadata)
            if bool(value.get("terminal_interface", False))
        ]
        if terminal_indices != [interface_count - 1]:
            raise ValueError(
                "full-state Graph-KBE paths require exactly one final terminal interface"
            )
        terminal_index = terminal_indices[0]
        if int(interface_kind[terminal_index]) != 2:
            raise ValueError("the terminal interface must be a deadline")
        if "terminal_success" not in metadata[terminal_index]:
            raise ValueError("terminal interface must record terminal_success")
        outcome = float(tape.get("success", np.nan))
        if not math.isfinite(outcome) or outcome not in (0.0, 1.0):
            raise ValueError("path success must be binary")
        if bool(metadata[terminal_index]["terminal_success"]) != bool(outcome):
            raise ValueError("terminal_success disagrees with the path outcome")
        terminal_time = float(local_interface_times[terminal_index])
        if not math.isclose(
            terminal_time,
            float(context["terminal_time"]),
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError("terminal interface differs from the context horizon")
        if np.any(
            slice_times[retained_mask == 1]
            >= terminal_time - _TIME_TOLERANCE
        ):
            raise ValueError(
                "a retained stochastic row occurs at or after the terminal interface"
            )

        retained_indices = np.flatnonzero(retained_mask == 1)
        if retained_indices.size != expected_rows:
            raise ValueError(
                "full-state Graph-KBE retained-row count differs from "
                f"expected_rows_per_path={expected_rows}"
            )
        for slice_index in range(slice_count):
            enabled_low = int(enabled_offsets[slice_index])
            enabled_high = int(enabled_offsets[slice_index + 1])
            if retained_mask[slice_index] == 0:
                if enabled_high != enabled_low:
                    raise ValueError("a sparse carrier row cannot retain enabled events")
                if int(current_offsets[slice_index + 1]) != int(
                    current_offsets[slice_index]
                ):
                    raise ValueError("a sparse carrier row cannot retain partial state")
                continue

            row_index = len(current_graphs)
            time_value = float(slice_times[slice_index])
            current_state = _state_from_columns(
                current_state_columns,
                record_index=slice_index,
                time_value=time_value,
                context=context,
                validation_token=validation_token,
            )
            current_graph = encode_full_state_graph(
                current_state,
                context=context,
                calendar=calendar,
                _validation_token=validation_token,
                _state_already_normalized=True,
            )
            current_graphs.append(current_graph)
            row_times.append(time_value)
            terminal_times.append(terminal_time)
            path_ids.append(path_id)
            source_path_ids.append(int(tape.get("split_group_id", emitted_path_id)))
            source_rows.append(slice_index)
            outcomes.append(outcome)

            for local_event_index in range(enabled_low, enabled_high):
                if int(successor_offsets[local_event_index + 1]) < int(
                    successor_offsets[local_event_index]
                ):
                    raise ValueError("successor-state offsets move backwards")
                successor_state = _state_from_columns(
                    successor_state_columns,
                    record_index=local_event_index,
                    time_value=time_value,
                    context=context,
                    validation_token=validation_token,
                )
                successor_graph = encode_full_state_graph(
                    successor_state,
                    context=context,
                    calendar=calendar,
                    _validation_token=validation_token,
                    _state_already_normalized=True,
                )
                if not math.isclose(
                    successor_graph.state_t,
                    current_graph.state_t,
                    rel_tol=0.0,
                    abs_tol=_TIME_TOLERANCE,
                ):
                    raise ValueError("current and successor graph times differ")
                successor_graphs.append(successor_graph)
                event_rows.append(row_index)
                rates.append(float(event_rate[local_event_index]))
                event_group_ids.append(int(group_id[local_event_index]))
                event_kinds.append(int(event_kind[local_event_index]))
                event_entity_ids.append(int(entity_id[local_event_index]))
            event_offsets.append(len(successor_graphs))

        for interface_index in range(interface_count):
            time_value = float(local_interface_times[interface_index])
            pre_state = _state_from_json(
                pre_json[interface_index],
                time_value=time_value,
                context=context,
                label="pre-interface",
                validation_token=validation_token,
            )
            post_state = _state_from_json(
                post_json[interface_index],
                time_value=time_value,
                context=context,
                label="post-interface",
                validation_token=validation_token,
            )
            pre_graph = encode_full_state_graph(
                pre_state,
                context=context,
                calendar=calendar,
                _validation_token=validation_token,
                _state_already_normalized=True,
            )
            post_graph = encode_full_state_graph(
                post_state,
                context=context,
                calendar=calendar,
                _validation_token=validation_token,
                _state_already_normalized=True,
            )
            is_terminal = interface_index == terminal_index
            target = outcome if is_terminal else 0.0
            if is_terminal:
                if not post_graph.terminal_processed:
                    raise ValueError("terminal post-state has incomplete deadline history")
                if float(post_graph.terminal_target) != outcome:
                    raise ValueError("terminal post-state target disagrees with path outcome")
            interface_pre_graphs.append(pre_graph)
            interface_post_graphs.append(post_graph)
            interface_times.append(time_value)
            interface_path_ids.append(path_id)
            interface_kinds.append(int(interface_kind[interface_index]))
            interface_entity_ids.append(int(interface_entity[interface_index]))
            interface_terminal_mask.append(int(is_terminal))
            interface_targets.append(target)
            interface_metadata_json.append(
                json.dumps(
                    metadata[interface_index],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )

        path_outcomes.append(outcome)
        source_path_id_by_path.append(int(tape.get("split_group_id", emitted_path_id)))

    if observed_paths == 0:
        raise ValueError("full-state Graph-KBE materialization requires at least one path")
    dataset: dict[str, Any] = {
        "schema": FULL_STATE_KBE_DATASET_SCHEMA,
        "identity_schema": FULL_STATE_KBE_IDENTITY_SCHEMA,
        "source_commit": commit,
        "source_data_identity": data_identity,
        "expected_rows_per_path": expected_rows,
        "graph_context_sha256": str(common_context_sha256),
        "path_calendar_sha256": np.asarray(calendar_sha256_by_path, dtype=np.str_),
        "path_count": observed_paths,
        "row_count": len(current_graphs),
        "event_count": len(successor_graphs),
        "interface_count": len(interface_pre_graphs),
        "current_graphs": tuple(current_graphs),
        "successor_graphs": tuple(successor_graphs),
        "row_times": np.asarray(row_times, dtype=np.float64),
        "terminal_times": np.asarray(terminal_times, dtype=np.float64),
        "path_ids": np.asarray(path_ids, dtype=np.int64),
        "source_path_ids": np.asarray(source_path_ids, dtype=np.int64),
        "source_rows": np.asarray(source_rows, dtype=np.int64),
        "outcomes": np.asarray(outcomes, dtype=np.float64),
        "event_offsets": np.asarray(event_offsets, dtype=np.int64),
        "event_row": np.asarray(event_rows, dtype=np.int64),
        "rates": np.asarray(rates, dtype=np.float64),
        "event_group_id": np.asarray(event_group_ids, dtype=np.int16),
        "event_kind": np.asarray(event_kinds, dtype=np.int16),
        "event_entity_id": np.asarray(event_entity_ids, dtype=np.int32),
        "interface_pre_graphs": tuple(interface_pre_graphs),
        "interface_post_graphs": tuple(interface_post_graphs),
        "interface_times": np.asarray(interface_times, dtype=np.float64),
        "interface_path_ids": np.asarray(interface_path_ids, dtype=np.int64),
        "interface_kind": np.asarray(interface_kinds, dtype=np.int8),
        "interface_entity_id": np.asarray(interface_entity_ids, dtype=np.int32),
        "interface_terminal_mask": np.asarray(
            interface_terminal_mask, dtype=np.uint8
        ),
        "interface_targets": np.asarray(interface_targets, dtype=np.float64),
        "interface_metadata_json": np.asarray(
            interface_metadata_json, dtype=np.str_
        ),
        "path_outcomes": np.asarray(path_outcomes, dtype=np.float64),
        "source_path_id_by_path": np.asarray(
            source_path_id_by_path, dtype=np.int64
        ),
    }
    _validate_dataset_structure(dataset)
    dataset["dataset_sha256"] = canonical_sha256(
        _dataset_hash_payload(dataset, graphs_already_validated=True)
    )
    return dataset


def _typed_array_payload(value: Any) -> dict[str, Any]:
    array = np.asarray(value)
    if array.dtype.kind == "O":
        raise ValueError("dataset identity cannot hash object arrays")
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "values": array.tolist(),
    }


def _graph_payload(graph: FullStateGraph) -> dict[str, Any]:
    validate_full_state_graph(graph)
    return {
        "node_key": list(graph.node_key),
        "node_type": _typed_array_payload(graph.node_type),
        "node_numeric": _typed_array_payload(graph.node_numeric),
        "node_categorical": _typed_array_payload(graph.node_categorical),
        "edge_type": _typed_array_payload(graph.edge_type),
        "edge_index": _typed_array_payload(graph.edge_index),
        "edge_numeric": _typed_array_payload(graph.edge_numeric),
        "graph_numeric": _typed_array_payload(graph.graph_numeric),
        "state_t": float(graph.state_t),
        "terminal_t": float(graph.terminal_t),
        "absorbing_failure": bool(graph.absorbing_failure),
        "terminal_processed": bool(graph.terminal_processed),
        "terminal_target": float(graph.terminal_target),
        "context_sha256": str(graph.context_sha256),
        "calendar_sha256": str(graph.calendar_sha256),
        "canonical_sha256": str(graph.canonical_sha256),
    }


_HASHED_ARRAY_FIELDS = (
    "path_calendar_sha256",
    "row_times",
    "terminal_times",
    "path_ids",
    "source_path_ids",
    "source_rows",
    "outcomes",
    "event_offsets",
    "event_row",
    "rates",
    "event_group_id",
    "event_kind",
    "event_entity_id",
    "interface_times",
    "interface_path_ids",
    "interface_kind",
    "interface_entity_id",
    "interface_terminal_mask",
    "interface_targets",
    "interface_metadata_json",
    "path_outcomes",
    "source_path_id_by_path",
)
FULL_STATE_KBE_ARRAY_FIELDS = _HASHED_ARRAY_FIELDS


def _dataset_hash_payload(
    dataset: Mapping[str, Any],
    *,
    graphs_already_validated: bool = False,
) -> dict[str, Any]:
    def array_identity(value: Any) -> dict[str, Any]:
        array = np.asarray(value)
        if array.dtype.kind == "O":
            raise ValueError("dataset identity cannot hash object arrays")
        if array.dtype.kind in {"U", "S"}:
            values_sha256 = canonical_sha256(array.tolist())
            canonical_dtype = array.dtype.str
        else:
            canonical_dtype_obj = array.dtype.newbyteorder("<")
            normalized = np.ascontiguousarray(
                array.astype(canonical_dtype_obj, copy=False)
            )
            values_sha256 = hashlib.sha256(
                normalized.tobytes(order="C")
            ).hexdigest()
            canonical_dtype = canonical_dtype_obj.str
        return {
            "dtype": canonical_dtype,
            "shape": list(array.shape),
            "values_sha256": values_sha256,
        }

    def graph_identities(values: Any) -> list[str]:
        identities: list[str] = []
        for graph in values:
            if not graphs_already_validated:
                validate_full_state_graph(graph)
            identities.append(str(graph.canonical_sha256))
        return identities

    return {
        "schema": str(dataset["schema"]),
        "identity_schema": str(dataset["identity_schema"]),
        "source_commit": str(dataset["source_commit"]),
        "source_data_identity": str(dataset["source_data_identity"]),
        "expected_rows_per_path": int(dataset["expected_rows_per_path"]),
        "graph_context_sha256": str(dataset["graph_context_sha256"]),
        "path_count": int(dataset["path_count"]),
        "row_count": int(dataset["row_count"]),
        "event_count": int(dataset["event_count"]),
        "interface_count": int(dataset["interface_count"]),
        "current_graph_sha256": graph_identities(dataset["current_graphs"]),
        "successor_graph_sha256": graph_identities(dataset["successor_graphs"]),
        "interface_pre_graph_sha256": graph_identities(
            dataset["interface_pre_graphs"]
        ),
        "interface_post_graph_sha256": graph_identities(
            dataset["interface_post_graphs"]
        ),
        "arrays": {
            name: array_identity(dataset[name])
            for name in _HASHED_ARRAY_FIELDS
        },
    }


def _require_dataset_dtype(
    dataset: Mapping[str, Any], name: str, dtype: Any, size: int
) -> np.ndarray:
    if name not in dataset:
        raise ValueError(f"Graph-KBE dataset is missing {name}")
    array = np.asarray(dataset[name])
    expected_dtype = np.dtype(dtype)
    dtype_matches = (
        array.dtype.kind == "U"
        if expected_dtype.kind == "U"
        else array.dtype == expected_dtype
    )
    if not dtype_matches:
        raise ValueError(f"Graph-KBE dataset {name} must use {np.dtype(dtype)}")
    if array.reshape(-1).size != int(size):
        raise ValueError(f"Graph-KBE dataset {name} has the wrong length")
    return array.reshape(-1)


def _validate_dataset_structure(
    dataset: Mapping[str, Any],
    *,
    validate_graphs: bool = True,
) -> None:
    if not isinstance(dataset, Mapping):
        raise ValueError("Graph-KBE dataset must be a mapping")
    if str(dataset.get("schema", "")) != FULL_STATE_KBE_DATASET_SCHEMA:
        raise ValueError("unsupported full-state Graph-KBE dataset schema")
    if str(dataset.get("identity_schema", "")) != FULL_STATE_KBE_IDENTITY_SCHEMA:
        raise ValueError("unsupported full-state Graph-KBE identity schema")
    commit = str(dataset.get("source_commit", ""))
    if not _HEX_40.fullmatch(commit):
        raise ValueError("Graph-KBE dataset source_commit is invalid")
    if not str(dataset.get("source_data_identity", "")).strip():
        raise ValueError("Graph-KBE dataset source_data_identity is empty")
    context_sha = str(dataset.get("graph_context_sha256", ""))
    if not _HEX_64.fullmatch(context_sha):
        raise ValueError("Graph-KBE dataset context sha256 is invalid")
    path_count = int(dataset.get("path_count", -1))
    row_count = int(dataset.get("row_count", -1))
    event_count = int(dataset.get("event_count", -1))
    interface_count = int(dataset.get("interface_count", -1))
    expected_rows = int(dataset.get("expected_rows_per_path", -1))
    if min(path_count, row_count, event_count, interface_count) < 0:
        raise ValueError("Graph-KBE dataset counts must be nonnegative")
    if path_count <= 0 or expected_rows <= 0 or row_count != path_count * expected_rows:
        raise ValueError("Graph-KBE dataset path/row counts are inconsistent")

    current_graphs = tuple(dataset.get("current_graphs", ()))
    successor_graphs = tuple(dataset.get("successor_graphs", ()))
    interface_pre = tuple(dataset.get("interface_pre_graphs", ()))
    interface_post = tuple(dataset.get("interface_post_graphs", ()))
    if len(current_graphs) != row_count or len(successor_graphs) != event_count:
        raise ValueError("Graph-KBE dataset graph counts are inconsistent")
    if len(interface_pre) != interface_count or len(interface_post) != interface_count:
        raise ValueError("Graph-KBE dataset interface graph counts are inconsistent")
    for graph in (*current_graphs, *successor_graphs, *interface_pre, *interface_post):
        if validate_graphs:
            validate_full_state_graph(graph)
        if graph.context_sha256 != context_sha:
            raise ValueError("Graph-KBE dataset graph context changed")

    row_times = _require_dataset_dtype(dataset, "row_times", np.float64, row_count)
    terminal_times = _require_dataset_dtype(
        dataset, "terminal_times", np.float64, row_count
    )
    path_ids = _require_dataset_dtype(dataset, "path_ids", np.int64, row_count)
    source_path_ids = _require_dataset_dtype(
        dataset, "source_path_ids", np.int64, row_count
    )
    _require_dataset_dtype(dataset, "source_rows", np.int64, row_count)
    outcomes = _require_dataset_dtype(dataset, "outcomes", np.float64, row_count)
    event_offsets = _require_dataset_dtype(
        dataset, "event_offsets", np.int64, row_count + 1
    )
    event_row = _require_dataset_dtype(dataset, "event_row", np.int64, event_count)
    rates = _require_dataset_dtype(dataset, "rates", np.float64, event_count)
    _require_dataset_dtype(dataset, "event_group_id", np.int16, event_count)
    _require_dataset_dtype(dataset, "event_kind", np.int16, event_count)
    _require_dataset_dtype(dataset, "event_entity_id", np.int32, event_count)
    interface_times = _require_dataset_dtype(
        dataset, "interface_times", np.float64, interface_count
    )
    interface_path_ids = _require_dataset_dtype(
        dataset, "interface_path_ids", np.int64, interface_count
    )
    _require_dataset_dtype(dataset, "interface_kind", np.int8, interface_count)
    _require_dataset_dtype(
        dataset, "interface_entity_id", np.int32, interface_count
    )
    terminal_mask = _require_dataset_dtype(
        dataset, "interface_terminal_mask", np.uint8, interface_count
    )
    targets = _require_dataset_dtype(
        dataset, "interface_targets", np.float64, interface_count
    )
    _require_dataset_dtype(
        dataset, "interface_metadata_json", np.str_, interface_count
    )
    path_outcomes = _require_dataset_dtype(
        dataset, "path_outcomes", np.float64, path_count
    )
    source_path_id_by_path = _require_dataset_dtype(
        dataset, "source_path_id_by_path", np.int64, path_count
    )
    calendars = _require_dataset_dtype(
        dataset, "path_calendar_sha256", np.str_, path_count
    )

    if not np.all(np.isfinite(row_times)) or not np.all(np.isfinite(terminal_times)):
        raise ValueError("Graph-KBE dataset times must be finite")
    if np.any(row_times >= terminal_times - _TIME_TOLERANCE):
        raise ValueError("Graph-KBE dataset contains a terminal-leaking row")
    if np.any((outcomes != 0.0) & (outcomes != 1.0)) or np.any(
        (path_outcomes != 0.0) & (path_outcomes != 1.0)
    ):
        raise ValueError("Graph-KBE dataset outcomes must be binary")
    if sorted(np.unique(path_ids).tolist()) != list(range(path_count)):
        raise ValueError("Graph-KBE dataset path IDs must be contiguous")
    if (
        np.any(source_path_id_by_path < 0)
        or np.unique(source_path_id_by_path).size != path_count
    ):
        raise ValueError("Graph-KBE source path identities must be unique")
    if not np.array_equal(source_path_ids, source_path_id_by_path[path_ids]):
        raise ValueError("Graph-KBE dataset source path ownership changed")
    if any(not _HEX_64.fullmatch(str(value)) for value in calendars.tolist()):
        raise ValueError("Graph-KBE path calendar identity is invalid")
    path_terminal_times = np.empty(path_count, dtype=np.float64)
    for path_id in range(path_count):
        mask = path_ids == path_id
        if int(mask.sum()) != expected_rows:
            raise ValueError("Graph-KBE dataset path row balance changed")
        if not np.all(outcomes[mask] == path_outcomes[path_id]):
            raise ValueError("Graph-KBE row outcomes differ from path outcomes")
        path_horizons = terminal_times[mask]
        path_terminal_t = float(path_horizons[0])
        if not np.all(
            np.isclose(
                path_horizons,
                path_terminal_t,
                rtol=0.0,
                atol=_TIME_TOLERANCE,
            )
        ):
            raise ValueError(
                "Graph-KBE terminal horizon changed within a path"
            )
        path_terminal_times[path_id] = path_terminal_t
    if event_offsets[0] != 0 or event_offsets[-1] != event_count or np.any(
        np.diff(event_offsets) < 0
    ):
        raise ValueError("Graph-KBE dataset event offsets are invalid")
    expected_event_row = np.repeat(
        np.arange(row_count, dtype=np.int64), np.diff(event_offsets)
    )
    if not np.array_equal(event_row, expected_event_row):
        raise ValueError("Graph-KBE dataset event-row ownership is invalid")
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0.0):
        raise ValueError("Graph-KBE dataset rates must be finite and positive")
    for row_index, graph in enumerate(current_graphs):
        if graph.calendar_sha256 != str(calendars[path_ids[row_index]]):
            raise ValueError(
                "Graph-KBE current graph calendar ownership changed"
            )
        if not math.isclose(
            graph.state_t, row_times[row_index], rel_tol=0.0, abs_tol=_TIME_TOLERANCE
        ) or not math.isclose(
            graph.terminal_t,
            terminal_times[row_index],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError("Graph-KBE current graph time identity changed")
    for event_index, graph in enumerate(successor_graphs):
        event_row_index = int(event_row[event_index])
        event_path_id = path_ids[event_row_index]
        if graph.calendar_sha256 != str(calendars[event_path_id]):
            raise ValueError(
                "Graph-KBE successor graph calendar ownership changed"
            )
        if not math.isclose(
            graph.state_t,
            row_times[event_row_index],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError("Graph-KBE successor graph time identity changed")
        if not math.isclose(
            graph.terminal_t,
            terminal_times[event_row_index],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError(
                "Graph-KBE successor graph terminal horizon changed"
            )
    if not np.all(np.isfinite(interface_times)) or np.any(
        (terminal_mask != 0) & (terminal_mask != 1)
    ):
        raise ValueError("Graph-KBE interface arrays are invalid")
    if np.any(interface_path_ids < 0) or np.any(interface_path_ids >= path_count):
        raise ValueError("Graph-KBE interface path ID is invalid")
    for interface_index, (pre_graph, post_graph) in enumerate(
        zip(interface_pre, interface_post)
    ):
        time_value = interface_times[interface_index]
        interface_path_id = int(interface_path_ids[interface_index])
        interface_calendar = str(calendars[interface_path_id])
        if (
            pre_graph.calendar_sha256 != interface_calendar
            or post_graph.calendar_sha256 != interface_calendar
        ):
            raise ValueError(
                "Graph-KBE interface graph calendar ownership changed"
            )
        if not math.isclose(
            pre_graph.state_t, time_value, rel_tol=0.0, abs_tol=_TIME_TOLERANCE
        ) or not math.isclose(
            post_graph.state_t, time_value, rel_tol=0.0, abs_tol=_TIME_TOLERANCE
        ):
            raise ValueError("Graph-KBE interface graph time identity changed")
        interface_terminal_t = float(path_terminal_times[interface_path_id])
        if not math.isclose(
            pre_graph.terminal_t,
            interface_terminal_t,
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ) or not math.isclose(
            post_graph.terminal_t,
            interface_terminal_t,
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError(
                "Graph-KBE interface graph terminal horizon changed"
            )
    for path_id in range(path_count):
        local = np.flatnonzero(interface_path_ids == path_id)
        if local.size == 0 or int(np.sum(terminal_mask[local])) != 1:
            raise ValueError("Graph-KBE path lacks one terminal interface")
        terminal_local = int(local[np.flatnonzero(terminal_mask[local] == 1)[0]])
        if terminal_local != int(local[-1]):
            raise ValueError("Graph-KBE terminal interface is not final")
        if targets[terminal_local] != path_outcomes[path_id]:
            raise ValueError("Graph-KBE terminal target differs from path outcome")


def hash_full_state_kbe_dataset(
    dataset: Mapping[str, Any], *, graphs_already_validated: bool = False
) -> str:
    _validate_dataset_structure(dataset, validate_graphs=not graphs_already_validated)
    return canonical_sha256(
        _dataset_hash_payload(dataset, graphs_already_validated=True)
    )


def validate_full_state_kbe_dataset(dataset: Mapping[str, Any]) -> None:
    _validate_dataset_structure(dataset)
    supplied = str(dataset.get("dataset_sha256", ""))
    if not _HEX_64.fullmatch(supplied):
        raise ValueError("Graph-KBE dataset sha256 is absent or invalid")
    observed = canonical_sha256(
        _dataset_hash_payload(dataset, graphs_already_validated=True)
    )
    if observed != supplied:
        raise ValueError("Graph-KBE dataset sha256 mismatch")


def _integer_path_ids(path_ids: Any) -> np.ndarray:
    raw = np.asarray(path_ids)
    values = raw.reshape(-1)
    if values.size == 0:
        raise ValueError("path_ids must be nonempty")
    if raw.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("path_ids must be nonnegative integers")
    return values.astype(np.int64, copy=False)


def whole_path_folds(
    path_ids: Any,
    *,
    fold_count: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    values = _integer_path_ids(path_ids)
    count = int(fold_count)
    unique_paths = np.unique(values)
    if count < 2 or count > unique_paths.size:
        raise ValueError("fold_count must be in [2, number of unique paths]")
    shuffled = unique_paths.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for validation_paths in np.array_split(shuffled, count):
        validation_mask = np.isin(values, validation_paths)
        validation_index = np.flatnonzero(validation_mask).astype(np.int64)
        train_index = np.flatnonzero(~validation_mask).astype(np.int64)
        folds.append((train_index, validation_index))
    return folds


def path_balanced_row_weights(path_ids: Any) -> np.ndarray:
    values = _integer_path_ids(path_ids)
    unique_paths, inverse, counts = np.unique(
        values, return_inverse=True, return_counts=True
    )
    return 1.0 / (float(unique_paths.size) * counts[inverse].astype(np.float64))


def final_graph_epoch_count(
    best_epochs_one_based: Sequence[Any],
    *,
    maximum_epochs: int,
) -> int:
    values = np.asarray(best_epochs_one_based, dtype=np.float64).reshape(-1)
    maximum = int(maximum_epochs)
    if values.size == 0 or maximum <= 0:
        raise ValueError("one-based best epochs and maximum_epochs must be positive")
    if not np.all(np.isfinite(values)) or np.any(values < 1.0) or np.any(
        values != np.floor(values)
    ):
        raise ValueError("best epochs must be finite one-based integers")
    return min(maximum, int(math.ceil(float(np.median(values)))))


def _validate_selection_report(
    candidate_id: str,
    report: Mapping[str, Any],
    *,
    seeds: tuple[int, ...],
    fold_count: int,
) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        raise ValueError(f"candidate report {candidate_id} must be a mapping")
    aggregate_names = (
        "mean_brier",
        "raw_residual_mse",
        "mean_brier_skill",
    )
    aggregates = {name: float(report.get(name, np.nan)) for name in aggregate_names}
    if not all(math.isfinite(value) for value in aggregates.values()):
        raise ValueError(f"candidate report {candidate_id} contains nonfinite metrics")
    rows = list(report.get("fold_reports", []))
    expected_pairs = {
        (int(seed), int(fold_index))
        for seed in seeds
        for fold_index in range(fold_count)
    }
    observed_pairs: set[tuple[int, int]] = set()
    fold_signature: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    outcome_support = True
    finite = True
    best_epochs: list[int] = []
    brier_values: list[float] = []
    residual_values: list[float] = []
    skill_values: list[float] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError(f"candidate {candidate_id} fold report is not a mapping")
        seed = int(raw.get("model_seed", -1))
        fold_index = int(raw.get("fold_index", -1))
        pair = (seed, fold_index)
        if pair in observed_pairs:
            raise ValueError(f"candidate {candidate_id} duplicates a seed/fold report")
        observed_pairs.add(pair)
        train_paths = tuple(sorted(int(value) for value in raw.get("train_paths", [])))
        validation_paths = tuple(
            sorted(int(value) for value in raw.get("validation_paths", []))
        )
        if not train_paths or not validation_paths:
            raise ValueError(f"candidate {candidate_id} fold paths must be nonempty")
        if set(train_paths) & set(validation_paths):
            raise ValueError(f"candidate {candidate_id} has whole-path leakage")
        signature = (train_paths, validation_paths)
        if fold_index in fold_signature and fold_signature[fold_index] != signature:
            raise ValueError(f"candidate {candidate_id} changes a common fold by seed")
        fold_signature[fold_index] = signature
        outcomes = np.asarray(
            raw.get("validation_outcomes", []), dtype=np.float64
        ).reshape(-1)
        if outcomes.size == 0 or np.any((outcomes != 0.0) & (outcomes != 1.0)):
            outcome_support = False
        elif np.unique(outcomes).size != 2:
            outcome_support = False
        metrics = np.asarray(
            [
                raw.get("validation_brier", np.nan),
                raw.get("raw_residual_mse", np.nan),
                raw.get("brier_skill", np.nan),
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(metrics)) or raw.get("finite") is not True:
            finite = False
        best_epoch = int(raw.get("best_epoch_one_based", 0))
        if best_epoch <= 0:
            raise ValueError(f"candidate {candidate_id} has an invalid best epoch")
        best_epochs.append(best_epoch)
        brier_values.append(float(metrics[0]))
        residual_values.append(float(metrics[1]))
        skill_values.append(float(metrics[2]))
    if observed_pairs != expected_pairs:
        raise ValueError(f"candidate {candidate_id} seed/fold coverage is incomplete")
    if not finite:
        raise ValueError(f"candidate report {candidate_id} contains nonfinite fold output")
    recomputed = {
        "mean_brier": float(np.mean(brier_values)),
        "raw_residual_mse": float(np.mean(residual_values)),
        "mean_brier_skill": float(np.mean(skill_values)),
    }
    for name in aggregate_names:
        if not math.isclose(
            aggregates[name], recomputed[name], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"candidate {candidate_id} aggregate {name} is inconsistent")
    return {
        **aggregates,
        "fold_signature": fold_signature,
        "outcome_support": outcome_support,
        "best_epochs_one_based": best_epochs,
        "exact_oracle_improved": report.get("exact_oracle_improved") is True,
    }


def select_graph_kbe_candidate(
    reports: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    endpoint_id = str(policy.get("endpoint_candidate", "G0_ENDPOINT"))
    kbe_ids = tuple(str(value) for value in policy.get("kbe_candidates", ()))
    if kbe_ids != ("G1_KBE_01", "G2_KBE_1"):
        raise ValueError("selection policy must freeze G1_KBE_01 and G2_KBE_1")
    required_ids = (endpoint_id, *kbe_ids)
    if set(reports) != set(required_ids):
        raise ValueError("candidate reports differ from the frozen candidate family")
    seeds = tuple(int(value) for value in policy.get("model_seeds", ()))
    fold_count = int(policy.get("fold_count", 0))
    if len(seeds) != 3 or len(set(seeds)) != 3 or fold_count < 2:
        raise ValueError("selection policy requires three seeds and at least two folds")
    validated = {
        candidate_id: _validate_selection_report(
            candidate_id,
            reports[candidate_id],
            seeds=seeds,
            fold_count=fold_count,
        )
        for candidate_id in required_ids
    }
    common_signature = validated[endpoint_id]["fold_signature"]
    if any(
        validated[candidate_id]["fold_signature"] != common_signature
        for candidate_id in kbe_ids
    ):
        raise ValueError("candidate reports do not use common whole-path folds")

    tolerance = float(policy.get("brier_tie_tolerance", np.nan))
    margin = float(policy.get("noninferiority_margin", np.nan))
    maximum_epochs = int(policy.get("maximum_epochs", 0))
    if (
        not math.isfinite(tolerance)
        or tolerance < 0.0
        or not math.isfinite(margin)
        or margin < 0.0
        or maximum_epochs <= 0
    ):
        raise ValueError("selection tolerances and maximum_epochs are invalid")
    first_id, second_id = kbe_ids
    first = validated[first_id]
    second = validated[second_id]
    brier_difference = abs(first["mean_brier"] - second["mean_brier"])
    if brier_difference > tolerance:
        selected_id = (
            first_id
            if first["mean_brier"] < second["mean_brier"]
            else second_id
        )
        reason = "strictly_lower_brier"
    elif first["raw_residual_mse"] != second["raw_residual_mse"]:
        selected_id = (
            first_id
            if first["raw_residual_mse"] < second["raw_residual_mse"]
            else second_id
        )
        reason = "brier_tie_resolved_by_raw_residual"
    else:
        selected_id = "G1_KBE_01"
        reason = "exact_tie_defaults_to_g1"
    selected = validated[selected_id]
    epoch_count = final_graph_epoch_count(
        selected["best_epochs_one_based"], maximum_epochs=maximum_epochs
    )
    endpoint_epoch_count = final_graph_epoch_count(
        validated[endpoint_id]["best_epochs_one_based"],
        maximum_epochs=maximum_epochs,
    )
    base = {
        "selected_candidate": selected_id,
        "selection_reason": reason,
        "brier_difference_between_kbe_candidates": brier_difference,
        "selected_mean_brier": selected["mean_brier"],
        "endpoint_mean_brier": validated[endpoint_id]["mean_brier"],
        "selected_minus_endpoint_brier": (
            selected["mean_brier"] - validated[endpoint_id]["mean_brier"]
        ),
        "final_epoch_count": epoch_count,
        "endpoint_final_epoch_count": endpoint_epoch_count,
    }
    if policy.get("require_both_endpoint_outcomes", True) and not all(
        value["outcome_support"] for value in validated.values()
    ):
        return {
            **base,
            "status": "blocked_development_endpoint_support",
            "development_gate_passed": False,
            "validation_bank_allowed": False,
        }
    if policy.get("require_positive_brier_skill", True) and not (
        selected["mean_brier_skill"] > 0.0
    ):
        return {
            **base,
            "status": "blocked_kbe_development_no_positive_skill",
            "development_gate_passed": False,
            "validation_bank_allowed": False,
        }
    if base["selected_minus_endpoint_brier"] > margin:
        return {
            **base,
            "status": "blocked_kbe_development_noninferiority",
            "development_gate_passed": False,
            "validation_bank_allowed": False,
        }
    return {
        **base,
        "status": "development_kbe_candidate_selected",
        "development_gate_passed": True,
        "validation_bank_allowed": True,
    }


def _projected_graph_feature_names() -> tuple[str, ...]:
    names = ["time_fraction", "terminal_slack"]
    names.extend(
        f"graph_{name}"
        for name in GRAPH_NUMERIC_FEATURES
        if name != "terminal_target"
    )
    for node_type in NODE_TYPES:
        names.append(f"{node_type}_count")
        names.extend(f"{node_type}_mean_numeric_{name}" for name in NODE_NUMERIC_FEATURES)
        names.extend(
            f"{node_type}_mean_categorical_{name}"
            for name in NODE_CATEGORICAL_FEATURES
        )
    return tuple(names)


def project_full_state_graphs(
    graphs: Sequence[FullStateGraph],
    *,
    graphs_already_validated: bool = False,
) -> tuple[np.ndarray, tuple[str, ...]]:
    graph_list = list(graphs)
    if not graph_list:
        raise ValueError("projected graph comparator requires at least one graph")
    rows: list[np.ndarray] = []
    for graph in graph_list:
        if not bool(graphs_already_validated):
            validate_full_state_graph(graph)
        terminal = max(float(graph.terminal_t), 1e-12)
        values: list[float] = [
            float(graph.state_t) / terminal,
            (terminal - float(graph.state_t)) / terminal,
        ]
        values.extend(
            float(graph.graph_numeric[index])
            for index, name in enumerate(GRAPH_NUMERIC_FEATURES)
            if name != "terminal_target"
        )
        for type_code, _node_type in enumerate(NODE_TYPES):
            offsets = np.flatnonzero(graph.node_type == type_code)
            values.append(float(offsets.size))
            if offsets.size:
                values.extend(
                    np.mean(graph.node_numeric[offsets], axis=0).astype(np.float64).tolist()
                )
                values.extend(
                    np.mean(graph.node_categorical[offsets], axis=0)
                    .astype(np.float64)
                    .tolist()
                )
            else:
                values.extend([0.0] * len(NODE_NUMERIC_FEATURES))
                values.extend([0.0] * len(NODE_CATEGORICAL_FEATURES))
        row = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(row)):
            raise ValueError("projected graph features contain nonfinite values")
        rows.append(row)
    matrix = np.vstack(rows).astype(np.float64, copy=False)
    names = _projected_graph_feature_names()
    if matrix.shape[1] != len(names):
        raise RuntimeError("projected graph feature schema drift")
    return matrix, names


def fit_projected_graph_ridge(
    dataset: Mapping[str, Any],
    *,
    train_paths: Any,
    ridge_penalty: float,
    dataset_already_validated: bool = False,
) -> dict[str, Any]:
    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    selected_paths = np.unique(_integer_path_ids(train_paths))
    dataset_paths = np.asarray(dataset["path_ids"], dtype=np.int64)
    if np.any(~np.isin(selected_paths, np.unique(dataset_paths))):
        raise ValueError("projected ridge train path is outside the dataset")
    row_mask = np.isin(dataset_paths, selected_paths)
    if not np.any(row_mask):
        raise ValueError("projected ridge training rows are empty")
    features, names = project_full_state_graphs(
        [
            dataset["current_graphs"][index]
            for index in np.flatnonzero(row_mask)
        ],
        graphs_already_validated=True,
    )
    from .main_strict_state_model import fit_path_balanced_ridge

    model = fit_path_balanced_ridge(
        features,
        np.asarray(dataset["outcomes"], dtype=np.float64)[row_mask],
        np.asarray(dataset_paths[row_mask], dtype=np.str_),
        ridge_penalty=float(ridge_penalty),
    )
    return {
        "schema": "v15_projected_graph_ridge_v1",
        "model": model,
        "feature_names": names,
        "train_paths": selected_paths.astype(np.int64),
        "train_row_count": int(np.sum(row_mask)),
        "ridge_penalty": float(ridge_penalty),
        "dataset_sha256": str(dataset["dataset_sha256"]),
    }


def predict_projected_graph_ridge(
    fitted: Mapping[str, Any],
    dataset: Mapping[str, Any],
    *,
    dataset_already_validated: bool = False,
) -> np.ndarray:
    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    if str(fitted.get("schema", "")) != "v15_projected_graph_ridge_v1":
        raise ValueError("unsupported projected graph ridge schema")
    features, names = project_full_state_graphs(
        dataset["current_graphs"], graphs_already_validated=True
    )
    if tuple(fitted.get("feature_names", ())) != names:
        raise ValueError("projected graph ridge feature schema mismatch")
    model = fitted.get("model")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("projected graph ridge model is absent")
    return np.asarray(model.predict(features), dtype=np.float64).reshape(-1)


def predict_projected_graph_ridge_for_paths(
    fitted: Mapping[str, Any],
    dataset: Mapping[str, Any],
    paths: Any,
    *,
    dataset_already_validated: bool = False,
) -> dict[str, np.ndarray]:
    """Predict a frozen projected ridge on an authenticated path subset."""

    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    if str(fitted.get("schema", "")) != "v15_projected_graph_ridge_v1":
        raise ValueError("unsupported projected graph ridge schema")
    selected_paths = np.unique(_integer_path_ids(paths))
    dataset_paths = np.asarray(dataset["path_ids"], dtype=np.int64)
    if np.any(~np.isin(selected_paths, np.unique(dataset_paths))):
        raise ValueError("projected ridge evaluation path is outside the dataset")
    row_indices = np.flatnonzero(
        np.isin(dataset_paths, selected_paths)
    ).astype(np.int64)
    if row_indices.size == 0:
        raise ValueError("projected ridge evaluation rows are empty")
    features, names = project_full_state_graphs(
        [dataset["current_graphs"][index] for index in row_indices],
        graphs_already_validated=True,
    )
    if tuple(fitted.get("feature_names", ())) != names:
        raise ValueError("projected graph ridge feature schema mismatch")
    model = fitted.get("model")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("projected graph ridge model is absent")
    predictions = _validated_probability_vector(
        model.predict(features),
        name="projected graph ridge path-subset",
        expected_size=int(row_indices.size),
    )
    return {
        "predictions": predictions,
        "row_indices": row_indices,
        "path_ids": dataset_paths[row_indices].copy(),
        "outcomes": np.asarray(
            dataset["outcomes"], dtype=np.float64
        )[row_indices].copy(),
    }


_CANDIDATE_WEIGHTS = {
    "G0_ENDPOINT": (0.0, 0.0),
    "G1_KBE_01": (0.1, 1.0),
    "G2_KBE_1": (1.0, 1.0),
}


def _normalize_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    candidate_id = str(candidate.get("id", ""))
    if candidate_id not in _CANDIDATE_WEIGHTS:
        raise ValueError("undeclared Graph-KBE candidate")
    expected_kbe, expected_interface = _CANDIDATE_WEIGHTS[candidate_id]
    kbe = float(candidate.get("lambda_kbe", np.nan))
    interface = float(candidate.get("lambda_interface", np.nan))
    if kbe != expected_kbe or interface != expected_interface:
        raise ValueError("Graph-KBE candidate loss weights differ from preregistration")
    return {
        **dict(candidate),
        "id": candidate_id,
        "lambda_kbe": kbe,
        "lambda_interface": interface,
    }


def _normalize_training(training: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(training, Mapping):
        raise ValueError("Graph-KBE training configuration must be explicit")
    result = {
        "optimizer": str(training.get("optimizer", "")).lower(),
        "learning_rate": float(training.get("learning_rate", np.nan)),
        "weight_decay": float(training.get("weight_decay", np.nan)),
        "maximum_epochs": int(training.get("maximum_epochs", 0)),
        "batch_paths": int(training.get("batch_paths", 0)),
        "gradient_clip_norm": float(training.get("gradient_clip_norm", np.nan)),
        "patience": int(training.get("patience", 0)),
        "minimum_epochs": int(training.get("minimum_epochs", 1)),
        "model_config": dict(training.get("model_config", {})),
    }
    if result["optimizer"] != "adamw":
        raise ValueError("Graph-KBE v1 training requires AdamW")
    if (
        not math.isfinite(result["learning_rate"])
        or result["learning_rate"] <= 0.0
        or not math.isfinite(result["weight_decay"])
        or result["weight_decay"] < 0.0
        or result["maximum_epochs"] <= 0
        or result["batch_paths"] <= 0
        or not math.isfinite(result["gradient_clip_norm"])
        or result["gradient_clip_norm"] <= 0.0
        or result["patience"] < 0
        or result["minimum_epochs"] <= 0
    ):
        raise ValueError("Graph-KBE training hyperparameters are invalid")
    if not result["model_config"]:
        raise ValueError("Graph-KBE training model_config must be explicit")
    return result


def _loss_batch_structure_binding(
    dataset: Mapping[str, Any],
) -> tuple[Any, ...] | None:
    """Return the exact process-local objects used by an attached batch index."""

    array_bindings: list[tuple[Any, ...]] = []
    for name, expected_dtype in zip(
        _LOSS_BATCH_NORMALIZED_ARRAY_FIELDS,
        _LOSS_BATCH_ARRAY_DTYPES,
    ):
        value = dataset.get(name)
        if not isinstance(value, np.ndarray):
            return None
        if value.dtype != np.dtype(expected_dtype) or value.flags.writeable:
            return None
        array_bindings.append(
            (
                name,
                id(value),
                value.dtype.str,
                tuple(value.shape),
                tuple(value.strides),
                int(value.__array_interface__["data"][0]),
            )
        )
    graph_bindings: list[tuple[Any, ...]] = []
    for name in (
        "current_graphs",
        "successor_graphs",
        "interface_pre_graphs",
        "interface_post_graphs",
    ):
        value = dataset.get(name)
        if not isinstance(value, tuple):
            return None
        graph_bindings.append((name, id(value), len(value)))
    try:
        counts = tuple(
            int(dataset[name])
            for name in (
                "path_count",
                "row_count",
                "event_count",
                "interface_count",
            )
        )
    except (KeyError, TypeError, ValueError):
        return None
    return (*counts, tuple(array_bindings), tuple(graph_bindings))


def _stable_indices_by_path(
    path_ids: np.ndarray, *, path_count: int
) -> tuple[np.ndarray, ...]:
    order = np.argsort(path_ids, kind="stable").astype(np.int64, copy=False)
    counts = np.bincount(path_ids, minlength=int(path_count)).astype(
        np.int64, copy=False
    )
    offsets = np.concatenate(
        (np.asarray([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64))
    )
    order.setflags(write=False)
    result: list[np.ndarray] = []
    for path_id in range(int(path_count)):
        values = order[int(offsets[path_id]) : int(offsets[path_id + 1])]
        values.setflags(write=False)
        result.append(values)
    return tuple(result)


def _build_loss_batch_runtime_index(
    dataset: Mapping[str, Any],
) -> _LossBatchRuntimeIndex:
    """Build one immutable, process-local path index for a verified dataset."""

    if not isinstance(dataset, dict):
        raise ValueError("verified Graph-KBE dataset must be a mutable dictionary")
    try:
        path_count = int(dataset["path_count"])
        row_count = int(dataset["row_count"])
        event_count = int(dataset["event_count"])
        interface_count = int(dataset["interface_count"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Graph-KBE batch-index counts are invalid") from error
    if path_count <= 0 or min(row_count, event_count, interface_count) < 0:
        raise ValueError("Graph-KBE batch-index counts are invalid")
    expected_sizes = {
        "path_ids": row_count,
        "event_offsets": row_count + 1,
        "rates": event_count,
        "row_times": row_count,
        "terminal_times": row_count,
        "outcomes": row_count,
        "interface_path_ids": interface_count,
        "interface_times": interface_count,
        "interface_terminal_mask": interface_count,
        "interface_targets": interface_count,
    }
    normalized: list[np.ndarray] = []
    for name, dtype in zip(
        _LOSS_BATCH_NORMALIZED_ARRAY_FIELDS,
        _LOSS_BATCH_ARRAY_DTYPES,
    ):
        value = dataset.get(name)
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype(dtype):
            raise ValueError(
                f"Graph-KBE batch-index field {name} has the wrong dtype"
            )
        if value.reshape(-1).size != expected_sizes[name]:
            raise ValueError(
                f"Graph-KBE batch-index field {name} has the wrong length"
            )
        value.setflags(write=False)
        view = value.reshape(-1)
        if not np.shares_memory(value, view):
            raise ValueError(
                f"Graph-KBE batch-index field {name} is not a reusable view"
            )
        view.setflags(write=False)
        normalized.append(view)
    arrays = tuple(normalized)
    path_ids = arrays[_LOSS_BATCH_ARRAY_INDEX["path_ids"]]
    interface_path_ids = arrays[
        _LOSS_BATCH_ARRAY_INDEX["interface_path_ids"]
    ]
    event_offsets = arrays[_LOSS_BATCH_ARRAY_INDEX["event_offsets"]]
    if np.any(path_ids < 0) or np.any(path_ids >= path_count):
        raise ValueError("Graph-KBE batch-index path ownership is invalid")
    if np.any(interface_path_ids < 0) or np.any(
        interface_path_ids >= path_count
    ):
        raise ValueError("Graph-KBE batch-index interface ownership is invalid")
    if (
        int(event_offsets[0]) != 0
        or int(event_offsets[-1]) != event_count
        or np.any(np.diff(event_offsets) < 0)
    ):
        raise ValueError("Graph-KBE batch-index event offsets are invalid")
    expected_graph_counts = {
        "current_graphs": row_count,
        "successor_graphs": event_count,
        "interface_pre_graphs": interface_count,
        "interface_post_graphs": interface_count,
    }
    for name, expected_count in expected_graph_counts.items():
        value = dataset.get(name)
        if not isinstance(value, tuple) or len(value) != expected_count:
            raise ValueError(
                f"Graph-KBE batch-index graph collection {name} is invalid"
            )
    structure_binding = _loss_batch_structure_binding(dataset)
    if structure_binding is None:
        raise ValueError("Graph-KBE batch-index structure binding failed")
    return _LossBatchRuntimeIndex(
        guard=_LOSS_BATCH_INDEX_TOKEN,
        dataset_id=id(dataset),
        structure_binding=structure_binding,
        path_count=path_count,
        row_indices_by_path=_stable_indices_by_path(
            path_ids, path_count=path_count
        ),
        interface_indices_by_path=_stable_indices_by_path(
            interface_path_ids, path_count=path_count
        ),
        normalized_arrays=arrays,
    )


def _attach_verified_loss_batch_index(
    dataset: Mapping[str, Any],
) -> _LossBatchRuntimeIndex:
    """Attach the private index used only after artifact identity verification."""

    index = _build_loss_batch_runtime_index(dataset)
    dataset[_LOSS_BATCH_INDEX_KEY] = index
    return index


def _trusted_loss_batch_index(
    dataset: Mapping[str, Any],
) -> _LossBatchRuntimeIndex | None:
    index = dataset.get(_LOSS_BATCH_INDEX_KEY)
    if (
        not isinstance(index, _LossBatchRuntimeIndex)
        or index.guard is not _LOSS_BATCH_INDEX_TOKEN
        or index.dataset_id != id(dataset)
    ):
        return None
    current_binding = _loss_batch_structure_binding(dataset)
    if current_binding is None or current_binding != index.structure_binding:
        return None
    return index


def _loss_batch_for_paths_reference(
    dataset: Mapping[str, Any], selected_paths: Any
) -> dict[str, Any]:
    """Reference implementation retained as the fail-closed public path."""

    paths = np.unique(_integer_path_ids(selected_paths))
    dataset_path_ids = np.asarray(dataset["path_ids"], dtype=np.int64)
    row_indices = np.flatnonzero(np.isin(dataset_path_ids, paths))
    if row_indices.size == 0:
        raise ValueError("selected whole-path batch has no current rows")
    offsets = np.asarray(dataset["event_offsets"], dtype=np.int64)
    successor_graphs: list[FullStateGraph] = []
    rates: list[float] = []
    event_rows: list[int] = []
    event_offsets = [0]
    for new_row, old_row in enumerate(row_indices.tolist()):
        low, high = int(offsets[old_row]), int(offsets[old_row + 1])
        successor_graphs.extend(dataset["successor_graphs"][low:high])
        rates.extend(np.asarray(dataset["rates"], dtype=np.float64)[low:high].tolist())
        event_rows.extend([new_row] * (high - low))
        event_offsets.append(len(successor_graphs))
    interface_mask = np.isin(
        np.asarray(dataset["interface_path_ids"], dtype=np.int64), paths
    )
    interface_indices = np.flatnonzero(interface_mask)
    return {
        "_prevalidated_graph_batch_token": _PREVALIDATED_GRAPH_BATCH_TOKEN,
        "current_graphs": tuple(dataset["current_graphs"][index] for index in row_indices),
        "successor_graphs": tuple(successor_graphs),
        "row_times": np.asarray(dataset["row_times"], dtype=np.float64)[row_indices],
        "terminal_times": np.asarray(dataset["terminal_times"], dtype=np.float64)[row_indices],
        "path_ids": dataset_path_ids[row_indices],
        "outcomes": np.asarray(dataset["outcomes"], dtype=np.float64)[row_indices],
        "event_offsets": np.asarray(event_offsets, dtype=np.int64),
        "event_row": np.asarray(event_rows, dtype=np.int64),
        "rates": np.asarray(rates, dtype=np.float64),
        "interface_pre_graphs": tuple(
            dataset["interface_pre_graphs"][index] for index in interface_indices
        ),
        "interface_post_graphs": tuple(
            dataset["interface_post_graphs"][index] for index in interface_indices
        ),
        "interface_times": np.asarray(dataset["interface_times"], dtype=np.float64)[interface_indices],
        "interface_path_ids": np.asarray(dataset["interface_path_ids"], dtype=np.int64)[interface_indices],
        "interface_terminal_mask": np.asarray(
            dataset["interface_terminal_mask"], dtype=np.uint8
        )[interface_indices],
        "interface_targets": np.asarray(dataset["interface_targets"], dtype=np.float64)[interface_indices],
        "source_row_indices": row_indices.astype(np.int64),
    }


def _merged_indexed_path_rows(
    paths: np.ndarray,
    indices_by_path: tuple[np.ndarray, ...],
    *,
    path_count: int,
) -> np.ndarray:
    pieces = [
        indices_by_path[int(path_id)]
        for path_id in paths.tolist()
        if int(path_id) < int(path_count)
    ]
    if not pieces:
        return np.asarray([], dtype=np.int64)
    return np.sort(
        np.concatenate(pieces).astype(np.int64, copy=False), kind="stable"
    )


def _loss_batch_for_paths_indexed(
    dataset: Mapping[str, Any],
    selected_paths: Any,
    *,
    index: _LossBatchRuntimeIndex,
) -> dict[str, Any]:
    paths = np.unique(_integer_path_ids(selected_paths))
    row_indices = _merged_indexed_path_rows(
        paths,
        index.row_indices_by_path,
        path_count=index.path_count,
    )
    if row_indices.size == 0:
        raise ValueError("selected whole-path batch has no current rows")
    offsets = index.array("event_offsets")
    all_rates = index.array("rates")
    successor_graphs: list[FullStateGraph] = []
    rates: list[float] = []
    event_rows: list[int] = []
    event_offsets = [0]
    for new_row, old_row in enumerate(row_indices.tolist()):
        low, high = int(offsets[old_row]), int(offsets[old_row + 1])
        successor_graphs.extend(dataset["successor_graphs"][low:high])
        rates.extend(all_rates[low:high].tolist())
        event_rows.extend([new_row] * (high - low))
        event_offsets.append(len(successor_graphs))
    interface_indices = _merged_indexed_path_rows(
        paths,
        index.interface_indices_by_path,
        path_count=index.path_count,
    )
    row_times = index.array("row_times")
    terminal_times = index.array("terminal_times")
    dataset_path_ids = index.array("path_ids")
    outcomes = index.array("outcomes")
    interface_times = index.array("interface_times")
    interface_path_ids = index.array("interface_path_ids")
    terminal_mask = index.array("interface_terminal_mask")
    interface_targets = index.array("interface_targets")
    return {
        "_prevalidated_graph_batch_token": _PREVALIDATED_GRAPH_BATCH_TOKEN,
        "current_graphs": tuple(
            dataset["current_graphs"][index] for index in row_indices
        ),
        "successor_graphs": tuple(successor_graphs),
        "row_times": row_times[row_indices],
        "terminal_times": terminal_times[row_indices],
        "path_ids": dataset_path_ids[row_indices],
        "outcomes": outcomes[row_indices],
        "event_offsets": np.asarray(event_offsets, dtype=np.int64),
        "event_row": np.asarray(event_rows, dtype=np.int64),
        "rates": np.asarray(rates, dtype=np.float64),
        "interface_pre_graphs": tuple(
            dataset["interface_pre_graphs"][index]
            for index in interface_indices
        ),
        "interface_post_graphs": tuple(
            dataset["interface_post_graphs"][index]
            for index in interface_indices
        ),
        "interface_times": interface_times[interface_indices],
        "interface_path_ids": interface_path_ids[interface_indices],
        "interface_terminal_mask": terminal_mask[interface_indices],
        "interface_targets": interface_targets[interface_indices],
        "source_row_indices": row_indices.astype(np.int64),
    }


def _loss_batch_for_paths(
    dataset: Mapping[str, Any], selected_paths: Any
) -> dict[str, Any]:
    index = _trusted_loss_batch_index(dataset)
    if index is None:
        return _loss_batch_for_paths_reference(dataset, selected_paths)
    return _loss_batch_for_paths_indexed(
        dataset, selected_paths, index=index
    )


def _iter_loss_batches(
    dataset: Mapping[str, Any],
    shuffled_paths: Any,
    *,
    batch_paths: int,
    prefetch_batches: bool,
) -> Any:
    """Yield the frozen batches, optionally preparing one CPU batch ahead."""

    shuffled = _integer_path_ids(shuffled_paths)
    chunk_size = int(batch_paths)
    if chunk_size <= 0:
        raise ValueError("Graph-KBE training batch_paths must be positive")
    chunks = tuple(
        shuffled[start : start + chunk_size].copy()
        for start in range(0, shuffled.size, chunk_size)
    )
    if not bool(prefetch_batches):
        for current_paths in chunks:
            yield current_paths, _loss_batch_for_paths(dataset, current_paths), None
        return

    from concurrent.futures import ThreadPoolExecutor

    def prepare(current_paths: np.ndarray) -> tuple[dict[str, Any], Any]:
        batch = _loss_batch_for_paths(dataset, current_paths)
        return batch, _prepare_loss_batch_graph_arrays(batch)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="g3v2r1-batch") as pool:
        if not chunks:
            return
        future = pool.submit(prepare, chunks[0])
        for current_index, current_paths in enumerate(chunks):
            batch, prepared = future.result()
            future = (
                pool.submit(prepare, chunks[current_index + 1])
                if current_index + 1 < len(chunks)
                else None
            )
            yield current_paths, batch, prepared


def _predict_graph_rows(model: Any, batch: Mapping[str, Any], *, device: str) -> Any:
    import torch

    from .full_state_graph_model import (
        _FINITE_TIME_VALIDATION_TOKEN,
        _GRAPHS_VALIDATION_TOKEN,
        batch_full_state_graphs,
    )

    model.eval()
    row_times = np.asarray(batch["row_times"], dtype=np.float64)
    if not np.all(np.isfinite(row_times)):
        raise ValueError("Graph-KBE prediction times must be finite")
    finite_time_validation_kwargs = _finite_time_validation_kwargs(
        model, _FINITE_TIME_VALIDATION_TOKEN
    )
    with torch.no_grad():
        return model(
            batch_full_state_graphs(
                batch["current_graphs"],
                device=device,
                _graphs_validation_token=(
                    _GRAPHS_VALIDATION_TOKEN
                    if batch.get("_prevalidated_graph_batch_token")
                    is _PREVALIDATED_GRAPH_BATCH_TOKEN
                    else None
                ),
            ),
            torch.as_tensor(row_times, dtype=torch.float64, device=device),
            **finite_time_validation_kwargs,
        ).detach().cpu().numpy().astype(np.float64)


def _predict_graph_rows_for_paths(
    model: Any,
    dataset: Mapping[str, Any],
    paths: np.ndarray,
    *,
    batch_paths: int,
    device: str,
) -> dict[str, np.ndarray]:
    selected_paths = np.unique(_integer_path_ids(paths))
    chunk_size = int(batch_paths)
    if chunk_size <= 0:
        raise ValueError("Graph-KBE evaluation batch_paths must be positive")
    prediction_chunks: list[np.ndarray] = []
    row_chunks: list[np.ndarray] = []
    path_chunks: list[np.ndarray] = []
    outcome_chunks: list[np.ndarray] = []
    for start in range(0, selected_paths.size, chunk_size):
        batch = _loss_batch_for_paths(
            dataset, selected_paths[start : start + chunk_size]
        )
        prediction_chunks.append(
            _predict_graph_rows(model, batch, device=device)
        )
        row_chunks.append(
            np.asarray(batch["source_row_indices"], dtype=np.int64)
        )
        path_chunks.append(np.asarray(batch["path_ids"], dtype=np.int64))
        outcome_chunks.append(np.asarray(batch["outcomes"], dtype=np.float64))
    row_indices = np.concatenate(row_chunks)
    order = np.argsort(row_indices, kind="stable")
    return {
        "predictions": np.concatenate(prediction_chunks)[order],
        "row_indices": row_indices[order],
        "path_ids": np.concatenate(path_chunks)[order],
        "outcomes": np.concatenate(outcome_chunks)[order],
    }


def _evaluate_graph_candidate_paths(
    model: Any,
    dataset: Mapping[str, Any],
    paths: np.ndarray,
    *,
    candidate: Mapping[str, Any],
    batch_paths: int,
    device: str,
) -> dict[str, Any]:
    selected_paths = np.unique(_integer_path_ids(paths))
    chunk_size = int(batch_paths)
    if chunk_size <= 0:
        raise ValueError("Graph-KBE evaluation batch_paths must be positive")
    metric_names = (
        "raw_residual_mse",
        "normalized_kbe_mse",
        "interface_mse",
        "boundary_mse",
    )
    metric_totals = {name: 0.0 for name in metric_names}
    prediction_chunks: list[np.ndarray] = []
    row_chunks: list[np.ndarray] = []
    path_chunks: list[np.ndarray] = []
    outcome_chunks: list[np.ndarray] = []
    model.eval()
    for start in range(0, selected_paths.size, chunk_size):
        current_paths = selected_paths[start : start + chunk_size]
        batch = _loss_batch_for_paths(dataset, current_paths)
        losses = full_state_graph_kbe_losses(
            model,
            batch,
            lambda_kbe=float(candidate["lambda_kbe"]),
            lambda_interface=float(candidate["lambda_interface"]),
            create_parameter_graph=False,
        )
        path_weight = float(current_paths.size) / float(selected_paths.size)
        chunk_metrics = {
            "raw_residual_mse": float(losses.raw_kbe_mse.detach().cpu()),
            "normalized_kbe_mse": float(
                losses.normalized_kbe_mse.detach().cpu()
            ),
            "interface_mse": float(losses.interface_mse.detach().cpu()),
            "boundary_mse": float(losses.boundary_mse.detach().cpu()),
        }
        if not all(math.isfinite(value) for value in chunk_metrics.values()):
            raise FloatingPointError(
                "Graph-KBE chunked validation metrics are nonfinite"
            )
        for name, value in chunk_metrics.items():
            metric_totals[name] += path_weight * value
        prediction_chunks.append(
            _predict_graph_rows(model, batch, device=device)
        )
        row_chunks.append(
            np.asarray(batch["source_row_indices"], dtype=np.int64)
        )
        path_chunks.append(np.asarray(batch["path_ids"], dtype=np.int64))
        outcome_chunks.append(np.asarray(batch["outcomes"], dtype=np.float64))
    row_indices = np.concatenate(row_chunks)
    order = np.argsort(row_indices, kind="stable")
    predictions = np.concatenate(prediction_chunks)[order]
    path_ids = np.concatenate(path_chunks)[order]
    outcomes = np.concatenate(outcome_chunks)[order]
    validation_brier = _path_balanced_brier_numpy(
        predictions, outcomes, path_ids
    )
    weights = path_balanced_row_weights(path_ids)
    calibration_gap = float(
        abs(np.sum(weights * predictions) - np.sum(weights * outcomes))
    )
    return {
        "validation_predictions": predictions,
        "validation_row_indices": row_indices[order],
        "validation_path_ids": path_ids,
        "validation_outcomes_by_row": outcomes,
        "validation_brier": validation_brier,
        "calibration_gap": calibration_gap,
        **metric_totals,
    }


def _path_balanced_brier_numpy(
    prediction: np.ndarray, outcomes: np.ndarray, path_ids: np.ndarray
) -> float:
    weights = path_balanced_row_weights(path_ids)
    return float(np.sum(weights * (prediction - outcomes) ** 2))


def _clip_finite_gradients(
    model: Any, max_norm: float, *, phase: str
) -> None:
    import torch

    try:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float(max_norm),
            error_if_nonfinite=True,
        )
    except RuntimeError as error:
        message = str(error).lower()
        if "non-finite" not in message and "nonfinite" not in message:
            raise
        raise FloatingPointError(
            f"Graph-KBE {phase} gradient norm is nonfinite"
        ) from error


def _clip_finite_loss_and_gradients(
    model: Any,
    loss: Any,
    max_norm: float,
    *,
    phase: str,
    loss_error_message: str,
) -> None:
    """Validate loss and gradients with one finite-path scalar transfer."""

    import torch

    parameters = tuple(model.parameters())
    gradients = tuple(
        parameter.grad
        for parameter in parameters
        if parameter.grad is not None
    )
    total_norm = torch.nn.utils.get_total_norm(
        gradients,
        error_if_nonfinite=False,
    )
    loss_finite = torch.isfinite(loss).all()
    gradient_finite = torch.isfinite(total_norm).all().to(loss_finite.device)
    aggregate_finite = torch.stack(
        (loss_finite, gradient_finite)
    ).all()
    if not _finite_scalar_to_bool(aggregate_finite):
        if not _finite_scalar_to_bool(loss_finite):
            raise FloatingPointError(loss_error_message)
        raise FloatingPointError(
            f"Graph-KBE {phase} gradient norm is nonfinite"
        )
    torch.nn.utils.clip_grads_with_norm_(
        parameters,
        float(max_norm),
        total_norm,
    )


def _finite_scalar_to_bool(value: Any) -> bool:
    return bool(value)


def _require_finite_model_state(model: Any, *, phase: str) -> None:
    import torch

    state_tensors = [
        (f"parameter {name}", value)
        for name, value in model.named_parameters()
    ]
    state_tensors.extend(
        (f"buffer {name}", value) for name, value in model.named_buffers()
    )
    tensors_by_device: dict[Any, list[tuple[str, Any]]] = {}
    tensors_by_device_and_dtype: dict[
        tuple[Any, Any], list[Any]
    ] = {}
    for name, value in state_tensors:
        if torch.is_floating_point(value) or torch.is_complex(value):
            tensors_by_device.setdefault(value.device, []).append(
                (name, value)
            )
            if value.numel() > 0:
                tensors_by_device_and_dtype.setdefault(
                    (value.device, value.dtype), []
                ).append(value)
    finite_flags_by_device: dict[Any, list[Any]] = {}
    with torch.no_grad():
        for (device, _dtype), tensors in tensors_by_device_and_dtype.items():
            infinity_norms = torch._foreach_norm(tensors, float("inf"))
            finite_flags_by_device.setdefault(device, []).append(
                torch.isfinite(torch.stack(list(infinity_norms))).all()
            )
    for device, device_tensors in tensors_by_device.items():
        device_flags = finite_flags_by_device.get(device, [])
        aggregate_finite = (
            torch.stack(device_flags).all()
            if device_flags
            else torch.tensor(True, device=device)
        )
        if _finite_scalar_to_bool(aggregate_finite):
            continue
        for name, value in device_tensors:
            if not _finite_scalar_to_bool(torch.all(torch.isfinite(value))):
                raise FloatingPointError(
                    f"Graph-KBE {phase} model state is nonfinite: {name}"
                )


def _validated_probability_vector(
    values: Any, *, name: str, expected_size: int
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (int(expected_size),):
        raise RuntimeError(f"{name} probability vector has the wrong shape")
    if not np.all(np.isfinite(array)):
        raise FloatingPointError(f"{name} probabilities are nonfinite")
    if np.any((array < 0.0) | (array > 1.0)):
        raise FloatingPointError(
            f"{name} probabilities are outside the closed unit interval"
        )
    return array


def _fit_graph_candidate_fold_impl(
    dataset: Mapping[str, Any],
    *,
    train_paths: np.ndarray,
    validation_paths: np.ndarray,
    candidate: Mapping[str, Any],
    model_seed: int,
    training: Mapping[str, Any],
    device: str,
    dataset_already_validated: bool = False,
    _fit_tracker: Any | None = None,
    _fit_id: str | None = None,
) -> dict[str, Any]:
    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    train_ids = np.unique(_integer_path_ids(train_paths))
    validation_ids = np.unique(_integer_path_ids(validation_paths))
    if set(train_ids.tolist()) & set(validation_ids.tolist()):
        raise ValueError("Graph-KBE fold has whole-path leakage")
    all_paths = set(np.unique(np.asarray(dataset["path_ids"], dtype=np.int64)).tolist())
    if set(train_ids.tolist()) | set(validation_ids.tolist()) != all_paths:
        raise ValueError("Graph-KBE fold must partition every development path")
    path_outcomes = np.asarray(dataset["path_outcomes"], dtype=np.float64)
    for name, ids in (("training", train_ids), ("validation", validation_ids)):
        if np.unique(path_outcomes[ids]).size != 2:
            raise ValueError(f"Graph-KBE {name} fold lacks both endpoint outcomes")
    candidate_value = _normalize_candidate(candidate)
    training_value = _normalize_training(training)
    seed = int(model_seed)
    if seed < 0:
        raise ValueError("Graph-KBE model seed must be nonnegative")

    import torch

    from .full_state_graph_model import FullStateGraphCommittor

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = FullStateGraphCommittor(training_value["model_config"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_value["learning_rate"],
        weight_decay=training_value["weight_decay"],
    )
    evaluation_batch_paths = training_value["batch_paths"]
    initial_evaluation = _predict_graph_rows_for_paths(
        model,
        dataset,
        validation_ids,
        batch_paths=evaluation_batch_paths,
        device=device,
    )
    initial_prediction = initial_evaluation["predictions"]
    initial_brier = _path_balanced_brier_numpy(
        initial_prediction,
        initial_evaluation["outcomes"],
        initial_evaluation["path_ids"],
    )
    best_brier = math.inf
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, float] = {}
    best_prediction: np.ndarray | None = None
    best_row_indices: np.ndarray | None = None
    initial_row_indices = np.asarray(
        initial_evaluation["row_indices"], dtype=np.int64
    )
    stale = 0
    epochs_run = 0
    for epoch_index in range(training_value["maximum_epochs"]):
        epochs_run = epoch_index + 1
        shuffled = train_ids.copy()
        np.random.default_rng(seed + epoch_index).shuffle(shuffled)
        model.train()
        for start in range(0, shuffled.size, training_value["batch_paths"]):
            batch_paths = shuffled[start : start + training_value["batch_paths"]]
            train_batch = _loss_batch_for_paths(dataset, batch_paths)
            optimizer.zero_grad(set_to_none=True)
            losses = full_state_graph_kbe_losses(
                model,
                train_batch,
                lambda_kbe=candidate_value["lambda_kbe"],
                lambda_interface=candidate_value["lambda_interface"],
                compute_diagnostics=bool(
                    candidate_value["lambda_kbe"]
                    or candidate_value["lambda_interface"]
                ),
            )
            losses.total.backward()
            _clip_finite_loss_and_gradients(
                model,
                losses.total,
                training_value["gradient_clip_norm"],
                phase="candidate-fold",
                loss_error_message=(
                    "Graph-KBE training loss is nonfinite"
                ),
            )
            optimizer.step()
            if _fit_tracker is not None and _fit_id is not None:
                _fit_tracker.optimizer_step(
                    _fit_id,
                    path_exposures=int(batch_paths.size),
                    row_exposures=int(
                        np.asarray(train_batch["outcomes"]).size
                    ),
                )
            _require_finite_model_state(model, phase="candidate-fold")
        validation_evaluation = _evaluate_graph_candidate_paths(
            model,
            dataset,
            validation_ids,
            candidate=candidate_value,
            batch_paths=evaluation_batch_paths,
            device=device,
        )
        prediction = np.asarray(
            validation_evaluation["validation_predictions"], dtype=np.float64
        )
        validation_row_indices = np.asarray(
            validation_evaluation["validation_row_indices"], dtype=np.int64
        )
        if not np.array_equal(validation_row_indices, initial_row_indices):
            raise RuntimeError(
                "Graph-KBE validation row order changed during fold training"
            )
        brier = float(validation_evaluation["validation_brier"])
        metric_values = {
            "validation_brier": brier,
            "raw_residual_mse": float(
                validation_evaluation["raw_residual_mse"]
            ),
            "normalized_kbe_mse": float(
                validation_evaluation["normalized_kbe_mse"]
            ),
            "interface_mse": float(validation_evaluation["interface_mse"]),
            "boundary_mse": float(validation_evaluation["boundary_mse"]),
            "calibration_gap": float(validation_evaluation["calibration_gap"]),
        }
        if not all(math.isfinite(value) for value in metric_values.values()):
            raise FloatingPointError("Graph-KBE validation metrics are nonfinite")
        if brier < best_brier:
            best_brier = brier
            best_epoch = epoch_index + 1
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_metrics = metric_values
            best_prediction = prediction.copy()
            best_row_indices = validation_row_indices.copy()
            stale = 0
        else:
            stale += 1
        if _fit_tracker is not None and _fit_id is not None:
            _fit_tracker.epoch_complete(_fit_id)
        if (
            training_value["patience"] > 0
            and epochs_run >= training_value["minimum_epochs"]
            and stale >= training_value["patience"]
        ):
            break
    if (
        best_state is None
        or best_prediction is None
        or best_row_indices is None
    ):
        raise RuntimeError("Graph-KBE fold did not produce a finite checkpoint")
    model.load_state_dict(best_state, strict=True)
    train_climatology = float(np.mean(path_outcomes[train_ids]))
    validation_outcomes = np.asarray(
        initial_evaluation["outcomes"], dtype=np.float64
    )
    climatology_brier = _path_balanced_brier_numpy(
        np.full(validation_outcomes.size, train_climatology, dtype=np.float64),
        validation_outcomes,
        np.asarray(initial_evaluation["path_ids"], dtype=np.int64),
    )
    brier_skill = 1.0 - best_brier / max(climatology_brier, 1e-15)
    return {
        "candidate_id": candidate_value["id"],
        "model_seed": seed,
        "train_paths": train_ids,
        "validation_paths": validation_ids,
        "validation_outcomes": np.unique(path_outcomes[validation_ids]),
        "best_epoch_one_based": best_epoch,
        "epochs_run": epochs_run,
        "initial_validation_brier": initial_brier,
        **best_metrics,
        "brier_skill": float(brier_skill),
        "finite": True,
        "validation_predictions": best_prediction,
        "validation_row_indices": best_row_indices,
        "validation_batch_paths": evaluation_batch_paths,
        "training_improved_from_initialization": bool(best_brier < initial_brier),
        "model": model,
        "training": training_value,
    }


def fit_graph_candidate_fold(
    dataset: Mapping[str, Any],
    *,
    train_paths: np.ndarray,
    validation_paths: np.ndarray,
    candidate: Mapping[str, Any],
    model_seed: int,
    training: Mapping[str, Any],
    device: str,
    dataset_already_validated: bool = False,
    fit_tracker: Any | None = None,
    fit_id: str | None = None,
) -> dict[str, Any]:
    if (fit_tracker is None) != (fit_id is None):
        raise ValueError("Graph-KBE fold tracker and fit ID must be supplied together")
    if fit_tracker is None:
        return _fit_graph_candidate_fold_impl(
            dataset,
            train_paths=train_paths,
            validation_paths=validation_paths,
            candidate=candidate,
            model_seed=model_seed,
            training=training,
            device=device,
            dataset_already_validated=dataset_already_validated,
        )
    normalized_fit_id = str(fit_id)
    fit_tracker.start(normalized_fit_id)
    try:
        result = _fit_graph_candidate_fold_impl(
            dataset,
            train_paths=train_paths,
            validation_paths=validation_paths,
            candidate=candidate,
            model_seed=model_seed,
            training=training,
            device=device,
            dataset_already_validated=dataset_already_validated,
            _fit_tracker=fit_tracker,
            _fit_id=normalized_fit_id,
        )
        fit_tracker.complete(normalized_fit_id)
    except Exception as error:
        fit_tracker.fail(normalized_fit_id, error)
        raise
    return result


def _fit_graph_ensemble_member(
    dataset: Mapping[str, Any],
    *,
    candidate_value: Mapping[str, Any],
    training_value: Mapping[str, Any],
    all_paths: np.ndarray,
    seed: int,
    epochs: int,
    device: str,
    fit_tracker: Any | None,
    fit_id: str | None,
    phase: str,
    prefetch_batches: bool = False,
    initial_state_dict: Mapping[str, Any] | None = None,
) -> Any:
    import torch

    from .full_state_graph_model import FullStateGraphCommittor

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = FullStateGraphCommittor(training_value["model_config"]).to(device)
    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict, strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_value["learning_rate"],
        weight_decay=training_value["weight_decay"],
    )
    for epoch_index in range(epochs):
        shuffled = all_paths.copy()
        np.random.default_rng(seed + epoch_index).shuffle(shuffled)
        model.train()
        for current_paths, batch, prepared_graph_arrays in _iter_loss_batches(
            dataset,
            shuffled,
            batch_paths=training_value["batch_paths"],
            prefetch_batches=prefetch_batches,
        ):
            optimizer.zero_grad(set_to_none=True)
            losses = full_state_graph_kbe_losses(
                model,
                batch,
                lambda_kbe=candidate_value["lambda_kbe"],
                lambda_interface=candidate_value["lambda_interface"],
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
                phase=phase,
                loss_error_message=(
                    f"Graph-KBE {phase} loss is nonfinite"
                ),
            )
            optimizer.step()
            if fit_tracker is not None and fit_id is not None:
                fit_tracker.optimizer_step(
                    fit_id,
                    path_exposures=int(current_paths.size),
                    row_exposures=int(np.asarray(batch["outcomes"]).size),
                )
            _require_finite_model_state(model, phase=phase)
        if fit_tracker is not None and fit_id is not None:
            fit_tracker.epoch_complete(fit_id)
    model.eval()
    _require_finite_model_state(model, phase=phase)
    setattr(model, "graph_kbe_seed", seed)
    setattr(model, "graph_kbe_epoch_count", epochs)
    setattr(model, "graph_kbe_candidate_id", candidate_value["id"])
    return model


def fit_graph_candidate_fixed_epoch_fold(
    dataset: Mapping[str, Any],
    *,
    train_paths: np.ndarray,
    evaluation_paths: np.ndarray,
    candidate: Mapping[str, Any],
    model_seed: int,
    training: Mapping[str, Any],
    epoch_count: int,
    device: str,
    dataset_already_validated: bool = False,
    fit_tracker: Any | None = None,
    fit_id: str | None = None,
) -> dict[str, Any]:
    """Fit for a prespecified epoch count, then evaluate an untouched fold."""

    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    train_ids = np.unique(_integer_path_ids(train_paths))
    evaluation_ids = np.unique(_integer_path_ids(evaluation_paths))
    if set(train_ids.tolist()) & set(evaluation_ids.tolist()):
        raise ValueError("fixed-epoch Graph-KBE fold has whole-path leakage")
    all_paths = set(
        np.unique(
            np.asarray(dataset["path_ids"], dtype=np.int64)
        ).tolist()
    )
    if set(train_ids.tolist()) | set(evaluation_ids.tolist()) != all_paths:
        raise ValueError(
            "fixed-epoch Graph-KBE fold must partition every path"
        )
    path_outcomes = np.asarray(dataset["path_outcomes"], dtype=np.float64)
    for name, ids in (
        ("training", train_ids),
        ("evaluation", evaluation_ids),
    ):
        if np.unique(path_outcomes[ids]).size != 2:
            raise ValueError(
                f"fixed-epoch Graph-KBE {name} fold lacks both outcomes"
            )
    candidate_value = _normalize_candidate(candidate)
    training_value = _normalize_training(training)
    epochs = int(epoch_count)
    if epochs <= 0 or epochs > training_value["maximum_epochs"]:
        raise ValueError(
            "fixed-epoch Graph-KBE epoch_count is outside the frozen range"
        )
    seed = int(model_seed)
    if seed < 0:
        raise ValueError("fixed-epoch Graph-KBE seed must be nonnegative")
    if (fit_tracker is None) != (fit_id is None):
        raise ValueError(
            "fixed-epoch Graph-KBE tracker and fit ID must be supplied together"
        )
    normalized_fit_id = str(fit_id) if fit_id is not None else None
    if fit_tracker is not None and normalized_fit_id is not None:
        fit_tracker.start(normalized_fit_id)
    try:
        model = _fit_graph_ensemble_member(
            dataset,
            candidate_value=candidate_value,
            training_value=training_value,
            all_paths=train_ids,
            seed=seed,
            epochs=epochs,
            device=device,
            fit_tracker=fit_tracker,
            fit_id=normalized_fit_id,
            phase="fixed-epoch-fold",
        )
        evaluation = _evaluate_graph_candidate_paths(
            model,
            dataset,
            evaluation_ids,
            candidate=candidate_value,
            batch_paths=training_value["batch_paths"],
            device=device,
        )
        if fit_tracker is not None and normalized_fit_id is not None:
            fit_tracker.complete(normalized_fit_id)
    except Exception as error:
        if fit_tracker is not None and normalized_fit_id is not None:
            fit_tracker.fail(normalized_fit_id, error)
        raise
    evaluation_predictions = np.asarray(
        evaluation["validation_predictions"], dtype=np.float64
    )
    evaluation_path_ids = np.asarray(
        evaluation["validation_path_ids"], dtype=np.int64
    )
    evaluation_outcomes = np.asarray(
        evaluation["validation_outcomes_by_row"], dtype=np.float64
    )
    train_climatology = float(np.mean(path_outcomes[train_ids]))
    climatology_brier = _path_balanced_brier_numpy(
        np.full(
            evaluation_outcomes.size,
            train_climatology,
            dtype=np.float64,
        ),
        evaluation_outcomes,
        evaluation_path_ids,
    )
    evaluation_brier = float(evaluation["validation_brier"])
    return {
        "candidate_id": candidate_value["id"],
        "model_seed": seed,
        "train_paths": train_ids,
        "evaluation_paths": evaluation_ids,
        "evaluation_outcomes": np.unique(path_outcomes[evaluation_ids]),
        "fixed_epoch_count": epochs,
        "epoch_rule": "fixed_before_evaluation",
        "evaluation_predictions": evaluation_predictions,
        "evaluation_row_indices": np.asarray(
            evaluation["validation_row_indices"], dtype=np.int64
        ),
        "evaluation_path_ids": evaluation_path_ids,
        "evaluation_outcomes_by_row": evaluation_outcomes,
        "evaluation_brier": evaluation_brier,
        "raw_residual_mse": float(evaluation["raw_residual_mse"]),
        "normalized_kbe_mse": float(
            evaluation["normalized_kbe_mse"]
        ),
        "interface_mse": float(evaluation["interface_mse"]),
        "boundary_mse": float(evaluation["boundary_mse"]),
        "calibration_gap": float(evaluation["calibration_gap"]),
        "brier_skill": float(
            1.0 - evaluation_brier / max(climatology_brier, 1e-15)
        ),
        "finite": True,
        "model": model,
        "training": training_value,
    }


def fit_graph_ensemble_full(
    dataset: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any],
    model_seeds: Sequence[int],
    epoch_count: int,
    device: str,
    dataset_already_validated: bool = False,
    fit_tracker: Any | None = None,
    fit_id_prefix: str | None = None,
) -> list[Any]:
    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    candidate_value = _normalize_candidate(candidate)
    training_value = _normalize_training(candidate_value.get("training", {}))
    seeds = tuple(int(value) for value in model_seeds)
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(value < 0 for value in seeds):
        raise ValueError("final Graph-KBE ensemble requires three unique model seeds")
    epochs = int(epoch_count)
    if epochs <= 0 or epochs > training_value["maximum_epochs"]:
        raise ValueError("final Graph-KBE epoch_count is outside the frozen range")

    all_paths = np.unique(np.asarray(dataset["path_ids"], dtype=np.int64))
    if (fit_tracker is None) != (fit_id_prefix is None):
        raise ValueError(
            "final Graph-KBE tracker and fit-ID prefix must be supplied together"
        )
    if fit_id_prefix is not None and str(fit_id_prefix) not in {
        "final/selected",
        "final/endpoint",
    }:
        raise ValueError("final Graph-KBE fit-ID prefix is not frozen")
    models: list[Any] = []
    for seed in seeds:
        fit_id = (
            f"{fit_id_prefix}/seed={seed}"
            if fit_id_prefix is not None
            else None
        )
        if fit_tracker is not None and fit_id is not None:
            fit_tracker.start(fit_id)
        try:
            model = _fit_graph_ensemble_member(
                dataset,
                candidate_value=candidate_value,
                training_value=training_value,
                all_paths=all_paths,
                seed=seed,
                epochs=epochs,
                device=device,
                fit_tracker=fit_tracker,
                fit_id=fit_id,
                phase="final-refit",
            )
            if fit_tracker is not None and fit_id is not None:
                fit_tracker.complete(fit_id)
        except Exception as error:
            if fit_tracker is not None and fit_id is not None:
                fit_tracker.fail(fit_id, error)
            raise
        models.append(model)
    return models


def predict_graph_ensemble(
    models: Sequence[Any],
    dataset: Mapping[str, Any],
    *,
    batch_paths: int,
    device: str,
    dataset_already_validated: bool = False,
) -> np.ndarray:
    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    model_list = list(models)
    if len(model_list) != 3:
        raise ValueError("Graph-KBE predictor requires the frozen three-model ensemble")
    paths = np.unique(np.asarray(dataset["path_ids"], dtype=np.int64))
    expected_rows = np.arange(int(dataset["row_count"]), dtype=np.int64)
    member_predictions: list[np.ndarray] = []
    for member_index, model in enumerate(model_list):
        evaluation = _predict_graph_rows_for_paths(
            model,
            dataset,
            paths,
            batch_paths=int(batch_paths),
            device=device,
        )
        if not np.array_equal(evaluation["row_indices"], expected_rows):
            raise RuntimeError("Graph-KBE ensemble prediction row order changed")
        member_predictions.append(
            _validated_probability_vector(
                evaluation["predictions"],
                name=f"Graph-KBE ensemble member {member_index}",
                expected_size=int(dataset["row_count"]),
            )
        )
    predictions = np.vstack(member_predictions)
    return _validated_probability_vector(
        np.mean(predictions, axis=0, dtype=np.float64),
        name="Graph-KBE ensemble mean",
        expected_size=int(dataset["row_count"]),
    )


def predict_graph_ensemble_for_paths(
    models: Sequence[Any],
    dataset: Mapping[str, Any],
    paths: Any,
    *,
    batch_paths: int,
    device: str,
    dataset_already_validated: bool = False,
) -> dict[str, np.ndarray]:
    """Predict the frozen three-model ensemble on selected whole paths."""

    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    model_list = list(models)
    if len(model_list) != 3:
        raise ValueError(
            "Graph-KBE predictor requires the frozen three-model ensemble"
        )
    selected_paths = np.unique(_integer_path_ids(paths))
    dataset_paths = np.asarray(dataset["path_ids"], dtype=np.int64)
    if np.any(~np.isin(selected_paths, np.unique(dataset_paths))):
        raise ValueError("Graph-KBE evaluation path is outside the dataset")
    expected_rows = np.flatnonzero(
        np.isin(dataset_paths, selected_paths)
    ).astype(np.int64)
    if expected_rows.size == 0:
        raise ValueError("Graph-KBE evaluation rows are empty")
    expected_outcomes = np.asarray(
        dataset["outcomes"], dtype=np.float64
    )[expected_rows]
    member_predictions: list[np.ndarray] = []
    for member_index, model in enumerate(model_list):
        evaluation = _predict_graph_rows_for_paths(
            model,
            dataset,
            selected_paths,
            batch_paths=int(batch_paths),
            device=device,
        )
        if (
            not np.array_equal(evaluation["row_indices"], expected_rows)
            or not np.array_equal(
                evaluation["path_ids"], dataset_paths[expected_rows]
            )
            or not np.array_equal(
                evaluation["outcomes"], expected_outcomes
            )
        ):
            raise RuntimeError(
                "Graph-KBE path-subset prediction alignment changed"
            )
        member_predictions.append(
            _validated_probability_vector(
                evaluation["predictions"],
                name=f"Graph-KBE path-subset member {member_index}",
                expected_size=int(expected_rows.size),
            )
        )
    predictions = _validated_probability_vector(
        np.mean(np.vstack(member_predictions), axis=0, dtype=np.float64),
        name="Graph-KBE path-subset ensemble mean",
        expected_size=int(expected_rows.size),
    )
    return {
        "predictions": predictions,
        "row_indices": expected_rows,
        "path_ids": dataset_paths[expected_rows].copy(),
        "outcomes": expected_outcomes.copy(),
    }


def _loss_batch_arrays(batch: Mapping[str, Any]) -> dict[str, Any]:
    graphs_already_validated = (
        batch.get("_prevalidated_graph_batch_token")
        is _PREVALIDATED_GRAPH_BATCH_TOKEN
    )
    current_graphs = tuple(batch.get("current_graphs", ()))
    successor_graphs = tuple(batch.get("successor_graphs", ()))
    row_count = len(current_graphs)
    event_count = len(successor_graphs)
    if row_count == 0:
        raise ValueError("Graph-KBE loss requires at least one current graph")
    if not graphs_already_validated:
        for graph in (*current_graphs, *successor_graphs):
            validate_full_state_graph(graph)
    row_times = np.asarray(batch.get("row_times", []), dtype=np.float64).reshape(-1)
    terminal_times = np.asarray(
        batch.get("terminal_times", []), dtype=np.float64
    ).reshape(-1)
    path_ids = _integer_path_ids(batch.get("path_ids", []))
    outcomes = np.asarray(batch.get("outcomes", []), dtype=np.float64).reshape(-1)
    if any(value.size != row_count for value in (row_times, terminal_times, path_ids, outcomes)):
        raise ValueError("Graph-KBE loss current-row arrays are misaligned")
    if not np.all(np.isfinite(row_times)) or not np.all(np.isfinite(terminal_times)):
        raise ValueError("Graph-KBE loss times must be finite")
    if np.any(terminal_times <= 0.0) or np.any(row_times > terminal_times + _TIME_TOLERANCE):
        raise ValueError("Graph-KBE loss terminal times are invalid")
    if not np.all(np.isfinite(outcomes)) or np.any((outcomes < 0.0) | (outcomes > 1.0)):
        raise ValueError("Graph-KBE loss outcomes must lie in [0, 1]")
    event_offsets = _validate_offsets(
        batch.get("event_offsets", []),
        expected_size=row_count + 1,
        label="loss event",
    )
    if int(event_offsets[-1]) != event_count:
        raise ValueError("Graph-KBE loss event offsets differ from successors")
    event_row = np.asarray(batch.get("event_row", []), dtype=np.int64).reshape(-1)
    rates = np.asarray(batch.get("rates", []), dtype=np.float64).reshape(-1)
    if event_row.size != event_count or rates.size != event_count:
        raise ValueError("Graph-KBE loss event arrays are misaligned")
    expected_event_row = np.repeat(
        np.arange(row_count, dtype=np.int64), np.diff(event_offsets)
    )
    if not np.array_equal(event_row, expected_event_row):
        raise ValueError("Graph-KBE loss event-row ownership is invalid")
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0.0):
        raise ValueError("Graph-KBE loss rates must be finite and positive")
    for row_index, graph in enumerate(current_graphs):
        if not math.isclose(
            graph.state_t, row_times[row_index], rel_tol=0.0, abs_tol=_TIME_TOLERANCE
        ):
            raise ValueError("Graph-KBE current graph time differs from row time")
    for event_index, graph in enumerate(successor_graphs):
        if not math.isclose(
            graph.state_t,
            row_times[event_row[event_index]],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError("Graph-KBE successor graph time differs from row time")

    interface_pre = tuple(batch.get("interface_pre_graphs", ()))
    interface_post = tuple(batch.get("interface_post_graphs", ()))
    interface_count = len(interface_pre)
    if len(interface_post) != interface_count:
        raise ValueError("Graph-KBE loss interface graph counts differ")
    if not graphs_already_validated:
        for graph in (*interface_pre, *interface_post):
            validate_full_state_graph(graph)
    interface_times = np.asarray(
        batch.get("interface_times", np.zeros(interface_count)), dtype=np.float64
    ).reshape(-1)
    interface_path_ids = np.asarray(
        batch.get("interface_path_ids", np.zeros(interface_count)), dtype=np.int64
    ).reshape(-1)
    interface_terminal_mask = np.asarray(
        batch.get("interface_terminal_mask", np.zeros(interface_count)),
        dtype=np.uint8,
    ).reshape(-1)
    interface_targets = np.asarray(
        batch.get("interface_targets", np.zeros(interface_count)), dtype=np.float64
    ).reshape(-1)
    if any(
        value.size != interface_count
        for value in (
            interface_times,
            interface_path_ids,
            interface_terminal_mask,
            interface_targets,
        )
    ):
        raise ValueError("Graph-KBE loss interface arrays are misaligned")
    if not np.all(np.isfinite(interface_times)) or not np.all(
        np.isfinite(interface_targets)
    ):
        raise ValueError("Graph-KBE loss interface arrays must be finite")
    if np.any((interface_terminal_mask != 0) & (interface_terminal_mask != 1)):
        raise ValueError("Graph-KBE interface terminal mask must contain zero or one")
    for index, (pre_graph, post_graph) in enumerate(zip(interface_pre, interface_post)):
        if not math.isclose(
            pre_graph.state_t,
            interface_times[index],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ) or not math.isclose(
            post_graph.state_t,
            interface_times[index],
            rel_tol=0.0,
            abs_tol=_TIME_TOLERANCE,
        ):
            raise ValueError("Graph-KBE interface graph time differs from interface time")
    return {
        # At this point the input graphs were either checked above or arrived
        # through the process-local verified-dataset token.  Tensor batching
        # can therefore reuse that result within this loss call.
        "graphs_already_validated": True,
        "times_already_validated": True,
        "current_graphs": current_graphs,
        "successor_graphs": successor_graphs,
        "row_times": row_times,
        "terminal_times": terminal_times,
        "path_ids": path_ids,
        "outcomes": outcomes,
        "event_offsets": event_offsets,
        "event_row": event_row,
        "rates": rates,
        "interface_pre_graphs": interface_pre,
        "interface_post_graphs": interface_post,
        "interface_times": interface_times,
        "interface_path_ids": interface_path_ids,
        "interface_terminal_mask": interface_terminal_mask,
        "interface_targets": interface_targets,
    }


def _prepare_loss_batch_graph_arrays(
    batch: Mapping[str, Any],
) -> _PreparedLossGraphArrays:
    """Validate and CPU-collate all graph groups before the GPU needs them."""

    data = _loss_batch_arrays(batch)
    from .full_state_graph_model import (
        _GRAPHS_VALIDATION_TOKEN,
        _collate_full_state_graph_arrays,
    )

    def collate(graphs: Sequence[FullStateGraph]) -> Any | None:
        if not graphs:
            return None
        return _collate_full_state_graph_arrays(
            graphs,
            _graphs_validation_token=_GRAPHS_VALIDATION_TOKEN,
        )

    return _PreparedLossGraphArrays(
        guard=_PREPARED_LOSS_GRAPH_ARRAYS_TOKEN,
        batch_id=id(batch),
        batch_binding=_prepared_loss_batch_binding(batch),
        validated_arrays=MappingProxyType(data),
        current=collate(data["current_graphs"]),
        successor=collate(data["successor_graphs"]),
        interface_pre=collate(data["interface_pre_graphs"]),
        interface_post=collate(data["interface_post_graphs"]),
    )


def _validated_prepared_loss_graph_arrays(
    batch: Mapping[str, Any],
    prepared: Any,
) -> _PreparedLossGraphArrays:
    if (
        not isinstance(prepared, _PreparedLossGraphArrays)
        or prepared.guard is not _PREPARED_LOSS_GRAPH_ARRAYS_TOKEN
        or prepared.batch_id != id(batch)
        or prepared.batch_binding != _prepared_loss_batch_binding(batch)
        or not isinstance(prepared.validated_arrays, Mapping)
        or prepared.current is None
    ):
        raise ValueError("prepared Graph-KBE loss array binding is invalid")
    return prepared


def full_state_graph_kbe_losses(
    model: Any,
    batch: Mapping[str, Any],
    *,
    lambda_kbe: float,
    lambda_interface: float,
    create_parameter_graph: bool = True,
    compute_diagnostics: bool = True,
    _prepared_graph_arrays: Any | None = None,
) -> GraphKbeLosses:
    """Compute path-balanced endpoint, KBE, interface, and boundary losses."""

    kbe_weight = float(lambda_kbe)
    interface_weight = float(lambda_interface)
    if not math.isfinite(kbe_weight) or kbe_weight < 0.0:
        raise ValueError("lambda_kbe must be finite and nonnegative")
    if not math.isfinite(interface_weight) or interface_weight < 0.0:
        raise ValueError("lambda_interface must be finite and nonnegative")
    prepared = (
        None
        if _prepared_graph_arrays is None
        else _validated_prepared_loss_graph_arrays(
            batch, _prepared_graph_arrays
        )
    )
    data = (
        _loss_batch_arrays(batch)
        if prepared is None
        else prepared.validated_arrays
    )

    import torch

    from .full_state_graph_model import (
        _FINITE_TIME_VALIDATION_TOKEN,
        _GRAPHS_VALIDATION_TOKEN,
        _SEGMENT_IDS_VALIDATION_TOKEN,
        batch_full_state_graphs,
        deterministic_segment_sum,
        _tensorize_collated_full_state_graph_arrays,
    )

    def tensorize_graphs(
        name: str,
        graphs: Sequence[FullStateGraph],
        *,
        device: Any,
    ) -> Any:
        if prepared is not None:
            collated = getattr(prepared, name)
            if collated is None:
                raise ValueError("prepared Graph-KBE graph group is absent")
            return _tensorize_collated_full_state_graph_arrays(
                collated,
                device=device,
            )
        return batch_full_state_graphs(
            graphs,
            device=device,
            _graphs_validation_token=(
                _GRAPHS_VALIDATION_TOKEN
                if data["graphs_already_validated"]
                else None
            ),
        )
    finite_time_validation_kwargs = (
        _finite_time_validation_kwargs(model, _FINITE_TIME_VALIDATION_TOKEN)
        if data["times_already_validated"]
        else {}
    )

    if not bool(compute_diagnostics):
        if kbe_weight != 0.0 or interface_weight != 0.0:
            raise ValueError(
                "Graph-KBE fast endpoint loss requires zero diagnostic weights"
            )
        if not callable(model):
            raise ValueError("Graph-KBE endpoint loss model must be callable")
        try:
            first_parameter = next(model.parameters())
            device = first_parameter.device
        except (AttributeError, StopIteration):
            device = torch.device("cpu")
        current_time = torch.as_tensor(
            data["row_times"], dtype=torch.float64, device=device
        )
        with torch.enable_grad():
            current_h = model(
                tensorize_graphs(
                    "current",
                    data["current_graphs"],
                    device=device,
                ),
                current_time,
                **finite_time_validation_kwargs,
            ).to(dtype=torch.float64)
        outcome_tensor = torch.as_tensor(
            data["outcomes"], dtype=torch.float64, device=device
        )
        weight_tensor = torch.as_tensor(
            path_balanced_row_weights(data["path_ids"]),
            dtype=torch.float64,
            device=device,
        )
        brier = torch.sum(weight_tensor * (current_h - outcome_tensor).square())
        calibration_gap = torch.abs(
            torch.sum(weight_tensor * current_h)
            - torch.sum(weight_tensor * outcome_tensor)
        )
        zero = current_h.sum() * 0.0
        return GraphKbeLosses(
            total=brier,
            brier=brier,
            normalized_kbe_mse=zero,
            raw_kbe_mse=zero,
            interface_mse=zero,
            boundary_mse=zero,
            calibration_gap=calibration_gap,
            raw_residual=torch.zeros_like(current_h),
        )

    exact_lookup = callable(getattr(model, "value_and_derivative", None))
    if exact_lookup:
        device = torch.device("cpu")

        def exact_values(
            graphs: Sequence[FullStateGraph],
            times: np.ndarray,
            *,
            derivative: bool,
        ) -> tuple[Any, Any]:
            graph_list = list(graphs)
            values = np.zeros(len(graph_list), dtype=np.float64)
            derivatives = np.zeros(len(graph_list), dtype=np.float64)
            lookup_indices = [
                index
                for index, graph in enumerate(graph_list)
                if not graph.terminal_processed and not graph.absorbing_failure
            ]
            for index, graph in enumerate(graph_list):
                if graph.terminal_processed:
                    values[index] = float(graph.terminal_target)
                elif graph.absorbing_failure:
                    values[index] = 0.0
            if lookup_indices:
                hashes = [graph_list[index].canonical_sha256 for index in lookup_indices]
                lookup_times = np.asarray(times, dtype=np.float64)[lookup_indices]
                lookup_value, lookup_derivative = model.value_and_derivative(
                    hashes, lookup_times
                )
                values[lookup_indices] = np.asarray(
                    lookup_value, dtype=np.float64
                ).reshape(-1)
                if derivative:
                    derivatives[lookup_indices] = np.asarray(
                        lookup_derivative, dtype=np.float64
                    ).reshape(-1)
            return (
                torch.as_tensor(values, dtype=torch.float64, device=device),
                torch.as_tensor(derivatives, dtype=torch.float64, device=device),
            )

        current_h, time_derivative = exact_values(
            data["current_graphs"], data["row_times"], derivative=True
        )
        if data["successor_graphs"]:
            successor_times = data["row_times"][data["event_row"]]
            successor_h, _ = exact_values(
                data["successor_graphs"], successor_times, derivative=False
            )
        else:
            successor_h = torch.zeros(0, dtype=torch.float64, device=device)

        interface_count = len(data["interface_pre_graphs"])
        interface_pre_h = torch.zeros(
            interface_count, dtype=torch.float64, device=device
        )
        interface_post_h = torch.zeros_like(interface_pre_h)
        terminal_mask_np = data["interface_terminal_mask"].astype(bool)
        nonterminal_indices = np.flatnonzero(~terminal_mask_np)
        if nonterminal_indices.size:
            if not callable(getattr(model, "interface_values", None)):
                raise ValueError(
                    "exact lookup adapter must expose interface_values for "
                    "deterministic interface rows"
                )
            pre_hashes = [
                data["interface_pre_graphs"][int(index)].canonical_sha256
                for index in nonterminal_indices
            ]
            post_hashes = [
                data["interface_post_graphs"][int(index)].canonical_sha256
                for index in nonterminal_indices
            ]
            pre_value, post_value = model.interface_values(
                pre_hashes,
                post_hashes,
                data["interface_times"][nonterminal_indices],
            )
            index_tensor = torch.as_tensor(
                nonterminal_indices, dtype=torch.long, device=device
            )
            interface_pre_h.index_copy_(
                0,
                index_tensor,
                torch.as_tensor(pre_value, dtype=torch.float64, device=device),
            )
            interface_post_h.index_copy_(
                0,
                index_tensor,
                torch.as_tensor(post_value, dtype=torch.float64, device=device),
            )
        terminal_indices = np.flatnonzero(terminal_mask_np)
        if terminal_indices.size:
            terminal_graphs = [
                data["interface_post_graphs"][int(index)]
                for index in terminal_indices
            ]
            terminal_values, _ = exact_values(
                terminal_graphs,
                data["interface_times"][terminal_indices],
                derivative=False,
            )
            interface_post_h.index_copy_(
                0,
                torch.as_tensor(terminal_indices, dtype=torch.long, device=device),
                terminal_values,
            )
    else:
        if not callable(model):
            raise ValueError("Graph-KBE loss model must be callable")
        try:
            first_parameter = next(model.parameters())
            device = first_parameter.device
        except (AttributeError, StopIteration):
            device = torch.device("cpu")
        retain_parameter_graph = bool(create_parameter_graph)
        with torch.enable_grad():
            current_time = torch.as_tensor(
                data["row_times"], dtype=torch.float64, device=device
            ).clone().detach().requires_grad_(True)
            active_current_h = model(
                tensorize_graphs(
                    "current",
                    data["current_graphs"],
                    device=device,
                ),
                current_time,
                **finite_time_validation_kwargs,
            ).to(dtype=torch.float64)
            time_derivative = torch.autograd.grad(
                active_current_h.sum(),
                current_time,
                create_graph=retain_parameter_graph,
                retain_graph=retain_parameter_graph,
            )[0]
        current_h = (
            active_current_h
            if retain_parameter_graph
            else active_current_h.detach()
        )
        if not retain_parameter_graph:
            time_derivative = time_derivative.detach()
        forward_context = (
            torch.enable_grad() if retain_parameter_graph else torch.no_grad()
        )
        with forward_context:
            if data["successor_graphs"]:
                successor_time = current_time.index_select(
                    0,
                    torch.as_tensor(
                        data["event_row"], dtype=torch.long, device=device
                    ),
                )
                successor_h = model(
                    tensorize_graphs(
                        "successor",
                        data["successor_graphs"],
                        device=device,
                    ),
                    successor_time,
                    **finite_time_validation_kwargs,
                ).to(dtype=torch.float64)
            else:
                successor_h = current_h.new_zeros((0,))
            if data["interface_pre_graphs"]:
                interface_time = torch.as_tensor(
                    data["interface_times"], dtype=torch.float64, device=device
                )
                interface_pre_h = model(
                    tensorize_graphs(
                        "interface_pre",
                        data["interface_pre_graphs"],
                        device=device,
                    ),
                    interface_time,
                    **finite_time_validation_kwargs,
                ).to(dtype=torch.float64)
                interface_post_h = model(
                    tensorize_graphs(
                        "interface_post",
                        data["interface_post_graphs"],
                        device=device,
                    ),
                    interface_time,
                    **finite_time_validation_kwargs,
                ).to(dtype=torch.float64)
            else:
                interface_pre_h = current_h.new_zeros((0,))
                interface_post_h = current_h.new_zeros((0,))

    event_row_tensor = torch.as_tensor(
        data["event_row"], dtype=torch.long, device=device
    )
    rate_tensor = torch.as_tensor(data["rates"], dtype=torch.float64, device=device)
    if rate_tensor.numel():
        jump_terms = rate_tensor * (
            successor_h - current_h.index_select(0, event_row_tensor)
        )
    else:
        jump_terms = current_h.new_zeros((0,))
    row_count = current_h.numel()
    # _loss_batch_arrays has already checked exact event ownership and range
    # on the CPU arrays. Repeating those reductions on CUDA would only force
    # device-to-host synchronization before the unchanged stable reduction.
    jump_term = deterministic_segment_sum(
        jump_terms,
        event_row_tensor,
        row_count,
        _segment_ids_validation_token=_SEGMENT_IDS_VALIDATION_TOKEN,
    )
    total_rate = deterministic_segment_sum(
        rate_tensor,
        event_row_tensor,
        row_count,
        _segment_ids_validation_token=_SEGMENT_IDS_VALIDATION_TOKEN,
    )
    raw_residual = time_derivative + jump_term
    terminal_time = torch.as_tensor(
        data["terminal_times"], dtype=torch.float64, device=device
    )
    normalized_residual = raw_residual / (
        terminal_time.reciprocal() + total_rate
    )
    path_id_values = data["path_ids"]

    def path_mean(values: Any, ids: np.ndarray) -> Any:
        if values.numel() == 0:
            return current_h.sum() * 0.0
        unique, inverse = np.unique(ids, return_inverse=True)
        segment_ids = torch.as_tensor(inverse, dtype=torch.long, device=device)
        # np.unique constructs inverse in [0, unique.size), so this internal
        # path can reuse that CPU proof without changing reduction order.
        sums = deterministic_segment_sum(
            values,
            segment_ids,
            unique.size,
            _segment_ids_validation_token=_SEGMENT_IDS_VALIDATION_TOKEN,
        )
        counts = deterministic_segment_sum(
            torch.ones_like(values),
            segment_ids,
            unique.size,
            _segment_ids_validation_token=_SEGMENT_IDS_VALIDATION_TOKEN,
        )
        return (sums / counts.clamp_min(1.0)).mean()

    outcome_tensor = torch.as_tensor(
        data["outcomes"], dtype=torch.float64, device=device
    )
    brier = path_mean((current_h - outcome_tensor).square(), path_id_values)
    raw_kbe_mse = path_mean(raw_residual.square(), path_id_values)
    normalized_kbe_mse = path_mean(
        normalized_residual.square(), path_id_values
    )
    predicted_mean = path_mean(current_h, path_id_values)
    outcome_mean = path_mean(outcome_tensor, path_id_values)
    calibration_gap = torch.abs(predicted_mean - outcome_mean)

    # Branch presence is already known from the validated CPU mask. Testing it
    # there avoids draining the CUDA queue solely to choose the same branch.
    terminal_interface_mask_np = data["interface_terminal_mask"].astype(bool)
    terminal_interface_mask = torch.as_tensor(
        terminal_interface_mask_np,
        dtype=torch.bool,
        device=device,
    )
    nonterminal_interface_mask = ~terminal_interface_mask
    nonterminal_interface_mask_np = ~terminal_interface_mask_np
    if bool(np.any(nonterminal_interface_mask_np)):
        interface_mse = path_mean(
            (
                interface_pre_h[nonterminal_interface_mask]
                - interface_post_h[nonterminal_interface_mask]
            ).square(),
            data["interface_path_ids"][nonterminal_interface_mask_np],
        )
    else:
        interface_mse = current_h.sum() * 0.0
    if bool(np.any(terminal_interface_mask_np)):
        boundary_targets = torch.as_tensor(
            data["interface_targets"][terminal_interface_mask_np],
            dtype=torch.float64,
            device=device,
        )
        boundary_mse = path_mean(
            (
                interface_post_h[terminal_interface_mask] - boundary_targets
            ).square(),
            data["interface_path_ids"][terminal_interface_mask_np],
        )
    else:
        boundary_mse = current_h.sum() * 0.0
    total = (
        brier
        + kbe_weight * normalized_kbe_mse
        + interface_weight * (interface_mse + boundary_mse)
    )
    return GraphKbeLosses(
        total=total,
        brier=brier,
        normalized_kbe_mse=normalized_kbe_mse,
        raw_kbe_mse=raw_kbe_mse,
        interface_mse=interface_mse,
        boundary_mse=boundary_mse,
        calibration_gap=calibration_gap,
        raw_residual=raw_residual,
    )
