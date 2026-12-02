"""Versioned full-state contracts for the calendar-conditioned Graph-KBE reset.

This module is deliberately torch-free.  It owns the audit-state, fixed design
context, path calendar, policy reduction, and canonical hashing boundaries used
by the later tape, graph, and learner layers.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
import hashlib
import json
import math
import re
from typing import Any

import numpy as np


GRAPH_KBE_STATE_SCHEMA = "compact_markov_v3_graph_kbe"
POLICY_REDUCED_STATE_SCHEMA = "policy_reduced_markov_v1"
GRAPH_CONTEXT_SCHEMA = "full_state_graph_context_v1"
PATH_CALENDAR_SCHEMA = "path_calendar_v1"
SUPPORTED_DISPATCH_RULE = "fcfs"
SUPPORTED_TRANSPORT_RULE = "oldest_ready_first"
FULL_STATE_GRAPH_SCHEMA = "full_state_manufacturing_graph_v1"

NODE_TYPES = (
    "global",
    "stage",
    "input_buffer",
    "output_buffer",
    "machine",
    "agv",
    "subclass",
    "job",
)
EDGE_TYPES = (
    "job_to_subclass",
    "subclass_route_stage",
    "machine_to_stage",
    "input_buffer_to_stage",
    "output_buffer_to_stage",
    "job_to_input_buffer",
    "job_to_output_buffer",
    "queue_predecessor",
    "job_to_machine",
    "job_to_agv",
    "agv_source_stage",
    "agv_destination_stage",
    "stage_transport_stage",
)
EDGE_TYPE_NAMES = EDGE_TYPES + tuple(
    f"reverse_{edge_type}" for edge_type in EDGE_TYPES
)
NODE_NUMERIC_FEATURES = (
    "absolute_due_time",
    "absolute_release_time",
    "required_count",
    "completed_count",
    "deadline_snapshot",
    "deadline_processed",
    "capacity",
    "ready_rank",
)
NODE_CATEGORICAL_FEATURES = (
    "identity_0",
    "identity_1",
    "identity_2",
    "class_idx",
    "stage_pos",
    "loc_kind",
    "stage_idx",
    "aux_idx",
    "slot_idx",
    "phase_left",
    "flag",
    "product_idx",
)
EDGE_NUMERIC_FEATURES = (
    "position",
    "queue_kind",
    "segment_idx",
    "phases",
    "rate",
)
GRAPH_NUMERIC_FEATURES = (
    "terminal_time",
    "terminal_target",
    "absorbing_failure",
    "terminal_processed",
    "job_count",
    "stage_count",
    "subclass_count",
    "unreleased_count",
)

_NODE_TYPE_CODE = {name: index for index, name in enumerate(NODE_TYPES)}
_EDGE_TYPE_CODE = {name: index for index, name in enumerate(EDGE_TYPES)}
_NODE_NUMERIC_INDEX = {
    name: index for index, name in enumerate(NODE_NUMERIC_FEATURES)
}
_NODE_CATEGORICAL_INDEX = {
    name: index for index, name in enumerate(NODE_CATEGORICAL_FEATURES)
}

_V2_STATE_SCHEMA = "compact_markov_v2_t0"
_ROW_WIDTH = 10
_INTEGER_ROW_COLUMNS = tuple(range(9))
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_GRAPH_ENCODING_TOKEN_GUARD = object()


@dataclass(frozen=True)
class CanonicalPayload:
    schema_version: str
    payload: dict[str, Any]
    sha256: str


@dataclass(frozen=True)
class PolicyReducedState:
    schema_version: str
    t: float
    jobs: tuple[dict[str, Any], ...]
    n_done: tuple[int, ...]
    deadline_snapshot: tuple[int, ...]
    deadline_processed: tuple[int, ...]
    absorbing_failure: bool
    context_sha256: str


@dataclass(frozen=True)
class FullStateGraph:
    node_key: tuple[str, ...]
    node_type: np.ndarray
    node_numeric: np.ndarray
    node_categorical: np.ndarray
    edge_type: np.ndarray
    edge_index: np.ndarray
    edge_numeric: np.ndarray
    graph_numeric: np.ndarray
    state_t: float
    terminal_t: float
    absorbing_failure: bool
    terminal_processed: bool
    terminal_target: float
    context_sha256: str
    calendar_sha256: str
    canonical_sha256: str


@dataclass(frozen=True)
class _GraphEncodingValidationToken:
    guard: object
    context_id: int
    calendar_id: int
    context_sha256: str
    calendar_sha256: str


def _require_graph_encoding_validation_token(
    token: Any,
    *,
    context: Mapping[str, Any],
    calendar: Mapping[str, Any] | None = None,
) -> None:
    if (
        not isinstance(token, _GraphEncodingValidationToken)
        or token.guard is not _GRAPH_ENCODING_TOKEN_GUARD
        or token.context_id != id(context)
        or token.context_sha256 != str(context.get("sha256", ""))
    ):
        raise ValueError("Graph-KBE static-input validation token is invalid")
    if calendar is not None and (
        token.calendar_id != id(calendar)
        or token.calendar_sha256 != str(calendar.get("sha256", ""))
    ):
        raise ValueError("Graph-KBE calendar validation token is invalid")


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("canonical payload contains a nonfinite float")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"unsupported canonical payload value: {type(value).__name__}")


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        _plain(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _required(value: Any, name: str) -> Any:
    result = _read(value, name, None)
    if result is None:
        raise ValueError(f"missing required Graph-KBE field: {name}")
    return result


def _finite_float(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_int(value: Any, name: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def validate_supported_policy(dispatch_rule: str, transport_rule: str) -> None:
    dispatch = str(dispatch_rule).strip().lower()
    transport = str(transport_rule).strip().lower()
    if dispatch != SUPPORTED_DISPATCH_RULE or transport != SUPPORTED_TRANSPORT_RULE:
        raise ValueError(
            "unsupported Graph-KBE policy: expected fcfs plus "
            f"oldest_ready_first, got {dispatch!r} plus {transport!r}"
        )


def _source_identity(params: Any) -> dict[str, str]:
    config_sha = str(_read(params, "source_config_sha256", "")).strip().lower()
    source_commit = str(_read(params, "source_commit", "")).strip().lower()
    if not config_sha:
        config_sha = str(_read(_read(params, "execution", {}), "source_config_sha256", "")).strip().lower()
    if not source_commit:
        source_commit = str(_read(_read(params, "execution", {}), "source_commit", "")).strip().lower()
    if not _HEX_64.fullmatch(config_sha):
        raise ValueError("source_config_sha256 must be a lowercase 64-hex digest")
    if not _HEX_40.fullmatch(source_commit):
        raise ValueError("source_commit must be a lowercase 40-hex commit")
    return {"config_sha256": config_sha, "source_commit": source_commit}


def _capacity_rows(
    stages: Sequence[str], capacities: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage_idx, stage_id in enumerate(stages):
        raw = capacities[stage_id]
        if raw is None:
            rows.append(
                {
                    "stage_id": stage_id,
                    "stage_idx": stage_idx,
                    "capacity": None,
                    "infinite": True,
                }
            )
            continue
        capacity = int(raw)
        if capacity < 0:
            raise ValueError(f"buffer capacity for {stage_id} must be nonnegative")
        rows.append(
            {
                "stage_id": stage_id,
                "stage_idx": stage_idx,
                "capacity": capacity,
                "infinite": False,
            }
        )
    return rows


def _ph_rows(
    ph_map: Mapping[tuple[str, str], Any],
    *,
    key_names: tuple[str, str],
    order: Mapping[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, spec in ph_map.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("PH maps must use two-element tuple keys")
        first, second = str(key[0]), str(key[1])
        phases = _positive_int(_required(spec, "phases"), "PH phases")
        rate = _finite_float(_required(spec, "rate"), "PH rate")
        if rate <= 0.0:
            raise ValueError("PH rate must be positive")
        rows.append(
            {
                key_names[0]: first,
                key_names[1]: second,
                "kind": str(_read(spec, "kind", "erlang")),
                "phases": phases,
                "rate": rate,
            }
        )
    rows.sort(
        key=lambda row: (
            order.get(str(row[key_names[0]]), len(order)),
            order.get(str(row[key_names[1]]), len(order)),
            str(row[key_names[0]]),
            str(row[key_names[1]]),
        )
    )
    return rows


def build_static_graph_context(params: Any, *, tau_min: float) -> dict[str, Any]:
    stages = [str(stage) for stage in _required(params, "stages")]
    if not stages or len(stages) != len(set(stages)):
        raise ValueError("Graph-KBE stages must be nonempty and unique")
    stage_index = {stage: idx for idx, stage in enumerate(stages)}

    policy = dict(_required(params, "simulation_policy"))
    dispatch_rule = str(policy.get("dispatch_rule", "")).strip().lower()
    transport_rule = str(policy.get("transport_dispatch_rule", "")).strip().lower()
    validate_supported_policy(dispatch_rule, transport_rule)
    hidden_random = bool(
        policy.get("randomize_transport_order", False)
        or policy.get("randomize_unload_order", False)
        or policy.get("hidden_random_tie_breaker", False)
    )
    if hidden_random:
        raise ValueError("unsupported Graph-KBE policy: hidden random tie breaker")

    stage_cap = dict(_required(params, "stage_cap"))
    input_cap = dict(_required(params, "buf_in_cap"))
    output_cap = dict(_required(params, "buf_out_cap"))
    for name, mapping in (
        ("stage_cap", stage_cap),
        ("buf_in_cap", input_cap),
        ("buf_out_cap", output_cap),
    ):
        missing = [stage for stage in stages if stage not in mapping]
        if missing:
            raise ValueError(f"{name} is missing stages: {missing}")

    machines: list[dict[str, Any]] = []
    machine_id = 0
    machine_capacity_rows: list[dict[str, Any]] = []
    for stage_idx, stage_id in enumerate(stages):
        capacity = _positive_int(stage_cap[stage_id], f"stage capacity {stage_id}")
        machine_capacity_rows.append(
            {"stage_id": stage_id, "stage_idx": stage_idx, "capacity": capacity}
        )
        for local_id in range(capacity):
            machines.append(
                {
                    "machine_id": machine_id,
                    "stage_id": stage_id,
                    "stage_idx": stage_idx,
                    "local_id": local_id,
                }
            )
            machine_id += 1

    agv_capacity = _positive_int(_required(params, "agv_cap"), "agv_cap")
    agvs = [{"agv_id": agv_id} for agv_id in range(agv_capacity)]

    routes: list[dict[str, Any]] = []
    for product_id, route_value in sorted(dict(_required(params, "routes")).items()):
        route = [str(stage) for stage in route_value]
        if not route or any(stage not in stage_index for stage in route):
            raise ValueError(f"route for {product_id} contains an unknown stage")
        routes.append({"product_id": str(product_id), "stages": route})

    segments: list[dict[str, Any]] = []
    for segment_idx, segment in enumerate(_required(params, "transport_segments")):
        if len(segment) != 2:
            raise ValueError("transport segments must contain source and destination")
        source, destination = str(segment[0]), str(segment[1])
        if source not in stage_index or destination not in stage_index:
            raise ValueError("transport segment contains an unknown stage")
        segments.append(
            {
                "segment_idx": segment_idx,
                "source_stage": source,
                "destination_stage": destination,
            }
        )

    subclasses: list[dict[str, Any]] = []
    due_times: list[float] = []
    for subclass_idx, subclass in enumerate(_required(params, "subclasses")):
        product_id = str(_required(subclass, "base_type"))
        start_stage = str(_required(subclass, "start_stage"))
        due_time = _finite_float(_required(subclass, "due_min"), "subclass due_min")
        required_count = int(_required(subclass, "count"))
        if required_count < 0 or start_stage not in stage_index:
            raise ValueError("invalid Graph-KBE subclass contract")
        subclasses.append(
            {
                "subclass_idx": subclass_idx,
                "subclass_id": str(_required(subclass, "name")),
                "product_id": product_id,
                "required_count": required_count,
                "due_time": due_time,
                "start_stage": start_stage,
            }
        )
        due_times.append(due_time)

    declared_c = int(_required(params, "C"))
    if declared_c != len(subclasses):
        raise ValueError("params.C must match the subclass count")

    tau = _finite_float(tau_min, "tau_min")
    horizon = _finite_float(_required(params, "horizon_min"), "horizon_min")
    if horizon <= 0.0:
        raise ValueError("horizon_min must be positive")
    terminal_time = max((due + tau for due in due_times), default=horizon)

    payload: dict[str, Any] = {
        "schema_version": GRAPH_CONTEXT_SCHEMA,
        "stages": [
            {"stage_id": stage_id, "stage_idx": stage_idx}
            for stage_idx, stage_id in enumerate(stages)
        ],
        "transport_segments": segments,
        "machines": machines,
        "agvs": agvs,
        "capacities": {
            "stage_machines": machine_capacity_rows,
            "agv": agv_capacity,
            "input_buffers": _capacity_rows(stages, input_cap),
            "output_buffers": _capacity_rows(stages, output_cap),
        },
        "routes": routes,
        "subclasses": subclasses,
        "processing_ph": _ph_rows(
            dict(_required(params, "ph_proc")),
            key_names=("stage_id", "product_id"),
            order=stage_index,
        ),
        "transport_ph": _ph_rows(
            dict(_required(params, "ph_tr")),
            key_names=("source_stage", "destination_stage"),
            order=stage_index,
        ),
        "horizon_min": horizon,
        "tau_min": tau,
        "terminal_time": terminal_time,
        "policy": {
            "dispatch_rule": dispatch_rule,
            "dispatch_tie_breakers": ["input_queue_slot", "job_id"],
            "transport_dispatch_rule": transport_rule,
            "transport_tie_breakers": ["ready_time", "stage_idx", "job_id"],
            "free_machine_tie_breaker": "machine_id",
            "free_agv_tie_breaker": "agv_id",
            "hidden_random_tie_breaker": False,
        },
        "information_structure": "conditioned_calendar",
        "source_identity": _source_identity(params),
    }
    return {**payload, "sha256": canonical_sha256(payload)}


def build_path_calendar(jobs: Sequence[Any]) -> dict[str, Any]:
    release_rows: list[dict[str, Any]] = []
    seen_job_ids: set[int] = set()
    for job in jobs:
        job_id = int(_required(job, "job_id"))
        if job_id < 0 or job_id in seen_job_ids:
            raise ValueError("path calendar job_id values must be unique and nonnegative")
        seen_job_ids.add(job_id)
        class_value = _read(job, "class_idx", _read(job, "subclass_idx", None))
        if class_value is None or int(class_value) < 0:
            raise ValueError("path calendar requires a nonnegative subclass index")
        release_rows.append(
            {
                "job_id": job_id,
                "subclass_idx": int(class_value),
                "product_id": str(_read(job, "base_type", "")),
                "release_time": _finite_float(
                    _required(job, "release_time"), "release_time"
                ),
            }
        )
    release_rows.sort(key=lambda row: (row["release_time"], row["job_id"]))
    payload = {
        "schema_version": PATH_CALENDAR_SCHEMA,
        "release_time_dtype": "float64",
        "release_rows": release_rows,
    }
    return {**payload, "sha256": canonical_sha256(payload)}


def _normalize_deadline_vectors(
    state: Mapping[str, Any], n_done: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    missing = sorted(
        {"deadline_snapshot", "deadline_processed", "absorbing_failure"}
        - set(state)
    )
    if missing:
        raise ValueError(f"incomplete Graph-KBE state: missing {missing}")
    snapshot = np.asarray(state["deadline_snapshot"], dtype=np.int64).reshape(-1)
    processed = np.asarray(state["deadline_processed"], dtype=np.int64).reshape(-1)
    if snapshot.size != n_done.size or processed.size != n_done.size:
        raise ValueError("deadline vectors must match n_done")
    if np.any((processed != 0) & (processed != 1)):
        raise ValueError("deadline_processed must contain only zero or one")
    if np.any(snapshot < -1) or np.any(snapshot > np.iinfo(np.int32).max):
        raise ValueError("deadline_snapshot must fit int32 and be at least -1")
    if np.any((processed == 0) & (snapshot != -1)):
        raise ValueError("unprocessed deadlines must have snapshot -1")
    if np.any((processed == 1) & (snapshot < 0)):
        raise ValueError("processed deadlines must have nonnegative snapshots")
    failure = np.asarray(state["absorbing_failure"]).reshape(-1)
    if failure.size != 1 or failure[0] not in (False, True, 0, 1):
        raise ValueError("absorbing_failure must be one boolean value")
    return snapshot.astype(np.int32), processed.astype(np.uint8), bool(failure[0])


def _validate_row_contract(rows: np.ndarray, *, now: float) -> None:
    if rows.size == 0:
        return
    integer_part = rows[:, _INTEGER_ROW_COLUMNS]
    if not np.all(integer_part == np.round(integer_part)):
        raise ValueError("Graph-KBE integer state columns must be integral")
    ints = integer_part.astype(np.int64)
    if np.any(ints[:, 0] < 0):
        raise ValueError("job_id must be nonnegative")
    unique_job_ids, counts = np.unique(ints[:, 0], return_counts=True)
    if np.any(counts != 1):
        duplicate = int(unique_job_ids[np.flatnonzero(counts != 1)[0]])
        raise ValueError(f"duplicate job_id in Graph-KBE state: {duplicate}")
    if np.any(ints[:, 1] < 0) or np.any(ints[:, 2] < 0):
        raise ValueError("class_idx and stage_pos must be nonnegative")
    if np.any((ints[:, 3] < 0) | (ints[:, 3] > 4)):
        raise ValueError("loc_kind must be in 0..4")
    if np.any(ints[:, 4] < 0) or np.any(ints[:, 5] < -1):
        raise ValueError("stage_idx/aux_idx are outside the supported range")
    if np.any(ints[:, 6] < 0):
        raise ValueError("slot_idx must be nonnegative")
    if np.any(ints[:, 7] < 0):
        raise ValueError("phase_left must be nonnegative")
    if np.any((ints[:, 8] != 0) & (ints[:, 8] != 1)):
        raise ValueError("flag must contain only zero or one")

    for raw_row, int_row in zip(rows, ints):
        loc_kind = int(int_row[3])
        aux_idx = int(int_row[5])
        phase_left = int(int_row[7])
        flag = int(int_row[8])
        audit_time = float(raw_row[9])
        if loc_kind != 4 and aux_idx != -1:
            raise ValueError("only AGV rows may carry aux_idx")
        if loc_kind in (1, 2) and (phase_left != 0 or flag != 0):
            raise ValueError("buffer rows cannot carry PH phase/flag")
        if loc_kind == 0 and (phase_left != 0 or flag not in (0, 1)):
            raise ValueError(
                "external-demand rows require zero PH and a binary release flag"
            )
        if loc_kind in (1, 3, 4) and audit_time != 0.0:
            raise ValueError("ready_time is allowed only for unreleased/output rows")
        if loc_kind == 0 and flag == 0 and audit_time + 1e-9 < now:
            raise ValueError("unreleased job release time lies in the past")
        if loc_kind == 0 and flag == 1 and audit_time > now + 1e-9:
            raise ValueError("released waiting job has a future release time")
        if loc_kind == 4 and aux_idx < 0:
            raise ValueError("AGV rows require a destination stage")
        if loc_kind in (3, 4):
            if flag == 0 and phase_left < 1:
                raise ValueError("active resource phase_left must be positive")
            if flag == 1 and phase_left != 0:
                raise ValueError("blocked resource phase_left must be zero")

    for loc_kind in (1, 2):
        for stage_idx in np.unique(ints[ints[:, 3] == loc_kind, 4]):
            mask = (ints[:, 3] == loc_kind) & (ints[:, 4] == stage_idx)
            slots = sorted(int(value) for value in ints[mask, 6])
            if slots != list(range(len(slots))):
                raise ValueError("buffer slot_idx values must be contiguous and unique")

    machine_rows = ints[ints[:, 3] == 3]
    machine_keys = [(int(row[4]), int(row[6])) for row in machine_rows]
    if len(machine_keys) != len(set(machine_keys)):
        raise ValueError("one machine cannot own two jobs")
    agv_ids = [int(row[6]) for row in ints[ints[:, 3] == 4]]
    if len(agv_ids) != len(set(agv_ids)):
        raise ValueError("one AGV cannot own two jobs")


def _verify_context(context: Mapping[str, Any]) -> None:
    if str(context.get("schema_version", "")) != GRAPH_CONTEXT_SCHEMA:
        raise ValueError("state validation requires full_state_graph_context_v1")
    supplied = str(context.get("sha256", ""))
    if not _HEX_64.fullmatch(supplied):
        raise ValueError("Graph-KBE context requires a 64-hex sha256")
    payload = {key: value for key, value in context.items() if key != "sha256"}
    if canonical_sha256(payload) != supplied:
        raise ValueError("Graph-KBE context sha256 mismatch")
    policy = context.get("policy", {})
    validate_supported_policy(
        str(policy.get("dispatch_rule", "")),
        str(policy.get("transport_dispatch_rule", "")),
    )
    if bool(policy.get("hidden_random_tie_breaker", True)):
        raise ValueError("unsupported Graph-KBE policy: hidden random tie breaker")
    if str(context.get("information_structure", "")) != "conditioned_calendar":
        raise ValueError("Graph-KBE v1 requires conditioned_calendar")


def _validate_against_context(
    rows: np.ndarray,
    n_done: np.ndarray,
    context: Mapping[str, Any],
    *,
    validation_token: _GraphEncodingValidationToken | None = None,
) -> None:
    if validation_token is None:
        _verify_context(context)
    else:
        _require_graph_encoding_validation_token(
            validation_token, context=context
        )
    stage_count = len(context["stages"])
    subclass_count = len(context["subclasses"])
    if n_done.size != subclass_count:
        raise ValueError("n_done dimension must match the context subclasses")
    if rows.size:
        ints = rows[:, _INTEGER_ROW_COLUMNS].astype(np.int64)
        if np.any(ints[:, 1] >= subclass_count):
            raise ValueError("state class_idx is outside the context")
        if np.any(ints[:, 4] >= stage_count):
            raise ValueError("state stage_idx is outside the context")
        agv_mask = ints[:, 3] == 4
        if np.any(ints[agv_mask, 5] >= stage_count):
            raise ValueError("state AGV destination is outside the context")

    capacities = context["capacities"]
    for loc_kind, key, label in (
        (1, "input_buffers", "input buffer capacity"),
        (2, "output_buffers", "output buffer capacity"),
    ):
        by_stage = {int(row["stage_idx"]): row for row in capacities[key]}
        for stage_idx in range(stage_count):
            count = int(np.sum((rows[:, 3] == loc_kind) & (rows[:, 4] == stage_idx)))
            capacity_row = by_stage[stage_idx]
            if not bool(capacity_row["infinite"]) and count > int(capacity_row["capacity"]):
                raise ValueError(f"{label} exceeded at stage {stage_idx}")

    valid_machine_keys = {
        (int(row["stage_idx"]), int(row["local_id"])) for row in context["machines"]
    }
    for row in rows[rows[:, 3] == 3]:
        if (int(row[4]), int(row[6])) not in valid_machine_keys:
            raise ValueError("machine assignment is outside the context")
    agv_capacity = int(capacities["agv"])
    if np.any(rows[rows[:, 3] == 4, 6] >= agv_capacity):
        raise ValueError("AGV assignment is outside the context")


def normalize_graph_kbe_state(
    state: Mapping[str, Any],
    *,
    context: Mapping[str, Any] | None = None,
    _context_validation_token: _GraphEncodingValidationToken | None = None,
) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise ValueError("Graph-KBE state must be a mapping")
    schema = str(state.get("schema_version", ""))
    if schema != GRAPH_KBE_STATE_SCHEMA:
        raise ValueError(
            "formal Graph-KBE state requires compact_markov_v3_graph_kbe; "
            f"got {schema!r}"
        )
    now = _finite_float(state.get("t", None), "state t")
    raw_rows = np.asarray(state.get("rows", []))
    if raw_rows.dtype.kind == "f" and raw_rows.dtype.itemsize < 8:
        raise ValueError("compact_markov_v3_graph_kbe rows require float64 time fields")
    try:
        rows = np.asarray(state.get("rows", []), dtype=np.float64).reshape(-1, _ROW_WIDTH)
    except (TypeError, ValueError) as error:
        raise ValueError("Graph-KBE rows must have width 10") from error
    if not np.all(np.isfinite(rows)):
        raise ValueError("Graph-KBE rows must be finite")
    _validate_row_contract(rows, now=now)

    n_done_raw = np.asarray(state.get("n_done", []), dtype=np.int64).reshape(-1)
    if np.any(n_done_raw < 0) or np.any(n_done_raw > np.iinfo(np.uint16).max):
        raise ValueError("n_done must be nonnegative and fit uint16")
    n_done = n_done_raw.astype(np.uint16)
    snapshot, processed, failure = _normalize_deadline_vectors(state, n_done)

    order = np.argsort(rows[:, 0], kind="stable") if rows.size else np.zeros(0, dtype=int)
    rows = rows[order].copy()
    if context is not None:
        _validate_against_context(
            rows,
            n_done,
            context,
            validation_token=_context_validation_token,
        )
    elif _context_validation_token is not None:
        raise ValueError("a Graph-KBE validation token requires context")
    normalized: dict[str, Any] = {
        "schema_version": GRAPH_KBE_STATE_SCHEMA,
        "t": now,
        "rows": rows,
        "n_done": n_done,
        "deadline_snapshot": snapshot,
        "deadline_processed": processed,
        "absorbing_failure": failure,
    }
    source_schema = str(state.get("source_state_schema", ""))
    if source_schema:
        normalized["source_state_schema"] = source_schema
    return normalized


def convert_v2_state_to_v3(state: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(state, Mapping) or str(state.get("schema_version", "")) != _V2_STATE_SCHEMA:
        raise ValueError("v2 compatibility conversion requires compact_markov_v2_t0")
    converted = dict(state)
    converted["schema_version"] = GRAPH_KBE_STATE_SCHEMA
    converted["source_state_schema"] = _V2_STATE_SCHEMA
    try:
        converted["rows"] = np.asarray(
            state.get("rows", []), dtype=np.float64
        ).reshape(-1, _ROW_WIDTH)
    except (TypeError, ValueError) as error:
        raise ValueError("v2 compact state rows must have width 10") from error
    return normalize_graph_kbe_state(converted)


def _state_hash_payload(state: Mapping[str, Any]) -> dict[str, Any]:
    normalized = normalize_graph_kbe_state(state)
    return {
        "schema_version": normalized["schema_version"],
        "t": normalized["t"],
        "rows": normalized["rows"],
        "n_done": normalized["n_done"],
        "deadline_snapshot": normalized["deadline_snapshot"],
        "deadline_processed": normalized["deadline_processed"],
        "absorbing_failure": normalized["absorbing_failure"],
    }


def canonical_state_sha256(state: Mapping[str, Any]) -> str:
    return canonical_sha256(_state_hash_payload(state))


def _reduce_normalized_policy_state(
    normalized: Mapping[str, Any], context: Mapping[str, Any]
) -> PolicyReducedState:
    rows = normalized["rows"]
    output_rows = [row for row in rows if int(row[3]) == 2]
    output_rows.sort(key=lambda row: (float(row[9]), int(row[4]), int(row[0])))
    ready_rank = {int(row[0]): rank for rank, row in enumerate(output_rows)}

    jobs: list[dict[str, Any]] = []
    for row in rows:
        job = {
            "job_id": int(row[0]),
            "class_idx": int(row[1]),
            "stage_pos": int(row[2]),
            "loc_kind": int(row[3]),
            "stage_idx": int(row[4]),
            "aux_idx": int(row[5]),
            "slot_idx": int(row[6]),
            "phase_left": int(row[7]),
            "flag": int(row[8]),
        }
        if job["loc_kind"] == 0:
            job["release_time"] = float(row[9])
        elif job["loc_kind"] == 2:
            job["ready_rank"] = int(ready_rank[job["job_id"]])
        jobs.append(job)

    return PolicyReducedState(
        schema_version=POLICY_REDUCED_STATE_SCHEMA,
        t=float(normalized["t"]),
        jobs=tuple(jobs),
        n_done=tuple(int(value) for value in normalized["n_done"]),
        deadline_snapshot=tuple(
            int(value) for value in normalized["deadline_snapshot"]
        ),
        deadline_processed=tuple(
            int(value) for value in normalized["deadline_processed"]
        ),
        absorbing_failure=bool(normalized["absorbing_failure"]),
        context_sha256=str(context["sha256"]),
    )


def reduce_policy_state(
    state: Mapping[str, Any], context: Mapping[str, Any]
) -> PolicyReducedState:
    normalized = normalize_graph_kbe_state(state, context=context)
    return _reduce_normalized_policy_state(normalized, context)


def _verify_calendar(calendar: Mapping[str, Any]) -> None:
    if not isinstance(calendar, Mapping):
        raise ValueError("Graph-KBE encoding requires a path calendar")
    if str(calendar.get("schema_version", "")) != PATH_CALENDAR_SCHEMA:
        raise ValueError("path calendar must use path_calendar_v1")
    if str(calendar.get("release_time_dtype", "")) != "float64":
        raise ValueError("path calendar release times must use float64")
    supplied = str(calendar.get("sha256", ""))
    if not _HEX_64.fullmatch(supplied):
        raise ValueError("path calendar requires a 64-hex sha256")
    payload = {key: value for key, value in calendar.items() if key != "sha256"}
    if canonical_sha256(payload) != supplied:
        raise ValueError("path calendar sha256 mismatch")
    rows = list(calendar.get("release_rows", []))
    normalized_rows: list[tuple[float, int]] = []
    job_ids: set[int] = set()
    for row in rows:
        job_id = int(_required(row, "job_id"))
        subclass_idx = int(_required(row, "subclass_idx"))
        release_time = _finite_float(_required(row, "release_time"), "release_time")
        if job_id < 0 or subclass_idx < 0 or job_id in job_ids:
            raise ValueError("path calendar has invalid or duplicate job identity")
        job_ids.add(job_id)
        normalized_rows.append((release_time, job_id))
    if normalized_rows != sorted(normalized_rows):
        raise ValueError("path calendar release rows are not canonical")


def _validated_graph_encoding_inputs(
    context: Mapping[str, Any], calendar: Mapping[str, Any]
) -> _GraphEncodingValidationToken:
    """Verify immutable path inputs once for internal bulk materialization."""

    _verify_context(context)
    _verify_calendar(calendar)
    return _GraphEncodingValidationToken(
        guard=_GRAPH_ENCODING_TOKEN_GUARD,
        context_id=id(context),
        calendar_id=id(calendar),
        context_sha256=str(context["sha256"]),
        calendar_sha256=str(calendar["sha256"]),
    )


def _graph_hash_payload(graph: FullStateGraph) -> dict[str, Any]:
    return {
        "schema_version": FULL_STATE_GRAPH_SCHEMA,
        "node_types": NODE_TYPES,
        "edge_types": EDGE_TYPE_NAMES,
        "node_numeric_features": NODE_NUMERIC_FEATURES,
        "node_categorical_features": NODE_CATEGORICAL_FEATURES,
        "edge_numeric_features": EDGE_NUMERIC_FEATURES,
        "graph_numeric_features": GRAPH_NUMERIC_FEATURES,
        "dtypes": {
            "node_type": "int16",
            "node_numeric": "float64",
            "node_categorical": "int64",
            "edge_type": "int16",
            "edge_index": "int64",
            "edge_numeric": "float64",
            "graph_numeric": "float64",
        },
        "node_key": graph.node_key,
        "node_type": graph.node_type,
        "node_numeric": graph.node_numeric,
        "node_categorical": graph.node_categorical,
        "edge_type": graph.edge_type,
        "edge_index": graph.edge_index,
        "edge_numeric": graph.edge_numeric,
        "graph_numeric": graph.graph_numeric,
        "state_t": graph.state_t,
        "terminal_t": graph.terminal_t,
        "absorbing_failure": graph.absorbing_failure,
        "terminal_processed": graph.terminal_processed,
        "terminal_target": graph.terminal_target,
        "context_sha256": graph.context_sha256,
        "calendar_sha256": graph.calendar_sha256,
    }


def encode_full_state_graph(
    state: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    calendar: Mapping[str, Any],
    _validation_token: _GraphEncodingValidationToken | None = None,
    _state_already_normalized: bool = False,
) -> FullStateGraph:
    """Encode a v3 state as a canonical, torch-free heterogeneous graph."""

    if _validation_token is None:
        if _state_already_normalized:
            raise ValueError(
                "pre-normalized Graph-KBE encoding requires a validation token"
            )
        _verify_calendar(calendar)
        normalized = normalize_graph_kbe_state(state, context=context)
    else:
        _require_graph_encoding_validation_token(
            _validation_token, context=context, calendar=calendar
        )
        normalized = (
            state
            if _state_already_normalized
            else normalize_graph_kbe_state(
                state,
                context=context,
                _context_validation_token=_validation_token,
            )
        )
    reduced = _reduce_normalized_policy_state(normalized, context)

    stages = sorted(
        (dict(row) for row in context["stages"]),
        key=lambda row: int(row["stage_idx"]),
    )
    if [int(row["stage_idx"]) for row in stages] != list(range(len(stages))):
        raise ValueError("context stage indices must be contiguous")
    stage_key = {
        int(row["stage_idx"]): f"stage:{int(row['stage_idx']):06d}"
        for row in stages
    }

    routes = sorted(
        (dict(row) for row in context["routes"]),
        key=lambda row: str(row["product_id"]),
    )
    product_index = {
        str(row["product_id"]): index for index, row in enumerate(routes)
    }
    route_by_product = {
        str(row["product_id"]): [str(stage) for stage in row["stages"]]
        for row in routes
    }
    processing_ph = {
        (str(row["stage_id"]), str(row["product_id"])): dict(row)
        for row in context["processing_ph"]
    }
    transport_ph = {
        (str(row["source_stage"]), str(row["destination_stage"])): dict(row)
        for row in context["transport_ph"]
    }
    stage_id_to_index = {
        str(row["stage_id"]): int(row["stage_idx"]) for row in stages
    }

    calendar_rows = {
        int(row["job_id"]): dict(row) for row in calendar["release_rows"]
    }
    subclasses = sorted(
        (dict(row) for row in context["subclasses"]),
        key=lambda row: int(row["subclass_idx"]),
    )
    if [int(row["subclass_idx"]) for row in subclasses] != list(
        range(len(subclasses))
    ):
        raise ValueError("context subclass indices must be contiguous")
    subclass_by_index = {
        int(row["subclass_idx"]): row for row in subclasses
    }
    for row in calendar_rows.values():
        if int(row["subclass_idx"]) not in range(len(subclasses)):
            raise ValueError("calendar subclass identity is outside the context")
        if str(row["product_id"]) not in product_index:
            raise ValueError("calendar product is missing from context routes")

    numeric_width = len(NODE_NUMERIC_FEATURES)
    categorical_width = len(NODE_CATEGORICAL_FEATURES)
    node_records: list[dict[str, Any]] = []

    def add_node(
        node_type_name: str,
        key: str,
        identity: tuple[int, int, int],
        *,
        numeric: Mapping[str, float] | None = None,
        categorical: Mapping[str, int] | None = None,
    ) -> None:
        numeric_row = np.zeros(numeric_width, dtype=np.float64)
        categorical_row = np.full(categorical_width, -1, dtype=np.int64)
        for offset, value in enumerate(identity):
            categorical_row[
                _NODE_CATEGORICAL_INDEX[f"identity_{offset}"]
            ] = int(value)
        for name, value in (numeric or {}).items():
            numeric_row[_NODE_NUMERIC_INDEX[name]] = float(value)
        for name, value in (categorical or {}).items():
            categorical_row[_NODE_CATEGORICAL_INDEX[name]] = int(value)
        node_records.append(
            {
                "type": _NODE_TYPE_CODE[node_type_name],
                "key": str(key),
                "identity": tuple(int(value) for value in identity),
                "numeric": numeric_row,
                "categorical": categorical_row,
            }
        )

    add_node("global", "global:000000", (0, -1, -1))
    for row in stages:
        stage_index = int(row["stage_idx"])
        add_node(
            "stage",
            stage_key[stage_index],
            (stage_index, -1, -1),
            categorical={"stage_idx": stage_index},
        )

    capacity_sections = (
        ("input_buffer", "input_buffers"),
        ("output_buffer", "output_buffers"),
    )
    buffer_key: dict[tuple[str, int], str] = {}
    for node_type_name, capacity_name in capacity_sections:
        rows = sorted(
            (dict(row) for row in context["capacities"][capacity_name]),
            key=lambda row: int(row["stage_idx"]),
        )
        for row in rows:
            stage_index = int(row["stage_idx"])
            key = f"{node_type_name}:{stage_index:06d}"
            buffer_key[(node_type_name, stage_index)] = key
            infinite = bool(row["infinite"])
            capacity = -1.0 if infinite else float(row["capacity"])
            add_node(
                node_type_name,
                key,
                (stage_index, -1, -1),
                numeric={"capacity": capacity},
                categorical={"stage_idx": stage_index, "flag": int(infinite)},
            )

    machine_key: dict[tuple[int, int], str] = {}
    for row in sorted(
        (dict(row) for row in context["machines"]),
        key=lambda row: int(row["machine_id"]),
    ):
        machine_id = int(row["machine_id"])
        stage_index = int(row["stage_idx"])
        local_id = int(row["local_id"])
        key = f"machine:{stage_index:06d}:{local_id:06d}"
        machine_key[(stage_index, local_id)] = key
        add_node(
            "machine",
            key,
            (machine_id, stage_index, local_id),
            categorical={"stage_idx": stage_index, "slot_idx": local_id},
        )

    agv_key: dict[int, str] = {}
    for row in sorted(
        (dict(row) for row in context["agvs"]),
        key=lambda row: int(row["agv_id"]),
    ):
        agv_id = int(row["agv_id"])
        key = f"agv:{agv_id:06d}"
        agv_key[agv_id] = key
        add_node("agv", key, (agv_id, -1, -1))

    for row in subclasses:
        class_idx = int(row["subclass_idx"])
        product_id = str(row["product_id"])
        if product_id not in product_index:
            raise ValueError("subclass product is missing from context routes")
        start_stage = stage_id_to_index[str(row["start_stage"])]
        add_node(
            "subclass",
            f"subclass:{class_idx:06d}",
            (class_idx, -1, -1),
            numeric={
                "absolute_due_time": float(row["due_time"]),
                "required_count": float(row["required_count"]),
                "completed_count": float(normalized["n_done"][class_idx]),
                "deadline_snapshot": float(
                    normalized["deadline_snapshot"][class_idx]
                ),
                "deadline_processed": float(
                    normalized["deadline_processed"][class_idx]
                ),
            },
            categorical={
                "class_idx": class_idx,
                "stage_idx": start_stage,
                "product_idx": product_index[product_id],
            },
        )

    reduced_by_job = {int(job["job_id"]): job for job in reduced.jobs}
    for job_id in sorted(reduced_by_job):
        job = reduced_by_job[job_id]
        if job_id not in calendar_rows:
            raise ValueError(f"state job {job_id} is missing from the path calendar")
        calendar_row = calendar_rows[job_id]
        class_idx = int(job["class_idx"])
        if int(calendar_row["subclass_idx"]) != class_idx:
            raise ValueError("state/calendar subclass identity mismatch")
        product_id = str(calendar_row["product_id"])
        if product_id not in product_index:
            raise ValueError("calendar product is missing from context routes")
        if product_id != str(subclass_by_index[class_idx]["product_id"]):
            raise ValueError("calendar product differs from the job subclass")
        route = route_by_product[product_id]
        stage_pos = int(job["stage_pos"])
        if stage_pos < 0 or stage_pos >= len(route):
            raise ValueError("job route position is outside the product route")
        current_stage = stage_id_to_index[route[stage_pos]]
        loc_kind = int(job["loc_kind"])
        if int(job["stage_idx"]) != current_stage:
            raise ValueError("job stage differs from its route position")
        if loc_kind == 4:
            if stage_pos + 1 >= len(route):
                raise ValueError("AGV job has no next route stage")
            if int(job["aux_idx"]) != stage_id_to_index[route[stage_pos + 1]]:
                raise ValueError("AGV destination differs from the product route")
        release_time = float(calendar_row["release_time"])
        if loc_kind == 0 and float(job["release_time"]) != release_time:
            raise ValueError("unreleased state time differs from the path calendar")
        add_node(
            "job",
            f"job:{job_id:010d}",
            (job_id, -1, -1),
            numeric={
                "absolute_release_time": (
                    release_time if loc_kind == 0 else 0.0
                ),
                "ready_rank": float(job.get("ready_rank", -1)),
            },
            categorical={
                "class_idx": class_idx,
                "stage_pos": int(job["stage_pos"]),
                "loc_kind": int(job["loc_kind"]),
                "stage_idx": int(job["stage_idx"]),
                "aux_idx": int(job["aux_idx"]),
                "slot_idx": int(job["slot_idx"]),
                "phase_left": int(job["phase_left"]),
                "flag": int(job["flag"]),
                "product_idx": product_index[product_id],
            },
        )

    node_records.sort(
        key=lambda row: (int(row["type"]), tuple(row["identity"]), row["key"])
    )
    node_key = tuple(str(row["key"]) for row in node_records)
    if len(node_key) != len(set(node_key)):
        raise ValueError("duplicate node key while encoding Graph-KBE state")
    node_index = {key: index for index, key in enumerate(node_key)}
    node_type = np.asarray(
        [row["type"] for row in node_records], dtype=np.int16
    )
    node_numeric = np.vstack([row["numeric"] for row in node_records]).astype(
        np.float64, copy=False
    )
    node_categorical = np.vstack(
        [row["categorical"] for row in node_records]
    ).astype(np.int64, copy=False)

    forward_edges: list[tuple[int, str, str, tuple[float, ...]]] = []

    def add_edge(
        edge_type_name: str,
        source_key: str,
        destination_key: str,
        *,
        position: float = -1.0,
        queue_kind: float = -1.0,
        segment_idx: float = -1.0,
        phases: float = -1.0,
        rate: float = -1.0,
    ) -> None:
        if source_key not in node_index or destination_key not in node_index:
            raise ValueError("graph construction produced a dangling edge")
        forward_edges.append(
            (
                _EDGE_TYPE_CODE[edge_type_name],
                source_key,
                destination_key,
                (
                    float(position),
                    float(queue_kind),
                    float(segment_idx),
                    float(phases),
                    float(rate),
                ),
            )
        )

    for row in context["machines"]:
        stage_index = int(row["stage_idx"])
        add_edge(
            "machine_to_stage",
            machine_key[(stage_index, int(row["local_id"]))],
            stage_key[stage_index],
        )
    for stage_index in range(len(stages)):
        add_edge(
            "input_buffer_to_stage",
            buffer_key[("input_buffer", stage_index)],
            stage_key[stage_index],
        )
        add_edge(
            "output_buffer_to_stage",
            buffer_key[("output_buffer", stage_index)],
            stage_key[stage_index],
        )

    for subclass in subclasses:
        class_idx = int(subclass["subclass_idx"])
        product_id = str(subclass["product_id"])
        route = route_by_product[product_id]
        for position, stage_id in enumerate(route):
            ph = processing_ph.get((stage_id, product_id))
            if ph is None:
                raise ValueError("route stage is missing its processing PH contract")
            add_edge(
                "subclass_route_stage",
                f"subclass:{class_idx:06d}",
                stage_key[stage_id_to_index[stage_id]],
                position=float(position),
                phases=float(ph["phases"]),
                rate=float(ph["rate"]),
            )

    for row in sorted(
        (dict(row) for row in context["transport_segments"]),
        key=lambda row: int(row["segment_idx"]),
    ):
        source = stage_id_to_index[str(row["source_stage"])]
        destination = stage_id_to_index[str(row["destination_stage"])]
        ph = transport_ph.get(
            (str(row["source_stage"]), str(row["destination_stage"]))
        )
        if ph is None:
            raise ValueError("transport segment is missing its PH contract")
        add_edge(
            "stage_transport_stage",
            stage_key[source],
            stage_key[destination],
            segment_idx=float(row["segment_idx"]),
            phases=float(ph["phases"]),
            rate=float(ph["rate"]),
        )

    queue_rows: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for job_id in sorted(reduced_by_job):
        job = reduced_by_job[job_id]
        job_key = f"job:{job_id:010d}"
        class_idx = int(job["class_idx"])
        add_edge(
            "job_to_subclass", job_key, f"subclass:{class_idx:06d}"
        )
        loc_kind = int(job["loc_kind"])
        stage_index = int(job["stage_idx"])
        slot = int(job["slot_idx"])
        if loc_kind == 1:
            add_edge(
                "job_to_input_buffer",
                job_key,
                buffer_key[("input_buffer", stage_index)],
                position=slot,
                queue_kind=loc_kind,
            )
            queue_rows.setdefault((loc_kind, stage_index), []).append(job)
        elif loc_kind == 2:
            add_edge(
                "job_to_output_buffer",
                job_key,
                buffer_key[("output_buffer", stage_index)],
                position=slot,
                queue_kind=loc_kind,
            )
            queue_rows.setdefault((loc_kind, stage_index), []).append(job)
        elif loc_kind == 3:
            target = (stage_index, slot)
            if target not in machine_key:
                raise ValueError("job machine assignment is outside the context")
            add_edge("job_to_machine", job_key, machine_key[target])
        elif loc_kind == 4:
            if slot not in agv_key:
                raise ValueError("job AGV assignment is outside the context")
            add_edge("job_to_agv", job_key, agv_key[slot])
            add_edge(
                "agv_source_stage", agv_key[slot], stage_key[stage_index]
            )
            add_edge(
                "agv_destination_stage",
                agv_key[slot],
                stage_key[int(job["aux_idx"])],
            )
        elif loc_kind != 0:
            raise ValueError(f"unsupported Graph-KBE job location: {loc_kind}")

    for (loc_kind, _stage_index), jobs in sorted(queue_rows.items()):
        ordered = sorted(
            jobs, key=lambda job: (int(job["slot_idx"]), int(job["job_id"]))
        )
        for predecessor, successor in zip(ordered[:-1], ordered[1:]):
            add_edge(
                "queue_predecessor",
                f"job:{int(predecessor['job_id']):010d}",
                f"job:{int(successor['job_id']):010d}",
                position=float(successor["slot_idx"]),
                queue_kind=float(loc_kind),
            )

    reverse_offset = len(EDGE_TYPES)
    edge_records = list(forward_edges)
    edge_records.extend(
        (edge_type + reverse_offset, destination, source, attributes)
        for edge_type, source, destination, attributes in forward_edges
    )
    edge_records.sort(
        key=lambda row: (row[0], row[1], row[2], tuple(row[3]))
    )
    edge_type = np.asarray([row[0] for row in edge_records], dtype=np.int16)
    edge_index = np.asarray(
        [
            [node_index[row[1]] for row in edge_records],
            [node_index[row[2]] for row in edge_records],
        ],
        dtype=np.int64,
    ).reshape(2, -1)
    edge_numeric = np.asarray(
        [row[3] for row in edge_records], dtype=np.float64
    ).reshape(-1, len(EDGE_NUMERIC_FEATURES))

    required = np.asarray(
        [int(row["required_count"]) for row in subclasses], dtype=np.int64
    )
    snapshot = np.asarray(normalized["deadline_snapshot"], dtype=np.int64)
    processed = np.asarray(normalized["deadline_processed"], dtype=np.uint8)
    terminal_processed = bool(processed.size > 0 and np.all(processed == 1))
    terminal_target = float(
        terminal_processed
        and not bool(normalized["absorbing_failure"])
        and np.all(snapshot >= required)
    )
    state_t = float(normalized["t"])
    terminal_t = float(context["terminal_time"])
    graph_numeric = np.asarray(
        [
            terminal_t,
            terminal_target,
            float(bool(normalized["absorbing_failure"])),
            float(terminal_processed),
            float(len(reduced.jobs)),
            float(len(stages)),
            float(len(subclasses)),
            float(sum(int(job["loc_kind"]) == 0 for job in reduced.jobs)),
        ],
        dtype=np.float64,
    )
    graph = FullStateGraph(
        node_key=node_key,
        node_type=node_type,
        node_numeric=node_numeric,
        node_categorical=node_categorical,
        edge_type=edge_type,
        edge_index=edge_index,
        edge_numeric=edge_numeric,
        graph_numeric=graph_numeric,
        state_t=state_t,
        terminal_t=terminal_t,
        absorbing_failure=bool(normalized["absorbing_failure"]),
        terminal_processed=terminal_processed,
        terminal_target=terminal_target,
        context_sha256=str(context["sha256"]),
        calendar_sha256=str(calendar["sha256"]),
        canonical_sha256="",
    )
    return replace(
        graph, canonical_sha256=canonical_sha256(_graph_hash_payload(graph))
    )


def validate_full_state_graph(graph: FullStateGraph) -> None:
    if not isinstance(graph, FullStateGraph):
        raise ValueError("full-state graph must be a FullStateGraph")
    if not _HEX_64.fullmatch(str(graph.context_sha256)):
        raise ValueError("graph context sha256 is missing or invalid")
    if not _HEX_64.fullmatch(str(graph.calendar_sha256)):
        raise ValueError("graph calendar sha256 is missing or invalid")

    node_key = tuple(str(value) for value in graph.node_key)
    if len(node_key) != len(set(node_key)):
        raise ValueError("duplicate node key in full-state graph")
    node_count = len(node_key)
    if np.asarray(graph.node_type).dtype != np.int16:
        raise ValueError("graph node_type must use int16")
    if np.asarray(graph.node_numeric).dtype != np.float64:
        raise ValueError("graph node_numeric must use float64")
    if np.asarray(graph.node_categorical).dtype != np.int64:
        raise ValueError("graph node_categorical must use int64")
    if np.asarray(graph.edge_type).dtype != np.int16:
        raise ValueError("graph edge_type must use int16")
    if np.asarray(graph.edge_index).dtype != np.int64:
        raise ValueError("graph edge_index must use int64")
    if np.asarray(graph.edge_numeric).dtype != np.float64:
        raise ValueError("graph edge_numeric must use float64")
    if np.asarray(graph.graph_numeric).dtype != np.float64:
        raise ValueError("graph graph_numeric must use float64")

    node_type = np.asarray(graph.node_type).reshape(-1)
    node_numeric = np.asarray(graph.node_numeric)
    node_categorical = np.asarray(graph.node_categorical)
    if node_type.size != node_count:
        raise ValueError("node type count does not match node keys")
    if node_numeric.shape != (node_count, len(NODE_NUMERIC_FEATURES)):
        raise ValueError("node numeric feature shape mismatch")
    if node_categorical.shape != (
        node_count,
        len(NODE_CATEGORICAL_FEATURES),
    ):
        raise ValueError("node categorical feature shape mismatch")
    if np.any((node_type < 0) | (node_type >= len(NODE_TYPES))):
        raise ValueError("node type is outside the schema")
    if not np.all(np.isfinite(node_numeric)):
        raise ValueError("node numeric features must be finite")
    physical_identities = [
        (int(node_type[index]), tuple(int(value) for value in node_categorical[index, :3]))
        for index in range(node_count)
    ]
    if len(physical_identities) != len(set(physical_identities)):
        raise ValueError("duplicate physical node identity in full-state graph")

    job_offsets = np.flatnonzero(node_type == _NODE_TYPE_CODE["job"])
    ready_ranks: list[int] = []
    queue_slots: dict[tuple[int, int], list[int]] = {}
    for node_offset in job_offsets:
        categorical = node_categorical[node_offset]
        loc_kind = int(categorical[_NODE_CATEGORICAL_INDEX["loc_kind"]])
        phase_left = int(categorical[_NODE_CATEGORICAL_INDEX["phase_left"]])
        flag = int(categorical[_NODE_CATEGORICAL_INDEX["flag"]])
        if loc_kind < 0 or loc_kind > 4:
            raise ValueError("graph job loc_kind must be in 0..4")
        if flag not in (0, 1):
            raise ValueError("graph job flag must contain zero or one")
        if loc_kind in (1, 2) and (phase_left != 0 or flag != 0):
            raise ValueError("graph buffer job cannot carry PH state")
        if loc_kind == 0 and (phase_left != 0 or flag not in (0, 1)):
            raise ValueError("graph external-demand job has invalid release state")
        if loc_kind == 0:
            release_time = float(
                node_numeric[
                    node_offset,
                    _NODE_NUMERIC_INDEX["absolute_release_time"],
                ]
            )
            if flag == 0 and release_time + 1e-9 < float(graph.state_t):
                raise ValueError("graph unreleased job release time lies in the past")
            if flag == 1 and release_time > float(graph.state_t) + 1e-9:
                raise ValueError("graph released waiting job has a future release time")
        if loc_kind in (3, 4):
            if (flag == 0 and phase_left < 1) or (flag == 1 and phase_left != 0):
                raise ValueError("graph resource job has invalid PH/blocked state")
        if loc_kind in (1, 2):
            key = (
                loc_kind,
                int(categorical[_NODE_CATEGORICAL_INDEX["stage_idx"]]),
            )
            queue_slots.setdefault(key, []).append(
                int(categorical[_NODE_CATEGORICAL_INDEX["slot_idx"]])
            )
        if loc_kind == 2:
            raw_rank = float(
                node_numeric[node_offset, _NODE_NUMERIC_INDEX["ready_rank"]]
            )
            if raw_rank < 0.0 or raw_rank != round(raw_rank):
                raise ValueError("graph output ready rank must be a nonnegative integer")
            ready_ranks.append(int(round(raw_rank)))
    for slots in queue_slots.values():
        if sorted(slots) != list(range(len(slots))):
            raise ValueError("graph queue slots must be contiguous and unique")
    if sorted(ready_ranks) != list(range(len(ready_ranks))):
        raise ValueError("graph output ready ranks must be contiguous and unique")

    subclass_offsets = np.flatnonzero(node_type == _NODE_TYPE_CODE["subclass"])
    subclass_indices: list[int] = []
    terminal_snapshot: list[int] = []
    terminal_required: list[int] = []
    terminal_processed_values: list[int] = []
    for node_offset in subclass_offsets:
        categorical = node_categorical[node_offset]
        numeric = node_numeric[node_offset]
        class_idx = int(categorical[_NODE_CATEGORICAL_INDEX["class_idx"]])
        subclass_indices.append(class_idx)
        values = {
            name: float(numeric[_NODE_NUMERIC_INDEX[name]])
            for name in (
                "required_count",
                "completed_count",
                "deadline_snapshot",
                "deadline_processed",
            )
        }
        if any(value != round(value) for value in values.values()):
            raise ValueError("graph subclass count/history fields must be integral")
        required_count = int(round(values["required_count"]))
        completed_count = int(round(values["completed_count"]))
        snapshot_value = int(round(values["deadline_snapshot"]))
        processed_value = int(round(values["deadline_processed"]))
        if required_count < 0 or completed_count < 0:
            raise ValueError("graph subclass counts must be nonnegative")
        if processed_value not in (0, 1):
            raise ValueError("graph deadline_processed must contain zero or one")
        if (processed_value == 0 and snapshot_value != -1) or (
            processed_value == 1 and snapshot_value < 0
        ):
            raise ValueError("graph deadline lock history is inconsistent")
        terminal_required.append(required_count)
        terminal_snapshot.append(snapshot_value)
        terminal_processed_values.append(processed_value)
    if sorted(subclass_indices) != list(range(len(subclass_indices))):
        raise ValueError("graph subclass identities must be contiguous and unique")

    edge_type = np.asarray(graph.edge_type).reshape(-1)
    edge_index = np.asarray(graph.edge_index)
    edge_numeric = np.asarray(graph.edge_numeric)
    edge_count = edge_type.size
    if edge_index.shape != (2, edge_count):
        raise ValueError("edge_index shape mismatch")
    if edge_numeric.shape != (edge_count, len(EDGE_NUMERIC_FEATURES)):
        raise ValueError("edge numeric feature shape mismatch")
    if np.any((edge_type < 0) | (edge_type >= len(EDGE_TYPE_NAMES))):
        raise ValueError("edge type is outside the schema")
    if not np.all(np.isfinite(edge_numeric)):
        raise ValueError("edge numeric features must be finite")
    if np.any(edge_index < 0) or np.any(edge_index >= node_count):
        raise ValueError("dangling edge in full-state graph")

    subclass_edge_counts: Counter[int] = Counter()
    subclass_edge_type = _EDGE_TYPE_CODE["job_to_subclass"]
    for edge_offset, type_code in enumerate(edge_type):
        if int(type_code) != subclass_edge_type:
            continue
        source = int(edge_index[0, edge_offset])
        destination = int(edge_index[1, edge_offset])
        if int(node_type[source]) != _NODE_TYPE_CODE["job"] or int(
            node_type[destination]
        ) != _NODE_TYPE_CODE["subclass"]:
            raise ValueError("job_to_subclass edge has invalid endpoint types")
        source_class = int(
            node_categorical[source, _NODE_CATEGORICAL_INDEX["class_idx"]]
        )
        destination_class = int(
            node_categorical[destination, _NODE_CATEGORICAL_INDEX["class_idx"]]
        )
        if source_class != destination_class:
            raise ValueError("job_to_subclass edge differs from job class")
        subclass_edge_counts[source] += 1
    if any(int(subclass_edge_counts[offset]) != 1 for offset in job_offsets):
        raise ValueError("every graph job requires one subclass edge")

    location_type_to_kind = {
        _EDGE_TYPE_CODE["job_to_input_buffer"]: 1,
        _EDGE_TYPE_CODE["job_to_output_buffer"]: 2,
        _EDGE_TYPE_CODE["job_to_machine"]: 3,
        _EDGE_TYPE_CODE["job_to_agv"]: 4,
    }
    location_counts: Counter[int] = Counter()
    location_kinds: dict[int, int] = {}
    for edge_offset, type_code in enumerate(edge_type):
        if int(type_code) in location_type_to_kind:
            source = int(edge_index[0, edge_offset])
            destination = int(edge_index[1, edge_offset])
            if int(node_type[source]) != _NODE_TYPE_CODE["job"]:
                raise ValueError("location edge source must be a job")
            location_counts[source] += 1
            location_kinds[source] = location_type_to_kind[int(type_code)]
            expected_destination_type = {
                1: _NODE_TYPE_CODE["input_buffer"],
                2: _NODE_TYPE_CODE["output_buffer"],
                3: _NODE_TYPE_CODE["machine"],
                4: _NODE_TYPE_CODE["agv"],
            }[location_type_to_kind[int(type_code)]]
            if int(node_type[destination]) != expected_destination_type:
                raise ValueError("location edge destination has the wrong node type")
            location_kind = location_type_to_kind[int(type_code)]
            source_categorical = node_categorical[source]
            destination_categorical = node_categorical[destination]
            source_stage = int(
                source_categorical[_NODE_CATEGORICAL_INDEX["stage_idx"]]
            )
            source_slot = int(
                source_categorical[_NODE_CATEGORICAL_INDEX["slot_idx"]]
            )
            if location_kind in (1, 2, 3) and int(
                destination_categorical[_NODE_CATEGORICAL_INDEX["stage_idx"]]
            ) != source_stage:
                raise ValueError("location edge stage differs from job assignment")
            if location_kind == 3 and int(
                destination_categorical[_NODE_CATEGORICAL_INDEX["slot_idx"]]
            ) != source_slot:
                raise ValueError("machine edge differs from job resource assignment")
            if location_kind == 4 and int(destination_categorical[0]) != source_slot:
                raise ValueError("AGV edge differs from job resource assignment")
    for node_offset, type_code in enumerate(node_type):
        if int(type_code) != _NODE_TYPE_CODE["job"]:
            continue
        loc_kind = int(
            node_categorical[node_offset, _NODE_CATEGORICAL_INDEX["loc_kind"]]
        )
        count = int(location_counts[node_offset])
        if count > 1:
            raise ValueError("job has two location edges")
        expected = 0 if loc_kind == 0 else 1
        if count != expected:
            raise ValueError("job location edge does not match loc_kind")
        if count == 1 and int(location_kinds[node_offset]) != loc_kind:
            raise ValueError("job location edge type does not match loc_kind")

    node_order = [
        (
            int(node_type[index]),
            tuple(int(value) for value in node_categorical[index, :3]),
            node_key[index],
        )
        for index in range(node_count)
    ]
    if node_order != sorted(node_order):
        raise ValueError("full-state graph node order is not canonical")
    edge_order = [
        (
            int(edge_type[index]),
            node_key[int(edge_index[0, index])],
            node_key[int(edge_index[1, index])],
            tuple(float(value) for value in edge_numeric[index]),
        )
        for index in range(edge_count)
    ]
    if edge_order != sorted(edge_order):
        raise ValueError("full-state graph edge order is not canonical")

    reverse_offset = len(EDGE_TYPES)
    forward_counter: Counter[tuple[Any, ...]] = Counter()
    reverse_counter: Counter[tuple[Any, ...]] = Counter()
    for index, type_code in enumerate(edge_type):
        source = node_key[int(edge_index[0, index])]
        destination = node_key[int(edge_index[1, index])]
        attributes = tuple(float(value) for value in edge_numeric[index])
        code = int(type_code)
        if code < reverse_offset:
            forward_counter[(code, source, destination, attributes)] += 1
        else:
            reverse_counter[
                (code - reverse_offset, destination, source, attributes)
            ] += 1
    if forward_counter != reverse_counter:
        raise ValueError("forward and reverse graph edges are inconsistent")

    graph_numeric = np.asarray(graph.graph_numeric).reshape(-1)
    if graph_numeric.shape != (len(GRAPH_NUMERIC_FEATURES),):
        raise ValueError("graph numeric feature shape mismatch")
    if not np.all(np.isfinite(graph_numeric)):
        raise ValueError("graph numeric features must be finite")
    for value, name in (
        (graph.state_t, "state_t"),
        (graph.terminal_t, "terminal_t"),
        (graph.terminal_target, "terminal_target"),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"graph {name} must be finite")
    if float(graph.terminal_target) not in (0.0, 1.0):
        raise ValueError("graph terminal_target must be zero or one")
    if graph.absorbing_failure and float(graph.terminal_target) != 0.0:
        raise ValueError("absorbing failure requires terminal target zero")
    if not graph.terminal_processed and float(graph.terminal_target) != 0.0:
        raise ValueError("nonterminal graph cannot carry a terminal-one target")
    expected_terminal_processed = bool(
        terminal_processed_values
        and all(value == 1 for value in terminal_processed_values)
    )
    if bool(graph.terminal_processed) != expected_terminal_processed:
        raise ValueError("graph terminal_processed differs from deadline history")
    expected_terminal_target = float(
        expected_terminal_processed
        and not bool(graph.absorbing_failure)
        and all(
            snapshot >= required
            for snapshot, required in zip(terminal_snapshot, terminal_required)
        )
    )
    if float(graph.terminal_target) != expected_terminal_target:
        raise ValueError("graph terminal target differs from deadline history")

    expected_graph_numeric = np.asarray(
        [
            float(graph.terminal_t),
            float(graph.terminal_target),
            float(bool(graph.absorbing_failure)),
            float(bool(graph.terminal_processed)),
            float(np.sum(node_type == _NODE_TYPE_CODE["job"])),
            float(np.sum(node_type == _NODE_TYPE_CODE["stage"])),
            float(np.sum(node_type == _NODE_TYPE_CODE["subclass"])),
            float(
                np.sum(
                    (node_type == _NODE_TYPE_CODE["job"])
                    & (
                        node_categorical[
                            :, _NODE_CATEGORICAL_INDEX["loc_kind"]
                        ]
                        == 0
                    )
                )
            ),
        ],
        dtype=np.float64,
    )
    if not np.array_equal(graph_numeric, expected_graph_numeric):
        raise ValueError("graph numeric summary differs from graph structure")

    supplied = str(graph.canonical_sha256)
    if not _HEX_64.fullmatch(supplied):
        raise ValueError("graph canonical sha256 is missing or invalid")
    if canonical_sha256(_graph_hash_payload(graph)) != supplied:
        raise ValueError("full-state graph canonical sha256 mismatch")


def decode_policy_reduced_graph(graph: FullStateGraph) -> PolicyReducedState:
    """Recover the exact policy-reduced state from a validated graph."""

    validate_full_state_graph(graph)
    jobs: list[dict[str, Any]] = []
    subclass_rows: list[tuple[int, int, int, int]] = []
    for index, type_code in enumerate(graph.node_type):
        categorical = graph.node_categorical[index]
        numeric = graph.node_numeric[index]
        if int(type_code) == _NODE_TYPE_CODE["job"]:
            job = {
                "job_id": int(categorical[_NODE_CATEGORICAL_INDEX["identity_0"]]),
                "class_idx": int(categorical[_NODE_CATEGORICAL_INDEX["class_idx"]]),
                "stage_pos": int(categorical[_NODE_CATEGORICAL_INDEX["stage_pos"]]),
                "loc_kind": int(categorical[_NODE_CATEGORICAL_INDEX["loc_kind"]]),
                "stage_idx": int(categorical[_NODE_CATEGORICAL_INDEX["stage_idx"]]),
                "aux_idx": int(categorical[_NODE_CATEGORICAL_INDEX["aux_idx"]]),
                "slot_idx": int(categorical[_NODE_CATEGORICAL_INDEX["slot_idx"]]),
                "phase_left": int(categorical[_NODE_CATEGORICAL_INDEX["phase_left"]]),
                "flag": int(categorical[_NODE_CATEGORICAL_INDEX["flag"]]),
            }
            if job["loc_kind"] == 0:
                job["release_time"] = float(
                    numeric[_NODE_NUMERIC_INDEX["absolute_release_time"]]
                )
            elif job["loc_kind"] == 2:
                ready_rank = float(numeric[_NODE_NUMERIC_INDEX["ready_rank"]])
                if ready_rank < 0.0 or ready_rank != round(ready_rank):
                    raise ValueError("job ready rank is invalid")
                job["ready_rank"] = int(round(ready_rank))
            jobs.append(job)
        elif int(type_code) == _NODE_TYPE_CODE["subclass"]:
            class_idx = int(
                categorical[_NODE_CATEGORICAL_INDEX["class_idx"]]
            )
            subclass_rows.append(
                (
                    class_idx,
                    int(round(numeric[_NODE_NUMERIC_INDEX["completed_count"]])),
                    int(round(numeric[_NODE_NUMERIC_INDEX["deadline_snapshot"]])),
                    int(round(numeric[_NODE_NUMERIC_INDEX["deadline_processed"]])),
                )
            )

    jobs.sort(key=lambda job: int(job["job_id"]))
    subclass_rows.sort(key=lambda row: row[0])
    if [row[0] for row in subclass_rows] != list(range(len(subclass_rows))):
        raise ValueError("graph subclass identities are not contiguous")
    return PolicyReducedState(
        schema_version=POLICY_REDUCED_STATE_SCHEMA,
        t=float(graph.state_t),
        jobs=tuple(jobs),
        n_done=tuple(row[1] for row in subclass_rows),
        deadline_snapshot=tuple(row[2] for row in subclass_rows),
        deadline_processed=tuple(row[3] for row in subclass_rows),
        absorbing_failure=bool(graph.absorbing_failure),
        context_sha256=str(graph.context_sha256),
    )
