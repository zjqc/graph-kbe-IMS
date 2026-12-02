"""Doob-native stochastic transition and deterministic interface tapes.

Stochastic PH clocks remain in the CSR generator tape.  Scheduled releases and
deadline snapshots are stored in a separate interface stream so they can never
be mistaken for positive-rate generator transitions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .full_state_graph_contract import (
    GRAPH_CONTEXT_SCHEMA,
    GRAPH_KBE_STATE_SCHEMA,
    PATH_CALENDAR_SCHEMA,
    canonical_sha256,
    normalize_graph_kbe_state,
)


DOOB_TAPE_SCHEMA = "doob_transition_tape_v3_t0_boundary"
DOOB_COMPACT_STATE_SCHEMA = "compact_markov_v2_t0"
DOOB_LEGACY_PARTIAL_STATE_SCHEMA = "compact_markov_v1_partial"
DOOB_ACTION_STATE_SCHEMA = "doob_action_state_v2_t0"
DOOB_INTERFACE_TIME_DTYPE = np.float64
DOOB_GRAPH_KBE_TAPE_SCHEMA = "doob_transition_tape_v4_full_state_kbe"
DOOB_GRAPH_KBE_STATE_SCHEMA = GRAPH_KBE_STATE_SCHEMA
DOOB_GRAPH_KBE_TIME_DTYPE = np.float64

DOOB_INTERFACE_KIND = {
    "release": 1,
    "deadline": 2,
}
DOOB_INTERFACE_KIND_NAMES = {
    value: key for key, value in DOOB_INTERFACE_KIND.items()
}

DOOB_EVENT_KIND = {
    "machine_phase_internal": 1,
    "machine_complete_to_output": 2,
    "machine_complete_blocked": 3,
    "machine_complete_final": 4,
    "agv_phase_internal": 5,
    "agv_arrive_enqueue": 6,
    "agv_arrive_blocked": 7,
}
DOOB_EVENT_KIND_NAMES = {value: key for key, value in DOOB_EVENT_KIND.items()}


def _schema_text(value: Any) -> str:
    array = np.asarray(value)
    if array.size == 0:
        return ""
    return str(array.reshape(-1)[0])


def normalize_compact_state(
    compact_state: Mapping[str, Any],
    *,
    allow_legacy_partial: bool = False,
) -> dict[str, Any]:
    """Validate a compact state and return a normalized representation.

    New T0 states must carry deadline history. Historical v1 states are
    accepted only when callers explicitly request the partial-state
    compatibility path, and are relabeled so the limitation cannot be hidden.
    """

    if not isinstance(compact_state, Mapping):
        raise ValueError("compact_state must be a mapping")
    schema = _schema_text(compact_state.get("schema_version", ""))
    rows = np.asarray(compact_state.get("rows", []), dtype=float).reshape(-1, 10)
    if not np.all(np.isfinite(rows)):
        raise ValueError("compact_state rows must be finite")
    n_done = np.asarray(compact_state.get("n_done", []), dtype=np.int64).reshape(-1)
    if np.any(n_done < 0) or np.any(n_done > np.iinfo(np.uint16).max):
        raise ValueError("compact_state n_done must fit uint16 and be nonnegative")
    time_value = float(compact_state.get("t", 0.0))
    if not np.isfinite(time_value):
        raise ValueError("compact_state t must be finite")

    if schema == DOOB_GRAPH_KBE_STATE_SCHEMA:
        state = normalize_graph_kbe_state(compact_state)
        return {
            "schema_version": DOOB_GRAPH_KBE_STATE_SCHEMA,
            "state_partial": False,
            "t": float(state["t"]),
            "rows": np.asarray(state["rows"], dtype=np.float64),
            "n_done": np.asarray(state["n_done"], dtype=np.uint16),
            "deadline_snapshot": np.asarray(
                state["deadline_snapshot"], dtype=np.int32
            ),
            "deadline_processed": np.asarray(
                state["deadline_processed"], dtype=np.uint8
            ),
            "absorbing_failure": bool(state["absorbing_failure"]),
        }

    if schema == DOOB_COMPACT_STATE_SCHEMA:
        required = {
            "deadline_snapshot",
            "deadline_processed",
            "absorbing_failure",
        }
        missing = sorted(required - set(compact_state))
        if missing:
            raise ValueError(f"incomplete T0 compact state: missing {missing}")
        snapshot = np.asarray(
            compact_state["deadline_snapshot"],
            dtype=np.int64,
        ).reshape(-1)
        processed = np.asarray(
            compact_state["deadline_processed"],
            dtype=np.uint8,
        ).reshape(-1)
        if snapshot.size != n_done.size or processed.size != n_done.size:
            raise ValueError(
                "incomplete T0 compact state: deadline vectors must match n_done"
            )
        if np.any((processed != 0) & (processed != 1)):
            raise ValueError("deadline_processed must contain only zero or one")
        if np.any(snapshot < -1) or np.any(snapshot > np.iinfo(np.int32).max):
            raise ValueError("deadline_snapshot values must fit int32 and be at least -1")
        if np.any((processed == 0) & (snapshot != -1)):
            raise ValueError("unprocessed deadlines must have snapshot -1")
        if np.any((processed == 1) & (snapshot < 0)):
            raise ValueError("processed deadlines must have nonnegative snapshots")
        failure_array = np.asarray(compact_state["absorbing_failure"]).reshape(-1)
        if failure_array.size != 1 or failure_array[0] not in (False, True, 0, 1):
            raise ValueError("absorbing_failure must be one boolean value")
        return {
            "schema_version": DOOB_COMPACT_STATE_SCHEMA,
            "state_partial": False,
            "t": time_value,
            "rows": rows,
            "n_done": n_done.astype(np.uint16),
            "deadline_snapshot": snapshot.astype(np.int32),
            "deadline_processed": processed.astype(np.uint8),
            "absorbing_failure": bool(failure_array[0]),
        }

    legacy_names = {"", "compact_markov_v1", DOOB_LEGACY_PARTIAL_STATE_SCHEMA}
    if schema in legacy_names and allow_legacy_partial:
        return {
            "schema_version": DOOB_LEGACY_PARTIAL_STATE_SCHEMA,
            "state_partial": True,
            "t": time_value,
            "rows": rows,
            "n_done": n_done.astype(np.uint16),
            "deadline_snapshot": np.full(n_done.size, -1, dtype=np.int32),
            "deadline_processed": np.zeros(n_done.size, dtype=np.uint8),
            "absorbing_failure": False,
        }
    if schema in legacy_names:
        raise ValueError(
            "incomplete T0 compact state: use allow_legacy_partial_state=True "
            "for explicitly labeled compatibility"
        )
    raise ValueError(f"unsupported compact state schema: {schema!r}")


def serialize_compact_state(compact_state: Mapping[str, Any]) -> str:
    state = normalize_compact_state(compact_state)
    payload = {
        "schema_version": state["schema_version"],
        "t": float(state["t"]),
        "rows": np.asarray(state["rows"], dtype=float).tolist(),
        "n_done": np.asarray(state["n_done"], dtype=int).tolist(),
        "deadline_snapshot": np.asarray(
            state["deadline_snapshot"],
            dtype=int,
        ).tolist(),
        "deadline_processed": np.asarray(
            state["deadline_processed"],
            dtype=int,
        ).tolist(),
        "absorbing_failure": bool(state["absorbing_failure"]),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def compact_state_terminal_success(
    compact_state: Mapping[str, Any],
    *,
    n_need: Sequence[int],
) -> bool:
    state = normalize_compact_state(compact_state)
    required = np.asarray(list(n_need), dtype=np.int64).reshape(-1)
    snapshot = np.asarray(state["deadline_snapshot"], dtype=np.int64).reshape(-1)
    processed = np.asarray(state["deadline_processed"], dtype=np.uint8).reshape(-1)
    if required.size != snapshot.size:
        raise ValueError("n_need must match the compact state's subclass dimension")
    if np.any(required < 0):
        raise ValueError("n_need must be nonnegative")
    if not np.all(processed == 1):
        raise ValueError("terminal success requires every deadline to be processed")
    return bool(
        not state["absorbing_failure"]
        and np.all(snapshot >= required)
    )


def build_doob_group_names(stages, transport_segments) -> list[str]:
    groups: list[str] = []
    for stage in stages:
        groups += [
            f"proc_phase_internal@{stage}",
            f"proc_complete_to_output@{stage}",
            f"proc_complete_blocked@{stage}",
            f"proc_complete_final@{stage}",
        ]
    for source, destination in transport_segments:
        groups += [
            f"tr_phase_internal@{source}->{destination}",
            f"tr_arrive_enqueue@{source}->{destination}",
            f"tr_arrive_blocked@{source}->{destination}",
        ]
    return groups


def _canonical_json(value: Mapping[str, Any]) -> str:
    return json.dumps(
        dict(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _validate_hashed_payload(
    value: Mapping[str, Any] | None,
    *,
    schema: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"full-state Graph-KBE requires {label}")
    payload = dict(value)
    if str(payload.get("schema_version", "")) != schema:
        raise ValueError(f"{label} must use {schema}")
    supplied = str(payload.pop("sha256", ""))
    if len(supplied) != 64 or canonical_sha256(payload) != supplied:
        raise ValueError(f"{label} sha256 mismatch")
    return {**payload, "sha256": supplied}


@dataclass
class _CompactStateColumnStore:
    offsets: list[int] = field(default_factory=lambda: [0])
    job_id: list[int] = field(default_factory=list)
    class_idx: list[int] = field(default_factory=list)
    stage_pos: list[int] = field(default_factory=list)
    loc_kind: list[int] = field(default_factory=list)
    stage_idx: list[int] = field(default_factory=list)
    aux_idx: list[int] = field(default_factory=list)
    slot_idx: list[int] = field(default_factory=list)
    phase_left: list[int] = field(default_factory=list)
    flag: list[int] = field(default_factory=list)
    ready_time: list[float] = field(default_factory=list)
    n_done: list[np.ndarray] = field(default_factory=list)
    deadline_snapshot: list[np.ndarray] = field(default_factory=list)
    deadline_processed: list[np.ndarray] = field(default_factory=list)
    absorbing_failure: list[int] = field(default_factory=list)
    recorded_mask: list[int] = field(default_factory=list)

    def snapshot_lengths(self) -> dict[str, int]:
        return {
            name: len(getattr(self, name))
            for name in (
                "offsets",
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
                "n_done",
                "deadline_snapshot",
                "deadline_processed",
                "absorbing_failure",
                "recorded_mask",
            )
        }

    def restore_lengths(self, snapshot: Mapping[str, int]) -> None:
        for name, length in snapshot.items():
            values = getattr(self, name)
            del values[int(length) :]

    def append(self, state: Mapping[str, Any]) -> None:
        rows = np.asarray(state["rows"], dtype=np.float64).reshape(-1, 10)
        for row in rows:
            self.job_id.append(int(row[0]))
            self.class_idx.append(int(row[1]))
            self.stage_pos.append(int(row[2]))
            self.loc_kind.append(int(row[3]))
            self.stage_idx.append(int(row[4]))
            self.aux_idx.append(int(row[5]))
            self.slot_idx.append(int(row[6]))
            self.phase_left.append(int(row[7]))
            self.flag.append(int(row[8]))
            self.ready_time.append(float(row[9]))
        self.offsets.append(len(self.job_id))
        self.n_done.append(np.asarray(state["n_done"], dtype=np.uint16).reshape(-1))
        self.deadline_snapshot.append(
            np.asarray(state["deadline_snapshot"], dtype=np.int32).reshape(-1)
        )
        self.deadline_processed.append(
            np.asarray(state["deadline_processed"], dtype=np.uint8).reshape(-1)
        )
        self.absorbing_failure.append(int(bool(state["absorbing_failure"])))
        self.recorded_mask.append(1)

    def append_missing(self) -> None:
        self.offsets.append(len(self.job_id))
        self.n_done.append(np.zeros(0, dtype=np.uint16))
        self.deadline_snapshot.append(np.zeros(0, dtype=np.int32))
        self.deadline_processed.append(np.zeros(0, dtype=np.uint8))
        self.absorbing_failure.append(0)
        self.recorded_mask.append(0)

    def to_dict(
        self,
        *,
        prefix: str,
        record_count: int,
        dimension: int,
        time_dtype: Any,
    ) -> dict[str, Any]:
        if len(self.offsets) != record_count + 1:
            raise ValueError(f"{prefix} offsets do not match the record count")
        if any(
            len(values) != record_count
            for values in (
                self.n_done,
                self.deadline_snapshot,
                self.deadline_processed,
                self.absorbing_failure,
                self.recorded_mask,
            )
        ):
            raise ValueError(f"{prefix} row metadata do not match the record count")
        n_done = np.zeros((record_count, dimension), dtype=np.uint16)
        snapshot = np.full((record_count, dimension), -1, dtype=np.int32)
        processed = np.zeros((record_count, dimension), dtype=np.uint8)
        for index in range(record_count):
            if not self.recorded_mask[index]:
                continue
            if self.n_done[index].size != dimension:
                raise ValueError(f"{prefix} subclass dimension changed")
            n_done[index, :] = self.n_done[index]
            snapshot[index, :] = self.deadline_snapshot[index]
            processed[index, :] = self.deadline_processed[index]
        return {
            f"{prefix}_offsets": np.asarray(self.offsets, dtype=np.int64),
            f"{prefix}_job_id": np.asarray(self.job_id, dtype=np.int32),
            f"{prefix}_class_idx": np.asarray(self.class_idx, dtype=np.int16),
            f"{prefix}_stage_pos": np.asarray(self.stage_pos, dtype=np.int16),
            f"{prefix}_loc_kind": np.asarray(self.loc_kind, dtype=np.int8),
            f"{prefix}_stage_idx": np.asarray(self.stage_idx, dtype=np.int16),
            f"{prefix}_aux_idx": np.asarray(self.aux_idx, dtype=np.int16),
            f"{prefix}_slot_idx": np.asarray(self.slot_idx, dtype=np.int16),
            f"{prefix}_phase_left": np.asarray(self.phase_left, dtype=np.int16),
            f"{prefix}_flag": np.asarray(self.flag, dtype=np.int8),
            f"{prefix}_ready_time": np.asarray(self.ready_time, dtype=time_dtype),
            f"{prefix}_n_done": n_done,
            f"{prefix}_deadline_snapshot": snapshot,
            f"{prefix}_deadline_processed": processed,
            f"{prefix}_absorbing_failure": np.asarray(
                self.absorbing_failure, dtype=np.uint8
            ),
            f"{prefix}_recorded_mask": np.asarray(
                self.recorded_mask, dtype=np.uint8
            ),
        }


@dataclass
class DoobTransitionTapeBuilder:
    feature_names: list[str]
    group_names: list[str]
    allow_legacy_partial_state: bool = False
    successor_dtype: Any = np.float16
    rate_dtype: Any = np.float32
    require_full_successor_state: bool = False
    graph_context: Mapping[str, Any] | None = None
    path_calendar: Mapping[str, Any] | None = None
    enabled_offsets: list[int] = field(default_factory=lambda: [0])
    enabled_group_id: list[int] = field(default_factory=list)
    enabled_event_kind: list[int] = field(default_factory=list)
    enabled_entity_id: list[int] = field(default_factory=list)
    enabled_rate: list[float] = field(default_factory=list)
    enabled_successor_features: list[np.ndarray] = field(default_factory=list)
    realized_local_index: list[int] = field(default_factory=list)
    slice_t: list[float] = field(default_factory=list)
    row_enabled_event_keys: list[list[tuple[str, int]]] = field(default_factory=list)
    recorded_mask: list[int] = field(default_factory=list)
    state_payload: list[str] = field(default_factory=list)
    interface_t: list[float] = field(default_factory=list)
    interface_kind: list[int] = field(default_factory=list)
    interface_entity_id: list[int] = field(default_factory=list)
    interface_pre_state: list[str] = field(default_factory=list)
    interface_post_state: list[str] = field(default_factory=list)
    interface_pre_features: list[np.ndarray] = field(default_factory=list)
    interface_post_features: list[np.ndarray] = field(default_factory=list)
    interface_feature_recorded_mask: list[int] = field(default_factory=list)
    interface_mapping_metadata: list[str] = field(default_factory=list)
    _current_state_store: _CompactStateColumnStore = field(
        default_factory=_CompactStateColumnStore, init=False, repr=False
    )
    _successor_state_store: _CompactStateColumnStore = field(
        default_factory=_CompactStateColumnStore, init=False, repr=False
    )
    _state_encoding: str = field(default="", init=False, repr=False)
    _state_dimension: int | None = field(default=None, init=False, repr=False)
    _graph_context_json: str = field(default="", init=False, repr=False)
    _path_calendar_json: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        if self.require_full_successor_state:
            context = _validate_hashed_payload(
                self.graph_context,
                schema=GRAPH_CONTEXT_SCHEMA,
                label="graph_context",
            )
            calendar = _validate_hashed_payload(
                self.path_calendar,
                schema=PATH_CALENDAR_SCHEMA,
                label="path_calendar",
            )
            if str(context.get("information_structure", "")) != "conditioned_calendar":
                raise ValueError(
                    "full-state Graph-KBE v4 requires conditioned_calendar"
                )
            self.graph_context = context
            self.path_calendar = calendar
            self._graph_context_json = _canonical_json(context)
            self._path_calendar_json = _canonical_json(calendar)

    def _register_state_contract(self, state: Mapping[str, Any]) -> None:
        schema = str(state["schema_version"])
        dimension = int(np.asarray(state["n_done"]).size)
        if self._state_encoding and self._state_encoding != schema:
            raise ValueError("cannot mix full and legacy-partial compact states")
        if self._state_dimension is not None and self._state_dimension != dimension:
            raise ValueError("compact state subclass dimension changed within one tape")
        self._state_encoding = schema
        self._state_dimension = dimension

    def _normalize_builder_state(
        self,
        compact_state: Mapping[str, Any],
        *,
        label: str,
    ) -> dict[str, Any]:
        if self.require_full_successor_state:
            if str(compact_state.get("schema_version", "")) != DOOB_GRAPH_KBE_STATE_SCHEMA:
                raise ValueError(
                    f"{label} must use compact_markov_v3_graph_kbe"
                )
            assert self.graph_context is not None
            state = normalize_graph_kbe_state(
                compact_state,
                context=self.graph_context,
            )
            return {
                **state,
                "state_partial": False,
            }
        return normalize_compact_state(
            compact_state,
            allow_legacy_partial=self.allow_legacy_partial_state,
        )

    def append_slice(
        self,
        *,
        t: float,
        enabled_events: list[dict[str, Any]],
        record_successors: bool = True,
        state_payload: str = "",
        compact_state: dict[str, Any] | None = None,
    ) -> int:
        time_value = float(t)
        if not np.isfinite(time_value):
            raise ValueError("slice time must be finite")
        if self.require_full_successor_state and not record_successors:
            if compact_state is not None or enabled_events or str(state_payload):
                raise ValueError(
                    "v4 sparse carrier slices cannot contain partial state or events"
                )
        if (
            self.require_full_successor_state
            and record_successors
            and compact_state is None
        ):
            raise ValueError("v4 retained rows require a current compact state")

        current_state = (
            self._normalize_builder_state(compact_state, label="current state")
            if compact_state is not None
            else None
        )
        if self.require_full_successor_state and current_state is not None and not np.isclose(
            float(current_state["t"]), time_value, rtol=0.0, atol=1e-12
        ):
            raise ValueError("current state time must equal slice time")

        prepared_events: list[dict[str, Any]] = []
        if record_successors:
            for event in enabled_events:
                if not isinstance(event, Mapping):
                    raise ValueError("enabled events must be mappings")
                group_id = int(event["group_id"])
                event_kind = int(event["event_kind"])
                entity_id = int(event["entity_id"])
                event_type = str(event["event_type"])
                rate = float(event["rate"])
                if group_id < 0 or group_id >= len(self.group_names):
                    raise ValueError("enabled event group_id is outside group_names")
                if event_kind not in DOOB_EVENT_KIND_NAMES:
                    raise ValueError("unsupported enabled event_kind")
                if entity_id < 0 or not event_type:
                    raise ValueError("enabled event identity is invalid")
                if not np.isfinite(rate) or rate <= 0.0:
                    raise ValueError("enabled event rate must be positive and finite")
                vector = np.asarray(
                    event["successor_features"], dtype=self.successor_dtype
                ).reshape(len(self.feature_names))
                if not np.all(np.isfinite(vector)):
                    raise ValueError("enabled successor features must be finite")
                successor_state = None
                if self.require_full_successor_state:
                    if "successor_state" not in event:
                        raise ValueError(
                            "every enabled event requires successor_state"
                        )
                    successor_state = self._normalize_builder_state(
                        event["successor_state"],
                        label="successor state",
                    )
                    if not np.isclose(
                        float(successor_state["t"]),
                        time_value,
                        rtol=0.0,
                        atol=1e-12,
                    ):
                        raise ValueError("successor state time must equal slice time")
                    if current_state is None or np.asarray(
                        successor_state["n_done"]
                    ).size != np.asarray(current_state["n_done"]).size:
                        raise ValueError(
                            "current and successor subclass dimensions must match"
                        )
                prepared_events.append(
                    {
                        "group_id": group_id,
                        "event_kind": event_kind,
                        "entity_id": entity_id,
                        "event_type": event_type,
                        "rate": rate,
                        "successor_features": vector,
                        "successor_state": successor_state,
                    }
                )

        if current_state is not None:
            self._register_state_contract(current_state)
        for event in prepared_events:
            successor_state = event["successor_state"]
            if successor_state is not None:
                self._register_state_contract(successor_state)

        keys: list[tuple[str, int]] = []
        for event in prepared_events:
            self.enabled_group_id.append(event["group_id"])
            self.enabled_event_kind.append(event["event_kind"])
            self.enabled_entity_id.append(event["entity_id"])
            self.enabled_rate.append(event["rate"])
            self.enabled_successor_features.append(event["successor_features"])
            keys.append((event["event_type"], event["entity_id"]))
            if event["successor_state"] is not None:
                self._successor_state_store.append(event["successor_state"])

        self.enabled_offsets.append(len(self.enabled_group_id))
        self.realized_local_index.append(-1)
        self.slice_t.append(time_value)
        self.row_enabled_event_keys.append(keys)
        self.recorded_mask.append(1 if record_successors else 0)
        self.state_payload.append(str(state_payload) if state_payload else "")
        if current_state is None:
            self._current_state_store.append_missing()
        else:
            self._current_state_store.append(current_state)
        return len(self.realized_local_index) - 1

    def append_interface(
        self,
        *,
        kind: str,
        t: float,
        entity_id: int,
        pre_state: Mapping[str, Any],
        post_state: Mapping[str, Any],
        pre_features: Sequence[float] | np.ndarray | None = None,
        post_features: Sequence[float] | np.ndarray | None = None,
        mapping_metadata: Mapping[str, Any] | None = None,
    ) -> int:
        normalized_kind = str(kind).strip().lower()
        if normalized_kind not in DOOB_INTERFACE_KIND:
            raise ValueError(f"unsupported deterministic interface kind: {kind!r}")
        time_value = float(t)
        if not np.isfinite(time_value):
            raise ValueError("interface time must be finite")
        pre = normalize_compact_state(pre_state)
        post = normalize_compact_state(post_state)
        if np.asarray(pre["n_done"]).size != np.asarray(post["n_done"]).size:
            raise ValueError("interface pre/post subclass dimensions must match")
        if (pre_features is None) != (post_features is None):
            raise ValueError(
                "interface pre_features and post_features must be recorded together"
            )
        if pre_features is None:
            pre_vector = np.zeros(len(self.feature_names), dtype=self.successor_dtype)
            post_vector = np.zeros(len(self.feature_names), dtype=self.successor_dtype)
            feature_recorded = 0
        else:
            pre_vector = np.asarray(
                pre_features,
                dtype=self.successor_dtype,
            ).reshape(len(self.feature_names))
            post_vector = np.asarray(
                post_features,
                dtype=self.successor_dtype,
            ).reshape(len(self.feature_names))
            if not np.all(np.isfinite(pre_vector)) or not np.all(
                np.isfinite(post_vector)
            ):
                raise ValueError("interface projected features must be finite")
            feature_recorded = 1
        pre_payload = serialize_compact_state(pre)
        post_payload = serialize_compact_state(post)
        metadata_payload = json.dumps(
            dict(mapping_metadata or {}),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        self._register_state_contract(pre)
        self._register_state_contract(post)
        self.interface_t.append(time_value)
        self.interface_kind.append(DOOB_INTERFACE_KIND[normalized_kind])
        self.interface_entity_id.append(int(entity_id))
        self.interface_pre_state.append(pre_payload)
        self.interface_post_state.append(post_payload)
        self.interface_pre_features.append(pre_vector)
        self.interface_post_features.append(post_vector)
        self.interface_feature_recorded_mask.append(feature_recorded)
        self.interface_mapping_metadata.append(metadata_payload)
        return len(self.interface_kind) - 1

    def mark_realized(
        self,
        row_index: int | None,
        event_type: str,
        entity_id: int,
    ) -> None:
        if row_index is None or row_index < 0 or row_index >= len(self.realized_local_index):
            return
        key = (str(event_type), int(entity_id))
        for local_index, candidate in enumerate(self.row_enabled_event_keys[row_index]):
            if candidate == key:
                self.realized_local_index[row_index] = int(local_index)
                return

    def to_dict(self) -> dict[str, Any]:
        enabled_count = len(self.enabled_group_id)
        feature_count = len(self.feature_names)
        successor = (
            np.vstack(self.enabled_successor_features).astype(
                self.successor_dtype,
                copy=False,
            )
            if self.enabled_successor_features
            else np.zeros((0, feature_count), dtype=self.successor_dtype)
        )
        is_v4 = bool(self.require_full_successor_state)
        output = {
            "schema": DOOB_GRAPH_KBE_TAPE_SCHEMA if is_v4 else DOOB_TAPE_SCHEMA,
            "feature_names": list(self.feature_names),
            "group_names": list(self.group_names),
            "event_kind_names": [
                DOOB_EVENT_KIND_NAMES[index]
                for index in sorted(DOOB_EVENT_KIND_NAMES)
            ],
            "enabled_offsets": np.asarray(self.enabled_offsets, dtype=np.int64),
            "enabled_group_id": np.asarray(self.enabled_group_id, dtype=np.int16),
            "enabled_event_kind": np.asarray(
                self.enabled_event_kind,
                dtype=np.int16,
            ),
            "enabled_entity_id": np.asarray(self.enabled_entity_id, dtype=np.int16),
            "enabled_rate": np.asarray(self.enabled_rate, dtype=self.rate_dtype),
            "enabled_successor_features": successor,
            "realized_local_index": np.asarray(
                self.realized_local_index,
                dtype=np.int16,
            ),
            "slice_t": np.asarray(
                self.slice_t,
                dtype=DOOB_GRAPH_KBE_TIME_DTYPE if is_v4 else np.float32,
            ),
            "recorded_mask": np.asarray(self.recorded_mask, dtype=np.uint8),
            "n_slices": int(len(self.realized_local_index)),
            "n_enabled_transitions": int(enabled_count),
            "interface_kind_names": [
                DOOB_INTERFACE_KIND_NAMES[index]
                for index in sorted(DOOB_INTERFACE_KIND_NAMES)
            ],
            "interface_t": np.asarray(
                self.interface_t,
                dtype=DOOB_INTERFACE_TIME_DTYPE,
            ),
            "interface_kind": np.asarray(self.interface_kind, dtype=np.int8),
            "interface_entity_id": np.asarray(
                self.interface_entity_id,
                dtype=np.int32,
            ),
            "interface_pre_state": np.asarray(
                self.interface_pre_state,
                dtype=np.str_,
            ),
            "interface_post_state": np.asarray(
                self.interface_post_state,
                dtype=np.str_,
            ),
            "interface_pre_features": (
                np.vstack(self.interface_pre_features).astype(
                    self.successor_dtype,
                    copy=False,
                )
                if self.interface_pre_features
                else np.zeros(
                    (0, feature_count),
                    dtype=self.successor_dtype,
                )
            ),
            "interface_post_features": (
                np.vstack(self.interface_post_features).astype(
                    self.successor_dtype,
                    copy=False,
                )
                if self.interface_post_features
                else np.zeros(
                    (0, feature_count),
                    dtype=self.successor_dtype,
                )
            ),
            "interface_feature_recorded_mask": np.asarray(
                self.interface_feature_recorded_mask,
                dtype=np.uint8,
            ),
            "interface_mapping_metadata": np.asarray(
                self.interface_mapping_metadata,
                dtype=np.str_,
            ),
            "n_interfaces": int(len(self.interface_kind)),
        }
        if any(self.state_payload):
            output["state_payload"] = np.asarray(self.state_payload, dtype=np.str_)
        dimension = int(self._state_dimension or 0)
        current_record_count = len(self.realized_local_index)
        if is_v4 or any(self._current_state_store.recorded_mask):
            output.update(
                {
                    "state_encoding": np.asarray(
                        self._state_encoding, dtype=np.str_
                    ),
                    "state_partial": np.asarray(
                        int(
                            self._state_encoding
                            == DOOB_LEGACY_PARTIAL_STATE_SCHEMA
                        ),
                        dtype=np.uint8,
                    ),
                    **self._current_state_store.to_dict(
                        prefix="state",
                        record_count=current_record_count,
                        dimension=dimension,
                        time_dtype=(
                            DOOB_GRAPH_KBE_TIME_DTYPE if is_v4 else np.float32
                        ),
                    ),
                }
            )
        if is_v4:
            if len(self._successor_state_store.recorded_mask) != enabled_count:
                raise ValueError(
                    "v4 enabled transitions and successor states are not one-to-one"
                )
            assert self.graph_context is not None
            assert self.path_calendar is not None
            output.update(
                {
                    "graph_context_json": self._graph_context_json,
                    "graph_context_sha256": str(self.graph_context["sha256"]),
                    "path_calendar_json": self._path_calendar_json,
                    "path_calendar_sha256": str(self.path_calendar["sha256"]),
                    "successor_state_encoding": np.asarray(
                        DOOB_GRAPH_KBE_STATE_SCHEMA, dtype=np.str_
                    ),
                    "successor_state_partial": np.asarray(0, dtype=np.uint8),
                    **self._successor_state_store.to_dict(
                        prefix="successor_state",
                        record_count=enabled_count,
                        dimension=dimension,
                        time_dtype=DOOB_GRAPH_KBE_TIME_DTYPE,
                    ),
                }
            )
        return output
