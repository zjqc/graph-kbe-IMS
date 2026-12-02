"""Exhaustive finite-state oracle for the full-state Graph-KBE reset.

The reference island is intentionally tiny but uses the production PH event
kernel, deterministic release/deadline interfaces, v3 state contract, and
heterogeneous graph encoder.  It is the exact gate between physical semantics
and later learned KBE objectives.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .case_3x4_delta5 import DBNParams, SubClass
from .ph_ctmc import PHSpec
from .ph_ctmc_sim import (
    AGVState,
    JobToken,
    MachineState,
    PHSystemState,
    apply_zero_time_closure,
    build_graph_kbe_state,
    clone_ph_system_state,
    enumerate_enabled_ph_events,
    replay_enabled_ph_event,
)
from .full_state_graph_contract import (
    FullStateGraph,
    PolicyReducedState,
    build_path_calendar,
    build_static_graph_context,
    canonical_sha256,
    encode_full_state_graph,
    reduce_policy_state,
)
from .main_exact_oracle import (
    backward_with_interfaces,
    ctmc_expm_action,
    validate_generator,
)


@dataclass(frozen=True)
class MicroIslandProblem:
    params: DBNParams
    tau_min: float
    breakpoints: tuple[float, ...]
    initial_state: Mapping[str, Any]
    terminal_target: Callable[[Mapping[str, Any]], float]
    context: Mapping[str, Any]
    calendar: Mapping[str, Any]


@dataclass(frozen=True)
class MicroTransition:
    interval_index: int
    source_index: int
    successor_index: int
    event_type: str
    entity_id: int
    event_kind: str
    rate: float
    replay_time: float


@dataclass(frozen=True)
class EnumeratedMicroIsland:
    problem: MicroIslandProblem
    breakpoints: np.ndarray
    states: tuple[dict[str, Any], ...]
    state_keys: tuple[str, ...]
    active_masks_by_interval: tuple[np.ndarray, ...]
    generators: tuple[np.ndarray, ...]
    interface_maps: tuple[np.ndarray, ...]
    terminal_values: np.ndarray
    transitions: tuple[MicroTransition, ...]
    state_count: int


@dataclass(frozen=True)
class ExactMicroCommittor:
    oracle: EnumeratedMicroIsland
    values: tuple[np.ndarray, ...]
    interval_end_values: tuple[np.ndarray, ...]
    max_terminal_defect: float
    max_interface_defect: float
    max_kbe_residual: float
    max_generic_backward_defect: float


@dataclass(frozen=True)
class ExactCompletionTrace:
    case_id: str
    path_id: str
    resource_mode: str
    event_rows: tuple[dict[str, Any], ...]
    completion_time_by_job: dict[int, float]
    due_time_by_job: dict[int, float]
    original_job_ids: tuple[int, ...]
    success: bool
    mechanism_trace: dict[str, Any]


@dataclass(frozen=True)
class NestedReplayOutcome:
    path_id: str
    base_success: bool
    high_success: bool
    original_completion_equal: bool


def _ph(phases: int, rate: float) -> PHSpec:
    phases_value = int(phases)
    rate_value = float(rate)
    return PHSpec(
        kind="erlang",
        phases=phases_value,
        rate=rate_value,
        mean_min=phases_value / rate_value,
        std_min=np.sqrt(phases_value) / rate_value,
        approx_mean_min=phases_value / rate_value,
        approx_std_min=np.sqrt(phases_value) / rate_value,
        target_cv=1.0 / np.sqrt(phases_value),
        approx_cv=1.0 / np.sqrt(phases_value),
        truncation_used=False,
    )


def _clone_micro_state(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "system": clone_ph_system_state(state["system"]),
        "deadline_snapshot": np.asarray(
            state["deadline_snapshot"], dtype=np.int32
        ).copy(),
        "deadline_processed": np.asarray(
            state["deadline_processed"], dtype=np.uint8
        ).copy(),
        "absorbing_failure": bool(state["absorbing_failure"]),
    }


def _normalize_output_ready_order(
    params: DBNParams, system: PHSystemState
) -> None:
    stage_index = {str(stage): index for index, stage in enumerate(params.stages)}
    ordered = sorted(
        (
            float(ready_time),
            int(stage_index[str(stage)]),
            int(job_id),
        )
        for stage in params.stages
        for job_id, ready_time in system.stage_outputs[stage]
    )
    ready_rank = {
        (stage_idx, job_id): rank
        for rank, (_ready, stage_idx, job_id) in enumerate(ordered)
    }
    for stage in params.stages:
        stage_idx = stage_index[str(stage)]
        system.stage_outputs[stage] = deque(
            (
                int(job_id),
                float(ready_rank[(stage_idx, int(job_id))]),
            )
            for job_id, _ready_time in system.stage_outputs[stage]
        )


def _located_job_ids(system: PHSystemState) -> set[int]:
    located: set[int] = set()
    for queue in system.stage_queues.values():
        located.update(int(job_id) for job_id in queue)
    for output in system.stage_outputs.values():
        located.update(int(job_id) for job_id, _ready in output)
    for machines in system.machines_by_stage.values():
        located.update(
            int(machine.job_id)
            for machine in machines
            if machine.job_id is not None
        )
    located.update(
        int(agv.job_id) for agv in system.agvs if agv.job_id is not None
    )
    return located


def _apply_scheduled_interface(
    problem: MicroIslandProblem,
    state: Mapping[str, Any],
    interface_time: float,
) -> dict[str, Any]:
    result = _clone_micro_state(state)
    system = result["system"]
    time_value = float(interface_time)

    for class_idx, subclass in enumerate(problem.params.subclasses):
        deadline_time = float(subclass.due_min + problem.tau_min)
        if not math.isclose(deadline_time, time_value, rel_tol=0.0, abs_tol=1e-12):
            continue
        if bool(result["deadline_processed"][class_idx]):
            raise ValueError("micro deadline interface was applied twice")
        snapshot = int(system.n_done[class_idx])
        result["deadline_snapshot"][class_idx] = snapshot
        result["deadline_processed"][class_idx] = 1
        if snapshot < int(subclass.count):
            result["absorbing_failure"] = True

    located = _located_job_ids(system)
    release_rows = sorted(
        (
            dict(row)
            for row in problem.calendar["release_rows"]
            if math.isclose(
                float(row["release_time"]),
                time_value,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ),
        key=lambda row: int(row["job_id"]),
    )
    for row in release_rows:
        job_id = int(row["job_id"])
        job = system.jobs[job_id]
        if job.completed or job_id in located:
            raise ValueError("micro release interface found an already released job")
        system.stage_queues[job.current_stage].append(job_id)
        located.add(job_id)
        apply_zero_time_closure(time_value, problem.params, system)

    _normalize_output_ready_order(problem.params, system)
    return result


def build_reference_micro_island() -> MicroIslandProblem:
    """Build the fixed two-job island used as the exactness gate."""

    ph_t = _ph(2, 1.0)
    ph_m = _ph(1, 0.75)
    ph_tr = _ph(1, 1.25)
    subclasses = [
        SubClass("A_early", "A", 2.0, 1, "T"),
        SubClass("A_terminal", "A", 3.0, 1, "T"),
    ]
    params = DBNParams(
        delta_min=1.0,
        horizon_min=3.0,
        T_steps=3,
        stages=["T", "M"],
        stage_cap={"T": 1, "M": 1},
        agv_cap=1,
        buf_in_cap={"T": 2, "M": 1},
        buf_out_cap={"T": 1, "M": 1},
        routes={"A": ["T", "M"]},
        transport_segments=[("T", "M")],
        seg_index={("T", "M"): 0},
        subclasses=subclasses,
        C=2,
        pmf_proc={
            ("T", "A"): np.asarray([1.0]),
            ("M", "A"): np.asarray([1.0]),
        },
        pmf_tr={("T", "M"): np.asarray([1.0])},
        proc_stats={
            ("T", "A"): (ph_t.mean_min, ph_t.std_min),
            ("M", "A"): (ph_m.mean_min, ph_m.std_min),
        },
        tr_stats={("T", "M"): (ph_tr.mean_min, ph_tr.std_min)},
        ph_proc={("T", "A"): ph_t, ("M", "A"): ph_m},
        ph_tr={("T", "M"): ph_tr},
        ph_summary={},
        release=np.zeros((3, 2, 2), dtype=int),
        release_window_min=0.0,
        sim_backend="ph_ctmc",
        simulation_policy={
            "dispatch_rule": "fcfs",
            "transport_dispatch_rule": "oldest_ready_first",
        },
        execution={
            "source_config_sha256": "e" * 64,
            "source_commit": "f" * 40,
        },
        ph_ctmc_cfg={},
    )
    jobs = [
        JobToken(
            job_id=0,
            class_idx=0,
            base_type="A",
            route=("T", "M"),
            release_time=0.0,
            due_min=2.0,
        ),
        JobToken(
            job_id=1,
            class_idx=1,
            base_type="A",
            route=("T", "M"),
            release_time=1.0,
            due_min=3.0,
        ),
    ]
    system = PHSystemState(
        jobs=jobs,
        stage_queues={"T": deque([0]), "M": deque()},
        stage_outputs={"T": deque(), "M": deque()},
        machines_by_stage={
            "T": [MachineState(stage="T", machine_idx=0)],
            "M": [MachineState(stage="M", machine_idx=1)],
        },
        agvs=[AGVState(agv_idx=0)],
        n_done=np.zeros(2, dtype=int),
    )
    apply_zero_time_closure(0.0, params, system)
    initial_state = {
        "system": system,
        "deadline_snapshot": np.asarray([-1, -1], dtype=np.int32),
        "deadline_processed": np.asarray([0, 0], dtype=np.uint8),
        "absorbing_failure": False,
    }
    context = build_static_graph_context(params, tau_min=0.0)
    calendar = build_path_calendar(jobs)

    def terminal_target(state: Mapping[str, Any]) -> float:
        snapshot = np.asarray(state["deadline_snapshot"], dtype=int)
        processed = np.asarray(state["deadline_processed"], dtype=np.uint8)
        system_state: PHSystemState = state["system"]
        return float(
            bool(processed[0])
            and int(snapshot[0]) >= 1
            and not bool(state["absorbing_failure"])
            and int(system_state.n_done[1]) >= 1
        )

    return MicroIslandProblem(
        params=params,
        tau_min=0.0,
        breakpoints=(0.0, 1.0, 2.0, 3.0),
        initial_state=initial_state,
        terminal_target=terminal_target,
        context=context,
        calendar=calendar,
    )


def micro_policy_reduced_state(
    problem: MicroIslandProblem,
    state: Mapping[str, Any],
    state_time: float = 0.0,
) -> PolicyReducedState:
    normalized_state = _clone_micro_state(state)
    _normalize_output_ready_order(problem.params, normalized_state["system"])
    full_state = build_graph_kbe_state(
        now=float(state_time),
        params=problem.params,
        system=normalized_state["system"],
        deadline_snapshot=normalized_state["deadline_snapshot"],
        deadline_processed=normalized_state["deadline_processed"],
        absorbing_failure=normalized_state["absorbing_failure"],
        context=problem.context,
    )
    return reduce_policy_state(full_state, problem.context)


def micro_state_key(
    problem: MicroIslandProblem, state: Mapping[str, Any]
) -> str:
    reduced = micro_policy_reduced_state(problem, state, 0.0)
    return canonical_sha256(
        {
            "schema_version": reduced.schema_version,
            "jobs": reduced.jobs,
            "n_done": reduced.n_done,
            "deadline_snapshot": reduced.deadline_snapshot,
            "deadline_processed": reduced.deadline_processed,
            "absorbing_failure": reduced.absorbing_failure,
        }
    )


def build_micro_state_graph(
    problem: MicroIslandProblem,
    state: Mapping[str, Any],
    state_time: float,
) -> FullStateGraph:
    normalized_state = _clone_micro_state(state)
    _normalize_output_ready_order(problem.params, normalized_state["system"])
    full_state = build_graph_kbe_state(
        now=float(state_time),
        params=problem.params,
        system=normalized_state["system"],
        deadline_snapshot=normalized_state["deadline_snapshot"],
        deadline_processed=normalized_state["deadline_processed"],
        absorbing_failure=normalized_state["absorbing_failure"],
        context=problem.context,
    )
    return encode_full_state_graph(
        full_state,
        context=problem.context,
        calendar=problem.calendar,
    )


def _oracle_replay_time(system: PHSystemState) -> float:
    ready_values = [
        float(ready_time)
        for output in system.stage_outputs.values()
        for _job_id, ready_time in output
    ]
    return float(max(ready_values, default=-1.0) + 1.0)


def replay_micro_event(
    problem: MicroIslandProblem,
    state: Mapping[str, Any],
    *,
    event_type: str,
    entity_id: int,
) -> dict[str, Any]:
    replay_time = _oracle_replay_time(state["system"])
    successor_system, _activated = replay_enabled_ph_event(
        now=replay_time,
        params=problem.params,
        system=state["system"],
        event_type=str(event_type),
        entity_id=int(entity_id),
    )
    _normalize_output_ready_order(problem.params, successor_system)
    return {
        "system": successor_system,
        "deadline_snapshot": np.asarray(
            state["deadline_snapshot"], dtype=np.int32
        ).copy(),
        "deadline_processed": np.asarray(
            state["deadline_processed"], dtype=np.uint8
        ).copy(),
        "absorbing_failure": bool(state["absorbing_failure"]),
    }


def enumerate_micro_island(
    problem: MicroIslandProblem,
) -> EnumeratedMicroIsland:
    """Breadth-first enumerate a common super-state across all intervals."""

    breakpoints = np.asarray(problem.breakpoints, dtype=np.float64).reshape(-1)
    if breakpoints.size < 2 or not np.all(np.isfinite(breakpoints)):
        raise ValueError("micro breakpoints must contain finite intervals")
    if np.any(np.diff(breakpoints) <= 0.0):
        raise ValueError("micro breakpoints must be strictly increasing")

    states: list[dict[str, Any]] = []
    state_keys: list[str] = []
    state_index: dict[str, int] = {}

    def register(state: Mapping[str, Any]) -> tuple[int, bool]:
        candidate = _clone_micro_state(state)
        _normalize_output_ready_order(problem.params, candidate["system"])
        key = micro_state_key(problem, candidate)
        if key in state_index:
            return state_index[key], False
        index = len(states)
        state_index[key] = index
        states.append(candidate)
        state_keys.append(key)
        return index, True

    initial_index, _ = register(problem.initial_state)
    start_indices = [initial_index]
    active_sets: list[set[int]] = []
    interface_mappings: list[dict[int, int]] = []
    transitions: list[MicroTransition] = []

    for interval_index in range(breakpoints.size - 1):
        active: set[int] = set()
        pending: deque[int] = deque(sorted(set(start_indices)))
        while pending:
            source_index = int(pending.popleft())
            if source_index in active:
                continue
            active.add(source_index)
            source_state = states[source_index]
            replay_time = _oracle_replay_time(source_state["system"])
            enabled = enumerate_enabled_ph_events(
                replay_time, problem.params, source_state["system"]
            )
            for event in enabled:
                successor = replay_micro_event(
                    problem,
                    source_state,
                    event_type=str(event["event_type"]),
                    entity_id=int(event["entity_id"]),
                )
                successor_index, is_new = register(successor)
                if successor_index == source_index:
                    raise ValueError(
                        "full-state micro replay collapsed a physical PH event"
                    )
                transitions.append(
                    MicroTransition(
                        interval_index=interval_index,
                        source_index=source_index,
                        successor_index=successor_index,
                        event_type=str(event["event_type"]),
                        entity_id=int(event["entity_id"]),
                        event_kind=str(event["event_kind_name"]),
                        rate=float(event["rate"]),
                        replay_time=replay_time,
                    )
                )
                if is_new or successor_index not in active:
                    pending.append(successor_index)
        active_sets.append(active)

        if interval_index < breakpoints.size - 2:
            interface_time = float(breakpoints[interval_index + 1])
            mapping: dict[int, int] = {}
            next_start: list[int] = []
            for source_index in sorted(active):
                post_state = _apply_scheduled_interface(
                    problem, states[source_index], interface_time
                )
                post_index, _ = register(post_state)
                mapping[source_index] = post_index
                next_start.append(post_index)
            interface_mappings.append(mapping)
            start_indices = sorted(set(next_start))

    state_count = len(states)
    active_masks: list[np.ndarray] = []
    for active in active_sets:
        mask = np.zeros(state_count, dtype=bool)
        mask[list(sorted(active))] = True
        active_masks.append(mask)

    generators: list[np.ndarray] = []
    for interval_index in range(breakpoints.size - 1):
        generator = np.zeros((state_count, state_count), dtype=np.float64)
        for transition in transitions:
            if transition.interval_index != interval_index:
                continue
            generator[
                transition.source_index, transition.successor_index
            ] += transition.rate
        for row_index in range(state_count):
            generator[row_index, row_index] = -float(generator[row_index].sum())
        validate_generator(generator, atol=1e-12)
        generators.append(generator)

    interfaces: list[np.ndarray] = []
    for mapping in interface_mappings:
        interface = np.eye(state_count, dtype=np.float64)
        for source_index, destination_index in mapping.items():
            interface[source_index, :] = 0.0
            interface[source_index, destination_index] = 1.0
        if not np.all(interface >= 0.0) or not np.all(
            interface.sum(axis=1) == 1.0
        ):
            raise ValueError("micro deterministic interface is not row stochastic")
        interfaces.append(interface)

    terminal_values = np.asarray(
        [float(problem.terminal_target(state)) for state in states],
        dtype=np.float64,
    )
    if np.any((terminal_values < 0.0) | (terminal_values > 1.0)):
        raise ValueError("micro terminal target must be in [0, 1]")
    return EnumeratedMicroIsland(
        problem=problem,
        breakpoints=breakpoints,
        states=tuple(states),
        state_keys=tuple(state_keys),
        active_masks_by_interval=tuple(active_masks),
        generators=tuple(generators),
        interface_maps=tuple(interfaces),
        terminal_values=terminal_values,
        transitions=tuple(transitions),
        state_count=state_count,
    )


def solve_micro_committor(
    oracle: EnumeratedMicroIsland,
) -> ExactMicroCommittor:
    """Solve the piecewise backward problem and audit exact defects."""

    interval_count = len(oracle.generators)
    values: list[np.ndarray] = [
        np.zeros(oracle.state_count, dtype=np.float64)
        for _ in range(interval_count + 1)
    ]
    interval_end_values: list[np.ndarray] = [
        np.zeros(oracle.state_count, dtype=np.float64)
        for _ in range(interval_count)
    ]
    values[-1] = np.asarray(oracle.terminal_values, dtype=np.float64).copy()

    interface_defects: list[float] = []
    kbe_defects: list[float] = []
    for interval_index in range(interval_count - 1, -1, -1):
        if interval_index == interval_count - 1:
            end_value = values[-1].copy()
        else:
            end_value = (
                oracle.interface_maps[interval_index] @ values[interval_index + 1]
            )
            interface_defects.append(
                float(
                    np.max(
                        np.abs(
                            end_value
                            - oracle.interface_maps[interval_index]
                            @ values[interval_index + 1]
                        )
                    )
                )
            )
        interval_end_values[interval_index] = end_value
        duration = float(
            oracle.breakpoints[interval_index + 1]
            - oracle.breakpoints[interval_index]
        )
        values[interval_index] = ctmc_expm_action(
            oracle.generators[interval_index],
            end_value,
            horizon=duration,
        )
        midpoint_duration = duration / 2.0
        midpoint_value = ctmc_expm_action(
            oracle.generators[interval_index],
            end_value,
            horizon=midpoint_duration,
        )
        derivative = -oracle.generators[interval_index] @ midpoint_value
        kbe_defects.append(
            float(
                np.max(
                    np.abs(
                        derivative
                        + oracle.generators[interval_index] @ midpoint_value
                    )
                )
            )
        )

    generic = backward_with_interfaces(
        generators=oracle.generators,
        breakpoints=oracle.breakpoints,
        terminal_value=oracle.terminal_values,
        interface_maps=oracle.interface_maps,
    )
    generic_defect = float(np.max(np.abs(values[0] - generic)))
    terminal_defect = float(np.max(np.abs(values[-1] - oracle.terminal_values)))
    all_values = np.vstack(values)
    if np.any(all_values < -1e-12) or np.any(all_values > 1.0 + 1e-12):
        raise ValueError("exact micro committor left the probability interval")
    return ExactMicroCommittor(
        oracle=oracle,
        values=tuple(np.asarray(value, dtype=np.float64) for value in values),
        interval_end_values=tuple(
            np.asarray(value, dtype=np.float64) for value in interval_end_values
        ),
        max_terminal_defect=terminal_defect,
        max_interface_defect=max(interface_defects, default=0.0),
        max_kbe_residual=max(kbe_defects, default=0.0),
        max_generic_backward_defect=generic_defect,
    )


def evaluate_micro_committor(
    solution: ExactMicroCommittor, time: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return exact h(t), its analytic time derivative, and interval index."""

    oracle = solution.oracle
    time_value = float(time)
    if not math.isfinite(time_value):
        raise ValueError("micro lookup time must be finite")
    if time_value < float(oracle.breakpoints[0]) or time_value > float(
        oracle.breakpoints[-1]
    ):
        raise ValueError("micro lookup time is outside the oracle horizon")
    if time_value == float(oracle.breakpoints[-1]):
        return (
            np.asarray(solution.values[-1], dtype=np.float64).copy(),
            np.zeros(oracle.state_count, dtype=np.float64),
            len(oracle.generators) - 1,
        )
    interval_index = int(
        np.searchsorted(oracle.breakpoints, time_value, side="right") - 1
    )
    interval_end = float(oracle.breakpoints[interval_index + 1])
    generator = oracle.generators[interval_index]
    value = ctmc_expm_action(
        generator,
        solution.interval_end_values[interval_index],
        horizon=interval_end - time_value,
    )
    derivative = -generator @ value
    return (
        np.asarray(value, dtype=np.float64),
        np.asarray(derivative, dtype=np.float64),
        interval_index,
    )


class ExactLookupCommittor:
    """Exact graph-hash adapter for production KBE loss tests."""

    def __init__(
        self,
        oracle: EnumeratedMicroIsland,
        solution: ExactMicroCommittor,
    ) -> None:
        if solution.oracle is not oracle:
            raise ValueError("lookup solution belongs to a different oracle")
        self.oracle = oracle
        self.solution = solution
        self._hash_cache: dict[tuple[float, int], dict[str, int]] = {}
        self._interface_hash_cache: dict[
            tuple[str, float, int], dict[str, int]
        ] = {}

    def _hash_to_state(self, time: float, interval_index: int) -> dict[str, int]:
        cache_key = (float(time), int(interval_index))
        if cache_key in self._hash_cache:
            return self._hash_cache[cache_key]
        active = self.oracle.active_masks_by_interval[interval_index]
        mapping: dict[str, int] = {}
        for state_index in np.flatnonzero(active):
            graph = build_micro_state_graph(
                self.oracle.problem,
                self.oracle.states[int(state_index)],
                float(time),
            )
            if graph.canonical_sha256 in mapping:
                raise ValueError("micro graph hash collision")
            mapping[graph.canonical_sha256] = int(state_index)
        self._hash_cache[cache_key] = mapping
        return mapping

    def _interface_hash_to_state(
        self,
        *,
        time: float,
        interval_index: int,
        side: str,
    ) -> dict[str, int]:
        cache_key = (str(side), float(time), int(interval_index))
        if cache_key in self._interface_hash_cache:
            return self._interface_hash_cache[cache_key]
        if side == "left":
            active = self.oracle.active_masks_by_interval[interval_index]
        elif side == "right":
            active = self.oracle.active_masks_by_interval[interval_index + 1]
        else:
            raise ValueError("micro interface lookup side must be left or right")
        mapping: dict[str, int] = {}
        for state_index in np.flatnonzero(active):
            graph = build_micro_state_graph(
                self.oracle.problem,
                self.oracle.states[int(state_index)],
                float(time),
            )
            if graph.canonical_sha256 in mapping:
                raise ValueError("micro interface graph hash collision")
            mapping[graph.canonical_sha256] = int(state_index)
        self._interface_hash_cache[cache_key] = mapping
        return mapping

    def interface_values(
        self,
        pre_graph_hashes: str | Sequence[str],
        post_graph_hashes: str | Sequence[str],
        times: float | Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact left/right values for deterministic interface pairs."""

        pre_hashes = (
            [str(pre_graph_hashes)]
            if isinstance(pre_graph_hashes, str)
            else [str(value) for value in pre_graph_hashes]
        )
        post_hashes = (
            [str(post_graph_hashes)]
            if isinstance(post_graph_hashes, str)
            else [str(value) for value in post_graph_hashes]
        )
        time_values = np.asarray(times, dtype=np.float64).reshape(-1)
        if time_values.size == 1 and len(pre_hashes) != 1:
            time_values = np.repeat(time_values, len(pre_hashes))
        if len(pre_hashes) != len(post_hashes) or time_values.size != len(
            pre_hashes
        ):
            raise ValueError("micro interface hashes and times must align")

        pre_values = np.zeros(len(pre_hashes), dtype=np.float64)
        post_values = np.zeros(len(pre_hashes), dtype=np.float64)
        internal_breakpoints = np.asarray(
            self.oracle.breakpoints[1:-1], dtype=np.float64
        )
        for row_index, (pre_hash, post_hash, time_value) in enumerate(
            zip(pre_hashes, post_hashes, time_values)
        ):
            matches = np.flatnonzero(
                np.isclose(
                    internal_breakpoints,
                    float(time_value),
                    rtol=0.0,
                    atol=1e-12,
                )
            )
            if matches.size != 1:
                raise ValueError(
                    "micro deterministic interface time is not an internal breakpoint"
                )
            left_interval = int(matches[0])
            pre_mapping = self._interface_hash_to_state(
                time=float(time_value),
                interval_index=left_interval,
                side="left",
            )
            post_mapping = self._interface_hash_to_state(
                time=float(time_value),
                interval_index=left_interval,
                side="right",
            )
            if pre_hash not in pre_mapping or post_hash not in post_mapping:
                raise ValueError("graph hash is not active on its interface side")
            pre_state_index = pre_mapping[pre_hash]
            post_state_index = post_mapping[post_hash]
            interface_row = self.oracle.interface_maps[left_interval][
                pre_state_index
            ]
            if not np.isclose(
                float(interface_row[post_state_index]),
                1.0,
                rtol=0.0,
                atol=0.0,
            ) or not np.isclose(
                float(np.sum(interface_row)),
                1.0,
                rtol=0.0,
                atol=0.0,
            ):
                raise ValueError("pre/post graphs do not form an oracle interface pair")
            pre_values[row_index] = self.solution.interval_end_values[
                left_interval
            ][pre_state_index]
            post_values[row_index] = self.solution.values[left_interval + 1][
                post_state_index
            ]
        return pre_values, post_values

    def value_and_derivative(
        self,
        graph_hashes: str | Sequence[str],
        times: float | Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        hashes = (
            [str(graph_hashes)]
            if isinstance(graph_hashes, str)
            else [str(value) for value in graph_hashes]
        )
        time_values = np.asarray(times, dtype=np.float64).reshape(-1)
        if time_values.size == 1 and len(hashes) != 1:
            time_values = np.repeat(time_values, len(hashes))
        if time_values.size != len(hashes):
            raise ValueError("graph hashes and lookup times must align")
        values = np.zeros(len(hashes), dtype=np.float64)
        derivatives = np.zeros(len(hashes), dtype=np.float64)
        for row_index, (graph_hash, time_value) in enumerate(
            zip(hashes, time_values)
        ):
            value_vector, derivative_vector, interval_index = (
                evaluate_micro_committor(self.solution, float(time_value))
            )
            mapping = self._hash_to_state(float(time_value), interval_index)
            if graph_hash not in mapping:
                raise ValueError("graph hash is not active at the requested time")
            state_index = mapping[graph_hash]
            values[row_index] = value_vector[state_index]
            derivatives[row_index] = derivative_vector[state_index]
        return values, derivatives

    def __call__(
        self,
        graph_hashes: str | Sequence[str],
        times: float | Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        values, _derivatives = self.value_and_derivative(graph_hashes, times)
        return values

    def derivative(
        self,
        graph_hashes: str | Sequence[str],
        times: float | Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        _values, derivatives = self.value_and_derivative(graph_hashes, times)
        return derivatives


def _exact_case_jobs(case: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    rows = case.get("jobs")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("exact replay case requires a jobs list")
    jobs: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("exact replay job rows must be mappings")
        job_id = int(row["job_id"])
        if job_id in jobs:
            raise ValueError(f"duplicate exact replay job_id={job_id}")
        due_time = float(row["due_time_min"])
        release_time = float(row.get("release_time_min", 0.0))
        if not math.isfinite(due_time) or not math.isfinite(release_time):
            raise ValueError("exact replay job times must be finite")
        jobs[job_id] = {
            "job_id": job_id,
            "product": str(row.get("product", "")),
            "release_time_min": release_time,
            "due_time_min": due_time,
            "original_job": bool(row.get("original_job", True)),
        }
    if not jobs:
        raise ValueError("exact replay case requires at least one job")
    return jobs


def _exact_event_tape(
    case: Mapping[str, Any], resource_mode: str
) -> list[dict[str, Any]]:
    event_tapes = case.get("event_tapes")
    if not isinstance(event_tapes, Mapping):
        raise ValueError("exact replay case requires event_tapes")
    mode = str(resource_mode)
    selected = event_tapes.get(mode)
    if selected is None and mode == "default":
        selected = event_tapes.get("resource_enabled")
    if not isinstance(selected, Sequence) or isinstance(
        selected, (str, bytes)
    ):
        raise ValueError(f"exact replay event tape is missing for mode={mode!r}")
    return [dict(row) for row in selected]


def exact_completion_trace(
    case: Mapping[str, Any],
    *,
    resource_mode: str = "default",
) -> ExactCompletionTrace:
    """Replay a frozen deterministic event order with exact resource clocks."""

    jobs = _exact_case_jobs(case)
    tape = _exact_event_tape(case, resource_mode)
    event_end: dict[str, float] = {}
    resource_ready: dict[str, float] = {}
    completion: dict[int, float] = {}
    event_rows: list[dict[str, Any]] = []
    resource_busy: dict[str, float] = {}
    blocking_min = 0.0
    starvation_min = 0.0
    agv_busy_min = 0.0
    agv_blocked_unload_min = 0.0

    for event_index, source in enumerate(tape):
        event_id = str(source.get("event_id", "")).strip()
        if not event_id or event_id in event_end:
            raise ValueError("exact replay event_id values must be unique")
        job_id = int(source["job_id"])
        if job_id not in jobs:
            raise ValueError(f"exact replay event references unknown job_id={job_id}")
        duration = float(source["duration_min"])
        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError("exact replay event duration must be finite and nonnegative")
        resource_id = str(source.get("resource_id", "")).strip()
        if not resource_id:
            raise ValueError("exact replay event requires resource_id")
        predecessor_id = source.get("predecessor_event_id")
        if predecessor_id is None:
            predecessor_ready = float(jobs[job_id]["release_time_min"])
        else:
            predecessor_key = str(predecessor_id)
            if predecessor_key not in event_end:
                raise ValueError(
                    "exact replay predecessor must appear earlier in the tape"
                )
            predecessor_ready = event_end[predecessor_key]
        start = max(
            predecessor_ready,
            float(resource_ready.get(resource_id, 0.0)),
        )
        end = start + duration
        event_end[event_id] = end
        resource_ready[resource_id] = end
        completion[job_id] = max(completion.get(job_id, 0.0), end)
        resource_busy[resource_id] = resource_busy.get(resource_id, 0.0) + duration

        kind = str(source.get("kind", ""))
        blocking = float(source.get("blocking_min", 0.0))
        starvation = float(source.get("starvation_min", 0.0))
        blocked_unload = float(source.get("agv_blocked_unload_min", 0.0))
        if min(blocking, starvation, blocked_unload) < 0.0:
            raise ValueError("exact replay mechanism durations must be nonnegative")
        blocking_min += blocking
        starvation_min += starvation
        agv_blocked_unload_min += blocked_unload
        if kind == "transport":
            agv_busy_min += duration
        event_rows.append(
            {
                "event_index": event_index,
                "event_id": event_id,
                "job_id": job_id,
                "kind": kind,
                "stage": source.get("stage"),
                "segment": source.get("segment"),
                "resource_id": resource_id,
                "predecessor_event_id": predecessor_id,
                "duration_min": duration,
                "start_min": start,
                "end_min": end,
                "queue_delay_min": start - predecessor_ready,
                "blocking_min": blocking,
                "starvation_min": starvation,
                "agv_blocked_unload_min": blocked_unload,
            }
        )

    missing_jobs = sorted(set(jobs) - set(completion))
    if missing_jobs:
        raise ValueError(f"exact replay jobs have no completion event: {missing_jobs}")
    due_by_job = {
        job_id: float(row["due_time_min"]) for job_id, row in jobs.items()
    }
    success = all(
        completion[job_id] <= due_by_job[job_id] + 1e-12 for job_id in jobs
    )
    return ExactCompletionTrace(
        case_id=str(case.get("case_id", "exact_case")),
        path_id=str(case.get("path_id", "exact_path_000")),
        resource_mode=str(resource_mode),
        event_rows=tuple(event_rows),
        completion_time_by_job=dict(sorted(completion.items())),
        due_time_by_job=dict(sorted(due_by_job.items())),
        original_job_ids=tuple(
            sorted(
                job_id
                for job_id, row in jobs.items()
                if bool(row["original_job"])
            )
        ),
        success=bool(success),
        mechanism_trace={
            "blocking_min": blocking_min,
            "starvation_min": starvation_min,
            "agv_busy_min": agv_busy_min,
            "agv_blocked_unload_min": agv_blocked_unload_min,
            "resource_busy_min": dict(sorted(resource_busy.items())),
        },
    )


def evaluate_success_on_trace(
    trace: ExactCompletionTrace,
    *,
    due_shift: float = 0.0,
) -> bool:
    """Evaluate all-job on-time success without changing the completion trace."""

    shift = float(due_shift)
    if not math.isfinite(shift):
        raise ValueError("due_shift must be finite")
    return all(
        completion
        <= float(trace.due_time_by_job[job_id]) + shift + 1e-12
        for job_id, completion in trace.completion_time_by_job.items()
    )


def _replay_payload(trace: ExactCompletionTrace) -> dict[str, Any]:
    return {
        "path_id": trace.path_id,
        "events": [dict(row) for row in trace.event_rows],
        "completion_time_by_job": {
            str(key): value
            for key, value in trace.completion_time_by_job.items()
        },
        "due_time_by_job": {
            str(key): value for key, value in trace.due_time_by_job.items()
        },
        "original_job_ids": list(trace.original_job_ids),
        "success": trace.success,
        "mechanism_trace": dict(trace.mechanism_trace),
    }


def replay(case: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical default exact replay payload."""

    return _replay_payload(exact_completion_trace(case))


def replay_with_new_resource_disabled(
    expanded_case: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay an expanded design while forcing the added resource off."""

    return _replay_payload(
        exact_completion_trace(
            expanded_case,
            resource_mode="resource_disabled",
        )
    )


def original_jobs_are_identical(
    base_case: Mapping[str, Any],
    high_case: Mapping[str, Any],
) -> bool:
    """Return whether original jobs and their frozen events are byte-semantic peers."""

    base_jobs = _exact_case_jobs(base_case)
    high_jobs = _exact_case_jobs(high_case)
    original_ids = {
        job_id
        for job_id, row in base_jobs.items()
        if bool(row["original_job"])
    }
    if {
        job_id
        for job_id, row in high_jobs.items()
        if bool(row["original_job"])
    } != original_ids:
        return False
    if any(base_jobs[job_id] != high_jobs.get(job_id) for job_id in original_ids):
        return False
    base_events = [
        row
        for row in _exact_event_tape(base_case, "default")
        if int(row["job_id"]) in original_ids
    ]
    high_events = [
        row
        for row in _exact_event_tape(high_case, "default")
        if int(row["job_id"]) in original_ids
    ]
    return canonical_sha256(base_events) == canonical_sha256(high_events)


def exact_nested_replay_outcomes(
    base_case: Mapping[str, Any],
    high_case: Mapping[str, Any],
) -> tuple[NestedReplayOutcome, ...]:
    """Evaluate a demand pair whose original jobs use an identical event tape."""

    if not original_jobs_are_identical(base_case, high_case):
        raise ValueError("higher-demand replay changed original jobs or events")
    base_trace = exact_completion_trace(base_case)
    high_trace = exact_completion_trace(high_case)
    original_equal = all(
        math.isclose(
            base_trace.completion_time_by_job[job_id],
            high_trace.completion_time_by_job[job_id],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for job_id in base_trace.original_job_ids
    )
    return (
        NestedReplayOutcome(
            path_id=base_trace.path_id,
            base_success=base_trace.success,
            high_success=high_trace.success,
            original_completion_equal=original_equal,
        ),
    )


def first_event_divergence(
    base_trace: ExactCompletionTrace,
    changed_trace: ExactCompletionTrace,
) -> dict[str, Any] | None:
    """Return the first exact event-row divergence, including missing tails."""

    row_count = max(len(base_trace.event_rows), len(changed_trace.event_rows))
    for index in range(row_count):
        base_row = (
            dict(base_trace.event_rows[index])
            if index < len(base_trace.event_rows)
            else None
        )
        changed_row = (
            dict(changed_trace.event_rows[index])
            if index < len(changed_trace.event_rows)
            else None
        )
        if base_row != changed_row:
            return {
                "event_index": index,
                "base_event": base_row,
                "changed_event": changed_row,
            }
    return None
