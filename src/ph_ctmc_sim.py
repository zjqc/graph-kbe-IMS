"""真正的 PH-CTMC 连续时间事件驱动仿真器。

本模块在连续时间轴上维护事件优先队列。加工时间与运输时间均采用
PH（Phase-Type，位相型）分布的 Erlang 近似，因此当“尚余多少阶段”被纳入状态时，
系统就是一个真正的 CTMC（Continuous-Time Markov Chain，连续时间马尔可夫链）。

相较于旧版离散时间近似，这里最重要的新增是：
1. 事件按真实连续时间发生；
2. 统计量通过时间积分获得；
3. 为路径空间 ELBO 显式收集“状态上下文 × 事件组”的局部核统计量，并将
   holding-time（持留时间）项并入连续时间路径测度比。

当前路径空间层使用的充分统计量是：
- counts[m, g]    ：在上下文掩码 m 下，事件组 g 实际发生的次数；
- exposures[m, g] ：在上下文掩码 m 下，事件组 g 的 ∫ λ_g(x_t) dt 曝光量。

若局部倾斜参数为 η_{c,g}，当前上下文掩码为 m，则定义

    θ_m(g) = Σ_c m_c η_{c,g}

倾斜后的连续时间率为

    λ^Q_g(x) = λ^P_g(x) exp(θ_m(g)).

于是单条路径的对数测度比可以重建为

    log(dQ/dP)
      = Σ_{m,g} counts[m,g] θ_m(g)
        - Σ_{m,g} exposures[m,g] (exp(θ_m(g)) - 1).

这比之前仅在嵌入跳链上做经验重加权更接近解析局部转移核。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import count
from collections.abc import Mapping
from typing import Any, Optional
from copy import deepcopy
import math
import json
import numpy as np

from .resource_conditioning import resource_snapshot_features

from .case_3x4_delta5 import DBNParams
from .dbn_model import BASIC_FEATURE_ORDER
from .ph_ctmc import PHSpec
from .path_tape import (
    PATH_TAPE_COUNT_DTYPE,
    PATH_TAPE_DT_DTYPE,
    PATH_TAPE_EXPOSURE_DTYPE,
    PATH_TAPE_FEATURE_DTYPE,
    make_compact_path_tape_dict,
)
from .doob_tape import (
    DOOB_ACTION_STATE_SCHEMA,
    DOOB_COMPACT_STATE_SCHEMA,
    DOOB_EVENT_KIND,
    DOOB_GRAPH_KBE_TAPE_SCHEMA,
    DOOB_TAPE_SCHEMA,
    DoobTransitionTapeBuilder,
    build_doob_group_names,
)
from .full_state_graph_contract import (
    GRAPH_KBE_STATE_SCHEMA,
    build_path_calendar,
    build_static_graph_context,
    normalize_graph_kbe_state,
)


@dataclass
class JobToken:
    """单件工件状态。"""

    job_id: int
    class_idx: int
    base_type: str
    route: tuple[str, ...]
    release_time: float
    due_min: float
    stage_pos: int = 0
    completed: bool = False
    released: bool = False

    @property
    def current_stage(self) -> str:
        return self.route[self.stage_pos]

    @property
    def has_next_stage(self) -> bool:
        return self.stage_pos < len(self.route) - 1

    @property
    def next_stage(self) -> Optional[str]:
        return self.route[self.stage_pos + 1] if self.has_next_stage else None


@dataclass
class MachineState:
    """单台机器的当前状态。"""

    stage: str
    machine_idx: int
    job_id: Optional[int] = None
    class_idx: Optional[int] = None
    ph: Optional[PHSpec] = None
    phases_left: int = 0
    blocked_complete: bool = False
    event_version: int = 0

    @property
    def busy(self) -> bool:
        return self.job_id is not None


@dataclass
class AGVState:
    """单台 AGV 的当前状态。"""

    agv_idx: int
    job_id: Optional[int] = None
    class_idx: Optional[int] = None
    src_stage: Optional[str] = None
    dst_stage: Optional[str] = None
    ph: Optional[PHSpec] = None
    phases_left: int = 0
    blocked_unload: bool = False
    event_version: int = 0

    @property
    def busy(self) -> bool:
        return self.job_id is not None


@dataclass
class PHSystemState:
    """Mutable physical PH state shared by simulation and counterfactual replay."""

    jobs: list[JobToken]
    stage_queues: dict[str, deque[int]]
    stage_outputs: dict[str, deque[tuple[int, float]]]
    machines_by_stage: dict[str, list[MachineState]]
    agvs: list[AGVState]
    n_done: np.ndarray


@dataclass(frozen=True, order=True)
class ActivatedClock:
    """A PH clock that must be scheduled after a physical mutation."""

    event_type: str
    entity_id: int


def clone_ph_system_state(system: PHSystemState) -> PHSystemState:
    """Return a physically independent copy suitable for event replay."""

    if not isinstance(system, PHSystemState):
        raise TypeError("system must be a PHSystemState")
    return deepcopy(system)


def _job_for_id(system: PHSystemState, job_id: int) -> JobToken:
    jid = int(job_id)
    if 0 <= jid < len(system.jobs) and int(system.jobs[jid].job_id) == jid:
        return system.jobs[jid]
    matches = [job for job in system.jobs if int(job.job_id) == jid]
    if len(matches) != 1:
        raise ValueError(f"unknown or duplicate job identity: {jid}")
    return matches[0]


def _machine_for_id(
    params: DBNParams, system: PHSystemState, entity_id: int
) -> MachineState:
    target = int(entity_id)
    offset = 0
    for stage in params.stages:
        machines = system.machines_by_stage.get(stage, [])
        local_id = target - offset
        if 0 <= local_id < len(machines):
            candidate = machines[local_id]
            if int(candidate.machine_idx) == target:
                return candidate
        offset += len(machines)
    matches = [
        machine
        for stage in params.stages
        for machine in system.machines_by_stage.get(stage, [])
        if int(machine.machine_idx) == target
    ]
    if len(matches) != 1:
        raise ValueError(f"unknown machine identity: {target}")
    return matches[0]


def _agv_for_id(system: PHSystemState, entity_id: int) -> AGVState:
    target = int(entity_id)
    if 0 <= target < len(system.agvs):
        candidate = system.agvs[target]
        if int(candidate.agv_idx) == target:
            return candidate
    matches = [agv for agv in system.agvs if int(agv.agv_idx) == target]
    if len(matches) != 1:
        raise ValueError(f"unknown AGV identity: {target}")
    return matches[0]


def _clear_machine(machine: MachineState) -> None:
    machine.job_id = None
    machine.class_idx = None
    machine.ph = None
    machine.phases_left = 0
    machine.blocked_complete = False


def _clear_agv(agv: AGVState) -> None:
    agv.job_id = None
    agv.class_idx = None
    agv.src_stage = None
    agv.dst_stage = None
    agv.ph = None
    agv.phases_left = 0
    agv.blocked_unload = False


def _dedupe_activated_clocks(
    clocks: list[ActivatedClock],
) -> tuple[ActivatedClock, ...]:
    seen: set[tuple[str, int]] = set()
    ordered: list[ActivatedClock] = []
    for clock in clocks:
        key = (str(clock.event_type), int(clock.entity_id))
        if key not in seen:
            ordered.append(clock)
            seen.add(key)
    return tuple(ordered)


def build_graph_kbe_state(
    *,
    now: float,
    params: DBNParams,
    system: PHSystemState,
    deadline_snapshot: np.ndarray,
    deadline_processed: np.ndarray,
    absorbing_failure: bool,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize the complete unfinished physical state under the v3 contract."""

    stage_to_idx = {str(stage): index for index, stage in enumerate(params.stages)}
    rows: list[list[float]] = []
    located_job_ids: list[int] = []

    for stage in params.stages:
        stage_index = stage_to_idx[str(stage)]
        for slot, job_id in enumerate(system.stage_queues[stage]):
            job = _job_for_id(system, int(job_id))
            located_job_ids.append(int(job_id))
            rows.append(
                [
                    int(job_id),
                    int(job.class_idx),
                    int(job.stage_pos),
                    1,
                    stage_index,
                    -1,
                    slot,
                    0,
                    0,
                    0.0,
                ]
            )
        for slot, (job_id, ready_time) in enumerate(system.stage_outputs[stage]):
            job = _job_for_id(system, int(job_id))
            located_job_ids.append(int(job_id))
            rows.append(
                [
                    int(job_id),
                    int(job.class_idx),
                    int(job.stage_pos),
                    2,
                    stage_index,
                    -1,
                    slot,
                    0,
                    0,
                    float(ready_time),
                ]
            )

    for stage in params.stages:
        stage_index = stage_to_idx[str(stage)]
        for local_id, machine in enumerate(system.machines_by_stage[stage]):
            if machine.job_id is None:
                continue
            job = _job_for_id(system, int(machine.job_id))
            located_job_ids.append(int(machine.job_id))
            rows.append(
                [
                    int(machine.job_id),
                    int(job.class_idx),
                    int(job.stage_pos),
                    3,
                    stage_index,
                    -1,
                    local_id,
                    int(machine.phases_left),
                    int(bool(machine.blocked_complete)),
                    0.0,
                ]
            )

    for agv in sorted(system.agvs, key=lambda value: int(value.agv_idx)):
        if agv.job_id is None:
            continue
        if agv.src_stage is None or agv.dst_stage is None:
            raise ValueError("busy AGV requires source and destination stages")
        job = _job_for_id(system, int(agv.job_id))
        located_job_ids.append(int(agv.job_id))
        rows.append(
            [
                int(agv.job_id),
                int(job.class_idx),
                int(job.stage_pos),
                4,
                stage_to_idx[str(agv.src_stage)],
                stage_to_idx[str(agv.dst_stage)],
                int(agv.agv_idx),
                int(agv.phases_left),
                int(bool(agv.blocked_unload)),
                0.0,
            ]
        )

    located = set(located_job_ids)
    for job in system.jobs:
        job_id = int(job.job_id)
        if bool(job.completed) or job_id in located:
            continue
        rows.append(
            [
                job_id,
                int(job.class_idx),
                int(job.stage_pos),
                0,
                stage_to_idx[str(job.current_stage)],
                -1,
                0,
                0,
                int(bool(job.released)),
                float(job.release_time),
            ]
        )

    state = {
        "schema_version": GRAPH_KBE_STATE_SCHEMA,
        "t": float(now),
        "rows": np.asarray(rows, dtype=np.float64).reshape(-1, 10),
        "n_done": np.asarray(system.n_done, dtype=np.uint16).reshape(-1),
        "deadline_snapshot": np.asarray(deadline_snapshot, dtype=np.int32).reshape(-1),
        "deadline_processed": np.asarray(deadline_processed, dtype=np.uint8).reshape(-1),
        "absorbing_failure": bool(absorbing_failure),
    }
    return normalize_graph_kbe_state(state, context=context)


def _classify_enabled_ph_event(
    *,
    params: DBNParams,
    system: PHSystemState,
    event_type: str,
    entity_id: int,
) -> tuple[str, str, int, float]:
    if event_type == "machine_phase":
        machine = _machine_for_id(params, system, entity_id)
        if not (
            machine.busy
            and machine.ph is not None
            and int(machine.phases_left) >= 1
            and not machine.blocked_complete
        ):
            raise ValueError(f"machine PH clock {entity_id} is not enabled")
        stage = str(machine.stage)
        rate = float(machine.ph.rate)
        if machine.phases_left > 1:
            kind_name = "machine_phase_internal"
            group_name = f"proc_phase_internal@{stage}"
        else:
            assert machine.job_id is not None
            job = _job_for_id(system, int(machine.job_id))
            if job.has_next_stage:
                if len(system.stage_outputs[stage]) < int(params.buf_out_cap[stage]):
                    kind_name = "machine_complete_to_output"
                    group_name = f"proc_complete_to_output@{stage}"
                else:
                    kind_name = "machine_complete_blocked"
                    group_name = f"proc_complete_blocked@{stage}"
            else:
                kind_name = "machine_complete_final"
                group_name = f"proc_complete_final@{stage}"
        return group_name, kind_name, DOOB_EVENT_KIND[kind_name], rate

    if event_type == "agv_phase":
        agv = _agv_for_id(system, entity_id)
        if not (
            agv.busy
            and agv.ph is not None
            and int(agv.phases_left) >= 1
            and not agv.blocked_unload
        ):
            raise ValueError(f"AGV PH clock {entity_id} is not enabled")
        if agv.src_stage is None or agv.dst_stage is None:
            raise ValueError("enabled AGV clock requires source and destination")
        source, destination = str(agv.src_stage), str(agv.dst_stage)
        rate = float(agv.ph.rate)
        if agv.phases_left > 1:
            kind_name = "agv_phase_internal"
            group_name = f"tr_phase_internal@{source}->{destination}"
        elif len(system.stage_queues[destination]) < int(
            params.buf_in_cap[destination]
        ):
            kind_name = "agv_arrive_enqueue"
            group_name = f"tr_arrive_enqueue@{source}->{destination}"
        else:
            kind_name = "agv_arrive_blocked"
            group_name = f"tr_arrive_blocked@{source}->{destination}"
        return group_name, kind_name, DOOB_EVENT_KIND[kind_name], rate

    raise ValueError(f"unsupported PH event type: {event_type!r}")


def enumerate_enabled_ph_events(
    now: float, params: DBNParams, system: PHSystemState
) -> list[dict[str, Any]]:
    """Enumerate each enabled physical PH clock exactly once from the pre-state."""

    pre_state_time = float(now)
    if not math.isfinite(pre_state_time):
        raise ValueError("enabled-event time must be finite")
    events: list[dict[str, Any]] = []
    for stage in params.stages:
        for machine in system.machines_by_stage.get(stage, []):
            if not (
                machine.busy
                and machine.ph is not None
                and int(machine.phases_left) >= 1
                and not machine.blocked_complete
            ):
                continue
            group_name, kind_name, kind, rate = _classify_enabled_ph_event(
                params=params,
                system=system,
                event_type="machine_phase",
                entity_id=int(machine.machine_idx),
            )
            events.append(
                {
                    "event_type": "machine_phase",
                    "entity_id": int(machine.machine_idx),
                    "group_name": group_name,
                    "event_kind_name": kind_name,
                    "event_kind": int(kind),
                    "rate": float(rate),
                    "pre_state_time": pre_state_time,
                }
            )
    for agv in sorted(system.agvs, key=lambda value: int(value.agv_idx)):
        if not (
            agv.busy
            and agv.ph is not None
            and int(agv.phases_left) >= 1
            and not agv.blocked_unload
        ):
            continue
        group_name, kind_name, kind, rate = _classify_enabled_ph_event(
            params=params,
            system=system,
            event_type="agv_phase",
            entity_id=int(agv.agv_idx),
        )
        events.append(
            {
                "event_type": "agv_phase",
                "entity_id": int(agv.agv_idx),
                "group_name": group_name,
                "event_kind_name": kind_name,
                "event_kind": int(kind),
                "rate": float(rate),
                "pre_state_time": pre_state_time,
            }
        )
    return events


def apply_zero_time_closure(
    now: float, params: DBNParams, system: PHSystemState
) -> tuple[ActivatedClock, ...]:
    """Apply deterministic unblocking/dispatch until the physical state is stable."""

    closure_time = float(now)
    if not math.isfinite(closure_time):
        raise ValueError("zero-time closure time must be finite")
    stage_index = {str(stage): index for index, stage in enumerate(params.stages)}
    activated: list[ActivatedClock] = []
    changed = True
    while changed:
        changed = False

        for stage in params.stages:
            output_capacity = int(params.buf_out_cap[stage])
            for machine in system.machines_by_stage[stage]:
                if not machine.blocked_complete:
                    continue
                if len(system.stage_outputs[stage]) < output_capacity:
                    if machine.job_id is None:
                        raise ValueError("blocked machine has no job")
                    system.stage_outputs[stage].append(
                        (int(machine.job_id), closure_time)
                    )
                    _clear_machine(machine)
                    changed = True

        for agv in sorted(system.agvs, key=lambda value: int(value.agv_idx)):
            if not agv.blocked_unload:
                continue
            if agv.dst_stage is None or agv.job_id is None:
                raise ValueError("blocked AGV has incomplete assignment")
            destination = str(agv.dst_stage)
            if len(system.stage_queues[destination]) < int(
                params.buf_in_cap[destination]
            ):
                job = _job_for_id(system, int(agv.job_id))
                job.stage_pos += 1
                system.stage_queues[destination].append(int(agv.job_id))
                _clear_agv(agv)
                changed = True

        located_job_ids = {
            int(job_id)
            for stage in params.stages
            for job_id in system.stage_queues[stage]
        }
        located_job_ids.update(
            int(job_id)
            for stage in params.stages
            for job_id, _ready_time in system.stage_outputs[stage]
        )
        located_job_ids.update(
            int(machine.job_id)
            for stage in params.stages
            for machine in system.machines_by_stage[stage]
            if machine.job_id is not None
        )
        located_job_ids.update(
            int(agv.job_id) for agv in system.agvs if agv.job_id is not None
        )
        released_waiting = sorted(
            (
                job
                for job in system.jobs
                if bool(job.released)
                and not bool(job.completed)
                and int(job.job_id) not in located_job_ids
            ),
            key=lambda job: (float(job.release_time), int(job.job_id)),
        )
        for job in released_waiting:
            stage = str(job.current_stage)
            inbound_reservations = sum(
                1
                for agv in system.agvs
                if agv.busy and str(agv.dst_stage) == stage
            )
            if (
                len(system.stage_queues[stage]) + inbound_reservations
                >= int(params.buf_in_cap[stage])
            ):
                continue
            system.stage_queues[stage].append(int(job.job_id))
            located_job_ids.add(int(job.job_id))
            changed = True

        for stage in params.stages:
            for machine in system.machines_by_stage[stage]:
                if machine.busy or not system.stage_queues[stage]:
                    continue
                job_id = _select_machine_job_id(
                    system.stage_queues[stage], system.jobs, stage, params
                )
                job = _job_for_id(system, int(job_id))
                ph = params.ph_proc[(stage, job.base_type)]
                machine.job_id = int(job_id)
                machine.class_idx = int(job.class_idx)
                machine.ph = ph
                machine.phases_left = int(ph.phases)
                machine.blocked_complete = False
                activated.append(
                    ActivatedClock("machine_phase", int(machine.machine_idx))
                )
                changed = True

        idle_agvs = sorted(
            (agv for agv in system.agvs if not agv.busy),
            key=lambda value: int(value.agv_idx),
        )
        while idle_agvs:
            candidates = _find_transport_candidates(
                system.stage_outputs,
                system.stage_queues,
                system.agvs,
                system.jobs,
                params,
                stage_index,
            )
            if not candidates:
                break
            selected = _select_transport_candidate(candidates, params)
            source = str(selected[3])
            job_id = int(selected[4])
            output_position = int(selected[5]) if len(selected) > 5 else None
            agv = idle_agvs.pop(0)
            _remove_stage_output_job(
                system.stage_outputs, source, job_id, output_position
            )
            job = _job_for_id(system, job_id)
            destination = job.next_stage
            if destination is None:
                raise ValueError("transport candidate has no destination stage")
            ph = params.ph_tr[(source, destination)]
            agv.job_id = job_id
            agv.class_idx = int(job.class_idx)
            agv.src_stage = source
            agv.dst_stage = destination
            agv.ph = ph
            agv.phases_left = int(ph.phases)
            agv.blocked_unload = False
            activated.append(ActivatedClock("agv_phase", int(agv.agv_idx)))
            changed = True

    return _dedupe_activated_clocks(activated)


def apply_enabled_ph_event(
    now: float,
    params: DBNParams,
    system: PHSystemState,
    event_type: str,
    entity_id: int,
) -> tuple[ActivatedClock, ...]:
    """Mutate one enabled PH jump and then apply the common zero-time closure."""

    event_time = float(now)
    if not math.isfinite(event_time):
        raise ValueError("PH event time must be finite")
    _classify_enabled_ph_event(
        params=params,
        system=system,
        event_type=event_type,
        entity_id=entity_id,
    )
    activated: list[ActivatedClock] = []

    if event_type == "machine_phase":
        machine = _machine_for_id(params, system, entity_id)
        if machine.phases_left > 1:
            machine.phases_left -= 1
            activated.append(
                ActivatedClock("machine_phase", int(machine.machine_idx))
            )
        else:
            assert machine.job_id is not None
            job_id = int(machine.job_id)
            job = _job_for_id(system, job_id)
            stage = str(machine.stage)
            if job.has_next_stage:
                if len(system.stage_outputs[stage]) < int(
                    params.buf_out_cap[stage]
                ):
                    system.stage_outputs[stage].append((job_id, event_time))
                    _clear_machine(machine)
                else:
                    machine.blocked_complete = True
                    machine.phases_left = 0
            else:
                class_idx = int(job.class_idx)
                if class_idx < 0 or class_idx >= np.asarray(system.n_done).size:
                    raise ValueError("completed job class is outside n_done")
                job.completed = True
                system.n_done[class_idx] += 1
                _clear_machine(machine)

    elif event_type == "agv_phase":
        agv = _agv_for_id(system, entity_id)
        if agv.phases_left > 1:
            agv.phases_left -= 1
            activated.append(ActivatedClock("agv_phase", int(agv.agv_idx)))
        else:
            if agv.dst_stage is None or agv.job_id is None:
                raise ValueError("enabled AGV clock has incomplete assignment")
            destination = str(agv.dst_stage)
            job_id = int(agv.job_id)
            if len(system.stage_queues[destination]) < int(
                params.buf_in_cap[destination]
            ):
                job = _job_for_id(system, job_id)
                job.stage_pos += 1
                system.stage_queues[destination].append(job_id)
                _clear_agv(agv)
            else:
                agv.blocked_unload = True
                agv.phases_left = 0

    activated.extend(apply_zero_time_closure(event_time, params, system))
    return _dedupe_activated_clocks(activated)


def replay_enabled_ph_event(
    now: float,
    params: DBNParams,
    system: PHSystemState,
    event_type: str,
    entity_id: int,
) -> tuple[PHSystemState, tuple[ActivatedClock, ...]]:
    """Replay one enabled event without mutating the supplied pre-state."""

    successor = clone_ph_system_state(system)
    activated = apply_enabled_ph_event(
        now=now,
        params=params,
        system=successor,
        event_type=event_type,
        entity_id=entity_id,
    )
    return successor, activated


@dataclass
class LocalKernelTemplate:
    """局部核模板。

    mode:
        ``context_event_kernel`` 表示手工上下文版；
        ``learned_regime_event_kernel`` 表示自动工况版。
    mask_mode:
        ``powerset`` 表示多上下文位掩码；
        ``identity`` 表示 one-regime-one-index。
    """

    mode: str
    mask_mode: str
    context_names: list[str]
    group_names: list[str]
    group_index: dict[str, int]
    n_masks: int
    thresholds: dict[str, float]
    feature_names: list[str] | None = None
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    regime_centers_std: np.ndarray | None = None


def _init_feature_accumulator(feature_spec: dict[str, Any] | None) -> dict[str, float] | None:
    if not feature_spec:
        return None
    feats = {}
    wanted = list(feature_spec.get("feature_names", BASIC_FEATURE_ORDER))
    for name in wanted:
        feats[str(name)] = 0.0
    return feats


def _feature_enabled(feats: dict[str, float] | None, name: str) -> bool:
    return feats is not None and name in feats


def jobs_by_class_meta(jobs: list[JobToken]) -> list[dict[str, float]]:
    """从单件工件列表恢复每个子类的交期元信息。"""
    out: dict[int, dict[str, float]] = {}
    for jb in jobs:
        if jb.class_idx not in out:
            out[jb.class_idx] = {"due_min": float(jb.due_min)}
    return [out[i] for i in sorted(out)]


def _make_jobs(params: DBNParams, rng: np.random.Generator) -> tuple[list[JobToken], list[tuple[float, int]]]:
    """根据子类需求生成工件与连续时间释放事件。"""
    jobs: list[JobToken] = []
    releases: list[tuple[float, int]] = []
    job_id = 0
    rw = max(0.0, float(params.release_window_min))

    for ci, sc in enumerate(params.subclasses):
        if sc.count <= 0:
            continue
        if rw <= 0:
            rel_times = np.zeros(sc.count, dtype=float)
        else:
            rel_times = np.sort(rng.uniform(0.0, rw, size=sc.count))
        route = tuple(params.routes[sc.base_type])
        for rt in rel_times.tolist():
            jobs.append(JobToken(
                job_id=job_id,
                class_idx=ci,
                base_type=sc.base_type,
                route=route,
                release_time=float(rt),
                due_min=float(sc.due_min),
            ))
            releases.append((float(rt), job_id))
            job_id += 1

    releases.sort(key=lambda x: x[0])
    return jobs, releases


def _schedule_next_machine_phase(heap, seq_counter, now: float, machine: MachineState, rng: np.random.Generator) -> None:
    assert machine.ph is not None and machine.phases_left >= 1
    dt = rng.exponential(1.0 / machine.ph.rate)
    machine.event_version += 1
    heappush(heap, (now + float(dt), next(seq_counter), "machine_phase", machine.machine_idx, machine.event_version))


def _schedule_next_agv_phase(heap, seq_counter, now: float, agv: AGVState, rng: np.random.Generator) -> None:
    assert agv.ph is not None and agv.phases_left >= 1
    dt = rng.exponential(1.0 / agv.ph.rate)
    agv.event_version += 1
    heappush(heap, (now + float(dt), next(seq_counter), "agv_phase", agv.agv_idx, agv.event_version))


def _build_local_kernel_template(params: DBNParams, pathspace_spec: dict[str, Any] | None) -> LocalKernelTemplate | None:
    if not pathspace_spec:
        return None
    mode = str(pathspace_spec.get("mode", "")).strip().lower()
    if mode in {"context_event_kernel", "local_kernel", "state_context_event_group"}:
        context_names = list(pathspace_spec.get(
            "context_names",
            [
                "baseline",
                "queue_M_high",
                "queue_total_high",
                "agv_busy_high",
                "blocked_proc_active",
                "blocked_unload_active",
                "near_due_pressure_high",
            ],
        ))
        proc_groups = [f"proc_{s}" for s in params.stages]
        tr_groups = [f"tr_{src}_{dst}" for (src, dst) in params.transport_segments]
        group_names = proc_groups + tr_groups
        group_index = {g: i for i, g in enumerate(group_names)}
        thresholds = {
            "near_due_window_min": float(pathspace_spec.get("near_due_window_min", 20.0)),
            "queue_M_high_threshold": float(pathspace_spec.get("queue_M_high_threshold", max(2, math.ceil(float(params.buf_in_cap.get("M", 0)) * 0.5)))),
            "queue_total_high_threshold": float(pathspace_spec.get("queue_total_high_threshold", max(4, math.ceil(sum(float(v) for v in params.buf_in_cap.values()) * 0.25)))),
            "agv_busy_frac_threshold": float(pathspace_spec.get("agv_busy_frac_threshold", 0.75)),
            "near_due_pressure_high_threshold": float(pathspace_spec.get("near_due_pressure_high_threshold", 1.0)),
            "blocked_proc_threshold": float(pathspace_spec.get("blocked_proc_threshold", 0.5)),
            "blocked_unload_threshold": float(pathspace_spec.get("blocked_unload_threshold", 0.5)),
        }
        return LocalKernelTemplate(mode=mode, mask_mode="powerset", context_names=context_names, group_names=group_names, group_index=group_index, n_masks=1 << len(context_names), thresholds=thresholds)
    if mode == "learned_regime_event_kernel":
        context_names = list(pathspace_spec.get("regime_names", []))
        feature_names = list(pathspace_spec.get("feature_names", []))
        centers = np.asarray(pathspace_spec.get("regime_centers_std", []), dtype=float)
        mean = np.asarray(pathspace_spec.get("feature_mean", []), dtype=float)
        std = np.asarray(pathspace_spec.get("feature_std", []), dtype=float)
        if len(context_names) == 0 or centers.size == 0 or len(feature_names) == 0:
            raise ValueError("learned_regime_event_kernel 缺少 regime_names / feature_names / regime_centers_std。")
        proc_groups = [f"proc_{s}" for s in params.stages]
        tr_groups = [f"tr_{src}_{dst}" for (src, dst) in params.transport_segments]
        group_names = proc_groups + tr_groups
        group_index = {g: i for i, g in enumerate(group_names)}
        return LocalKernelTemplate(mode=mode, mask_mode="identity", context_names=context_names, group_names=group_names, group_index=group_index, n_masks=len(context_names), thresholds={"near_due_window_min": float(pathspace_spec.get("near_due_window_min", 20.0))}, feature_names=feature_names, feature_mean=mean, feature_std=std, regime_centers_std=centers)
    return None


def _current_state_snapshot(
    stage_queues: dict[str, deque[int]],
    stage_outputs: dict[str, deque[tuple[int, float]]],
    machines_by_stage: dict[str, list[MachineState]],
    agvs: list[AGVState],
    jobs: list[JobToken],
    n_need: np.ndarray,
    n_done: np.ndarray,
    now: float,
    tau_min: float,
    feat_acc: dict[str, float] | None,
    near_due_window_min: float,
    params: DBNParams | None = None,
) -> dict[str, float]:
    """Extract a physical CTMC state snapshot.

    Remaining-work features are location-aware: output-buffer jobs no longer
    contribute current-stage processing; in-transit jobs contribute remaining
    transport plus downstream work; blocked-unload jobs have already completed
    transport. This keeps FG/GNN inputs consistent with the CTMC state.
    """
    queue_total = float(sum(len(q) for q in stage_queues.values()))
    queue_M = float(len(stage_queues.get("M", [])))
    output_total = float(sum(len(q) for q in stage_outputs.values()))
    agv_load = float(sum(1 for a in agvs if a.busy))
    blocked_proc = float(sum(1 for ms in machines_by_stage.values() for m in ms if m.blocked_complete))
    blocked_unload = float(sum(1 for a in agvs if a.blocked_unload))
    snap = {"queue_total": queue_total, "queue_M": queue_M, "output_total": output_total, "agv_load": agv_load, "blocked_proc": blocked_proc, "blocked_unload": blocked_unload}
    if params is None:
        snap["near_due_pressure"] = 0.0
        return snap

    total_busy = float(sum(1 for ms in machines_by_stage.values() for m in ms if m.busy))
    snap["global_wip"] = float(queue_total + output_total + total_busy + agv_load)
    snap["agv_busy_frac"] = float(agv_load / max(1, params.agv_cap))
    snap.update(
        resource_snapshot_features(
            params,
            qin_count={stage: len(stage_queues[stage]) for stage in params.stages},
            qout_count={stage: len(stage_outputs[stage]) for stage in params.stages},
            busy_count={
                stage: sum(1 for machine in machines_by_stage[stage] if machine.busy)
                for stage in params.stages
            },
            agv_busy_count=agv_load,
        )
    )
    stage_work = {s: 0.0 for s in params.stages}
    edge_work = {e: 0.0 for e in params.transport_segments}
    class_work = np.zeros(params.C, dtype=float)
    active_ids: set[int] = set()
    horizon_rem = max(1e-6, float(params.horizon_min - now))

    def _add_stage(ci: int, stage: str, amount: float) -> None:
        amount = float(max(0.0, amount))
        if amount <= 0.0:
            return
        if stage in stage_work:
            stage_work[stage] += amount
        if 0 <= int(ci) < params.C:
            class_work[int(ci)] += amount

    def _add_edge(ci: int, src: str, dst: str, amount: float) -> None:
        amount = float(max(0.0, amount))
        if amount <= 0.0:
            return
        key = (src, dst)
        if key in edge_work:
            edge_work[key] += amount
        if 0 <= int(ci) < params.C:
            class_work[int(ci)] += amount

    def _add_route_tail(jb: JobToken, start_pos: int, *, include_proc_at_start: bool = True, include_edge_from_start: bool = True) -> None:
        route = tuple(jb.route)
        start = int(max(0, min(start_pos, len(route))))
        if start >= len(route):
            return
        if include_proc_at_start:
            st = route[start]
            mu, _ = params.proc_stats[(st, jb.base_type)]
            _add_stage(jb.class_idx, st, mu)
        for k in range(start, len(route) - 1):
            if k == start and not include_edge_from_start:
                continue
            src, dst = route[k], route[k + 1]
            mu_tr, _ = params.tr_stats[(src, dst)]
            _add_edge(jb.class_idx, src, dst, mu_tr)
            mu, _ = params.proc_stats[(dst, jb.base_type)]
            _add_stage(jb.class_idx, dst, mu)

    for st in params.stages:
        for jid in stage_queues[st]:
            jid = int(jid); active_ids.add(jid)
            if 0 <= jid < len(jobs):
                _add_route_tail(jobs[jid], int(jobs[jid].stage_pos), include_proc_at_start=True, include_edge_from_start=True)
        for jid, _ready in stage_outputs[st]:
            jid = int(jid); active_ids.add(jid)
            if 0 <= jid < len(jobs):
                _add_route_tail(jobs[jid], int(jobs[jid].stage_pos), include_proc_at_start=False, include_edge_from_start=True)
    for st in params.stages:
        for m in machines_by_stage[st]:
            if m.job_id is None:
                continue
            jid = int(m.job_id); active_ids.add(jid)
            if not (0 <= jid < len(jobs)):
                continue
            jb = jobs[jid]
            if m.ph is not None and int(m.phases_left) >= 1 and not m.blocked_complete:
                _add_stage(jb.class_idx, str(m.stage), float(m.phases_left) / max(float(m.ph.rate), 1e-9))
            _add_route_tail(jb, int(jb.stage_pos), include_proc_at_start=False, include_edge_from_start=True)
    for a in agvs:
        if a.job_id is None:
            continue
        jid = int(a.job_id); active_ids.add(jid)
        if not (0 <= jid < len(jobs)):
            continue
        jb = jobs[jid]
        pos = int(jb.stage_pos)
        if (not a.blocked_unload) and a.src_stage is not None and a.dst_stage is not None:
            if a.ph is not None and int(a.phases_left) >= 1:
                _add_edge(jb.class_idx, str(a.src_stage), str(a.dst_stage), float(a.phases_left) / max(float(a.ph.rate), 1e-9))
            _add_route_tail(jb, pos + 1, include_proc_at_start=True, include_edge_from_start=True)
        else:
            _add_route_tail(jb, pos + 1, include_proc_at_start=True, include_edge_from_start=True)
    for jb in jobs:
        if jb.completed or int(jb.job_id) in active_ids:
            continue
        if float(jb.release_time) > float(now) + 1e-9:
            _add_route_tail(jb, 0, include_proc_at_start=True, include_edge_from_start=True)

    n_need_arr = np.asarray(n_need, dtype=float).reshape(-1)
    n_done_arr = np.asarray(n_done, dtype=float).reshape(-1)
    remaining = np.maximum(n_need_arr[:params.C] - n_done_arr[:params.C], 0.0)
    total_remaining = float(np.sum(remaining))
    total_need = float(max(1.0, np.sum(n_need_arr[:params.C])))
    win = max(float(near_due_window_min), 1e-6)
    time_left = np.asarray([(float(sc.due_min) + float(tau_min) - float(now)) for sc in params.subclasses], dtype=float)
    if time_left.size < params.C:
        time_left = np.pad(time_left, (0, params.C - time_left.size), constant_values=params.horizon_min - now)
    time_left = time_left[:params.C]
    overdue = remaining * (time_left < 0.0)
    critical = remaining * ((time_left >= 0.0) & (time_left <= win))
    upcoming = remaining * ((time_left > win) & (time_left <= 3.0 * win))
    positive_left = np.maximum(time_left, 0.0)
    lateness = np.maximum(-time_left, 0.0)
    urgency = remaining * (1.0 / (1.0 + positive_left / win) + lateness / win)
    due_pressure_raw = float(np.sum(urgency) / max(total_remaining, 1.0)) if total_remaining > 0 else 0.0
    snap["due_pressure"] = float(1.0 - math.exp(-max(0.0, due_pressure_raw)))
    snap["near_due_pressure"] = float(np.sum(critical))
    snap["due_remaining_demand_frac"] = float(total_remaining / total_need)
    snap["due_overdue_demand_frac"] = float(np.sum(overdue) / max(total_remaining, 1.0)) if total_remaining > 0 else 0.0
    snap["due_critical_demand_frac"] = float(np.sum(critical) / max(total_remaining, 1.0)) if total_remaining > 0 else 0.0
    snap["due_upcoming_demand_frac"] = float(np.sum(upcoming) / max(total_remaining, 1.0)) if total_remaining > 0 else 0.0
    if total_remaining > 0:
        slack_norm = time_left / max(float(params.horizon_min), 1e-6)
        snap["due_slack_min_norm"] = float(np.min(slack_norm[remaining > 0])) if np.any(remaining > 0) else 1.0
        snap["due_slack_mean_norm"] = float(np.sum(slack_norm * remaining) / max(total_remaining, 1.0))
        snap["due_lateness_pressure"] = float(1.0 - math.exp(-float(np.sum(remaining * lateness / win) / max(total_remaining, 1.0))))
        due_cap = np.maximum(time_left, win / 2.0)
        work_urgency = float(np.sum(class_work[:params.C] / np.maximum(due_cap, 1e-6))) / max(1.0, float(sum(params.stage_cap.values()) + params.agv_cap))
        snap["due_remaining_work_pressure"] = float(1.0 - math.exp(-max(0.0, work_urgency)))
    else:
        snap["due_slack_min_norm"] = 1.0
        snap["due_slack_mean_norm"] = 1.0
        snap["due_lateness_pressure"] = 0.0
        snap["due_remaining_work_pressure"] = 0.0

    for st in params.stages:
        qin = float(len(stage_queues[st])); qout = float(len(stage_outputs[st]))
        busy = float(sum(1 for m in machines_by_stage[st] if m.busy))
        blocked = float(sum(1 for m in machines_by_stage[st] if m.blocked_complete))
        starved = 1.0 if (busy < max(1, params.stage_cap[st]) and len(stage_queues[st]) == 0) else 0.0
        qin_ratio = qin / max(1, params.buf_in_cap[st]); qout_ratio = qout / max(1, min(int(params.buf_out_cap[st]), 50))
        snap[f"qin_frac@{st}"] = float(min(1.0, qin_ratio)); snap[f"qin_overflow@{st}"] = float(max(0.0, qin_ratio - 1.0))
        snap[f"qout_frac@{st}"] = float(min(1.0, qout_ratio)); snap[f"qout_overflow@{st}"] = float(max(0.0, qout_ratio - 1.0))
        snap[f"busy_frac@{st}"] = busy / max(1, params.stage_cap[st])
        snap[f"block_flag@{st}"] = blocked / max(1, params.stage_cap[st])
        snap[f"starve_flag@{st}"] = starved
        active_rem = 0.0
        for m in machines_by_stage[st]:
            if m.busy and m.ph is not None and m.phases_left >= 1 and not m.blocked_complete:
                active_rem += float(m.phases_left) / max(float(m.ph.rate), 1e-9)
        snap[f"rem_proc_work_min@{st}"] = float(active_rem)
        snap[f"dyn_stage_load@{st}"] = float(stage_work[st] / max(1e-6, params.stage_cap[st] * horizon_rem))
    edge_busy_counts: dict[tuple[str, str], float] = {}; edge_rem_work: dict[tuple[str, str], float] = {}
    for a in agvs:
        if a.busy and a.src_stage is not None and a.dst_stage is not None:
            edge_busy_counts[(a.src_stage, a.dst_stage)] = edge_busy_counts.get((a.src_stage, a.dst_stage), 0.0) + 1.0
            if (not a.blocked_unload) and a.ph is not None and a.phases_left >= 1:
                e = (a.src_stage, a.dst_stage)
                edge_rem_work[e] = edge_rem_work.get(e, 0.0) + float(a.phases_left) / max(float(a.ph.rate), 1e-9)
    for src, dst in params.transport_segments:
        snap[f"segment_busy@{src}->{dst}"] = float(edge_busy_counts.get((src, dst), 0.0) / max(1, params.agv_cap))
        snap[f"rem_transport_work_min@{src}->{dst}"] = float(edge_rem_work.get((src, dst), 0.0))
        snap[f"dyn_transport_load@{src}->{dst}"] = float(edge_work[(src, dst)] / max(1e-6, params.agv_cap * horizon_rem))
    return snap

def _compute_context_mask(
    template: LocalKernelTemplate | None,
    snapshot: dict[str, float],
    agv_cap: int,
) -> int:
    if template is None:
        return 0
    if template.mask_mode == "identity":
        from .auto_regime import assign_regime_from_snapshot

        assert template.feature_names is not None
        assert template.feature_mean is not None
        assert template.feature_std is not None
        assert template.regime_centers_std is not None
        return assign_regime_from_snapshot(snapshot=snapshot, feature_names=template.feature_names, mean=template.feature_mean, std=template.feature_std, centers_std=template.regime_centers_std)
    mask = 0
    th = template.thresholds
    for ci, cname in enumerate(template.context_names):
        active = False
        if cname == "baseline":
            active = True
        elif cname == "queue_M_high":
            active = snapshot.get("queue_M", 0.0) >= th["queue_M_high_threshold"]
        elif cname == "queue_total_high":
            active = snapshot.get("queue_total", 0.0) >= th["queue_total_high_threshold"]
        elif cname == "agv_busy_high":
            busy_frac = snapshot.get("agv_load", 0.0) / max(1.0, float(agv_cap))
            active = busy_frac >= th["agv_busy_frac_threshold"]
        elif cname == "blocked_proc_active":
            active = snapshot.get("blocked_proc", 0.0) > th["blocked_proc_threshold"]
        elif cname == "blocked_unload_active":
            active = snapshot.get("blocked_unload", 0.0) > th["blocked_unload_threshold"]
        elif cname == "near_due_pressure_high":
            active = snapshot.get("near_due_pressure", 0.0) >= th["near_due_pressure_high_threshold"]
        if active:
            mask |= (1 << ci)
    return mask


def _compute_group_rates(
    params: DBNParams,
    machines_by_stage: dict[str, list[MachineState]],
    agvs: list[AGVState],
    template: LocalKernelTemplate | None,
) -> np.ndarray | None:
    if template is None:
        return None
    rates = np.zeros(len(template.group_names), dtype=float)
    for s in params.stages:
        gi = template.group_index[f"proc_{s}"]
        total = 0.0
        for m in machines_by_stage[s]:
            if m.busy and (m.ph is not None) and (m.phases_left >= 1) and (not m.blocked_complete):
                total += float(m.ph.rate)
        rates[gi] = total
    for a in agvs:
        if a.busy and (a.ph is not None) and (a.phases_left >= 1) and (not a.blocked_unload):
            gi = template.group_index[f"tr_{a.src_stage}_{a.dst_stage}"]
            rates[gi] += float(a.ph.rate)
    return rates


def _select_machine_job_id(
    queue: deque[int],
    jobs: list[JobToken],
    stage: str,
    params: DBNParams,
) -> int:
    """根据配置的 dispatch_rule 从输入缓冲选择下一件工件。"""
    rule = str(params.simulation_policy.get("dispatch_rule", "fcfs")).strip().lower()
    if not queue:
        raise IndexError("empty queue")
    if rule in {"fcfs", "fifo", "oldest_first"}:
        return queue.popleft()

    cand = list(queue)
    if rule in {"edd", "earliest_due_date"}:
        best = min(cand, key=lambda jid: (jobs[jid].due_min, jobs[jid].release_time, jid))
    elif rule in {"spt", "shortest_processing_time"}:
        best = min(cand, key=lambda jid: (params.proc_stats[(stage, jobs[jid].base_type)][0], jobs[jid].release_time, jid))
    else:
        best = cand[0]
    queue.remove(best)
    return best


def _select_transport_candidate(
    candidates: list[tuple],
    params: DBNParams,
) -> tuple:
    """根据 transport_dispatch_rule 从可运输候选中选取下一件。"""
    rule = str(params.simulation_policy.get("transport_dispatch_rule", "oldest_ready_first")).strip().lower()
    if rule in {"oldest_ready_first", "orf", "fcfs", "fifo"}:
        key = lambda x: (x[1], x[2], x[4])
    elif rule in {"fewest_remaining_ops_first", "remaining_ops_first", "spt_route"}:
        key = lambda x: (x[0], x[1], x[2], x[4])
    else:
        key = lambda x: (x[1], x[2], x[4])
    return min(candidates, key=key)


def _find_transport_candidates(stage_outputs, stage_queues, agvs, jobs, params: DBNParams, stage_idx: dict[str, int]) -> list[tuple]:
    """List every output-buffer job that can currently be picked by an AGV."""
    candidates: list[tuple] = []
    for s in params.stages:
        for output_pos, (job_id, ready_time) in enumerate(stage_outputs[s]):
            jb = jobs[job_id]
            if jb.next_stage is None:
                continue
            dst = jb.next_stage
            assert dst is not None
            reserved = len(stage_queues[dst]) + sum(1 for a in agvs if a.busy and a.dst_stage == dst)
            if reserved >= int(params.buf_in_cap[dst]):
                continue
            remaining_ops = len(jb.route) - jb.stage_pos - 1
            candidates.append((remaining_ops, ready_time, stage_idx[s], s, job_id, output_pos))
    return candidates


def _remove_stage_output_job(stage_outputs, stage: str, job_id: int, output_pos: int | None = None) -> tuple[int, float]:
    """Remove a selected job from an output deque while preserving the rest of the order."""
    q = stage_outputs[stage]

    def _pop_at(idx: int) -> tuple[int, float]:
        q.rotate(-idx)
        entry = q.popleft()
        q.rotate(idx)
        return entry

    if output_pos is not None and 0 <= int(output_pos) < len(q):
        idx = int(output_pos)
        if int(q[idx][0]) == int(job_id):
            return _pop_at(idx)
    for idx, (jid, _ready) in enumerate(q):
        if int(jid) == int(job_id):
            return _pop_at(idx)
    raise ValueError(f"selected output job {job_id} not found at stage {stage}")


def _event_group_name(event_type: str, entity_idx: int, machine_index_map: list[MachineState], agvs: list[AGVState]) -> str | None:
    if event_type == "machine_phase":
        m = machine_index_map[entity_idx]
        return f"proc_{m.stage}"
    if event_type == "agv_phase":
        a = agvs[entity_idx]
        if a.src_stage is None or a.dst_stage is None:
            return None
        return f"tr_{a.src_stage}_{a.dst_stage}"
    return None


def simulate_one_ph_ctmc(
    params: DBNParams,
    rng: np.random.Generator,
    tau_min: float,
    feature_spec: dict[str, Any] | None = None,
    pathspace_spec: dict[str, Any] | None = None,
    *,
    record_job_completion_times: bool = False,
) -> dict[str, Any]:
    """执行一条真正的 PH-CTMC 连续时间轨迹仿真。"""
    jobs, release_events = _make_jobs(params, rng)

    stage_idx = {s: i for i, s in enumerate(params.stages)}
    stage_queues: dict[str, deque[int]] = {s: deque() for s in params.stages}
    stage_outputs: dict[str, deque[tuple[int, float]]] = {s: deque() for s in params.stages}
    machines_by_stage: dict[str, list[MachineState]] = {
        s: [MachineState(stage=s, machine_idx=sum(params.stage_cap[t] for t in params.stages[:si]) + mi)
            for mi in range(params.stage_cap[s])]
        for si, s in enumerate(params.stages)
    }
    machine_index_map: list[MachineState] = [m for s in params.stages for m in machines_by_stage[s]]
    agvs = [AGVState(agv_idx=i) for i in range(params.agv_cap)]

    n_need = np.array([sc.count for sc in params.subclasses], dtype=int)
    n_done = np.zeros(params.C, dtype=int)
    system = PHSystemState(
        jobs=jobs,
        stage_queues=stage_queues,
        stage_outputs=stage_outputs,
        machines_by_stage=machines_by_stage,
        agvs=agvs,
        n_done=n_done,
    )
    complete_time = np.full(params.C, np.nan, dtype=float)
    job_completion_times = np.full(len(jobs), np.inf, dtype=float) if record_job_completion_times else None
    deadline_done = np.full(params.C, np.nan, dtype=float)
    deadline_snapshot = np.full(params.C, -1, dtype=int)
    deadline_processed = np.zeros(params.C, dtype=bool)
    absorbing_deadline_failure = False
    t_deadline = np.array([float(sc.due_min + tau_min) for sc in params.subclasses], dtype=float)

    heap: list[tuple[float, int, str, int, int]] = []
    seq = count()
    for rel_time, job_id in release_events:
        heappush(heap, (rel_time, next(seq), "release", job_id, 0))

    pathspace_spec = dict(pathspace_spec or {})
    feat_acc = _init_feature_accumulator(feature_spec)
    near_due_window_min = float((feature_spec or {}).get("near_due_window_min", pathspace_spec.get("near_due_window_min", 20.0)))
    kernel_template = _build_local_kernel_template(params, pathspace_spec)
    kernel_counts = None
    kernel_exposures = None
    if kernel_template is not None:
        kernel_counts = np.zeros((kernel_template.n_masks, len(kernel_template.group_names)), dtype=float)
        kernel_exposures = np.zeros((kernel_template.n_masks, len(kernel_template.group_names)), dtype=float)
    discovery_mode = str(pathspace_spec.get("mode", "")).strip().lower() == "regime_discovery_state_bank"
    discovery_feature_names = list(pathspace_spec.get("feature_names", [])) if discovery_mode else []
    discovery_snapshot_stride = max(1, int(pathspace_spec.get("snapshot_stride", 1))) if discovery_mode else 1
    discovery_max_snapshots = max(1, int(pathspace_spec.get("max_snapshots_per_rep", 256))) if discovery_mode else 0
    discovery_failure_weight = float(pathspace_spec.get("failure_weight", 1.0)) if discovery_mode else 1.0
    discovery_due_weight = float(pathspace_spec.get("due_pressure_weight", 0.0)) if discovery_mode else 0.0
    discovery_stage_weight = float(pathspace_spec.get("stage_load_weight", 0.0)) if discovery_mode else 0.0
    discovery_transport_weight = float(pathspace_spec.get("transport_load_weight", 0.0)) if discovery_mode else 0.0
    discovery_snapshots: list[np.ndarray] = []
    discovery_weights: list[float] = []
    # 使用加权 reservoir，避免仅保留前段 snapshot 导致尾段/near-due 稀有工况系统性缺失。
    discovery_reservoir: list[tuple[float, int, np.ndarray, float]] = []
    discovery_counter = 0
    discovery_reservoir_seq = 0
    record_path_tapes = bool(pathspace_spec.get("record_path_tapes", False))
    tape_feature_names = list(pathspace_spec.get("feature_names", [])) if record_path_tapes else []
    raw_group_names = [f"proc_{s}" for s in params.stages] + [f"tr_{src}_{dst}" for (src, dst) in params.transport_segments]
    raw_group_index = {g: i for i, g in enumerate(raw_group_names)}
    path_tape_feature_rows: list[np.ndarray] = []
    path_tape_count_rows: list[np.ndarray] = []
    path_tape_exposure_rows: list[np.ndarray] = []
    path_tape_dt_rows: list[float] = []

    record_doob_transition_tape = bool(record_path_tapes and pathspace_spec.get("record_doob_transition_tape", pathspace_spec.get("record_doob_successors", False)))
    doob_successor_mode = str(pathspace_spec.get("doob_successor_mode", "exact_event_csr_debug")).strip().lower()
    doob_successor_stride = max(1, int(pathspace_spec.get("doob_successor_stride", 1)))
    doob_max_successor_slices_per_path = int(pathspace_spec.get("doob_max_successor_slices_per_path", pathspace_spec.get("max_slices_per_path", 220)))
    doob_min_slice_dt = float(pathspace_spec.get("doob_min_slice_dt", 1e-9))
    doob_successor_record_prob = float(pathspace_spec.get("doob_successor_record_prob", 0.0))
    doob_record_state_payload = bool(pathspace_spec.get("record_doob_state_payload", False))
    doob_record_compact_action_state = bool(pathspace_spec.get("record_doob_compact_action_state", pathspace_spec.get("record_doob_action_state", True)))
    doob_require_full_successor_state = bool(
        pathspace_spec.get("require_full_successor_state", False)
    )
    if doob_require_full_successor_state:
        if not record_doob_transition_tape or not tape_feature_names:
            raise ValueError(
                "full-state Graph-KBE requires a Doob transition tape with features"
            )
        if not doob_record_compact_action_state:
            raise ValueError(
                "full-state Graph-KBE requires compact action-state recording"
            )
        if doob_successor_mode not in {
            "exact_event_csr_debug",
            "exact_event_csr",
            "exact_generator",
        }:
            raise ValueError(
                "full-state Graph-KBE requires exact enabled-event enumeration"
            )
    graph_context = (
        build_static_graph_context(params, tau_min=tau_min)
        if doob_require_full_successor_state
        else None
    )
    path_calendar = (
        build_path_calendar(jobs) if doob_require_full_successor_state else None
    )
    doob_record_short_trajectory_state = bool(
        pathspace_spec.get("record_doob_short_trajectory_state", False)
    )
    doob_short_trajectory_block_length = int(
        pathspace_spec.get("doob_short_trajectory_block_length", 0)
    )
    raw_short_target_fractions = list(
        pathspace_spec.get("doob_short_trajectory_target_fractions", [])
    )
    doob_short_trajectory_target_fractions = sorted(
        {float(value) for value in raw_short_target_fractions}
    )
    if doob_record_short_trajectory_state:
        if not doob_record_compact_action_state:
            raise ValueError(
                "short-trajectory state blocks require compact action-state recording"
            )
        if doob_short_trajectory_block_length <= 0:
            raise ValueError("doob_short_trajectory_block_length must be positive")
        if not doob_short_trajectory_target_fractions or any(
            (not np.isfinite(value)) or value <= 0.0 or value >= 1.0
            for value in doob_short_trajectory_target_fractions
        ):
            raise ValueError(
                "doob_short_trajectory_target_fractions must be finite values in (0, 1)"
            )
    short_target_horizon = float(np.max(t_deadline)) if t_deadline.size else 0.0
    doob_short_trajectory_target_times = [
        short_target_horizon * fraction
        for fraction in doob_short_trajectory_target_fractions
    ]
    doob_group_names = build_doob_group_names(list(params.stages), list(params.transport_segments))
    doob_group_index = {g: i for i, g in enumerate(doob_group_names)}
    doob_tape = (
        DoobTransitionTapeBuilder(
            feature_names=list(tape_feature_names),
            group_names=doob_group_names,
            require_full_successor_state=doob_require_full_successor_state,
            graph_context=graph_context,
            path_calendar=path_calendar,
        )
        if (record_doob_transition_tape and tape_feature_names)
        else None
    )
    doob_slice_counter = 0
    doob_recorded_successor_slices = 0
    doob_successor_errors = 0
    doob_short_target_index = 0
    doob_short_block_remaining = 0
    doob_recorded_short_trajectory_state_rows = 0

    util_stage_area = np.zeros(len(params.stages), dtype=float)
    util_agv_area = 0.0
    queue_area = np.zeros(len(params.stages), dtype=float)
    blocked_machine_area = np.zeros(len(params.stages), dtype=float)
    blocked_unload_area = 0.0
    last_time = 0.0

    def _snapshot_from_state(now_for_snapshot: float, stage_queues_arg, stage_outputs_arg, machines_by_stage_arg, agvs_arg, jobs_arg, n_done_arg) -> dict[str, float]:
        return _current_state_snapshot(stage_queues=stage_queues_arg, stage_outputs=stage_outputs_arg, machines_by_stage=machines_by_stage_arg, agvs=agvs_arg, jobs=jobs_arg, n_need=n_need, n_done=n_done_arg, now=now_for_snapshot, tau_min=tau_min, feat_acc=feat_acc, near_due_window_min=near_due_window_min, params=params)

    def current_snapshot(now_for_snapshot: float) -> dict[str, float]:
        return _snapshot_from_state(now_for_snapshot, stage_queues, stage_outputs, machines_by_stage, agvs, jobs, n_done)

    def current_tape_features(now_for_snapshot: float) -> np.ndarray:
        snapshot = current_snapshot(now_for_snapshot)
        return np.asarray(
            [float(snapshot.get(name, 0.0)) for name in tape_feature_names],
            dtype=PATH_TAPE_FEATURE_DTYPE,
        )

    def _serialize_doob_state_payload(now0: float) -> str:
        """Compact JSON state snapshot for exact local generator re-evaluation under candidate actions."""
        payload = {
            "schema_version": DOOB_ACTION_STATE_SCHEMA,
            "state_completeness": "t0_full_history",
            "t": float(now0),
            "stage_queues": {s0: [int(x) for x in stage_queues[s0]] for s0 in params.stages},
            "stage_outputs": {s0: [[int(j), float(rt)] for (j, rt) in stage_outputs[s0]] for s0 in params.stages},
            "jobs": [[int(j.job_id), int(j.class_idx), str(j.base_type), list(j.route), float(j.release_time), float(j.due_min), int(j.stage_pos), bool(j.completed), bool(j.released)] for j in jobs],
            "machines": [[str(m.stage), int(m.machine_idx), -1 if m.job_id is None else int(m.job_id), -1 if m.class_idx is None else int(m.class_idx), int(m.phases_left), bool(m.blocked_complete)] for m in machine_index_map],
            "agvs": [[int(a.agv_idx), -1 if a.job_id is None else int(a.job_id), -1 if a.class_idx is None else int(a.class_idx), "" if a.src_stage is None else str(a.src_stage), "" if a.dst_stage is None else str(a.dst_stage), int(a.phases_left), bool(a.blocked_unload)] for a in agvs],
            "n_done": [int(x) for x in np.asarray(n_done, dtype=int).tolist()],
            "deadline_snapshot": [int(x) for x in deadline_snapshot.tolist()],
            "deadline_processed": [bool(x) for x in deadline_processed.tolist()],
            "absorbing_failure": bool(absorbing_deadline_failure),
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def _compact_doob_action_state(now0: float) -> dict[str, Any]:
        """Return a compact numeric Markov-state snapshot for exact action scoring.

        Rows encode active jobs only and preserve queue/output order.  This is a
        numerical alternative to the old full JSON payload.  loc_kind: 1=input
        queue, 2=output buffer, 3=machine, 4=AGV.  stage_idx is current/src
        stage; aux_idx is destination stage for AGV or -1 otherwise; slot_idx is
        queue order, machine_idx or agv_idx.
        """
        if doob_require_full_successor_state:
            return build_graph_kbe_state(
                now=now0,
                params=params,
                system=system,
                deadline_snapshot=deadline_snapshot,
                deadline_processed=deadline_processed,
                absorbing_failure=absorbing_deadline_failure,
                context=graph_context,
            )
        st_to_i = {str(st): i for i, st in enumerate(params.stages)}
        rows: list[list[float]] = []
        active_ids: set[int] = set()
        # input queues: preserve deque order via slot_idx
        for s0 in params.stages:
            si = st_to_i[str(s0)]
            for order, jid in enumerate(stage_queues[s0]):
                active_ids.add(int(jid))
                jb = jobs[int(jid)]
                rows.append([int(jid), int(jb.class_idx), int(jb.stage_pos), 1, si, -1, int(order), 0, 0, 0.0])
        # output buffers: preserve deque order and ready time
        for s0 in params.stages:
            si = st_to_i[str(s0)]
            for order, (jid, ready_time) in enumerate(stage_outputs[s0]):
                active_ids.add(int(jid))
                jb = jobs[int(jid)]
                rows.append([int(jid), int(jb.class_idx), int(jb.stage_pos), 2, si, -1, int(order), 0, 0, float(ready_time)])
        # machines
        for m in machine_index_map:
            if m.job_id is None:
                continue
            active_ids.add(int(m.job_id))
            jb = jobs[int(m.job_id)]
            rows.append([int(m.job_id), int(jb.class_idx), int(jb.stage_pos), 3, st_to_i[str(m.stage)], -1, int(m.machine_idx), int(m.phases_left), int(bool(m.blocked_complete)), 0.0])
        # AGVs
        for a in agvs:
            if a.job_id is None:
                continue
            active_ids.add(int(a.job_id))
            jb = jobs[int(a.job_id)]
            src_i = st_to_i.get(str(a.src_stage), -1) if a.src_stage is not None else -1
            dst_i = st_to_i.get(str(a.dst_stage), -1) if a.dst_stage is not None else -1
            rows.append([int(a.job_id), int(jb.class_idx), int(jb.stage_pos), 4, int(src_i), int(dst_i), int(a.agv_idx), int(a.phases_left), int(bool(a.blocked_unload)), 0.0])
        # External-demand rows: loc_kind=0, ready_time=release_time. flag=0
        # means the release interface is pending; flag=1 means it fired but the
        # finite first-stage input buffer has not admitted the job yet.
        for jb in jobs:
            if jb.completed or int(jb.job_id) in active_ids:
                continue
            si = st_to_i.get(str(jb.current_stage), -1)
            rows.append([int(jb.job_id), int(jb.class_idx), int(jb.stage_pos), 0, int(si), -1, 0, 0, int(bool(jb.released)), float(jb.release_time)])
        return {
            "schema_version": DOOB_COMPACT_STATE_SCHEMA,
            "t": float(now0),
            "rows": np.asarray(rows, dtype=np.float32).reshape(-1, 10),
            "n_done": np.asarray(n_done, dtype=np.uint16).reshape(-1),
            "deadline_snapshot": np.asarray(deadline_snapshot, dtype=np.int32).reshape(-1),
            "deadline_processed": np.asarray(deadline_processed, dtype=np.uint8).reshape(-1),
            "absorbing_failure": bool(absorbing_deadline_failure),
        }

    def _enumerate_doob_enabled_events(now0: float) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if doob_tape is None or doob_successor_mode not in {"exact_event_csr_debug", "exact_event_csr", "exact_generator"}:
            return events
        for enabled in enumerate_enabled_ph_events(now0, params, system):
            successor, _ = replay_enabled_ph_event(
                now=now0,
                params=params,
                system=system,
                event_type=str(enabled["event_type"]),
                entity_id=int(enabled["entity_id"]),
            )
            successor_snapshot = _snapshot_from_state(
                now0,
                successor.stage_queues,
                successor.stage_outputs,
                successor.machines_by_stage,
                successor.agvs,
                successor.jobs,
                successor.n_done,
            )
            event = {
                "event_type": str(enabled["event_type"]),
                "entity_id": int(enabled["entity_id"]),
                "group_id": int(doob_group_index[str(enabled["group_name"])]),
                "event_kind": int(enabled["event_kind"]),
                "rate": float(enabled["rate"]),
                "successor_features": np.asarray(
                    [
                        float(successor_snapshot.get(feature, 0.0))
                        for feature in tape_feature_names
                    ],
                    dtype=PATH_TAPE_FEATURE_DTYPE,
                ),
            }
            if doob_require_full_successor_state:
                event["successor_state"] = build_graph_kbe_state(
                    now=now0,
                    params=params,
                    system=successor,
                    deadline_snapshot=deadline_snapshot,
                    deadline_processed=deadline_processed,
                    absorbing_failure=absorbing_deadline_failure,
                    context=graph_context,
                )
            events.append(event)
        return events

    def integrate_until(now: float, snapshot_before: dict[str, float] | None = None) -> int | None:
        nonlocal last_time, util_agv_area, blocked_unload_area, discovery_counter, discovery_reservoir_seq, doob_slice_counter, doob_recorded_successor_slices, doob_successor_errors, doob_short_target_index, doob_short_block_remaining, doob_recorded_short_trajectory_state_rows
        dt = max(0.0, now - last_time)
        if dt <= 0:
            last_time = now
            return None
        for si, s in enumerate(params.stages):
            busy = sum(1 for m in machines_by_stage[s] if m.busy)
            blocked = sum(1 for m in machines_by_stage[s] if m.blocked_complete)
            util_stage_area[si] += dt * busy / max(1, params.stage_cap[s])
            queue_area[si] += dt * len(stage_queues[s])
            blocked_machine_area[si] += dt * blocked
        util_agv_area += dt * sum(1 for a in agvs if a.busy) / max(1, params.agv_cap)
        blocked_unload_area += dt * sum(1 for a in agvs if a.blocked_unload)
        snap = snapshot_before if snapshot_before is not None else current_snapshot(last_time)
        if feat_acc is not None:
            for k in feat_acc:
                feat_acc[k] += dt * float(snap.get(k, 0.0))
        if discovery_mode and discovery_feature_names and dt > 0.0:
            discovery_counter += 1
            if (discovery_counter % discovery_snapshot_stride) == 0 and discovery_max_snapshots > 0:
                stage_proxy = max((float(snap.get(f"dyn_stage_load@{s}", 0.0)) for s in params.stages), default=0.0)
                transport_proxy = max((float(snap.get(f"dyn_transport_load@{src}->{dst}", 0.0)) for src, dst in params.transport_segments), default=0.0)
                w_state = float(max(dt * (1.0 + discovery_due_weight * float(snap.get("due_pressure", 0.0)) + discovery_stage_weight * stage_proxy + discovery_transport_weight * transport_proxy), 1e-9))
                snap_vec = np.asarray([float(snap.get(f, 0.0)) for f in discovery_feature_names], dtype=PATH_TAPE_FEATURE_DTYPE)
                key = rng.random() ** (1.0 / w_state)
                # heapq 在主键相同的情况下会继续比较后续元素；若直接放入 ndarray，
                # 会触发 “The truth value of an array with more than one element is ambiguous”。
                # 因此加入严格递增的整型 tie-breaker，避免数组参与比较。
                discovery_reservoir_seq += 1
                item = (float(key), int(discovery_reservoir_seq), snap_vec, w_state)
                if len(discovery_reservoir) < discovery_max_snapshots:
                    heappush(discovery_reservoir, item)
                elif item[0] > discovery_reservoir[0][0]:
                    heappop(discovery_reservoir)
                    heappush(discovery_reservoir, item)
        rates = _compute_group_rates(params, machines_by_stage, agvs, kernel_template if kernel_template is not None else LocalKernelTemplate(mode="raw", mask_mode="identity", context_names=["raw"], group_names=raw_group_names, group_index=raw_group_index, n_masks=1, thresholds={}))
        if kernel_template is not None and kernel_exposures is not None:
            mask = _compute_context_mask(kernel_template, snap, params.agv_cap)
            if rates is not None and float(rates.sum()) > 0.0:
                kernel_exposures[mask, :] += dt * rates
        tape_idx = None
        if record_path_tapes and tape_feature_names:
            features = np.asarray([float(snap.get(f, 0.0)) for f in tape_feature_names], dtype=PATH_TAPE_FEATURE_DTYPE)
            exp_delta = (
                np.zeros(len(raw_group_names), dtype=PATH_TAPE_EXPOSURE_DTYPE)
                if rates is None
                else np.asarray(np.float32(dt) * np.asarray(rates, dtype=PATH_TAPE_EXPOSURE_DTYPE), dtype=PATH_TAPE_EXPOSURE_DTYPE)
            )
            path_tape_feature_rows.append(features)
            path_tape_count_rows.append(np.zeros(len(raw_group_names), dtype=PATH_TAPE_COUNT_DTYPE))
            path_tape_exposure_rows.append(exp_delta)
            path_tape_dt_rows.append(float(dt))
            tape_idx = len(path_tape_dt_rows) - 1
            if doob_tape is not None:
                doob_slice_counter += 1
                record_short_state = False
                if doob_record_short_trajectory_state:
                    if (
                        doob_short_block_remaining <= 0
                        and doob_short_target_index
                        < len(doob_short_trajectory_target_times)
                        and last_time + 1e-9
                        >= doob_short_trajectory_target_times[doob_short_target_index]
                    ):
                        doob_short_block_remaining = doob_short_trajectory_block_length
                        doob_short_target_index += 1
                    if doob_short_block_remaining > 0:
                        record_short_state = True
                        doob_short_block_remaining -= 1
                if doob_successor_record_prob > 0.0:
                    should_record = (dt >= doob_min_slice_dt) and (rng.random() < min(1.0, max(0.0, doob_successor_record_prob)))
                else:
                    should_record = (dt >= doob_min_slice_dt) and ((doob_slice_counter % doob_successor_stride) == 0)
                if (
                    doob_require_full_successor_state
                    and doob_record_short_trajectory_state
                ):
                    # The preregistered Graph-KBE row sampler owns selection:
                    # each selected state-block row retains every enabled clock.
                    should_record = bool(record_short_state and dt >= doob_min_slice_dt)
                if doob_max_successor_slices_per_path > 0:
                    should_record = should_record and (doob_recorded_successor_slices < doob_max_successor_slices_per_path)
                enabled_events = []
                if should_record:
                    try:
                        enabled_events = _enumerate_doob_enabled_events(last_time)
                        doob_recorded_successor_slices += 1
                    except Exception:
                        doob_successor_errors += 1
                        if doob_require_full_successor_state:
                            raise
                        enabled_events = []
                        should_record = False
                state_payload = _serialize_doob_state_payload(last_time) if (should_record and doob_record_state_payload) else ""
                compact_state = (
                    _compact_doob_action_state(last_time)
                    if (
                        doob_record_compact_action_state
                        and (should_record or record_short_state)
                    )
                    else None
                )
                if record_short_state and compact_state is not None:
                    doob_recorded_short_trajectory_state_rows += 1
                doob_tape.append_slice(t=last_time, enabled_events=enabled_events, record_successors=bool(should_record), state_payload=state_payload, compact_state=compact_state)
        last_time = now
        return tape_idx

    def record_deadline_snapshots(now: float) -> None:
        nonlocal absorbing_deadline_failure
        pending = sorted(
            (float(t_deadline[ci]), int(ci))
            for ci in range(params.C)
            if not bool(deadline_processed[ci])
            and float(now) + 1e-9 >= float(t_deadline[ci])
        )
        for scheduled_time, ci in pending:
            pre_features = (
                current_tape_features(scheduled_time)
                if doob_tape is not None
                else None
            )
            pre_state = (
                _compact_doob_action_state(scheduled_time)
                if doob_tape is not None
                else None
            )
            deadline_snapshot[ci] = int(n_done[ci])
            deadline_processed[ci] = True
            deadline_done[ci] = scheduled_time
            missed = bool(deadline_snapshot[ci] < n_need[ci])
            absorbing_deadline_failure = bool(absorbing_deadline_failure or missed)
            if doob_tape is not None and pre_state is not None:
                post_state = _compact_doob_action_state(scheduled_time)
                post_features = current_tape_features(scheduled_time)
                terminal_interface = bool(np.all(deadline_processed))
                terminal_success = bool(
                    terminal_interface
                    and not absorbing_deadline_failure
                    and np.all(deadline_snapshot >= n_need)
                )
                doob_tape.append_interface(
                    kind="deadline",
                    t=scheduled_time,
                    entity_id=ci,
                    pre_state=pre_state,
                    post_state=post_state,
                    pre_features=pre_features,
                    post_features=post_features,
                    mapping_metadata={
                        "mapping": "lock_subclass_completion_count",
                        "event_order": "before_same_timestamp_heap_event",
                        "left_limit": True,
                        "n_need": int(n_need[ci]),
                        "snapshot": int(deadline_snapshot[ci]),
                        "missed": missed,
                        "terminal_interface": terminal_interface,
                        "terminal_success": terminal_success,
                    },
                )

    def advance_with_deadline_interfaces(
        target_time: float,
    ) -> tuple[int | None, dict[str, float]]:
        """Advance without allowing a holding slice to cross a deadline map."""

        target = float(target_time)
        if target + 1e-9 < last_time:
            raise ValueError("cannot move the PH-CTMC clock backwards")
        final_tape_index: int | None = None
        final_snapshot = current_snapshot(last_time)
        pending_times = sorted(
            {
                float(t_deadline[ci])
                for ci in range(params.C)
                if not bool(deadline_processed[ci])
                and float(t_deadline[ci]) + 1e-9 >= last_time
                and float(t_deadline[ci]) <= target + 1e-9
            }
        )
        for deadline_time in pending_times:
            if deadline_time > last_time + 1e-9:
                final_snapshot = current_snapshot(last_time)
                final_tape_index = integrate_until(
                    deadline_time,
                    snapshot_before=final_snapshot,
                )
            record_deadline_snapshots(deadline_time)
            final_snapshot = current_snapshot(last_time)
            if abs(deadline_time - target) <= 1e-9:
                # An event at the same timestamp is post-interface and has no
                # positive holding interval under the left-limit convention.
                final_tape_index = None
        if target > last_time + 1e-9:
            final_snapshot = current_snapshot(last_time)
            final_tape_index = integrate_until(
                target,
                snapshot_before=final_snapshot,
            )
        return final_tape_index, final_snapshot

    def schedule_activated_clocks(
        now0: float, clocks: tuple[ActivatedClock, ...]
    ) -> None:
        for clock in clocks:
            if clock.event_type == "machine_phase":
                _schedule_next_machine_phase(
                    heap,
                    seq,
                    now0,
                    _machine_for_id(params, system, clock.entity_id),
                    rng,
                )
            elif clock.event_type == "agv_phase":
                _schedule_next_agv_phase(
                    heap,
                    seq,
                    now0,
                    _agv_for_id(system, clock.entity_id),
                    rng,
                )
            else:
                raise ValueError(
                    f"unsupported activated clock type: {clock.event_type!r}"
                )

    def try_unblock_or_start(now0: float) -> None:
        schedule_activated_clocks(
            now0,
            apply_zero_time_closure(now0, params, system),
        )

    now = 0.0

    while heap:
        event_time, _, event_type, entity_idx, version = heappop(heap)
        if event_time > params.horizon_min:
            _, _ = advance_with_deadline_interfaces(params.horizon_min)
            now = params.horizon_min
            break

        last_tape_idx, snap_before = advance_with_deadline_interfaces(event_time)
        now = float(event_time)

        realized_group_name = None
        valid_stochastic_event = False
        if event_type in {"machine_phase", "agv_phase"}:
            if event_type == "machine_phase":
                m = machine_index_map[entity_idx]
                valid_stochastic_event = bool(
                    version == m.event_version
                    and m.busy
                    and m.ph is not None
                    and m.phases_left >= 1
                    and not m.blocked_complete
                )
            else:
                a = agvs[entity_idx]
                valid_stochastic_event = bool(
                    version == a.event_version
                    and a.busy
                    and a.ph is not None
                    and a.phases_left >= 1
                    and not a.blocked_unload
                )
            if valid_stochastic_event:
                realized_group_name = _event_group_name(event_type, entity_idx, machine_index_map, agvs)
                if kernel_template is not None and kernel_counts is not None and realized_group_name is not None:
                    mask = _compute_context_mask(kernel_template, snap_before, params.agv_cap)
                    kernel_counts[mask, kernel_template.group_index[realized_group_name]] += 1.0
                if record_path_tapes and tape_feature_names and realized_group_name is not None:
                    gi_raw = raw_group_index.get(realized_group_name)
                    if gi_raw is not None:
                        if last_tape_idx is None:
                            path_tape_feature_rows.append(np.asarray([float(snap_before.get(f, 0.0)) for f in tape_feature_names], dtype=PATH_TAPE_FEATURE_DTYPE))
                            path_tape_count_rows.append(np.zeros(len(raw_group_names), dtype=PATH_TAPE_COUNT_DTYPE))
                            path_tape_exposure_rows.append(np.zeros(len(raw_group_names), dtype=PATH_TAPE_EXPOSURE_DTYPE))
                            path_tape_dt_rows.append(0.0)
                            last_tape_idx = len(path_tape_dt_rows) - 1
                            if doob_tape is not None:
                                doob_tape.append_slice(
                                    t=now,
                                    enabled_events=[],
                                    record_successors=False,
                                    state_payload="",
                                    compact_state=None,
                                )
                        path_tape_count_rows[last_tape_idx][gi_raw] += 1
                        if doob_tape is not None:
                            doob_tape.mark_realized(last_tape_idx, event_type, int(entity_idx))

        if event_type == "release":
            job_id = entity_idx
            jb = jobs[job_id]
            pre_features = (
                current_tape_features(now)
                if doob_tape is not None
                else None
            )
            pre_state = (
                _compact_doob_action_state(now)
                if doob_tape is not None
                else None
            )
            jb.released = True
            try_unblock_or_start(now)
            if doob_tape is not None and pre_state is not None:
                post_state = _compact_doob_action_state(now)
                post_features = current_tape_features(now)
                doob_tape.append_interface(
                    kind="release",
                    t=now,
                    entity_id=job_id,
                    pre_state=pre_state,
                    post_state=post_state,
                    pre_features=pre_features,
                    post_features=post_features,
                    mapping_metadata={
                        "mapping": "release_then_zero_time_closure",
                        "class_idx": int(jb.class_idx),
                        "scheduled_release_time": float(jb.release_time),
                        "external_admission": "finite_input_capacity_fcfs",
                    },
                )
            continue

        if event_type in {"machine_phase", "agv_phase"}:
            if not valid_stochastic_event:
                continue
            completed_class_idx: int | None = None
            completed_job_id: int | None = None
            if event_type == "machine_phase":
                machine = _machine_for_id(params, system, entity_idx)
                if machine.phases_left == 1 and machine.job_id is not None:
                    completing_job = _job_for_id(system, int(machine.job_id))
                    if not completing_job.has_next_stage:
                        completed_class_idx = int(completing_job.class_idx)
                        completed_job_id = int(completing_job.job_id)
            activated = apply_enabled_ph_event(
                now=now,
                params=params,
                system=system,
                event_type=event_type,
                entity_id=int(entity_idx),
            )
            if job_completion_times is not None and completed_job_id is not None:
                job_completion_times[completed_job_id] = now
            if (
                completed_class_idx is not None
                and math.isnan(complete_time[completed_class_idx])
                and n_done[completed_class_idx] >= n_need[completed_class_idx]
            ):
                complete_time[completed_class_idx] = now
            schedule_activated_clocks(now, activated)
            continue

    if now < params.horizon_min:
        _, _ = advance_with_deadline_interfaces(params.horizon_min)
        now = params.horizon_min

    for ci in range(params.C):
        if deadline_snapshot[ci] < 0:
            deadline_snapshot[ci] = int(n_done[ci])
        if math.isnan(complete_time[ci]) and n_done[ci] >= n_need[ci]:
            complete_time[ci] = now

    for ci in range(params.C):
        if math.isnan(complete_time[ci]):
            complete_time[ci] = now

    shortfall = int(sum(max(0, int(n_need[ci] - deadline_snapshot[ci])) for ci in range(params.C)))
    L_hat = max(float(complete_time[ci] - params.subclasses[ci].due_min) for ci in range(params.C)) if params.C > 0 else 0.0
    terminal_event_observed = bool(np.all(deadline_processed))
    success = bool(
        terminal_event_observed
        and not absorbing_deadline_failure
        and shortfall == 0
    )
    if discovery_mode and discovery_reservoir:
        mult = 1.0 if success else discovery_failure_weight
        ordered = sorted(discovery_reservoir, key=lambda x: x[0], reverse=True)
        discovery_snapshots = [item[2] for item in ordered]
        discovery_weights = [float(mult * item[3]) for item in ordered]
    elif discovery_mode:
        discovery_snapshots = []
        discovery_weights = []

    util_stage = (util_stage_area / max(params.horizon_min, 1e-9)).tolist()
    util_agv = float(util_agv_area / max(params.horizon_min, 1e-9))
    block_sum = (blocked_machine_area / max(params.horizon_min, 1e-9)).tolist()
    avg_W = (queue_area / max(params.horizon_min, 1e-9)).tolist()

    out = {
        "success": success,
        "shortfall": shortfall,
        "L_hat_min": float(L_hat),
        "util_stage": util_stage,
        "util_agv": util_agv,
        "block_sum": block_sum,
        "avg_W": avg_W,
        "backend": "ph_ctmc",
        "sim_time_end_min": now,
        "completion_times_min": complete_time.tolist(),
        "deadline_snapshot_done": deadline_snapshot.tolist(),
        "deadline_processed": [bool(x) for x in deadline_processed.tolist()],
        "absorbing_deadline_failure": bool(absorbing_deadline_failure),
        "success_terminal_time_min": (
            float(np.max(t_deadline)) if t_deadline.size else 0.0
        ),
        "terminal_event_observed": terminal_event_observed,
        "n_done_final": n_done.tolist(),
        "blocked_unload_time_mean": float(blocked_unload_area / max(params.horizon_min, 1e-9)),
        "path_features": None if feat_acc is None else {k: float(v) for k, v in feat_acc.items()},
        "path_feature_order": None if feat_acc is None else list(feat_acc.keys()),
        "pathspace_state_features": None if not discovery_mode or not discovery_snapshots else np.vstack(discovery_snapshots).astype(PATH_TAPE_FEATURE_DTYPE, copy=False),
        "pathspace_state_weights": None if not discovery_mode or not discovery_weights else np.asarray(discovery_weights, dtype=PATH_TAPE_FEATURE_DTYPE),
        "pathspace_state_feature_order": None if not discovery_mode else list(discovery_feature_names),
    }
    if job_completion_times is not None:
        if np.count_nonzero(np.isfinite(job_completion_times)) != int(n_done.sum()):
            raise RuntimeError("Job completion times do not reconcile with final job counts")
        out["job_completion_times_min"] = job_completion_times.tolist()
    if kernel_template is not None:
        out["pathspace_local_kernel"] = {
            "mode": str(kernel_template.mode),
            "context_names": list(kernel_template.context_names),
            "group_names": list(kernel_template.group_names),
            "counts": kernel_counts,
            "exposures": kernel_exposures,
            "thresholds": dict(kernel_template.thresholds),
            "holding_time_included": True,
            "mask_mode": str(kernel_template.mask_mode),
        }
    if record_path_tapes and tape_feature_names:
        out["pathspace_path_tape"] = make_compact_path_tape_dict(
            feature_names=list(tape_feature_names),
            group_names=list(raw_group_names),
            shortfall=float(shortfall),
            success=bool(success),
            lateness=float(L_hat),
            slice_features=np.vstack(path_tape_feature_rows) if path_tape_feature_rows else np.zeros((0, len(tape_feature_names)), dtype=PATH_TAPE_FEATURE_DTYPE),
            slice_delta_counts=np.vstack(path_tape_count_rows) if path_tape_count_rows else np.zeros((0, len(raw_group_names)), dtype=PATH_TAPE_COUNT_DTYPE),
            slice_delta_exposures=np.vstack(path_tape_exposure_rows) if path_tape_exposure_rows else np.zeros((0, len(raw_group_names)), dtype=PATH_TAPE_EXPOSURE_DTYPE),
            slice_dt=np.asarray(path_tape_dt_rows, dtype=PATH_TAPE_DT_DTYPE),
            doob_transition_tape=None if doob_tape is None else doob_tape.to_dict(),
        )
        if doob_tape is not None:
            out["doob_successor_diagnostics"] = {
                "schema": (
                    DOOB_GRAPH_KBE_TAPE_SCHEMA
                    if doob_require_full_successor_state
                    else DOOB_TAPE_SCHEMA
                ),
                "successor_mode": str(doob_successor_mode),
                "successor_stride": int(doob_successor_stride),
                "successor_record_prob": float(doob_successor_record_prob),
                "record_state_payload": bool(doob_record_state_payload),
                "record_compact_action_state": bool(doob_record_compact_action_state),
                "max_successor_slices_per_path": int(doob_max_successor_slices_per_path),
                "recorded_successor_slices": int(doob_recorded_successor_slices),
                "successor_error_count": int(doob_successor_errors),
                "record_short_trajectory_state": bool(doob_record_short_trajectory_state),
                "short_trajectory_block_length": int(doob_short_trajectory_block_length),
                "short_trajectory_target_fractions": list(doob_short_trajectory_target_fractions),
                "recorded_short_trajectory_state_rows": int(doob_recorded_short_trajectory_state_rows),
            }
    return out
