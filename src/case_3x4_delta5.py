"""案例参数展开模块。

本文件现在同时服务两种仿真后端：
1. legacy-db n：原有计数态离散时间 DBN；
2. ph_ctmc：新的真正 PH-CTMC 连续时间事件驱动仿真器。

因此，这一层的职责不再只是“把 JSON/Python 配置展开成离散 PMF”，还要把：
- 工程均值/方差参数；
- 路径与资源配置；
- PH 拟合参数；
- 并行执行与进度显示参数；
一并打包成统一的 ``DBNParams``（保留历史名称以减少兼容性改动）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any
import math
import numpy as np

from .distributions import discretize_trunc_normal_pmf
from .ph_ctmc import PHSpec, fit_erlang_ph, ph_summary_table


STAGES = ["T", "M", "D", "G"]


@dataclass(frozen=True)
class SubClass:
    name: str
    base_type: str
    due_min: float
    count: int
    start_stage: str


@dataclass
class DBNParams:
    # 时间参数
    delta_min: float
    horizon_min: float
    T_steps: int

    # 资源与结构参数
    stages: List[str]
    stage_cap: Dict[str, int]
    agv_cap: int
    buf_in_cap: Dict[str, int]
    buf_out_cap: Dict[str, int]

    # 路线与运输段
    routes: Dict[str, List[str]]
    transport_segments: List[Tuple[str, str]]
    seg_index: Dict[Tuple[str, str], int]

    # 子类
    subclasses: List[SubClass]
    C: int

    # 离散时间 DBN 仍然使用的 PMF
    pmf_proc: Dict[Tuple[str, str], np.ndarray]
    pmf_tr: Dict[Tuple[str, str], np.ndarray]

    # 连续时间 PH-CTMC 使用的原始均值/方差与 PH 参数
    proc_stats: Dict[Tuple[str, str], Tuple[float, float]]
    tr_stats: Dict[Tuple[str, str], Tuple[float, float]]
    ph_proc: Dict[Tuple[str, str], PHSpec]
    ph_tr: Dict[Tuple[str, str], PHSpec]
    ph_summary: Dict[str, Any]

    # release[t, c, s]：离散时间版本沿用；CTMC 版本会根据 release_window 连续采样
    release: np.ndarray
    release_window_min: float

    # 后端与运行策略
    sim_backend: str = "ph_ctmc"
    simulation_policy: Dict[str, Any] = field(default_factory=dict)
    execution: Dict[str, Any] = field(default_factory=dict)
    ph_ctmc_cfg: Dict[str, Any] = field(default_factory=dict)



def _build_subclasses(cfg: dict, routes: Dict[str, List[str]]) -> List[SubClass]:
    due_base = cfg["demand"]["due_base_min"]
    buckets = list(cfg["demand"]["due_buckets_min"])
    counts = cfg["demand"]["counts"]

    subclasses: List[SubClass] = []
    for base_type, total_n in counts.items():
        split = [total_n // len(buckets)] * len(buckets)
        for i in range(total_n % len(buckets)):
            split[i] += 1

        for bucket_shift, n_bucket in zip(buckets, split):
            subclasses.append(
                SubClass(
                    name=f"{base_type}_{bucket_shift:+d}",
                    base_type=base_type,
                    due_min=float(due_base[base_type] + bucket_shift),
                    count=int(n_bucket),
                    start_stage=routes[base_type][0],
                )
            )
    return subclasses



def _build_transport_segments(routes: Dict[str, List[str]]) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int]]:
    seg_set = set()
    for path in routes.values():
        for a, b in zip(path[:-1], path[1:]):
            seg_set.add((a, b))
    transport_segments = sorted(seg_set)
    seg_index = {seg: i for i, seg in enumerate(transport_segments)}
    return transport_segments, seg_index



def _build_proc_stats(cfg: dict, routes: Dict[str, List[str]]) -> Dict[Tuple[str, str], Tuple[float, float]]:
    proc_norm = cfg["products"]["proc_time_normal_min"]
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for base_type, path in routes.items():
        for stage_name in sorted(set(path)):
            mu, sig = proc_norm[base_type][stage_name]
            out[(stage_name, base_type)] = (float(mu), float(sig))
    return out



def _build_proc_pmfs(proc_stats: Dict[Tuple[str, str], Tuple[float, float]], delta: float) -> Dict[Tuple[str, str], np.ndarray]:
    pmf_proc: Dict[Tuple[str, str], np.ndarray] = {}
    for key, (mu, sig) in proc_stats.items():
        pmf_proc[key] = discretize_trunc_normal_pmf(mu_min=mu, sigma_min=sig, delta_min=float(delta))
    return pmf_proc



def _build_transport_stats(cfg: dict, transport_segments: List[Tuple[str, str]]) -> Dict[Tuple[str, str], Tuple[float, float]]:
    lay = cfg["layout"]
    col_spacing = float(lay["col_spacing_m"])
    row_spacing = float(lay["row_spacing_m"])
    dock_offset = float(lay["dock_offset_m"])
    speed = float(lay["speed_m_per_min"])
    load = float(lay["load_min"])
    unload = float(lay["unload_min"])
    cv = float(lay["transport_cv"])

    avg_row_diff_m = (8.0 / 9.0) * row_spacing
    stage_to_col = lay.get("stage_columns", {stage: i for i, stage in enumerate(STAGES)})

    tr_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for src, dst in transport_segments:
        dx = abs(float(stage_to_col[dst]) - float(stage_to_col[src])) * col_spacing
        dist = dx + avg_row_diff_m + dock_offset
        mu_tr = load + unload + dist / speed
        sig_tr = max(1e-6, cv * mu_tr)
        tr_stats[(src, dst)] = (float(mu_tr), float(sig_tr))
    return tr_stats



def _build_transport_pmfs(tr_stats: Dict[Tuple[str, str], Tuple[float, float]], delta: float) -> Dict[Tuple[str, str], np.ndarray]:
    pmf_tr: Dict[Tuple[str, str], np.ndarray] = {}
    for key, (mu, sig) in tr_stats.items():
        pmf_tr[key] = discretize_trunc_normal_pmf(mu_min=mu, sigma_min=sig, delta_min=float(delta))
    return pmf_tr



def _build_ph_maps(
    proc_stats: Dict[Tuple[str, str], Tuple[float, float]],
    tr_stats: Dict[Tuple[str, str], Tuple[float, float]],
    ph_cfg: dict,
) -> tuple[Dict[Tuple[str, str], PHSpec], Dict[Tuple[str, str], PHSpec], Dict[str, Any]]:
    max_proc_phases = int(ph_cfg.get("max_proc_phases", ph_cfg.get("max_phases", 60)))
    max_tr_phases = int(ph_cfg.get("max_tr_phases", ph_cfg.get("max_phases", 60)))

    ph_proc: Dict[Tuple[str, str], PHSpec] = {}
    ph_tr: Dict[Tuple[str, str], PHSpec] = {}
    for key, (mu, sig) in proc_stats.items():
        ph_proc[key] = fit_erlang_ph(mu, sig, max_phases=max_proc_phases)
    for key, (mu, sig) in tr_stats.items():
        ph_tr[key] = fit_erlang_ph(mu, sig, max_phases=max_tr_phases)

    trunc_proc = sum(1 for spec in ph_proc.values() if spec.truncation_used)
    trunc_tr = sum(1 for spec in ph_tr.values() if spec.truncation_used)
    ph_summary = {
        "method": "Erlang PH moment matching",
        "max_proc_phases": max_proc_phases,
        "max_tr_phases": max_tr_phases,
        "proc_table": ph_summary_table(ph_proc),
        "transport_table": ph_summary_table(ph_tr),
        "truncation_counts": {"proc": trunc_proc, "transport": trunc_tr},
    }
    return ph_proc, ph_tr, ph_summary



def build_case_from_config(cfg: dict) -> DBNParams:
    delta = float(cfg["time"]["delta_min"])
    if delta <= 0:
        raise ValueError("time.delta_min 必须为正数。")
    horizon = float(cfg["time"]["horizon_min"])
    if horizon <= 0:
        raise ValueError("time.horizon_min 必须为正数。")
    T_steps = int(math.ceil(horizon / delta))

    stage_cap = {k: int(v) for k, v in cfg["resources"]["machines_per_stage"].items()}
    agv_cap = int(cfg["resources"]["agv_count"])
    buf_in_cap = {k: int(v) for k, v in cfg["resources"]["buffer_in_capacity"].items()}
    buf_out_cap = {k: int(v) for k, v in cfg["resources"]["buffer_out_capacity"].items()}
    routes = {k: list(v) for k, v in cfg["products"]["routes"].items()}
    stages = list(cfg.get("stages", STAGES))
    if "stages" in cfg:
        stage_set = set(stages)
        if not stages or len(stages) != len(stage_set):
            raise ValueError("Explicit stages must be nonempty and unique")
        if any(set(capacity) != stage_set for capacity in (stage_cap, buf_in_cap, buf_out_cap)):
            raise ValueError("Every explicit stage requires machine, input and output capacities")
        columns = cfg["layout"].get("stage_columns", {})
        if set(columns) != stage_set or not all(math.isfinite(float(column)) for column in columns.values()):
            raise ValueError("Every explicit stage requires a finite layout column")
        if any(not route or not set(route).issubset(stage_set) for route in routes.values()):
            raise ValueError("Every route must use only explicit stages")

    subclasses = _build_subclasses(cfg, routes)
    C = len(subclasses)
    transport_segments, seg_index = _build_transport_segments(routes)

    proc_stats = _build_proc_stats(cfg, routes)
    tr_stats = _build_transport_stats(cfg, transport_segments)
    pmf_proc = _build_proc_pmfs(proc_stats, delta)
    pmf_tr = _build_transport_pmfs(tr_stats, delta)

    ph_cfg = dict(cfg.get("ph_ctmc", {}))
    ph_proc, ph_tr, ph_summary = _build_ph_maps(proc_stats, tr_stats, ph_cfg)

    # legacy DBN 用的离散释放计划
    release = np.zeros((T_steps, C, len(stages)), dtype=int)
    stage_idx = {s: i for i, s in enumerate(stages)}
    release_window_min = float(cfg["demand"]["release_window_min"])
    release_steps = max(1, int(math.ceil(release_window_min / delta)))
    for ci, sc in enumerate(subclasses):
        si = stage_idx[sc.start_stage]
        base = sc.count // release_steps
        rem = sc.count % release_steps
        for t in range(min(release_steps, T_steps)):
            release[t, ci, si] += base + (1 if t < rem else 0)

    sim_cfg = dict(cfg.get("simulation_policy", {}))
    sim_policy = {
        "dispatch_rule": str(sim_cfg.get("dispatch_rule", "fcfs")),
        "transport_dispatch_rule": str(sim_cfg.get("transport_dispatch_rule", "oldest_ready_first")),
    }
    # 旧版离散 DBN 后端仍可读取随机化参数；PH-CTMC 主后端默认不再暴露这些未使用参数。
    if str(cfg.get("simulation", {}).get("backend", "ph_ctmc")).strip().lower() != "ph_ctmc":
        sim_policy["randomize_transport_order"] = bool(sim_cfg.get("randomize_transport_order", True))
        sim_policy["randomize_unload_order"] = bool(sim_cfg.get("randomize_unload_order", True))

    exec_cfg = dict(cfg.get("execution", {}))
    execution = {
        "n_jobs": int(exec_cfg.get("n_jobs", -1)),
        "chunk_size": int(exec_cfg.get("chunk_size", 32)),
        "show_progress": bool(exec_cfg.get("show_progress", True)),
        "log_every_sec": float(exec_cfg.get("log_every_sec", 5.0)),
        "prefer_processes": bool(exec_cfg.get("prefer_processes", True)),
    }
    for key in [
        "windows_max_workers",
        "max_pending_chunks",
        "path_tape_max_workers",
        "path_tape_chunk_size",
        "path_tape_max_inflight_rep",
        "state_bank_max_workers",
        "state_bank_chunk_size",
        "state_bank_max_inflight_rep",
    ]:
        if key in exec_cfg and exec_cfg[key] is not None:
            execution[key] = int(exec_cfg[key])
    if "fallback_to_serial" in exec_cfg:
        execution["fallback_to_serial"] = bool(exec_cfg["fallback_to_serial"])
    if "path_tape_temp_dir" in exec_cfg:
        execution["path_tape_temp_dir"] = str(exec_cfg["path_tape_temp_dir"])
    if "offload_path_tapes_to_disk" in exec_cfg:
        execution["offload_path_tapes_to_disk"] = bool(exec_cfg["offload_path_tapes_to_disk"])
    if "path_tape_shard_size" in exec_cfg and exec_cfg["path_tape_shard_size"] is not None:
        execution["path_tape_shard_size"] = int(exec_cfg["path_tape_shard_size"])

    return DBNParams(
        delta_min=delta,
        horizon_min=horizon,
        T_steps=T_steps,
        stages=stages,
        stage_cap=stage_cap,
        agv_cap=agv_cap,
        buf_in_cap=buf_in_cap,
        buf_out_cap=buf_out_cap,
        routes=routes,
        transport_segments=transport_segments,
        seg_index=seg_index,
        subclasses=subclasses,
        C=C,
        pmf_proc=pmf_proc,
        pmf_tr=pmf_tr,
        proc_stats=proc_stats,
        tr_stats=tr_stats,
        ph_proc=ph_proc,
        ph_tr=ph_tr,
        ph_summary=ph_summary,
        release=release,
        release_window_min=release_window_min,
        sim_backend=str(cfg.get("simulation", {}).get("backend", "ph_ctmc")),
        simulation_policy=sim_policy,
        execution=execution,
        ph_ctmc_cfg=ph_cfg,
    )
