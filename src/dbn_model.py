"""dbn_model.py

计数态 DBN 的单轨迹仿真器。

本文件仍然是当前工程的核心状态转移核，但为了与论文中的“路径空间变分层”对齐，
本版在原有输出基础上增加了**轨迹局部特征累计**接口。这样做的目的不是把现有模型
伪装成完整的 PH-CTMC（Phase-Type Continuous-Time Markov Chain，位相型连续时间
马尔可夫链），而是为下列理论对象提供可计算的离散时间代理：

1. 局部转移特征 φ(X_t, X_{t+1})；
2. 路径累计特征 Φ(ξ)=Σ_t φ(X_t, X_{t+1})；
3. 基于样本路径经验分布的路径空间变分下界。

因此，本文件承担两层角色：
- 第一层：维持原有计数态 DBN 仿真；
- 第二层：向上层理论模块暴露“路径特征统计量”。

注意
----
这里的特征累计仍然基于**离散时间近似模型**，不是连续时间生成元上的精确局部核。
但只要明确这一点，它依然可以作为“论文理论 -> 当前工程实现”的桥接层。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .case_3x4_delta5 import DBNParams
from .sampling import multivariate_hypergeometric, multinomial_counts


@dataclass
class DBNState:
    """系统状态。

    记号说明
    --------
    W[s, c]
        子类 c 在工艺列 s 的输入缓冲中等待加工的件数。
    O[s, c]
        子类 c 在工艺列 s 的输出暂存/阻塞位中的件数。
    Xproc[s, c, r]
        子类 c 在工艺列 s 上加工中，且剩余 r+1 个离散步长的件数。
        这里数组下标从 0 开始，因此 r=0 表示“还剩 1 步会完成”。
    Xtr[l, c, r]
        子类 c 在运输段 l 上运输中，且剩余 r+1 个离散步长的件数。
    N[c]
        截至当前时刻，子类 c 已累计完成的件数。
    """

    W: np.ndarray
    O: np.ndarray
    Xproc: np.ndarray
    Xtr: np.ndarray
    N: np.ndarray


BASIC_FEATURE_ORDER = [
    "queue_total",
    "queue_M",
    "output_total",
    "agv_load",
    "blocked_proc",
    "blocked_unload",
    "near_due_pressure",
]


def _max_support_len(pmfs: dict) -> int:
    """求某组 PMF 的最大支持长度。"""
    if not pmfs:
        return 2
    return max(len(p) for p in pmfs.values())



def init_state(params: DBNParams) -> DBNState:
    """初始化全零状态。"""
    S = len(params.stages)
    C = params.C
    Lseg = len(params.transport_segments)

    # 由于不同工艺/运输段的 PMF 支持长度不同，这里统一取最大值来建数组。
    r_proc = max(2, _max_support_len(params.pmf_proc))
    r_tr = max(2, _max_support_len(params.pmf_tr))

    return DBNState(
        W=np.zeros((S, C), dtype=int),
        O=np.zeros((S, C), dtype=int),
        Xproc=np.zeros((S, C, r_proc - 1), dtype=int),
        Xtr=np.zeros((Lseg, C, r_tr - 1), dtype=int),
        N=np.zeros(C, dtype=int),
    )



def _accum_log_ratio_multinomial(add: np.ndarray, p0: np.ndarray, pq: np.ndarray) -> float:
    """累加多项分配样本的对数似然比。

    若在 q 下生成 ``add``，则
        log Mult_{p0}(add) - log Mult_{pq}(add)
    中组合系数相同，彼此抵消，因此只需累加
        Σ_r add[r] log(p0[r] / pq[r])

    这正是 ELBO 中 ``log(p0/q)`` 的局部组成部分。
    """
    logw = 0.0
    r_max = min(add.size, p0.size, pq.size) - 1
    for r in range(1, r_max + 1):
        a = int(add[r])
        if a <= 0:
            continue
        p0r = float(max(p0[r], 1e-300))
        pqr = float(max(pq[r], 1e-300))
        logw += a * np.log(p0r / pqr)
    return float(logw)



def _init_feature_accumulator(feature_spec: dict[str, Any] | None) -> dict[str, float] | None:
    """初始化路径特征累计器。"""
    if not feature_spec:
        return None
    feats = {}
    wanted = list(feature_spec.get("feature_names", BASIC_FEATURE_ORDER))
    for name in wanted:
        feats[str(name)] = 0.0
    return feats



def _feature_enabled(feats: dict[str, float] | None, name: str) -> bool:
    return feats is not None and name in feats



def simulate_one(
    params: DBNParams,
    rng: np.random.Generator,
    tau_min: float,
    pmf_proc_override: dict | None = None,
    pmf_tr_override: dict | None = None,
    calc_logw: bool = False,
    feature_spec: dict[str, Any] | None = None,
    pathspace_spec: dict[str, Any] | None = None,
) -> dict:
    """模拟一条轨迹。

    若 ``params.sim_backend == "ph_ctmc"``，则优先转发到真正的连续时间 PH-CTMC
    事件驱动仿真器；当前文件保留的长函数主体则作为 legacy DBN 后端继续存在。

    返回字段
    --------
    success:
        是否满足 ``L <= tau``。在实现上等价于截止时刻总短缺量 ``S_tau = 0``。
    shortfall:
        ``S_tau = Σ_c (n_c - N_c(deadline))_+``。
    L_hat_min:
        最大延期（分钟）。若某子类在时域内未全部完成，则以时域末端代替完成时刻。
    logw:
        当 ``calc_logw=True`` 时，返回在倾斜分布下仿真时对应的 ``log(p0/q)``。
    path_features:
        当 ``feature_spec`` 不为空时，返回路径累计特征，用于路径空间变分层。
    """
    if getattr(params, "sim_backend", "dbn") == "ph_ctmc":
        if pmf_proc_override is not None or pmf_tr_override is not None or calc_logw:
            raise NotImplementedError(
                "PH-CTMC 后端当前不支持 pmf_override 或 legacy duration-tilt logw 计算。"
            )
        from .ph_ctmc_sim import simulate_one_ph_ctmc
        return simulate_one_ph_ctmc(
            params=params,
            rng=rng,
            tau_min=tau_min,
            feature_spec=feature_spec,
            pathspace_spec=pathspace_spec,
        )

    pmf_proc = params.pmf_proc if pmf_proc_override is None else pmf_proc_override
    pmf_tr = params.pmf_tr if pmf_tr_override is None else pmf_tr_override

    S = len(params.stages)
    C = params.C
    Lseg = len(params.transport_segments)
    delta = float(params.delta_min)
    T_steps = int(params.T_steps)
    stage_idx = {s: i for i, s in enumerate(params.stages)}
    m_stage_idx = stage_idx.get("M", None)

    # 到“允许延期 tau 后的截止时刻”为止，仍未完成的件数就是短缺量来源。
    t_deadline = np.array([int(np.ceil((sc.due_min + tau_min) / delta)) for sc in params.subclasses], dtype=int)
    t_deadline = np.clip(t_deadline, 0, T_steps - 1)

    n_need = np.array([sc.count for sc in params.subclasses], dtype=int)
    base_type = [sc.base_type for sc in params.subclasses]

    # 记录：对子类 c 而言，在工艺列 s 加工完成后，下一列应去哪里。
    # 若为 -1，则表示该列已是该产品路线末端。
    next_stage_of_ci_at_si = -np.ones((C, S), dtype=int)
    for ci, sc in enumerate(params.subclasses):
        route = params.routes[sc.base_type]
        for a, b in zip(route[:-1], route[1:]):
            next_stage_of_ci_at_si[ci, stage_idx[a]] = stage_idx[b]

    st = init_state(params)

    # N_dead[c]：在子类 c 的截止时刻快照到的累计完工数
    N_dead = -np.ones(C, dtype=int)
    # t_complete[c]：子类 c 首次达到需求数量的时刻（离散步）
    t_complete = -np.ones(C, dtype=int)

    util_stage_sum = np.zeros(S, dtype=float)
    util_agv_sum = 0.0
    block_sum = np.zeros(S, dtype=int)
    wip_sum = np.zeros(S, dtype=float)

    # 路径空间特征累计器。它们是论文中 Φ(ξ)=Σ_t φ(X_t,X_{t+1}) 的离散时间代理。
    feat_acc = _init_feature_accumulator(feature_spec)
    near_due_window_min = float((feature_spec or {}).get("near_due_window_min", 20.0))

    logw = 0.0

    randomize_transport_order = bool(params.simulation_policy.get("randomize_transport_order", True))
    randomize_unload_order = bool(params.simulation_policy.get("randomize_unload_order", True))

    for t in range(T_steps):
        current_time_min = t * delta

        # -------------------------------------------------
        # 0) 先记录统计量与路径特征中的“状态型”部分。
        # -------------------------------------------------
        queue_total_now = 0.0
        output_total_now = float(st.O.sum())
        agv_load_now = float(st.Xtr.sum())

        for si, sname in enumerate(params.stages):
            cap = int(params.stage_cap[sname])
            util_stage_sum[si] += st.Xproc[si].sum() / max(1, cap)
            wip_sum[si] += st.W[si].sum()
            queue_total_now += float(st.W[si].sum())
        util_agv_sum += st.Xtr.sum() / max(1, params.agv_cap)

        if feat_acc is not None:
            if _feature_enabled(feat_acc, "queue_total"):
                feat_acc["queue_total"] += queue_total_now
            if _feature_enabled(feat_acc, "queue_M"):
                feat_acc["queue_M"] += float(st.W[m_stage_idx].sum()) if m_stage_idx is not None else 0.0
            if _feature_enabled(feat_acc, "output_total"):
                feat_acc["output_total"] += output_total_now
            if _feature_enabled(feat_acc, "agv_load"):
                feat_acc["agv_load"] += agv_load_now
            if _feature_enabled(feat_acc, "near_due_pressure"):
                due_pressure = 0.0
                for ci, sc in enumerate(params.subclasses):
                    time_left = (sc.due_min + tau_min) - current_time_min
                    if 0.0 <= time_left <= near_due_window_min:
                        due_pressure += float(max(0, n_need[ci] - st.N[ci]))
                feat_acc["near_due_pressure"] += due_pressure

        # -------------------------------------------------
        # 1) 外部释放：把 release[t] 加到对应首工序输入缓冲
        # params.release 的形状是 (T, C, S)，而 W 是 (S, C)，因此要转置。
        # -------------------------------------------------
        st.W += params.release[t].T

        # -------------------------------------------------
        # 2) 加工完成
        # Xproc[..., 0] 表示本步结束的件数；其它剩余时间整体左移一格。
        # -------------------------------------------------
        comp = st.Xproc[:, :, 0].copy()
        newXproc = np.zeros_like(st.Xproc)
        if st.Xproc.shape[2] >= 2:
            newXproc[:, :, 0:-1] += st.Xproc[:, :, 1:]

        blocked_proc_step = 0
        for si, sname in enumerate(params.stages):
            if comp[si].sum() <= 0:
                continue

            if sname == "G":
                # 末工序完成后直接记入累计完工数
                st.N += comp[si]
            else:
                # 非末工序：先尝试进入该列输出暂存位；放不下的会阻塞在机上。
                cap_out = int(params.buf_out_cap[sname])
                free = max(0, cap_out - int(st.O[si].sum()))
                moved_total = min(int(comp[si].sum()), free)
                if moved_total > 0:
                    moved = multivariate_hypergeometric(comp[si], moved_total, rng)
                    st.O[si] += moved
                    blocked = comp[si] - moved
                else:
                    blocked = comp[si].copy()

                # 被阻塞的件重新放回剩余 1 步箱，相当于“已加工完但仍占机等待卸货”。
                newXproc[si, :, 0] += blocked
                if blocked.sum() > 0:
                    block_sum[si] += int(blocked.sum())
                    blocked_proc_step += int(blocked.sum())

        if feat_acc is not None and _feature_enabled(feat_acc, "blocked_proc"):
            feat_acc["blocked_proc"] += float(blocked_proc_step)

        # -------------------------------------------------
        # 3) 运输到达并卸货
        # 与加工类似：Xtr[..., 0] 为本步到达件。若目标输入缓冲满，则阻塞在车上。
        # -------------------------------------------------
        comp_tr = st.Xtr[:, :, 0].copy()
        newXtr = np.zeros_like(st.Xtr)
        if st.Xtr.shape[2] >= 2:
            newXtr[:, :, 0:-1] += st.Xtr[:, :, 1:]

        seg_dst = [stage_idx[b] for (_a, b) in params.transport_segments]
        unload_order = list(range(Lseg))
        if randomize_unload_order and Lseg > 1:
            rng.shuffle(unload_order)

        blocked_unload_step = 0
        for li in unload_order:
            if comp_tr[li].sum() <= 0:
                continue
            dst = seg_dst[li]
            dst_name = params.stages[dst]
            cap_in = int(params.buf_in_cap[dst_name])
            free = max(0, cap_in - int(st.W[dst].sum()))
            moved_total = min(int(comp_tr[li].sum()), free)
            if moved_total > 0:
                moved = multivariate_hypergeometric(comp_tr[li], moved_total, rng)
                st.W[dst] += moved
                blocked = comp_tr[li] - moved
            else:
                blocked = comp_tr[li].copy()
            newXtr[li, :, 0] += blocked
            blocked_unload_step += int(blocked.sum())

        if feat_acc is not None and _feature_enabled(feat_acc, "blocked_unload"):
            feat_acc["blocked_unload"] += float(blocked_unload_step)

        # -------------------------------------------------
        # 4) 启动运输
        # 只要有空闲 AGV、目标输入缓冲有余量、源列输出暂存中有待运件，就尽量启动。
        # 原项目按目标列固定顺序扫描，可能形成隐式优先级；这里可随机化。
        # -------------------------------------------------
        seg_lookup = {seg: i for i, seg in enumerate(params.transport_segments)}
        agv_free = max(0, params.agv_cap - int(newXtr.sum()))
        if agv_free > 0:
            free_in = np.array(
                [
                    max(0, int(params.buf_in_cap[s]) - int(st.W[si].sum()))
                    for si, s in enumerate(params.stages)
                ],
                dtype=int,
            )
            remaining_agv = agv_free

            dst_order = list(range(S))
            if randomize_transport_order and S > 1:
                rng.shuffle(dst_order)

            for dst in dst_order:
                if remaining_agv <= 0:
                    break
                if free_in[dst] <= 0:
                    continue

                # 收集所有“此时可运往 dst 的候选 (段,源列,子类)”及其库存
                pairs = []
                counts = []
                for src in range(S):
                    src_name = params.stages[src]
                    if src_name == "G":
                        continue
                    if st.O[src].sum() <= 0:
                        continue

                    seg_key = (src_name, params.stages[dst])
                    li = seg_lookup.get(seg_key)
                    if li is None:
                        continue

                    for ci in range(C):
                        cnt = int(st.O[src, ci])
                        if cnt <= 0:
                            continue
                        if next_stage_of_ci_at_si[ci, src] != dst:
                            continue
                        pairs.append((li, src, ci))
                        counts.append(cnt)

                if not counts:
                    continue

                counts_arr = np.array(counts, dtype=int)
                draw = min(int(counts_arr.sum()), int(free_in[dst]), int(remaining_agv))
                if draw <= 0:
                    continue

                chosen = multivariate_hypergeometric(counts_arr, draw, rng)
                for idx, x in enumerate(chosen):
                    if x <= 0:
                        continue
                    li, src, ci = pairs[idx]
                    seg = params.transport_segments[li]
                    pmf_q = pmf_tr[seg]
                    add = multinomial_counts(int(x), pmf_q, rng)
                    if calc_logw:
                        pmf0 = params.pmf_tr[seg]
                        logw += _accum_log_ratio_multinomial(add, pmf0, pmf_q)

                    rmax = min(add.size - 1, newXtr.shape[2])
                    for r in range(1, rmax + 1):
                        newXtr[li, ci, r - 1] += int(add[r])
                    st.O[src, ci] -= int(x)

                free_in[dst] -= draw
                remaining_agv -= draw

        # -------------------------------------------------
        # 5) 启动加工
        # 只要该列尚有空闲加工位，就从输入缓冲按超几何抽样选择待加工件，
        # 再按加工时间 PMF 多项分配到不同剩余时间分箱。
        # -------------------------------------------------
        for si, sname in enumerate(params.stages):
            cap = int(params.stage_cap[sname])
            free = max(0, cap - int(newXproc[si].sum()))
            if free <= 0:
                continue

            eligible_idx = [ci for ci in range(C) if st.W[si, ci] > 0 and (sname, base_type[ci]) in pmf_proc]
            if not eligible_idx:
                continue

            eligible_counts = np.array([int(st.W[si, ci]) for ci in eligible_idx], dtype=int)
            total_wait = int(eligible_counts.sum())
            if total_wait <= 0:
                continue

            draw = min(free, total_wait)
            chosen_local = multivariate_hypergeometric(eligible_counts, draw, rng)

            for j, x in enumerate(chosen_local):
                if x <= 0:
                    continue
                ci = eligible_idx[j]
                st.W[si, ci] -= int(x)

                k = base_type[ci]
                pmf_q = pmf_proc[(sname, k)]
                add = multinomial_counts(int(x), pmf_q, rng)
                if calc_logw:
                    pmf0 = params.pmf_proc[(sname, k)]
                    logw += _accum_log_ratio_multinomial(add, pmf0, pmf_q)

                rmax = min(add.size - 1, newXproc.shape[2])
                for r in range(1, rmax + 1):
                    newXproc[si, ci, r - 1] += int(add[r])

        # 本步结束，状态整体更新
        st.Xproc = newXproc
        st.Xtr = newXtr

        # -------------------------------------------------
        # 6) 记录各子类首次完成时刻
        # -------------------------------------------------
        for ci in range(C):
            if t_complete[ci] < 0 and st.N[ci] >= n_need[ci]:
                t_complete[ci] = t

        # -------------------------------------------------
        # 7) 若当前步恰好是某个子类的截止步，则快照其累计完工数
        # -------------------------------------------------
        mask = (t_deadline == t) & (N_dead < 0)
        if mask.any():
            N_dead[mask] = st.N[mask]

        # -------------------------------------------------
        # 8) 若所有子类均完成，可提前结束仿真
        # -------------------------------------------------
        if (st.N >= n_need).all():
            for ci in range(C):
                if t_complete[ci] < 0:
                    t_complete[ci] = t
                if N_dead[ci] < 0 and t_deadline[ci] >= t:
                    N_dead[ci] = st.N[ci]
            break

    # 对于尚未在截止时刻快照到的子类，用最终累计完工数补上
    for ci in range(C):
        if N_dead[ci] < 0:
            N_dead[ci] = st.N[ci]

    # 短缺量 S_tau
    shortage_vec = np.maximum(0, n_need - N_dead)
    shortfall = int(shortage_vec.sum())
    success = bool(shortfall == 0)

    # 最大延期 L_hat
    L_hat = -1e18
    for ci, sc in enumerate(params.subclasses):
        t_fin = t_complete[ci] if t_complete[ci] >= 0 else (T_steps - 1)
        L_hat = max(L_hat, t_fin * delta - sc.due_min)

    out = {
        "success": success,
        "shortfall": shortfall,
        "shortage_by_class": shortage_vec.tolist(),
        "L_hat_min": float(L_hat),
        "logw": float(logw),
        "util_stage": (util_stage_sum / max(1, T_steps)).tolist(),
        "util_agv": float(util_agv_sum / max(1, T_steps)),
        "block_sum": block_sum.tolist(),
        "avg_W": (wip_sum / max(1, T_steps)).tolist(),
    }
    if feat_acc is not None:
        out["path_features"] = {k: float(v) for k, v in feat_acc.items()}
        out["path_feature_order"] = list(feat_acc.keys())
    return out
