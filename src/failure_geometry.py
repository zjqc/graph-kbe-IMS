"""Failure-geometry proxy layer.

Phase D.1 focuses on *closing the logic* of the proxy objects:
- stage / transport margin proxies share the same underlying definitions;
- failure_set_proxy and failure_set_flag are derived from the same min-margin criterion;
- path-level first-hit / pre-hit / post-hit summaries are computed consistently;
- event-group enrichment can use critical / due-critical / propagation / pre-hit / post-hit masks.

This is still a proxy layer (not an exact hard-failure hitting solver), but it is designed so that
all exported objects are internally consistent and can be used by later response-operator / design stages.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any
import math
import numpy as np

from .path_tape import path_tape_count, iter_path_tape_records


DEFAULT_CFG = {
    'enable': True,
    'augment_regime_features': True,
    'enrich_event_groups': True,
    'critical_prefixes': ['critical', 'due_critical', 'propagation'],
    'include_hit_phase_groups': True,
    'include_special_groups': True,
    'summary_quantile': 0.90,
    'critical_quantile': 0.70,
    'due_critical_quantile': 0.85,
    'propagation_quantile': 0.75,
    'failure_margin_epsilon': 0.05,
    'failure_margin_quantile': 0.75,
    'failure_margin_clip': 0.18,
    'failure_soft_scale': 0.08,
    'pressure_gate_quantile': 0.82,
    'pressure_gate_scale': 0.10,
    'due_gate_floor': 0.25,
    'due_gate_scale': 0.08,
    'failure_proxy_gate_mix': 0.65,
    'hit_persistence_slices': 2,
    'hit_entry_proxy_threshold': 0.72,
    'hit_exit_proxy_threshold': 0.45,
    'fallback_screen_weight': 1.10,
}


def _cfg(user_cfg: dict[str, Any] | None) -> dict[str, Any]:
    out = deepcopy(DEFAULT_CFG)
    if not user_cfg:
        return out
    for k, v in user_cfg.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def _feature_index(feature_names: list[str]) -> dict[str, int]:
    return {str(name): i for i, name in enumerate(feature_names)}


def _compact_float_array(x: np.ndarray | Any) -> np.ndarray:
    arr = np.asarray(x)
    if arr.dtype == np.float32:
        return arr
    return np.asarray(arr, dtype=np.float32)


def _clip01(v):
    return np.clip(v, 0.0, 1.0)


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def build_failure_feature_order(structural_summary: dict[str, Any]) -> list[str]:
    """GNN-safe FG feature block: continuous, physics-derived quantities only.

    Hard flags, primary labels and hit-phase markers are diagnostic-only and are
    intentionally excluded from this feature block to avoid label leakage and
    self-confirming bottleneck inputs in the GNN potential.
    """
    stage_names = [str(x['stage']) for x in structural_summary.get('stage_ranking', []) if 'stage' in x]
    seg_names = [str(x['segment']) for x in structural_summary.get('transport_ranking', []) if 'segment' in x]
    names: list[str] = []
    for s in stage_names:
        names.extend([
            f'fg_stage_pressure@{s}',
            f'fg_stage_margin_proxy@{s}',
            f'fg_stage_soft_overload@{s}',
            f'fg_stage_queue_pressure@{s}',
            f'fg_stage_block_pressure@{s}',
        ])
    for seg in seg_names:
        names.extend([
            f'fg_transport_pressure@{seg}',
            f'fg_transport_margin_proxy@{seg}',
            f'fg_transport_soft_overload@{seg}',
            f'fg_transport_coupling@{seg}',
        ])
    names.extend([
        'fg_global_margin_proxy',
        'fg_negative_margin_pressure',
        'fg_due_soft_pressure',
        'fg_system_overload_soft',
        'fg_transport_system_pressure',
    ])
    return names


def build_failure_diagnostic_feature_order(structural_summary: dict[str, Any]) -> list[str]:
    """Diagnostic-only fields; do not feed these to GNN by default."""
    return [
        'fg_primary_stage_pressure',
        'fg_primary_transport_pressure',
        'fg_propagation_pressure',
        'fg_due_critical_pressure',
        'fg_critical_chain_pressure',
        'fg_recoverability',
        'fg_primary_stage_margin_proxy',
        'fg_primary_transport_margin_proxy',
        'fg_stage_transport_coupling',
        'fg_failure_set_proxy',
        'fg_failure_set_flag',
    ]


def _has_failure_feature_block(feature_names: list[str], structural_summary: dict[str, Any]) -> bool:
    need = build_failure_feature_order(structural_summary)
    if not need:
        return False
    s = {str(x) for x in feature_names}
    return all(name in s for name in need)


def _stage_rank_weights(structural_summary: dict[str, Any]) -> dict[str, float]:
    """Stage order with neutral weights.

    Structural bottleneck rankings are diagnostic; they are not injected into
    physical FG inputs.  This prevents self-confirming GNN/Doob features.
    """
    ranking = [str(x['stage']) for x in structural_summary.get('stage_ranking', []) if 'stage' in x]
    return {s: 1.0 for s in ranking}


def _segment_rank_weights(structural_summary: dict[str, Any]) -> dict[str, float]:
    """Transport segment order with neutral weights."""
    ranking = [str(x['segment']) for x in structural_summary.get('transport_ranking', []) if 'segment' in x]
    return {seg: 1.0 for seg in ranking}


def _prepare_input_matrix(X: np.ndarray, feature_names: list[str]) -> tuple[np.ndarray, dict[str, int]]:
    X = _compact_float_array(X)
    if X.ndim != 2:
        X = X.reshape(-1, len(feature_names))
    return X, _feature_index(list(feature_names))


def _extract_feature_arrays(X: np.ndarray, idx: dict[str, int], names: list[str]) -> dict[str, np.ndarray]:
    n = X.shape[0]
    out: dict[str, np.ndarray] = {}
    for name in names:
        j = idx.get(name)
        if j is None:
            out[name] = np.zeros(n, dtype=np.float32)
        else:
            out[name] = X[:, j].astype(np.float32, copy=False)
    return out


def _compute_failure_columns(
    X: np.ndarray,
    feature_names: list[str],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    cfg_fg = _cfg(cfg_fg)
    X, idx = _prepare_input_matrix(X, feature_names)
    n = X.shape[0]
    stage_weights = _stage_rank_weights(structural_summary)
    seg_weights = _segment_rank_weights(structural_summary)

    base = _extract_feature_arrays(
        X,
        idx,
        ['due_pressure', 'due_remaining_demand_frac', 'due_overdue_demand_frac',
         'due_critical_demand_frac', 'due_upcoming_demand_frac', 'due_slack_min_norm',
         'due_slack_mean_norm', 'due_lateness_pressure', 'due_remaining_work_pressure',
         'agv_busy_frac', 'global_wip'] +
        [f'qin_frac@{s}' for s in stage_weights] +
        [f'qin_overflow@{s}' for s in stage_weights] +
        [f'qout_frac@{s}' for s in stage_weights] +
        [f'qout_overflow@{s}' for s in stage_weights] +
        [f'busy_frac@{s}' for s in stage_weights] +
        [f'block_flag@{s}' for s in stage_weights] +
        [f'starve_flag@{s}' for s in stage_weights] +
        [f'rem_proc_work_min@{s}' for s in stage_weights] +
        [f'dyn_stage_load@{s}' for s in stage_weights] +
        [f'segment_busy@{seg}' for seg in seg_weights] +
        [f'rem_transport_work_min@{seg}' for seg in seg_weights] +
        [f'dyn_transport_load@{seg}' for seg in seg_weights],
    )

    due = _clip01(np.maximum.reduce([
        base['due_pressure'], base['due_overdue_demand_frac'], base['due_critical_demand_frac'],
        base['due_lateness_pressure'], base['due_remaining_work_pressure']
    ]))
    due_work = _clip01(base['due_remaining_work_pressure'])
    agv_busy = _clip01(base['agv_busy_frac'])
    global_wip = _clip01(base['global_wip'] / 20.0)
    horizon_slack = _clip01(1.0 - due)

    fg_cols: dict[str, np.ndarray] = {}
    stage_pressures: dict[str, np.ndarray] = {}
    stage_margins: dict[str, np.ndarray] = {}
    for s, w in stage_weights.items():
        dyn = _clip01(base[f'dyn_stage_load@{s}'])
        qin = _clip01(base[f'qin_frac@{s}'] + 0.35 * base[f'qin_overflow@{s}'])
        qout = _clip01(base[f'qout_frac@{s}'] + 0.35 * base[f'qout_overflow@{s}'])
        busy = _clip01(base[f'busy_frac@{s}'])
        block = _clip01(base[f'block_flag@{s}'])
        starve = _clip01(base[f'starve_flag@{s}'])
        rem_proc = _clip01(base[f'rem_proc_work_min@{s}'] / 30.0)
        pressure = _clip01(0.28*dyn + 0.14*qin + 0.10*qout + 0.12*block + 0.05*starve + 0.10*due + 0.08*due_work + 0.08*busy + 0.05*rem_proc)
        cap = _clip01((0.60 + 0.40*horizon_slack) * (1.0 - 0.52*busy) * (1.0 - 0.35*block))
        dem = _clip01(0.48*dyn + 0.16*qin + 0.10*qout + 0.10*due + 0.08*due_work + 0.08*rem_proc)
        margin = np.clip(cap - dem, -1.0, 1.0).astype(np.float32, copy=False)
        soft_over = _sigmoid(-margin / max(float(cfg_fg.get('soft_margin_scale', 0.08)), 1e-6)).astype(np.float32, copy=False)
        queue_pressure = _clip01(np.maximum(qin, qout)).astype(np.float32, copy=False)
        block_pressure = _clip01(block + 0.35 * np.maximum(0.0, busy - 0.85)).astype(np.float32, copy=False)
        fg_cols[f'fg_stage_pressure@{s}'] = pressure.astype(np.float32, copy=False)
        fg_cols[f'fg_stage_margin_proxy@{s}'] = margin
        fg_cols[f'fg_stage_soft_overload@{s}'] = soft_over
        fg_cols[f'fg_stage_queue_pressure@{s}'] = queue_pressure
        fg_cols[f'fg_stage_block_pressure@{s}'] = block_pressure
        stage_pressures[s] = pressure.astype(np.float32, copy=False)
        stage_margins[s] = margin

    seg_pressures: dict[str, np.ndarray] = {}
    seg_margins: dict[str, np.ndarray] = {}
    for seg, w in seg_weights.items():
        src, dst = seg.split('->')
        dyn = _clip01(base[f'dyn_transport_load@{seg}'])
        busy = _clip01(base[f'segment_busy@{seg}'])
        rem_tr = _clip01(base[f'rem_transport_work_min@{seg}'] / 20.0)
        qout_src = _clip01(base[f'qout_frac@{src}'] + 0.35 * base[f'qout_overflow@{src}'])
        qin_dst = _clip01(base[f'qin_frac@{dst}'] + 0.35 * base[f'qin_overflow@{dst}'])
        pressure = _clip01(0.30*dyn + 0.15*busy + 0.16*agv_busy + 0.11*qout_src + 0.10*qin_dst + 0.08*due + 0.06*due_work + 0.04*rem_tr)
        cap = _clip01((0.62 + 0.38*horizon_slack) * (1.0 - 0.50*agv_busy) * (1.0 - 0.40*busy))
        dem = _clip01(0.44*dyn + 0.16*busy + 0.10*qout_src + 0.10*qin_dst + 0.10*due + 0.06*due_work + 0.04*rem_tr)
        margin = np.clip(cap - dem, -1.0, 1.0).astype(np.float32, copy=False)
        soft_over = _sigmoid(-margin / max(float(cfg_fg.get('soft_margin_scale', 0.08)), 1e-6)).astype(np.float32, copy=False)
        coupling = _clip01(np.sqrt(np.maximum(qout_src, 0.0) * np.maximum(qin_dst, 0.0)) + 0.35 * busy).astype(np.float32, copy=False)
        fg_cols[f'fg_transport_pressure@{seg}'] = pressure.astype(np.float32, copy=False)
        fg_cols[f'fg_transport_margin_proxy@{seg}'] = margin
        fg_cols[f'fg_transport_soft_overload@{seg}'] = soft_over
        fg_cols[f'fg_transport_coupling@{seg}'] = coupling
        seg_pressures[seg] = pressure.astype(np.float32, copy=False)
        seg_margins[seg] = margin

    primary_stage = max(stage_pressures, key=lambda k: float(np.mean(stage_pressures[k]))) if stage_pressures else str(structural_summary.get('primary_bottleneck_name') or '')
    primary_transport = max(seg_pressures, key=lambda k: float(np.mean(seg_pressures[k]))) if seg_pressures else str(structural_summary.get('primary_transport_segment') or '')

    p_stage = stage_pressures.get(primary_stage, np.max(np.stack(list(stage_pressures.values())), axis=0) if stage_pressures else np.zeros(n, dtype=np.float32))
    p_tr = seg_pressures.get(primary_transport, np.max(np.stack(list(seg_pressures.values())), axis=0) if seg_pressures else np.zeros(n, dtype=np.float32))
    m_stage = stage_margins.get(primary_stage, np.min(np.stack(list(stage_margins.values())), axis=0) if stage_margins else np.zeros(n, dtype=np.float32))
    m_tr = seg_margins.get(primary_transport, np.min(np.stack(list(seg_margins.values())), axis=0) if seg_margins else np.zeros(n, dtype=np.float32))

    max_block = np.max(np.stack([_clip01(base.get(f'block_flag@{s}', np.zeros(n, dtype=np.float32))) for s in stage_weights.keys()]), axis=0) if stage_weights else np.zeros(n, dtype=np.float32)
    max_qout = np.max(np.stack([_clip01(base.get(f'qout_frac@{s}', np.zeros(n, dtype=np.float32))) for s in stage_weights.keys()]), axis=0) if stage_weights else np.zeros(n, dtype=np.float32)
    propagation = _clip01(0.36*max_block + 0.26*max_qout + 0.22*agv_busy + 0.16*np.maximum(0.0, due - 0.25))

    min_stage_margin = np.min(np.stack(list(stage_margins.values())), axis=0) if stage_margins else np.zeros(n, dtype=np.float32)
    min_transport_margin = np.min(np.stack(list(seg_margins.values())), axis=0) if seg_margins else np.zeros(n, dtype=np.float32)
    delta_min = np.minimum(min_stage_margin, min_transport_margin).astype(np.float32, copy=False)
    neg_mag = np.maximum(0.0, -delta_min).astype(np.float32, copy=False)
    eps = float(cfg_fg.get('failure_margin_epsilon', 0.05))
    q_margin = float(cfg_fg.get('failure_margin_quantile', 0.75))
    eps_clip = float(cfg_fg.get('failure_margin_clip', 0.18))
    adaptive_eps = float(min(eps_clip, max(eps, np.quantile(neg_mag, q_margin)))) if n > 0 else eps
    scale = float(cfg_fg.get('failure_soft_scale', 0.08))
    stage_transport_coupling = _clip01(np.sqrt(np.maximum(p_stage, 0.0) * np.maximum(p_tr, 0.0))).astype(np.float32, copy=False)
    negative_margin_pressure = neg_mag
    due_gate_floor = float(cfg_fg.get('due_gate_floor', 0.25))
    due_gate_scale = float(cfg_fg.get('due_gate_scale', 0.08))
    due_gate_q = float(cfg_fg.get('due_critical_quantile', 0.85))
    due_gate_thr = float(np.quantile(due, due_gate_q)) if n > 0 else due_gate_floor
    due_gate_thr = max(min(due_gate_floor, 0.35), due_gate_thr, 0.05)
    due_activation = _sigmoid((due - due_gate_thr) / max(due_gate_scale, 1e-6)).astype(np.float32, copy=False)
    # 在 due_pressure 偏稀疏时，引入由 critical_chain / propagation 诱导的弱 deadline activation，
    # 避免 due_critical 通道长期失活。
    due_presence = _clip01(np.maximum(due_activation, np.maximum(0.0, 0.55 * (np.maximum(negative_margin_pressure, 0.75 * p_stage) + 0.45 * propagation - 0.35))))
    due_critical = _clip01(due_presence * np.maximum.reduce([negative_margin_pressure, 0.90*p_stage, 0.80*p_tr, 0.85*propagation, 0.65*stage_transport_coupling])).astype(np.float32, copy=False)
    critical_chain = _clip01(np.maximum.reduce([negative_margin_pressure, p_stage, 0.85*p_tr, 0.90*propagation, 0.80*stage_transport_coupling, 0.70*due_critical])).astype(np.float32, copy=False)
    pressure_bundle = np.maximum.reduce([critical_chain, due_critical, 0.85*propagation + 0.15*stage_transport_coupling]).astype(np.float32, copy=False)
    pressure_gate_q = float(cfg_fg.get('pressure_gate_quantile', 0.82))
    pressure_gate_thr = float(np.quantile(pressure_bundle, pressure_gate_q)) if n > 0 else 1.0
    pressure_gate_scale = float(cfg_fg.get('pressure_gate_scale', 0.10))
    margin_stress = _sigmoid((-(delta_min + adaptive_eps)) / max(scale, 1e-6)).astype(np.float32, copy=False)
    pressure_stress = _sigmoid((pressure_bundle - pressure_gate_thr) / max(pressure_gate_scale, 1e-6)).astype(np.float32, copy=False)
    # soft/hard due 门控与 activation 使用同一阈值，避免 due 通道前后口径不一致。
    due_stress = _sigmoid((due - due_gate_thr) / max(due_gate_scale, 1e-6)).astype(np.float32, copy=False)
    gate_mix = float(cfg_fg.get('failure_proxy_gate_mix', 0.65))
    failure_set_proxy = (margin_stress * (gate_mix * pressure_stress + (1.0 - gate_mix) * due_stress)).astype(np.float32, copy=False)
    hard_pressure = (pressure_bundle >= pressure_gate_thr)
    hard_due = (due >= due_gate_thr)
    hard_margin = (delta_min < -adaptive_eps)
    failure_set_flag = (hard_margin & hard_pressure & (hard_due | (critical_chain >= np.quantile(critical_chain, float(cfg_fg.get('critical_quantile', 0.70))) if n > 0 else False) | (propagation >= np.quantile(propagation, float(cfg_fg.get('propagation_quantile', 0.75))) if n > 0 else False))).astype(np.float32)
    recoverability = _clip01(1.0 - np.maximum(failure_set_proxy, 0.90*critical_chain)).astype(np.float32, copy=False)
    global_margin = delta_min.astype(np.float32, copy=False)
    due_soft_pressure = due_activation.astype(np.float32, copy=False)
    system_overload_soft = _clip01(np.maximum.reduce([negative_margin_pressure, margin_stress, 0.50 * critical_chain])).astype(np.float32, copy=False)
    transport_system_pressure = _clip01(np.max(np.stack(list(seg_pressures.values())), axis=0) if seg_pressures else np.zeros(n, dtype=np.float32)).astype(np.float32, copy=False)

    fg_cols.update({
        'fg_primary_stage_pressure': p_stage.astype(np.float32, copy=False),
        'fg_primary_transport_pressure': p_tr.astype(np.float32, copy=False),
        'fg_propagation_pressure': propagation.astype(np.float32, copy=False),
        'fg_due_critical_pressure': due_critical,
        'fg_critical_chain_pressure': critical_chain,
        'fg_recoverability': recoverability,
        'fg_primary_stage_margin_proxy': m_stage.astype(np.float32, copy=False),
        'fg_primary_transport_margin_proxy': m_tr.astype(np.float32, copy=False),
        'fg_stage_transport_coupling': stage_transport_coupling,
        'fg_global_margin_proxy': global_margin,
        'fg_negative_margin_pressure': negative_margin_pressure,
        'fg_due_soft_pressure': due_soft_pressure,
        'fg_system_overload_soft': system_overload_soft,
        'fg_transport_system_pressure': transport_system_pressure,
        'fg_failure_set_proxy': failure_set_proxy,
        'fg_failure_set_flag': failure_set_flag,
    })

    meta = {
        'primary_stage': primary_stage,
        'primary_transport_segment': primary_transport,
        'delta_min': delta_min,
        'adaptive_margin_epsilon': np.full(n, adaptive_eps, dtype=np.float32),
        'pressure_gate_threshold': np.full(n, pressure_gate_thr, dtype=np.float32),
        'failure_set_flag': failure_set_flag,
        'failure_set_proxy': failure_set_proxy,
        'critical_chain_pressure': critical_chain,
        'due_critical_pressure': due_critical,
        'propagation_pressure': propagation,
        'pressure_bundle': pressure_bundle,
        'negative_margin_pressure': negative_margin_pressure,
    }
    return fg_cols, meta


def derive_failure_geometry_vector(
    x: np.ndarray,
    feature_names: list[str],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, float]:
    X = np.asarray(x, dtype=np.float32).reshape(1, -1)
    fg_cols, _meta = _compute_failure_columns(X, feature_names, structural_summary, cfg_fg)
    return {k: float(v[0]) for k, v in fg_cols.items()}


def augment_feature_matrix_with_failure_geometry(
    X: np.ndarray,
    feature_names: list[str],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    cfg_fg = _cfg(cfg_fg)
    feature_names = list(feature_names)
    X = _compact_float_array(X)
    if not bool(cfg_fg.get('enable', True)) or not bool(cfg_fg.get('augment_regime_features', True)):
        return X, feature_names
    if X.size == 0:
        return X, feature_names
    if _has_failure_feature_block(feature_names, structural_summary):
        return X, feature_names
    fg_cols, _meta = _compute_failure_columns(X, feature_names, structural_summary, cfg_fg)
    fg_names = build_failure_feature_order(structural_summary)
    missing = [name for name in fg_names if name not in fg_cols]
    if missing:
        preview = ', '.join(missing[:5])
        suffix = ' ...' if len(missing) > 5 else ''
        raise KeyError(f'missing failure geometry columns: {preview}{suffix}')
    fg_mat = np.column_stack([fg_cols[name] for name in fg_names]).astype(np.float32, copy=False)
    return np.concatenate([X.astype(np.float32, copy=False), fg_mat], axis=1), feature_names + fg_names


def _compute_hit_phase_arrays(
    feature_matrix: np.ndarray,
    feature_names: list[str],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Diagnostic hit masks from recomputed FG quantities.

    These masks are not model inputs.  They remain available for reports and
    legacy event-group enrichment.
    """
    cfg_fg = _cfg(cfg_fg)
    X = np.asarray(feature_matrix, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    n = X.shape[0]
    fg_cols, _meta = _compute_failure_columns(X, list(feature_names), structural_summary, cfg_fg)

    def col(name: str) -> np.ndarray:
        return np.asarray(fg_cols.get(name, np.zeros(n, dtype=np.float32)), dtype=np.float32)

    critical = col('fg_critical_chain_pressure')
    due_c = col('fg_due_critical_pressure')
    prop = col('fg_propagation_pressure')
    fail_proxy = col('fg_failure_set_proxy')
    hard_fail = col('fg_failure_set_flag') >= 0.5
    neg_margin = col('fg_negative_margin_pressure')

    crit_thr = float(np.quantile(critical, float(cfg_fg.get('critical_quantile', 0.70)))) if n > 0 else 1.0
    due_thr = float(np.quantile(np.maximum(due_c, fail_proxy), float(cfg_fg.get('due_critical_quantile', 0.85)))) if n > 0 else 1.0
    prop_thr = float(np.quantile(np.maximum(prop, neg_margin), float(cfg_fg.get('propagation_quantile', 0.75)))) if n > 0 else 1.0

    critical_mask = critical >= crit_thr
    due_mask = np.maximum(due_c, fail_proxy) >= due_thr
    propagation_mask = np.maximum(prop, neg_margin) >= prop_thr

    persist = max(1, int(cfg_fg.get('hit_persistence_slices', 2)))
    entry_thr = float(cfg_fg.get('hit_entry_proxy_threshold', 0.72))
    exit_thr = float(cfg_fg.get('hit_exit_proxy_threshold', 0.45))
    fail_flag = np.zeros(n, dtype=bool)
    in_failure = False
    streak = 0
    exit_streak = 0
    first_idx = -1
    for i in range(n):
        enter_signal = bool(hard_fail[i] or fail_proxy[i] >= entry_thr)
        exit_signal = bool((not hard_fail[i]) and fail_proxy[i] <= exit_thr)
        if not in_failure:
            streak = streak + 1 if enter_signal else 0
            if streak >= persist:
                in_failure = True
                start = i - persist + 1
                fail_flag[start:i + 1] = True
                if first_idx < 0:
                    first_idx = start
                exit_streak = 0
        else:
            fail_flag[i] = True
            exit_streak = exit_streak + 1 if exit_signal else 0
            if exit_streak >= persist:
                in_failure = False
                streak = 0
                exit_streak = 0

    if first_idx >= 0:
        pre_mask = np.arange(n) < first_idx
        post_mask = np.arange(n) >= first_idx
        entry_mask = np.zeros(n, dtype=bool)
        entry_mask[first_idx] = True
    else:
        pre_mask = np.ones(n, dtype=bool)
        post_mask = np.zeros(n, dtype=bool)
        entry_mask = np.zeros(n, dtype=bool)

    prev_safe = np.concatenate([np.array([True]), ~fail_flag[:-1]]) if n > 0 else np.zeros(0, dtype=bool)
    margin_cross_negative = prev_safe & fail_flag

    diag_names = build_failure_feature_order(structural_summary) + build_failure_diagnostic_feature_order(structural_summary)
    diag_cols = [np.asarray(fg_cols.get(name, np.zeros(n, dtype=np.float32)), dtype=np.float32) for name in diag_names]
    diag_matrix = np.column_stack(diag_cols).astype(np.float32, copy=False) if diag_cols else np.zeros((n, 0), dtype=np.float32)

    return {
        'critical_mask': critical_mask,
        'due_critical_mask': due_mask,
        'propagation_mask': propagation_mask,
        'failure_set_mask': fail_flag,
        'pre_hit_mask': pre_mask,
        'post_hit_mask': post_mask,
        'entry_mask': entry_mask,
        'margin_cross_negative_mask': margin_cross_negative,
        'first_hit_index': np.int64(first_idx),
        'feature_names': diag_names,
        'feature_matrix': diag_matrix,
    }


def augment_path_tapes_with_failure_geometry(
    path_tapes: list[dict[str, Any]],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cfg_fg = _cfg(cfg_fg)
    if not bool(cfg_fg.get('enable', True)) or not bool(cfg_fg.get('augment_regime_features', True)):
        return path_tapes
    for tape in path_tapes:
        feat_names = list(tape.get('feature_names', []))
        if _has_failure_feature_block(feat_names, structural_summary):
            continue
        feats = _compact_float_array(tape.get('slice_features', np.zeros((0, len(feat_names)), dtype=np.float32)))
        if feats.size == 0:
            continue
        feats_aug, feat_names_aug = augment_feature_matrix_with_failure_geometry(feats, feat_names, structural_summary, cfg_fg)
        tape['feature_names'] = feat_names_aug
        tape['slice_features'] = feats_aug.astype(np.float16, copy=False)
        tape['slice_count'] = int(feats_aug.shape[0])
    return path_tapes


def _summarize_hit_phases(
    path_tapes: list[dict[str, Any]] | dict[str, Any] | None,
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if path_tapes is None or path_tape_count(path_tapes) <= 0:
        return {'path_tape_count': 0}
    cfg_fg = _cfg(cfg_fg)
    hit_times = []
    pre_slices = 0
    post_slices = 0
    total_slices = 0
    hit_paths = 0
    for _pid, tape in iter_path_tape_records(path_tapes):
        feat_names = list(tape.get('feature_names', []))
        feats = np.asarray(tape.get('slice_features', np.zeros((0, len(feat_names)), dtype=np.float32)), dtype=np.float32).reshape(-1, len(feat_names))
        dt = np.asarray(tape.get('slice_dt', np.zeros(feats.shape[0], dtype=np.float32)), dtype=np.float32).reshape(-1)
        if feats.shape[0] == 0:
            continue
        phase = _compute_hit_phase_arrays(feats, feat_names, structural_summary, cfg_fg)
        first = int(phase['first_hit_index'])
        total_slices += int(feats.shape[0])
        pre_slices += int(np.sum(phase['pre_hit_mask']))
        post_slices += int(np.sum(phase['post_hit_mask']))
        if first >= 0:
            hit_paths += 1
            hit_times.append(float(np.sum(dt[: first + 1], dtype=np.float64)) if dt.size else float(first + 1))
    out = {
        'path_tape_count': int(path_tape_count(path_tapes)),
        'hit_path_share': float(hit_paths / max(1, path_tape_count(path_tapes))),
        'pre_hit_slice_share': float(pre_slices / max(1, total_slices)),
        'post_hit_slice_share': float(post_slices / max(1, total_slices)),
    }
    if hit_times:
        out.update({
            'first_hit_time_mean': float(np.mean(hit_times)),
            'first_hit_time_p50': float(np.quantile(hit_times, 0.5)),
            'first_hit_time_p90': float(np.quantile(hit_times, 0.9)),
        })
    else:
        out.update({
            'first_hit_time_mean': None,
            'first_hit_time_p50': None,
            'first_hit_time_p90': None,
        })
    return out


def summarize_failure_geometry(
    state_features: np.ndarray | None,
    state_feature_order: list[str],
    path_tapes: list[dict[str, Any]] | dict[str, Any] | None,
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg_fg = _cfg(cfg_fg)
    q = float(cfg_fg.get('summary_quantile', 0.90))
    out: dict[str, Any] = {
        'enabled': bool(cfg_fg.get('enable', True)),
        'status': 'phase_f1_physical_continuous_fg_with_diagnostic_hits',
        'feature_names_added': build_failure_feature_order(structural_summary),
    }
    if state_features is None or np.asarray(state_features).size == 0:
        out['message'] = '无 state_features，未计算 failure geometry summary。'
        return out
    X = np.asarray(state_features, dtype=np.float32)
    # Recompute full FG dictionary for reporting.  Stored features may contain
    # only the GNN-safe block; diagnostic fields are computed here and excluded
    # from model input.
    fg_cols, meta = _compute_failure_columns(X, list(state_feature_order), structural_summary, cfg_fg)

    def _col(name: str) -> np.ndarray:
        if name in fg_cols:
            return np.asarray(fg_cols[name], dtype=np.float32)
        return np.zeros(X.shape[0], dtype=np.float32)

    stage_pressure_mean = {}
    stage_margin_mean = {}
    stage_overload_mean = {}
    for row in structural_summary.get('stage_ranking', []):
        s = str(row['stage'])
        stage_pressure_mean[s] = float(np.mean(_col(f'fg_stage_pressure@{s}')))
        stage_margin_mean[s] = float(np.mean(_col(f'fg_stage_margin_proxy@{s}')))
        stage_overload_mean[s] = float(np.mean(_col(f'fg_stage_soft_overload@{s}')))
    transport_pressure_mean = {}
    transport_margin_mean = {}
    transport_overload_mean = {}
    for row in structural_summary.get('transport_ranking', []):
        seg = str(row['segment'])
        transport_pressure_mean[seg] = float(np.mean(_col(f'fg_transport_pressure@{seg}')))
        transport_margin_mean[seg] = float(np.mean(_col(f'fg_transport_margin_proxy@{seg}')))
        transport_overload_mean[seg] = float(np.mean(_col(f'fg_transport_soft_overload@{seg}')))

    critical = _col('fg_critical_chain_pressure')
    due_critical = _col('fg_due_critical_pressure')
    propagation = _col('fg_propagation_pressure')
    recoverability = _col('fg_recoverability')
    fail_proxy = _col('fg_failure_set_proxy')
    fail_flag = _col('fg_failure_set_flag') >= 0.5
    neg_margin = _col('fg_negative_margin_pressure')
    crit_thr = float(np.quantile(critical, float(cfg_fg.get('critical_quantile', 0.70))))
    due_thr = float(np.quantile(np.maximum(due_critical, fail_proxy), float(cfg_fg.get('due_critical_quantile', 0.85))))
    prop_thr = float(np.quantile(np.maximum(propagation, neg_margin), float(cfg_fg.get('propagation_quantile', 0.75))))

    fg_primary_stage = str(meta.get('primary_stage') or structural_summary.get('primary_bottleneck_name') or '')
    fg_primary_transport = str(meta.get('primary_transport_segment') or structural_summary.get('primary_transport_segment') or '')
    structural_primary_stage = str(structural_summary.get('primary_bottleneck_name') or '')
    structural_primary_transport = str(structural_summary.get('primary_transport_segment') or '')

    out.update({
        'critical_chain_mean': float(np.mean(critical)),
        'critical_chain_p90': float(np.quantile(critical, q)),
        'due_critical_mean': float(np.mean(due_critical)),
        'propagation_mean': float(np.mean(propagation)),
        'recoverability_mean': float(np.mean(recoverability)),
        'critical_threshold': crit_thr,
        'due_critical_threshold': due_thr,
        'propagation_threshold': prop_thr,
        'adaptive_margin_epsilon': float(np.quantile(np.maximum(0.0, -_col('fg_global_margin_proxy')), float(cfg_fg.get('failure_margin_quantile', 0.75)))) if X.shape[0] > 0 else float(cfg_fg.get('failure_margin_epsilon', 0.05)),
        'pressure_gate_threshold': float(np.quantile(np.maximum.reduce([critical, due_critical, 0.85*propagation + 0.15*_col('fg_stage_transport_coupling')]), float(cfg_fg.get('pressure_gate_quantile', 0.82)))) if X.shape[0] > 0 else 1.0,
        'critical_slice_share': float(np.mean(critical >= crit_thr)),
        'due_critical_slice_share': float(np.mean(np.maximum(due_critical, fail_proxy) >= due_thr)),
        'propagation_slice_share': float(np.mean(np.maximum(propagation, neg_margin) >= prop_thr)),
        'stage_pressure_mean': stage_pressure_mean,
        'transport_pressure_mean': transport_pressure_mean,
        'stage_margin_mean': stage_margin_mean,
        'transport_margin_mean': transport_margin_mean,
        'transport_soft_overload_mean': transport_overload_mean,
        # ``primary_stage`` / ``primary_transport_segment`` are the dynamic FG
        # primaries used by fg_primary_* diagnostic columns.  Keep structural
        # bottlenecks under explicit names so the report does not mix the two
        # meanings.
        'primary_stage': fg_primary_stage,
        'primary_transport_segment': fg_primary_transport,
        'fg_primary_stage': fg_primary_stage,
        'fg_primary_transport_segment': fg_primary_transport,
        'structural_primary_stage': structural_primary_stage,
        'structural_primary_transport_segment': structural_primary_transport,
        'primary_stage_source': 'failure_geometry_pressure_mean',
        'primary_stage_pressure_mean': float(np.mean(_col('fg_primary_stage_pressure'))),
        'primary_transport_pressure_mean': float(np.mean(_col('fg_primary_transport_pressure'))),
        'structural_primary_stage_pressure_mean': float(stage_pressure_mean.get(structural_primary_stage, 0.0)),
        'structural_primary_transport_pressure_mean': float(transport_pressure_mean.get(structural_primary_transport, 0.0)),
        'primary_stage_margin_mean': float(stage_margin_mean.get(fg_primary_stage, 0.0)),
        'primary_transport_margin_mean': float(transport_margin_mean.get(fg_primary_transport, 0.0)),
        'structural_primary_stage_margin_mean': float(stage_margin_mean.get(structural_primary_stage, 0.0)),
        'structural_primary_transport_margin_mean': float(transport_margin_mean.get(structural_primary_transport, 0.0)),
        'global_margin_mean': float(np.mean(_col('fg_global_margin_proxy'))),
        'failure_set_proxy_mean': float(np.mean(fail_proxy)),
        'failure_set_proxy_share': float(np.mean(fail_proxy >= 0.5)),
        'failure_set_flag_share': float(np.mean(fail_flag)),
        'negative_margin_pressure_mean': float(np.mean(neg_margin)),
    })
    out.update(_summarize_hit_phases(path_tapes, structural_summary, cfg_fg))
    out['alignment'] = {
        'chapter_role': 'physical continuous FG inputs for GNN plus diagnostic-only hit/failure-set summaries',
        'status': 'implemented_as_phase_f1_physical_fg',
    }
    return out


def augment_unified_path_bank_with_failure_geometry(
    primary_bank: dict[str, Any],
    structural_summary: dict[str, Any],
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg_fg = _cfg(cfg_fg)
    if not bool(cfg_fg.get('enable', True)):
        bank = dict(primary_bank)
        bank['failure_geometry_summary'] = {'enabled': False, 'status': 'disabled'}
        return bank
    bank = dict(primary_bank)
    X = bank.get('state_features')
    feat_names = list(bank.get('state_feature_order') or [])
    if X is not None and feat_names:
        X_aug, feat_names_aug = augment_feature_matrix_with_failure_geometry(X, feat_names, structural_summary, cfg_fg)
        bank['state_features'] = X_aug.astype(np.float16, copy=False)
        bank['state_feature_order'] = feat_names_aug
    bank['failure_geometry_summary'] = summarize_failure_geometry(
        bank.get('state_features'),
        list(bank.get('state_feature_order') or []),
        bank.get('path_tapes'),
        structural_summary,
        cfg_fg,
    )
    return bank


def build_failure_enriched_group_names(raw_group_names: list[str], cfg_fg: dict[str, Any] | None = None) -> list[str]:
    cfg_fg = _cfg(cfg_fg)
    names = list(raw_group_names)
    if not bool(cfg_fg.get('enrich_event_groups', True)):
        return names
    for prefix in list(cfg_fg.get('critical_prefixes', ['critical', 'due_critical', 'propagation'])):
        names.extend([f'{prefix}::{g}' for g in raw_group_names])
    if bool(cfg_fg.get('include_hit_phase_groups', True)):
        names.extend([f'pre_hit::{g}' for g in raw_group_names])
        names.extend([f'post_hit::{g}' for g in raw_group_names])
    if bool(cfg_fg.get('include_special_groups', True)):
        names.extend(['enter_failure_set', 'margin_cross_negative', 'in_failure_set'])
    return names


def enrich_event_groups_from_slice(
    feats: np.ndarray,
    feature_names: list[str],
    raw_group_names: list[str],
    delta_counts: np.ndarray,
    delta_exposures: np.ndarray,
    cfg_fg: dict[str, Any] | None = None,
    structural_summary: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cfg_fg = _cfg(cfg_fg)
    raw_group_names = list(raw_group_names)
    c = np.asarray(delta_counts, dtype=np.float32).reshape(-1)
    h = np.asarray(delta_exposures, dtype=np.float32).reshape(-1)
    if structural_summary is None:
        return c, h, raw_group_names
    phase = _compute_hit_phase_arrays(feats.reshape(1, -1), feature_names, structural_summary, cfg_fg)
    idx = _feature_index(list(phase['feature_names']))
    X = phase['feature_matrix']
    crit = float(X[0, idx['fg_critical_chain_pressure']]) if 'fg_critical_chain_pressure' in idx else 0.0
    due = float(max(X[0, idx.get('fg_due_critical_pressure', -1)] if idx.get('fg_due_critical_pressure', None) is not None else 0.0,
                     X[0, idx.get('fg_failure_set_proxy', -1)] if idx.get('fg_failure_set_proxy', None) is not None else 0.0))
    prop = float(max(X[0, idx.get('fg_propagation_pressure', -1)] if idx.get('fg_propagation_pressure', None) is not None else 0.0,
                      X[0, idx.get('fg_negative_margin_pressure', -1)] if idx.get('fg_negative_margin_pressure', None) is not None else 0.0))
    weights = [crit, due, prop]
    counts_ext = [c]
    expo_ext = [h]
    for w in weights:
        counts_ext.append(np.float32(w) * c)
        expo_ext.append(np.float32(w) * h)
    if bool(cfg_fg.get('include_hit_phase_groups', True)):
        # single-slice fallback: no hit-phase context from one slice, default to pre-hit if not failed else post-hit
        failed = float(X[0, idx['fg_failure_set_flag']]) >= 0.5 if 'fg_failure_set_flag' in idx else False
        pre_w = 0.0 if failed else 1.0
        post_w = 1.0 if failed else 0.0
        counts_ext.append(np.float32(pre_w) * c)
        expo_ext.append(np.float32(pre_w) * h)
        counts_ext.append(np.float32(post_w) * c)
        expo_ext.append(np.float32(post_w) * h)
    if bool(cfg_fg.get('include_special_groups', True)):
        enter = np.array([1.0 if (float(X[0, idx['fg_failure_set_flag']]) >= 0.5 if 'fg_failure_set_flag' in idx else False) else 0.0], dtype=np.float32)
        cross = np.array([1.0 if (float(X[0, idx['fg_negative_margin_pressure']]) > float(cfg_fg.get('failure_margin_epsilon', 0.05))) else 0.0], dtype=np.float32)
        inflag = np.array([1.0 if (float(X[0, idx['fg_failure_set_flag']]) >= 0.5 if 'fg_failure_set_flag' in idx else False) else 0.0], dtype=np.float32)
        counts_ext.extend([enter, cross, inflag])
        expo_ext.extend([enter, cross, inflag])
    return np.concatenate(counts_ext, axis=0), np.concatenate(expo_ext, axis=0), build_failure_enriched_group_names(raw_group_names, cfg_fg)


def action_failure_proxy(
    apply: dict[str, Any],
    structural_summary: dict[str, Any],
    failure_summary: dict[str, Any] | None,
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, float]:
    cfg_fg = _cfg(cfg_fg)
    failure_summary = failure_summary or {}
    primary_stage = str(failure_summary.get('primary_stage') or structural_summary.get('primary_bottleneck_name') or '')
    primary_tr = str(failure_summary.get('primary_transport_segment') or structural_summary.get('primary_transport_segment') or '')
    stage_margin = dict(failure_summary.get('stage_margin_mean') or {})
    tr_margin = dict(failure_summary.get('transport_margin_mean') or {})
    stage_press = dict(failure_summary.get('stage_pressure_mean') or {})
    tr_press = dict(failure_summary.get('transport_pressure_mean') or {})
    fail_share = float(failure_summary.get('failure_set_flag_share', 0.0) or 0.0)
    fail_proxy = float(failure_summary.get('failure_set_proxy_mean', 0.0) or 0.0)
    prop_share = float(failure_summary.get('propagation_slice_share', 0.0) or 0.0)
    due_share = float(failure_summary.get('due_critical_slice_share', 0.0) or 0.0)

    def _neg(v: float) -> float:
        return max(0.0, -float(v))

    stage_relief = 0.0
    tr_relief = 0.0
    hit_relief = 0.0
    for s, add in dict(apply.get('machines_per_stage', {})).items():
        addf = float(add)
        mneg = _neg(stage_margin.get(str(s), 0.0))
        p = float(stage_press.get(str(s), 0.0))
        gain = addf * (1.35*mneg + 0.35*p + 0.20*due_share + (0.25 if str(s) == primary_stage else 0.0))
        stage_relief += gain
        hit_relief += 0.50 * gain
    for s, add in dict(apply.get('buffer_out_capacity', {})).items():
        addf = float(add)
        mneg = _neg(stage_margin.get(str(s), 0.0))
        p = float(stage_press.get(str(s), 0.0))
        gain = addf * (0.55*mneg + 0.30*p + 0.95*prop_share + 0.35*fail_share)
        stage_relief += 0.35 * gain
        hit_relief += 0.65 * gain
    for s, add in dict(apply.get('buffer_in_capacity', {})).items():
        addf = float(add)
        mneg = _neg(stage_margin.get(str(s), 0.0))
        p = float(stage_press.get(str(s), 0.0))
        gain = addf * (0.48*mneg + 0.20*p + 0.60*due_share + 0.20*fail_proxy + (0.20 if primary_tr.endswith(f'->{s}') else 0.0))
        stage_relief += 0.45 * gain
        tr_relief += 0.20 * gain
        hit_relief += 0.35 * gain
    if int(apply.get('agv_count', 0)) != 0:
        addf = float(apply.get('agv_count', 0))
        mneg = _neg(tr_margin.get(primary_tr, 0.0))
        p = float(tr_press.get(primary_tr, max(tr_press.values(), default=0.0)))
        gain = addf * (1.15*mneg + 0.50*p + 0.80*prop_share + 0.45*fail_proxy)
        tr_relief += gain
        hit_relief += 0.55 * gain

    score = stage_relief + 0.90*tr_relief + 1.10*hit_relief
    return {
        'failure_proxy_score': float(score * float(cfg_fg.get('fallback_screen_weight', 1.0))),
        'failure_stage_relief': float(stage_relief),
        'failure_transport_relief': float(tr_relief),
        'failure_propagation_relief': float(hit_relief),
        'failure_hit_relief': float(hit_relief),
    }
