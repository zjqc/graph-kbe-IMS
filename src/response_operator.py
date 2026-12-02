"""Approximate risk-response operator for design-stage ranking.

Phase E pushes the bridge one step further:
- still not exact ``Δ_a Ψ_α`` / ``∂_θ log Z_α``;
- but no longer a generic pressure score;
- instead it builds an *approximate local response* to the current failure-geometry state,
  decomposed into stage-tail, transport-tail, shortfall-barrier and failure-entry relief.

The intent is to let screening move from “proxy pressure” toward “proxy risk response”.
"""

from __future__ import annotations

from typing import Any


DEFAULT_RESPONSE_CFG = {
    'stage_tail_weight': 0.80,
    'transport_tail_weight': 0.90,
    'shortfall_tail_weight': 1.00,
    'failure_entry_weight': 1.20,
    'primary_stage_bonus': 0.30,
    'primary_transport_bonus': 0.25,
    'diminishing_return_floor': 0.35,
}


def _cfg(cfg_fg: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(DEFAULT_RESPONSE_CFG)
    for src in (cfg_fg or {}, (cfg_fg or {}).get('response_operator', {})):
        if isinstance(src, dict):
            out.update(src)
    return out


def _stage_priority_map(structural_summary: dict[str, Any]) -> dict[str, float]:
    ranking = [str(x.get('stage')) for x in structural_summary.get('stage_ranking', []) if x.get('stage') is not None]
    if not ranking:
        return {}
    n = max(1, len(ranking) - 1)
    return {s: 1.0 + 0.30 * (len(ranking) - 1 - i) / n for i, s in enumerate(ranking)}


def _transport_priority_map(structural_summary: dict[str, Any]) -> dict[str, float]:
    ranking = [str(x.get('segment')) for x in structural_summary.get('transport_ranking', []) if x.get('segment') is not None]
    if not ranking:
        return {}
    n = max(1, len(ranking) - 1)
    return {seg: 1.0 + 0.25 * (len(ranking) - 1 - i) / n for i, seg in enumerate(ranking)}


def _neg(v: float) -> float:
    return max(0.0, -float(v))


def _diminishing_multiplier(addf: float, current_relief: float, floor: float) -> float:
    scale = 1.0 / (1.0 + 0.35 * max(0.0, current_relief))
    return abs(float(addf)) * max(float(floor), scale)


def action_response_proxy(
    apply: dict[str, Any],
    structural_summary: dict[str, Any],
    failure_summary: dict[str, Any] | None,
    cfg_fg: dict[str, Any] | None = None,
) -> dict[str, float]:
    cfg = _cfg(cfg_fg)
    failure_summary = failure_summary or {}
    stage_margin = dict(failure_summary.get('stage_margin_mean') or {})
    tr_margin = dict(failure_summary.get('transport_margin_mean') or {})
    stage_pressure = dict(failure_summary.get('stage_pressure_mean') or {})
    tr_pressure = dict(failure_summary.get('transport_pressure_mean') or {})
    primary_stage = str(failure_summary.get('primary_stage') or structural_summary.get('primary_bottleneck_name') or '')
    primary_tr = str(failure_summary.get('primary_transport_segment') or structural_summary.get('primary_transport_segment') or '')
    fail_share = float(failure_summary.get('failure_set_flag_share', 0.0) or 0.0)
    fail_proxy = float(failure_summary.get('failure_set_proxy_mean', 0.0) or 0.0)
    due_share = float(failure_summary.get('due_critical_slice_share', 0.0) or 0.0)
    prop_share = float(failure_summary.get('propagation_slice_share', 0.0) or 0.0)
    critical_share = float(failure_summary.get('critical_slice_share', 0.0) or 0.0)

    stage_priority = _stage_priority_map(structural_summary)
    tr_priority = _transport_priority_map(structural_summary)
    floor = float(cfg.get('diminishing_return_floor', 0.35))

    stage_tail_relief = 0.0
    transport_tail_relief = 0.0
    shortfall_tail_relief = 0.0
    failure_entry_relief = 0.0

    for s, add in dict(apply.get('machines_per_stage', {})).items():
        s = str(s)
        sev = (
            1.55 * _neg(stage_margin.get(s, 0.0))
            + 0.45 * float(stage_pressure.get(s, 0.0))
            + 0.30 * due_share
            + 0.18 * critical_share
            + (float(cfg.get('primary_stage_bonus', 0.30)) if s == primary_stage else 0.0)
        ) * float(stage_priority.get(s, 1.0))
        base = _diminishing_multiplier(add, stage_tail_relief, floor) * sev
        stage_tail_relief += base
        shortfall_tail_relief += 0.70 * base
        failure_entry_relief += 0.42 * base

    for s, add in dict(apply.get('buffer_in_capacity', {})).items():
        s = str(s)
        sev = (
            0.75 * _neg(stage_margin.get(s, 0.0))
            + 0.28 * float(stage_pressure.get(s, 0.0))
            + 0.40 * due_share
            + 0.22 * fail_proxy
            + (0.18 if primary_tr.endswith(f'->{s}') else 0.0)
        ) * float(stage_priority.get(s, 1.0))
        base = _diminishing_multiplier(add, stage_tail_relief + transport_tail_relief, floor) * sev
        stage_tail_relief += 0.45 * base
        transport_tail_relief += 0.20 * base
        shortfall_tail_relief += 0.35 * base
        failure_entry_relief += 0.32 * base

    for s, add in dict(apply.get('buffer_out_capacity', {})).items():
        s = str(s)
        sev = (
            0.65 * _neg(stage_margin.get(s, 0.0))
            + 0.22 * float(stage_pressure.get(s, 0.0))
            + 0.95 * prop_share
            + 0.32 * fail_share
        ) * float(stage_priority.get(s, 1.0))
        base = _diminishing_multiplier(add, failure_entry_relief, floor) * sev
        stage_tail_relief += 0.25 * base
        shortfall_tail_relief += 0.30 * base
        failure_entry_relief += 0.75 * base

    if int(apply.get('agv_count', 0)) != 0:
        addf = float(apply.get('agv_count', 0))
        sev = (
            1.35 * _neg(tr_margin.get(primary_tr, 0.0))
            + 0.55 * float(tr_pressure.get(primary_tr, max(tr_pressure.values(), default=0.0)))
            + 0.90 * prop_share
            + 0.35 * fail_proxy
            + float(cfg.get('primary_transport_bonus', 0.25))
        ) * float(tr_priority.get(primary_tr, 1.0))
        base = _diminishing_multiplier(addf, transport_tail_relief, floor) * sev
        transport_tail_relief += base
        shortfall_tail_relief += 0.35 * base
        failure_entry_relief += 0.58 * base

    if float(apply.get('release_window_min', 0.0)) != 0.0:
        slack = max(0.0, float(apply.get('release_window_min', 0.0))) / 10.0
        base = slack * (0.25 + 0.85 * due_share + 0.25 * fail_proxy)
        shortfall_tail_relief += 0.65 * base
        failure_entry_relief += 0.50 * base

    approx_logz_gain = (
        float(cfg.get('stage_tail_weight', 0.80)) * stage_tail_relief
        + float(cfg.get('transport_tail_weight', 0.90)) * transport_tail_relief
        + float(cfg.get('shortfall_tail_weight', 1.00)) * shortfall_tail_relief
        + float(cfg.get('failure_entry_weight', 1.20)) * failure_entry_relief
    )

    return {
        'response_score': float(approx_logz_gain),
        'approx_logz_gain': float(approx_logz_gain),
        'stage_margin_relief': float(stage_tail_relief),
        'transport_margin_relief': float(transport_tail_relief),
        'shortfall_tail_relief': float(shortfall_tail_relief),
        'failure_entry_relief': float(failure_entry_relief),
    }


def summarize_response_operator(design_guidance: dict | None) -> dict:
    if not design_guidance or not design_guidance.get('enabled'):
        return {'enabled': False, 'message': 'design_guidance unavailable'}
    rows = list(design_guidance.get('action_guidance') or [])
    if not rows:
        return {'enabled': False, 'message': 'no action_guidance rows'}
    rows_sorted = sorted(rows, key=lambda r: float(r.get('response_score', r.get('guidance_score', 0.0)) or 0.0), reverse=True)
    top = []
    for row in rows_sorted[: min(5, len(rows_sorted))]:
        top.append({
            'name': str(row.get('name')),
            'guidance_mode': str(row.get('guidance_mode')),
            'response_score': None if row.get('response_score') is None else float(row.get('response_score')),
            'approx_logz_gain': None if row.get('approx_logz_gain') is None else float(row.get('approx_logz_gain')),
            'stage_margin_relief': None if row.get('stage_margin_relief') is None else float(row.get('stage_margin_relief')),
            'transport_margin_relief': None if row.get('transport_margin_relief') is None else float(row.get('transport_margin_relief')),
            'shortfall_tail_relief': None if row.get('shortfall_tail_relief') is None else float(row.get('shortfall_tail_relief')),
            'failure_entry_relief': None if row.get('failure_entry_relief') is None else float(row.get('failure_entry_relief')),
            'guidance_score': None if row.get('guidance_score') is None else float(row.get('guidance_score')),
        })
    return {
        'enabled': True,
        'status': 'phase_e1_bridge: approximate local risk-response operator from failure-set / tail-relief components',
        'top_actions_by_response': top,
    }
