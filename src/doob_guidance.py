"""Doob-native design screening.

This module turns the fitted Doob potential into design-action candidates.
The ranking quantity is the exact local-generator finite difference computed on
recorded compact Markov states,

    sum_i w_i dt_i [Gamma_theta^{rho+a}(y_i,t_i) - Gamma_theta^rho(y_i,t_i)].

Legacy semantic/proxy helpers remain in this file only for backward compatible
report fields and for generating a broad physical candidate universe; they are
not used as ranking scores when exact Doob action scores are available.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any
import math
import time

import numpy as np

from .design_utils import (
    build_candidate_actions,
    canonical_action_key,
    resolve_action_cost,
    structural_relevance,
    action_magnitude,
    is_atomic_action,
)
from .failure_geometry import action_failure_proxy
from .response_operator import action_response_proxy
from .doob_action_exact import evaluate_exact_action_response
from .lgbm_surrogate import score_lgbm_action_risk_reductions


def _try_lgbm_path_risk(path_tapes: Any, cfg: dict) -> float | None:
    try:
        surrogate_cfg = cfg.get('lgbm_surrogate', {})
        if not bool(surrogate_cfg.get('enable', True)):
            return None
        artifact_dir = str(surrogate_cfg.get(
            'artifact_dir',
            'experiments/results/X1_lgbm_10k',
        ))
        from pathlib import Path as _Path
        if not _Path(artifact_dir).exists():
            artifact_dir = str(_Path(__file__).resolve().parents[1] / artifact_dir)
        if not _Path(artifact_dir).exists():
            return None
        from src.lgbm_surrogate import LGBMSurrogateEvaluator
        from experiments.scripts.feature_engineering import build_path_features
        import pandas as pd
        evaluator = LGBMSurrogateEvaluator.from_artifact_dir(artifact_dir)
        tapes = path_tapes if isinstance(path_tapes, (list, tuple)) else [path_tapes]
        rows = []
        for pid, tape in enumerate(tapes):
            if not isinstance(tape, dict):
                continue
            feat_keys = [k for k in tape.keys() if k.startswith('x_')]
            if not feat_keys:
                continue
            n = len(tape[feat_keys[0]])
            for i in range(n):
                d: dict = {'path_id': pid, 'shortfall': 0.0,
                           'success': 1.0, 'lateness': 0.0}
                for k in feat_keys:
                    vals = tape[k]
                    d[k] = float(vals[i]) if i < len(vals) else 0.0
                rows.append(d)
        if not rows:
            return None
        df = pd.DataFrame(rows)
        path_df = build_path_features(df)
        feat_cols = [c for c in path_df.columns
                     if c not in ('path_id', 'shortfall', 'success', 'lateness', 'n_slices', 'horizon')]
        import numpy as _np
        X = path_df[feat_cols].values.astype(_np.float32)
        preds = evaluator.predict_calibrated(X)
        return float(_np.mean(preds))
    except Exception:
        return None


def _action_name(apply: dict[str, Any]) -> str:
    parts: list[str] = []
    for s, add in sorted(dict(apply.get('machines_per_stage', {})).items()):
        parts.append(f'{s}列机器 {int(add):+d}')
    for s, add in sorted(dict(apply.get('buffer_in_capacity', {})).items()):
        parts.append(f'{s}输入缓冲 {int(add):+d}')
    for s, add in sorted(dict(apply.get('buffer_out_capacity', {})).items()):
        parts.append(f'{s}输出缓冲 {int(add):+d}')
    if int(apply.get('agv_count', 0)) != 0:
        parts.append(f'AGV {int(apply["agv_count"]):+d}')
    return ' 且 '.join(parts) if parts else '无需扩容（no-op）'


def _canonical_apply(apply: dict[str, Any]) -> tuple:
    parts: list[tuple] = []
    for key in ('machines_per_stage', 'buffer_in_capacity', 'buffer_out_capacity'):
        dd = tuple(sorted((str(k), int(v)) for k, v in dict(apply.get(key, {})).items() if int(v) != 0))
        parts.append((key, dd))
    if int(apply.get('agv_count', 0)) != 0:
        parts.append(('agv_count', int(apply['agv_count'])))
    return tuple(parts)


def _combine_apply(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ('machines_per_stage', 'buffer_in_capacity', 'buffer_out_capacity'):
        merged: dict[str, int] = {}
        for src in (dict(a.get(key, {})), dict(b.get(key, {}))):
            for k, v in src.items():
                merged[str(k)] = int(merged.get(str(k), 0)) + int(v)
        if merged:
            out[key] = merged
    agv = int(a.get('agv_count', 0)) + int(b.get('agv_count', 0))
    if agv:
        out['agv_count'] = agv
    return out


def _estimate_cost(apply: dict[str, Any], cfg: dict[str, Any]) -> float:
    return resolve_action_cost(apply, cfg)


def _parse_edge_from_group(g: str) -> tuple[str | None, str | None]:
    if '@' not in g or '->' not in g:
        return None, None
    edge = g.split('@', 1)[1]
    u, v = edge.split('->', 1)
    return u, v


def _stage_from_proc_group(g: str) -> str | None:
    if '@' not in g:
        return None
    if g.startswith('proc_'):
        return g.split('@', 1)[1]
    return None


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _optional_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        if not math.isfinite(v):
            return None
        return v
    except Exception:
        return None


def canonical_exact_action_score_fields(exact: dict[str, Any]) -> dict[str, Any]:
    """Normalize exact-action output to the corrected local-response contract."""
    generator_delta = _safe_float(exact.get('doob_generator_delta_exact', 0.0))
    closure_delta_raw = _optional_float(exact.get('doob_closure_value_delta'))
    legacy_jump_raw = _optional_float(
        exact.get('doob_closure_value_jump_legacy', exact.get('doob_closure_value_jump'))
    )
    closure_delta = closure_delta_raw if closure_delta_raw is not None else -float(legacy_jump_raw or 0.0)
    legacy_jump = legacy_jump_raw if legacy_jump_raw is not None else -closure_delta
    local_exact = _safe_float(exact.get('doob_local_response_exact', generator_delta + closure_delta))
    boot_generator = dict(exact.get('bootstrap', {}) or {})
    boot_local = dict(exact.get('bootstrap_local_response', {}) or {})
    boot_closure = dict(exact.get('bootstrap_closure_delta', {}) or {})
    generator_p95 = _optional_float(boot_generator.get('delta_p95'))
    generator_p50 = _optional_float(boot_generator.get('delta_p50'))
    local_p95 = _optional_float(boot_local.get('delta_p95'))
    local_p50 = _optional_float(boot_local.get('delta_p50'))
    robust_local = local_p95 if local_p95 is not None else local_exact
    return {
        'doob_mechanism_score': float(-robust_local),
        'doob_mechanism_score_orientation': 'higher_is_better',
        'doob_mechanism_score_semantics': 'negative_robust_local_response',
        'doob_generator_delta_exact': generator_delta,
        'doob_generator_delta_exact_mean': _safe_float(exact.get('doob_generator_delta_exact_mean', 0.0)),
        'doob_generator_delta_robust': generator_p95 if generator_p95 is not None else generator_delta,
        'doob_generator_delta_boot_p95': generator_p95,
        'doob_generator_delta_boot_p50': generator_p50,
        'doob_prob_delta_negative': _optional_float(boot_generator.get('prob_delta_negative')),
        'doob_closure_value_delta': float(closure_delta),
        'doob_closure_value_delta_mean': _safe_float(exact.get('doob_closure_value_delta_mean', 0.0)),
        'doob_closure_value_jump_legacy': float(legacy_jump),
        'doob_closure_value_jump_mean_legacy': _safe_float(exact.get('doob_closure_value_jump_mean_legacy', 0.0)),
        'doob_local_response_exact': local_exact,
        'doob_local_response_exact_mean': _safe_float(exact.get('doob_local_response_exact_mean', 0.0)),
        'doob_local_response_robust': float(robust_local),
        'doob_local_response_boot_p95': local_p95,
        'doob_local_response_boot_p50': local_p50,
        'doob_prob_local_response_negative': _optional_float(boot_local.get('prob_delta_negative')),
        'doob_closure_value_delta_boot_p95': _optional_float(boot_closure.get('delta_p95')),
        'doob_closure_value_delta_boot_p50': _optional_float(boot_closure.get('delta_p50')),
        'doob_prob_closure_value_delta_negative': _optional_float(boot_closure.get('prob_delta_negative')),
        'doob_mechanism_score_exact': float(-local_exact),
    }


def _ranking_delta(row: dict[str, Any]) -> float:
    """Conservative action ranking delta; smaller is better."""
    for key in ('doob_local_response_robust', 'doob_local_response_boot_p95', 'doob_local_response_exact', 'doob_generator_delta_with_closure_robust', 'doob_generator_delta_with_closure_boot_p95', 'doob_generator_delta_with_closure_exact', 'doob_generator_delta_robust', 'doob_generator_delta_boot_p95', 'doob_generator_delta_exact'):
        v = _optional_float(row.get(key))
        if v is not None:
            return v
    return 0.0


def _group_rows(doob_report: dict[str, Any], dg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for r in list(doob_report.get('group_tilts') or []):
        g = str(r.get('group', ''))
        sup = _safe_float(r.get('support_exposure_mass', r.get('support_mass', 0.0)))
        net = _safe_float(r.get('net_risk_drift_mass', 0.0))
        pos = _safe_float(r.get('positive_risk_drift_mass', 0.0))
        neg = _safe_float(r.get('negative_risk_drift_mass', 0.0))
        md = _safe_float(r.get('mean_delta', r.get('mean_doob_tilt', 0.0)))
        med = _safe_float(r.get('mean_exp_delta_minus_1', 0.0))
        cnt = int(_safe_float(r.get('enabled_transition_count', 0), 0.0))
        rows.append({
            'group': g,
            'support_exposure_mass': sup,
            'net_risk_drift_mass': net,
            'positive_risk_drift_mass': pos,
            'negative_risk_drift_mass': neg,
            'mean_delta': md,
            'mean_exp_delta_minus_1': med,
            'enabled_transition_count': cnt,
            'positive_delta_share': _safe_float(r.get('positive_delta_share', 0.0)),
        })
    min_support = float(dg.get('min_group_support_mass', 1e-6))
    min_count = int(dg.get('min_group_enabled_count', 20))
    min_abs_net = float(dg.get('min_abs_group_net_drift', 0.0))
    for r in rows:
        r['stable_for_design'] = bool(
            r['support_exposure_mass'] >= min_support
            and r['enabled_transition_count'] >= min_count
            and abs(r['net_risk_drift_mass']) >= min_abs_net
        )
    rows.sort(key=lambda r: abs(r['net_risk_drift_mass']), reverse=True)
    return rows


def _confidence_gate(doob_report: dict[str, Any], dg: dict[str, Any]) -> dict[str, Any]:
    diag = dict(doob_report.get('diagnostics', {}))
    opt = dict(doob_report.get('optimization_info', {}))
    n_paths = int(diag.get('n_paths_used', 0) or 0)
    ess = _safe_float(diag.get('risk_weight_ess', 0.0))
    min_ess_abs = float(dg.get('min_ess_abs', 500.0))
    min_ess_frac = float(dg.get('min_ess_frac', 0.10))
    min_ess = max(min_ess_abs, min_ess_frac * max(n_paths, 1))
    val_obj = doob_report.get('objective_val')
    val_obj_f = None if val_obj is None else _safe_float(val_obj)
    min_val_obj = float(dg.get('min_validation_objective', -1e-3))
    max_abs_delta = _safe_float(diag.get('max_abs_delta', 0.0))
    max_delta_allowed = float(dg.get('max_abs_delta_allowed', 3.0))
    exact = bool(diag.get('has_exact_enabled_successors', False)) and str(doob_report.get('mode', '')).startswith('exact')
    opt_success = bool(opt.get('success', True))
    reasons: list[str] = []
    if not exact:
        reasons.append('successor_mode_not_exact')
    if ess < min_ess:
        reasons.append(f'low_ess:{ess:.3g}<required:{min_ess:.3g}')
    if val_obj_f is not None and val_obj_f < min_val_obj:
        reasons.append(f'validation_objective_too_low:{val_obj_f:.3g}<required:{min_val_obj:.3g}')
    if max_abs_delta > max_delta_allowed:
        reasons.append(f'max_abs_delta_too_large:{max_abs_delta:.3g}>{max_delta_allowed:.3g}')
    if not opt_success:
        reasons.append('optimizer_not_successful')
    level = 'high' if not reasons else ('medium' if exact and ess >= 0.5 * min_ess and max_abs_delta <= max_delta_allowed else 'low')
    force = bool(dg.get('force_doob_primary_scoring', False))
    allow = bool((not reasons) or force)
    return {
        'level': level,
        'allow_doob_primary_scoring': allow,
        'force_doob_primary_scoring': force,
        'reasons': reasons,
        'risk_weight_ess': ess,
        'required_ess': float(min_ess),
        'objective_val': val_obj_f,
        'min_validation_objective': min_val_obj,
        'max_abs_delta': max_abs_delta,
        'max_abs_delta_allowed': max_delta_allowed,
        'successor_mode_exact': bool(exact),
        'optimizer_success': bool(opt_success),
    }


def _lgbm_primary_enabled(cfg: dict[str, Any], dg: dict[str, Any]) -> bool:
    learned = dict(cfg.get('learned_risk_model', {}) or {})
    surrogate = dict(cfg.get('lgbm_surrogate', {}) or {})
    primary = str(learned.get('primary', dg.get('primary_model', ''))).lower()
    return bool(
        primary in {'lgbm', 'lightgbm', 'lgbm_surrogate', 'lightgbm_surrogate'}
        or surrogate.get('use_as_primary_guidance', False)
    )


def _lgbm_primary_guidance_report(
    *,
    cfg: dict[str, Any],
    structural_summary: dict[str, Any],
    candidates: list[dict[str, Any]],
    gen_summary: dict[str, Any],
    gate: dict[str, Any],
    groups: list[dict[str, Any]],
    stable_groups: list[dict[str, Any]],
    dg: dict[str, Any],
    path_tapes: Any,
    t0: float,
) -> dict[str, Any] | None:
    scored = score_lgbm_action_risk_reductions(path_tapes, cfg, candidates)
    if not scored.get('available'):
        return None
    rows: list[dict[str, Any]] = []
    for action in candidates:
        apply = dict(action.get('apply', {}) or {})
        key = str(canonical_action_key(apply))
        srow = dict((scored.get('action_scores') or {}).get(key, {}) or {})
        reduction = _safe_float(srow.get('risk_reduction_mean', 0.0))
        score_per_cost = _safe_float(srow.get('score_per_cost', 0.0))
        rel = float(structural_relevance(apply, structural_summary))
        learned_score = float(score_per_cost + 0.10 * max(0.0, reduction) + 0.05 * rel)
        rows.append({
            'name': str(action.get('name', _action_name(apply))),
            'cost': float(action.get('cost', 1.0)),
            'source': str(action.get('source', 'unknown')),
            'generation_reason': str(action.get('generation_reason', '')),
            'benchmark_reference': bool(action.get('benchmark_reference', False)),
            'benchmark_reason': str(action.get('benchmark_reason', '')),
            'apply': deepcopy(apply),
            'is_atomic_action': bool(is_atomic_action(apply)),
            'action_magnitude': float(action_magnitude(apply)),
            'structural_relevance': rel,
            'learned_screening_score': learned_score,
            'learned_score_per_cost': score_per_cost,
            'lgbm_risk_reduction_mean': reduction,
            'lgbm_risk_baseline_mean': _optional_float(srow.get('risk_baseline_mean')),
            'lgbm_risk_action_mean': _optional_float(srow.get('risk_action_mean')),
            'doob_screening_score': learned_score,
            'lgbm_path_risk': scored.get('baseline_risk_mean'),
            'guidance_mode': 'lgbm_action_risk_reduction',
            'risk_mechanism_interpretation': 'LightGBM surrogate estimates action-specific delivery-risk reduction from capacity-perturbed path features; CRN remains the acceptance gate.',
        })
    rows.sort(
        key=lambda r: (
            float(r.get('learned_screening_score', 0.0)),
            float(r.get('lgbm_risk_reduction_mean', 0.0)),
            float(r.get('structural_relevance', 0.0)),
            -float(r.get('cost', 0.0)),
        ),
        reverse=True,
    )
    k = int(dg.get('use_doob_top_k', dg.get('report_top_actions', 10)))
    top = [r for r in rows if float(r.get('action_magnitude', 0.0)) > 0.0][:max(1, min(k, len(rows)))]
    benchmark_rows = [r for r in rows if bool(r.get('benchmark_reference', False))]
    return {
        'enabled': True,
        'status': 'ok_lgbm_surrogate_guidance',
        'primary_model': 'lgbm_surrogate',
        'screening_mode': 'lgbm_action_risk_reduction',
        'learned_model_used_for_scoring': True,
        'doob_used_for_scoring': False,
        'doob_diagnostics_only': gate,
        'lgbm_surrogate_audit': {
            'available': True,
            'model': scored.get('model'),
            'mode': scored.get('mode'),
            'artifact_dir': scored.get('artifact_dir'),
            'baseline_risk_mean': scored.get('baseline_risk_mean'),
            'baseline_risk_p95': scored.get('baseline_risk_p95'),
            'n_slices': scored.get('n_slices'),
            'n_paths': scored.get('n_paths'),
            'score_path_cap': scored.get('score_path_cap'),
            'score_slice_cap': scored.get('score_slice_cap'),
            'action_count_scored': len(scored.get('action_scores', {}) or {}),
        },
        'stable_group_summary': {
            'group_count_total': int(len(groups)),
            'stable_group_count': int(len(stable_groups)),
            'stable_groups_top': stable_groups[:int(dg.get('top_group_count', 8))],
        },
        'candidate_generation_summary': gen_summary,
        'top_groups_used': stable_groups[:int(dg.get('top_group_count', 8))],
        'action_guidance': rows,
        'benchmark_actions': benchmark_rows,
        'recommended_actions': top,
        'screening_summary': {
            'candidate_count_total': len(candidates),
            'candidate_count_after_pareto': len(rows),
            'pareto_pruned_count': 0,
            'returned_top_k': len(top),
            'ranking_fields': ['learned_screening_score', 'lgbm_risk_reduction_mean', 'structural_relevance', 'cost'],
            'diagnostics_are_gates': False,
            'doob_gate_reasons_retained_for_audit': list(gate.get('reasons', [])),
        },
        'theory_note': 'Primary guidance uses the empirically selected LightGBM surrogate. Doob/GNN/linear diagnostics are retained as audit and ablation evidence; final design acceptance is still paired-CRN economic confirmation.',
        'timing': {'elapsed_sec': float(time.perf_counter() - t0)},
    }


def _resource_stage_score(stage: str, structural_summary: dict[str, Any], failure_geometry: dict[str, Any]) -> float:
    load = _safe_float(dict(structural_summary.get('stage_load_ratio', {})).get(stage, 0.0))
    sp = _safe_float(dict(failure_geometry.get('stage_pressure_mean', {})).get(stage, 0.0))
    margin = _safe_float(dict(failure_geometry.get('stage_margin_mean', {})).get(stage, 0.0))
    primary = 0.25 if str(structural_summary.get('primary_bottleneck_name', '')) == stage else 0.0
    return float(load + 0.5 * sp + primary - 0.2 * max(0.0, margin))


def _edge_pressure(edge: str, structural_summary: dict[str, Any], failure_geometry: dict[str, Any]) -> float:
    trans = {str(x.get('segment')): float(x.get('workload_min', 0.0)) for x in structural_summary.get('transport_ranking', [])}
    max_w = max(trans.values()) if trans else 1.0
    tp = _safe_float(dict(failure_geometry.get('transport_pressure_mean', {})).get(edge, 0.0))
    primary = 0.25 if str(structural_summary.get('primary_transport_segment', '')) == edge else 0.0
    return float((trans.get(edge, 0.0) / max(max_w, 1e-12)) + 0.7 * tp + primary)


def _append_action(actions: list[dict[str, Any]], seen: set[tuple], cfg: dict[str, Any], apply: dict[str, Any], source: str, reason: str):
    key = _canonical_apply(apply)
    if key in seen:
        if source == 'benchmark_action':
            for row in actions:
                if _canonical_apply(dict(row.get('apply', {}))) == key:
                    row['benchmark_reference'] = True
                    row['benchmark_reason'] = reason
                    break
        return
    seen.add(key)
    actions.append({
        'name': _action_name(apply),
        'apply': deepcopy(apply),
        'cost': _estimate_cost(apply, cfg),
        'source': source,
        'generation_reason': reason,
        'benchmark_reference': source == 'benchmark_action',
        'benchmark_reason': reason if source == 'benchmark_action' else '',
    })




def _append_benchmark_actions(actions: list[dict[str, Any]], seen: set[tuple], cfg: dict[str, Any], structural_summary: dict[str, Any], buffer_steps: list[int], agv_steps: list[int]) -> int:
    """Always include interpretable baseline actions for model debugging.

    These actions are not privileged in scoring; they merely ensure the report
    shows why exact Doob ranking prefers or rejects obvious alternatives such as
    G-machine and G-input-buffer expansion.
    """
    added = 0
    primary = str(structural_summary.get('primary_bottleneck_name', '') or '')
    pseg = str(structural_summary.get('primary_transport_segment', '') or '')
    stages = list((structural_summary.get('stage_load_ratio') or {}).keys())
    if primary:
        candidates = [
            ({'machines_per_stage': {primary: 1}}, f'benchmark: primary stage {primary} machine'),
            ({'buffer_in_capacity': {primary: buffer_steps[-1] if buffer_steps else 1}}, f'benchmark: primary stage {primary} input buffer'),
            ({'machines_per_stage': {primary: 1}, 'buffer_in_capacity': {primary: buffer_steps[-1] if buffer_steps else 1}}, f'benchmark: primary stage {primary} machine+input buffer'),
        ]
        for ap, reason in candidates:
            before = len(actions)
            _append_action(actions, seen, cfg, ap, 'benchmark_action', reason)
            added += int(len(actions) > before)
    if agv_steps:
        before = len(actions)
        _append_action(actions, seen, cfg, {'agv_count': agv_steps[0]}, 'benchmark_action', 'benchmark: AGV expansion')
        added += int(len(actions) > before)
    if pseg and '->' in pseg:
        u, v = pseg.split('->', 1)
        before = len(actions)
        _append_action(actions, seen, cfg, {'buffer_out_capacity': {u: buffer_steps[min(1, len(buffer_steps)-1)] if buffer_steps else 1}, 'buffer_in_capacity': {v: buffer_steps[-1] if buffer_steps else 1}}, 'benchmark_action', f'benchmark: primary edge {pseg} upstream output + downstream input')
        added += int(len(actions) > before)
    # Stable comparison points used repeatedly in previous diagnostics.
    for s in ['M', 'T', 'D']:
        if s in stages:
            before = len(actions)
            _append_action(actions, seen, cfg, {'buffer_out_capacity': {s: buffer_steps[min(1, len(buffer_steps)-1)] if buffer_steps else 1}}, 'benchmark_action', f'benchmark: {s} output buffer')
            added += int(len(actions) > before)
    return added

def _mechanism_candidate_actions(cfg: dict[str, Any], structural_summary: dict[str, Any], failure_geometry: dict[str, Any], dg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resources = dict(cfg.get('resources', {}))
    stages = [str(s) for s in resources.get('machines_per_stage', {}).keys()]
    if not stages:
        stages = [str(x.get('stage')) for x in structural_summary.get('stage_ranking', []) if x.get('stage') is not None]
    edges = [str(x.get('segment')) for x in structural_summary.get('transport_ranking', []) if x.get('segment')]
    stage_scores = {s: _resource_stage_score(s, structural_summary, failure_geometry) for s in stages}
    edge_scores = {e: _edge_pressure(e, structural_summary, failure_geometry) for e in edges}
    # Candidate universe is defined by physical resource graph, not by score thresholds.
    top_stages = [s for s, _ in sorted(stage_scores.items(), key=lambda kv: kv[1], reverse=True)]
    top_edges = [e for e, _ in sorted(edge_scores.items(), key=lambda kv: kv[1], reverse=True)]
    fixed_actions = list(dg.get('fixed_actions', []) or [])
    if fixed_actions:
        actions = [
            {
                'id': str(row.get('id', f'fixed_action_{idx}')),
                'name': str(row.get('name', row.get('id', f'fixed_action_{idx}'))),
                'cost': float(row.get('cost', resolve_action_cost(dict(row.get('apply', {}) or {}), cfg))),
                'apply': deepcopy(dict(row.get('apply', {}) or {})),
                'source': 'fixed_protocol_action',
                'generation_reason': 'frozen Phase 2 action set',
            }
            for idx, row in enumerate(fixed_actions)
        ]
        return actions, {
            'stage_scores': stage_scores,
            'edge_scores': edge_scores,
            'top_stages': top_stages,
            'top_edges': top_edges,
            'candidate_count': len(actions),
            'fixed_protocol_actions': True,
            'mechanism_combo_added': 0,
            'benchmark_action_added': 0,
            'max_generated_candidates': len(actions),
        }
    buffer_steps = list(dg.get('buffer_steps', [1, 2, 4]))
    buffer_steps = [int(x) for x in buffer_steps if int(x) > 0]
    allow_buffer_contraction = bool(dg.get('allow_buffer_contraction', False))
    min_buffer_capacity = int(dg.get('min_buffer_capacity', 1))
    buffer_contraction_steps = [int(x) for x in dg.get('buffer_contraction_steps', buffer_steps) if int(x) > 0]
    machine_steps = list(dg.get('machine_steps', [1]))
    machine_steps = [int(x) for x in machine_steps if int(x) > 0]
    agv_steps = list(dg.get('agv_steps', [1]))
    agv_steps = [int(x) for x in agv_steps if int(x) > 0]
    actions: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    _append_action(actions, seen, cfg, {}, 'generated_noop', 'baseline')
    for s in top_stages:
        for q in machine_steps:
            _append_action(actions, seen, cfg, {'machines_per_stage': {s: q}}, 'mechanism_atomic_machine', f'stage_score={stage_scores.get(s,0):.3g}')
        qlist = buffer_steps
        for q in qlist:
            _append_action(actions, seen, cfg, {'buffer_in_capacity': {s: q}}, 'mechanism_atomic_buffer_in', f'stage_input_pressure={stage_scores.get(s,0):.3g}')
            if int(dict(resources.get('buffer_out_capacity', {})).get(s, 0)) < 999999:
                _append_action(actions, seen, cfg, {'buffer_out_capacity': {s: q}}, 'mechanism_atomic_buffer_out', f'stage_output_pressure={stage_scores.get(s,0):.3g}')
        if allow_buffer_contraction:
            bin_cap = int(dict(resources.get('buffer_in_capacity', {})).get(s, 0))
            bout_cap = int(dict(resources.get('buffer_out_capacity', {})).get(s, 0))
            for q in buffer_contraction_steps:
                if bin_cap - q >= min_buffer_capacity:
                    _append_action(actions, seen, cfg, {'buffer_in_capacity': {s: -q}}, 'mechanism_atomic_buffer_in_contraction', f'nonmonotone_buffer_test; stage_input_pressure={stage_scores.get(s,0):.3g}')
                if bout_cap < 999999 and bout_cap - q >= min_buffer_capacity:
                    _append_action(actions, seen, cfg, {'buffer_out_capacity': {s: -q}}, 'mechanism_atomic_buffer_out_contraction', f'nonmonotone_buffer_test; stage_output_pressure={stage_scores.get(s,0):.3g}')
    agv_load = _safe_float(structural_summary.get('agv_load_ratio', 0.0))
    transport_pressure = max(edge_scores.values()) if edge_scores else 0.0
    for q in agv_steps:
        _append_action(actions, seen, cfg, {'agv_count': q}, 'mechanism_atomic_agv', f'all_agv_steps; agv_load={agv_load:.3g}, max_edge_score={transport_pressure:.3g}')
    # Graph-neighborhood combinations.
    max_combos = int(dg.get('mechanism_combo_max', 10**9))
    combos_added = 0
    def add_combo(apply: dict[str, Any], reason: str):
        nonlocal combos_added
        if combos_added >= max_combos:
            return
        before = len(actions)
        _append_action(actions, seen, cfg, apply, 'mechanism_graph_combo', reason)
        if len(actions) > before:
            combos_added += 1
    for e in top_edges:
        if '->' not in e:
            continue
        u, v = e.split('->', 1)
        # upstream output + downstream input
        add_combo({'buffer_out_capacity': {u: buffer_steps[min(1, len(buffer_steps)-1)]}, 'buffer_in_capacity': {v: buffer_steps[-1]}}, f'edge={e}: upstream_output + downstream_input')
        # downstream machine + downstream input
        add_combo({'machines_per_stage': {v: machine_steps[0]}, 'buffer_in_capacity': {v: buffer_steps[-1]}}, f'edge={e}: downstream_machine + downstream_input')
        # upstream output + AGV
        if agv_steps:
            add_combo({'buffer_out_capacity': {u: buffer_steps[min(1, len(buffer_steps)-1)]}, 'agv_count': agv_steps[0]}, f'edge={e}: upstream_output + AGV')
            add_combo({'machines_per_stage': {v: machine_steps[0]}, 'agv_count': agv_steps[0]}, f'edge={e}: downstream_machine + AGV')
    benchmark_added = _append_benchmark_actions(actions, seen, cfg, structural_summary, buffer_steps, agv_steps)
    # Merge configured/generated legacy actions to preserve comparability.
    for row in build_candidate_actions(cfg, structural_summary, include_existing=True):
        _append_action(actions, seen, cfg, dict(row.get('apply', {})), str(row.get('source', 'legacy_generated')), 'legacy_candidate_generator')
    max_total = int(dg.get('max_generated_candidates', 0))
    actions.sort(key=lambda a: (action_magnitude(a.get('apply', {})), float(a.get('cost', 0.0)), -structural_relevance(a.get('apply', {}), structural_summary)))
    if max_total > 0:
        actions_out = actions[:max_total]
    else:
        actions_out = actions
    return actions_out, {
        'stage_scores': stage_scores,
        'edge_scores': edge_scores,
        'top_stages': top_stages,
        'top_edges': top_edges,
        'candidate_count': len(actions_out),
        'mechanism_combo_added': combos_added,
        'benchmark_action_added': int(benchmark_added),
        'allow_buffer_contraction': bool(allow_buffer_contraction),
        'buffer_contraction_steps': buffer_contraction_steps,
        'max_generated_candidates': max_total if max_total > 0 else 'unlimited',
    }


def _effect_on_group(apply: dict[str, Any], group: str, structural_summary: dict[str, Any]) -> tuple[float, str]:
    """Return a semantic relief coefficient for one action/group pair.

    Positive coefficient means the action is expected to reduce the positive
    Doob generator drift of the group.  The value is intentionally conservative;
    downstream penalties are handled separately by the scoring function.
    """
    g = str(group)
    coeff = 0.0
    reason: list[str] = []
    machines = {str(k): int(v) for k, v in dict(apply.get('machines_per_stage', {})).items()}
    bin_cap = {str(k): int(v) for k, v in dict(apply.get('buffer_in_capacity', {})).items()}
    bout_cap = {str(k): int(v) for k, v in dict(apply.get('buffer_out_capacity', {})).items()}
    agv = int(apply.get('agv_count', 0))
    # Processing groups.
    s = _stage_from_proc_group(g)
    if s:
        if g.startswith('proc_complete_blocked@'):
            if bout_cap.get(s, 0):
                coeff += 1.00 * math.log1p(abs(bout_cap[s]))
                reason.append(f'{s}输出缓冲扩容直接缓解加工完成阻塞')
            if agv:
                coeff += 0.25 * math.log1p(abs(agv))
                reason.append('AGV扩容可能加速输出位清空')
        elif g.startswith('proc_complete_to_output@') or g.startswith('proc_complete_final@'):
            if machines.get(s, 0):
                coeff += 0.45 * math.log1p(abs(machines[s]))
                reason.append(f'{s}机器扩容缓解阶段服务压力')
            if bout_cap.get(s, 0):
                coeff += 0.25 * math.log1p(abs(bout_cap[s]))
                reason.append(f'{s}输出缓冲扩容降低完成后局部拥塞')
        elif g.startswith('proc_phase_internal@'):
            if machines.get(s, 0):
                coeff += 0.35 * math.log1p(abs(machines[s]))
                reason.append(f'{s}机器扩容缓解加工资源占用压力')
    # Transport groups.
    u, v = _parse_edge_from_group(g)
    if u and v:
        if g.startswith('tr_arrive_blocked@'):
            if bin_cap.get(v, 0):
                coeff += 1.00 * math.log1p(abs(bin_cap[v]))
                reason.append(f'{v}输入缓冲扩容直接缓解到达阻塞')
            if machines.get(v, 0):
                coeff += 0.40 * math.log1p(abs(machines[v]))
                reason.append(f'{v}机器扩容帮助消化输入缓冲')
        elif g.startswith('tr_arrive_enqueue@'):
            # Arrival-enqueue can be a risk signature if it pushes flow into an overloaded downstream stage.
            if machines.get(v, 0):
                coeff += 0.35 * math.log1p(abs(machines[v]))
                reason.append(f'{v}机器扩容吸收进入下游的风险流')
            if bin_cap.get(v, 0):
                coeff += 0.10 * math.log1p(abs(bin_cap[v]))
                reason.append(f'{v}输入缓冲扩容降低到达瞬时拥塞')
        elif g.startswith('tr_phase_internal@'):
            if agv:
                coeff += 0.45 * math.log1p(abs(agv))
                reason.append('AGV扩容缓解运输系统占用压力')
            if bout_cap.get(u, 0):
                coeff += 0.15 * math.log1p(abs(bout_cap[u]))
                reason.append(f'{u}输出缓冲扩容改善运输释放节奏')
    # Stage-rank scaling: actions on primary bottleneck get a mild bump.
    primary = str(structural_summary.get('primary_bottleneck_name', ''))
    if primary and (primary in machines or primary in bin_cap or primary in bout_cap):
        coeff *= 1.10
    return float(max(0.0, coeff)), '; '.join(reason)


def _score_action_by_doob(apply: dict[str, Any], group_rows: list[dict[str, Any]], structural_summary: dict[str, Any], dg: dict[str, Any]) -> dict[str, Any]:
    top_n = int(dg.get('max_group_attribution_per_action', 8))
    positive_only = bool(dg.get('positive_drift_only', True))
    details: list[dict[str, Any]] = []
    benefit = 0.0
    penalty = 0.0
    raw_alignment = 0.0
    for r in group_rows:
        if not r.get('stable_for_design', False):
            continue
        net = float(r['net_risk_drift_mass'])
        pos = float(r['positive_risk_drift_mass'])
        support = float(r['support_exposure_mass'])
        if positive_only and net <= 0.0 and pos <= 0.0:
            continue
        eff, why = _effect_on_group(apply, str(r['group']), structural_summary)
        if eff <= 0.0:
            continue
        # Relief is meaningful mainly for positive risk drift mass.  If a group has
        # negative net drift, relieving it can remove a protective transition, so we
        # count it as a small penalty.
        risk_mass = max(0.0, net) + 0.5 * max(0.0, pos)
        b = eff * risk_mass * (1.0 + math.log1p(max(0.0, support)))
        p = eff * max(0.0, -net) * 0.25
        benefit += b
        penalty += p
        raw_alignment += eff * abs(net)
        if b > 0.0 or p > 0.0:
            details.append({
                'group': str(r['group']),
                'effect': float(eff),
                'reason': why,
                'support_exposure_mass': float(support),
                'net_risk_drift_mass': float(net),
                'positive_risk_drift_mass': float(pos),
                'mean_delta': float(r['mean_delta']),
                'delta_generator_drift_proxy': float(-(b - p)),
                'benefit_contribution': float(b),
                'penalty_contribution': float(p),
            })
    details.sort(key=lambda x: x['benefit_contribution'] - x['penalty_contribution'], reverse=True)
    generator_response = float(-(benefit - penalty))
    return {
        'doob_generator_response_proxy': generator_response,
        'doob_benefit': float(max(0.0, -generator_response)),
        'doob_penalty': float(max(0.0, generator_response)),
        'doob_raw_alignment_score': float(raw_alignment),
        'main_reduced_groups': details[:top_n],
    }


def _pareto_prune(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    pruned = 0
    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        # Smaller conservative generator delta is better; lower cost is better.
        da = _ranking_delta(a)
        db = _ranking_delta(b)
        ca = _safe_float(a.get('cost', 0.0))
        cb = _safe_float(b.get('cost', 0.0))
        return (da <= db + 1e-12 and ca <= cb + 1e-12 and (da < db - 1e-12 or ca < cb - 1e-12))
    for row in sorted(rows, key=lambda r: (_ranking_delta(r), float(r['cost']))):
        if any(dominates(k, row) for k in kept):
            pruned += 1
            continue
        kept = [k for k in kept if not dominates(row, k)]
        kept.append(row)
    kept.sort(key=lambda r: (_ranking_delta(r), float(r['cost'])))
    return kept, pruned


def _interpret_action(row: dict[str, Any]) -> str:
    groups = row.get('main_reduced_groups') or []
    if not groups:
        return '未找到稳定 Doob 支持组；该动作主要由结构/failure-geometry proxy 保留。'
    top = str(groups[0].get('group', ''))
    if top.startswith('tr_arrive_blocked@'):
        return '主要缓解运输到达阻塞与下游输入容量不足之间的传播链。'
    if top.startswith('proc_complete_blocked@'):
        return '主要缓解加工完成后输出暂存受限导致的上游机器阻塞。'
    if top.startswith('tr_phase_internal@'):
        return '主要缓解运输系统占用和跨岛搬运链路压力。'
    if top.startswith('proc_'):
        return '主要缓解加工资源面上的风险漂移。'
    return '缓解 Doob 风险漂移最大的局部事件组。'


def summarize_doob_guidance(doob_report: dict[str, Any] | None, structural_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    if not doob_report or not bool(doob_report.get('enabled', False)):
        return {'enabled': False, 'status': 'no_doob_report'}
    if str(doob_report.get('status', '')).startswith('ok') is False:
        return {'enabled': True, 'status': str(doob_report.get('status', 'unknown'))}
    primary = None if structural_summary is None else structural_summary.get('primary_bottleneck_name')
    rows = list(doob_report.get('group_tilts', []))
    aligned = [r for r in rows if primary and str(primary) in str(r.get('group', ''))]
    aligned.sort(key=lambda r: abs(_safe_float(r.get('net_risk_drift_mass', 0.0))), reverse=True)
    return {
        'enabled': True,
        'status': 'ok',
        'solver_mode': doob_report.get('mode'),
        'risk_weight_mode': doob_report.get('risk_weight_mode'),
        'risk_temperature': doob_report.get('risk_temperature'),
        'interpretation': 'positive failure-oriented Doob generator drift means the event group is amplified in risk-weighted paths. Actions should be scored by the induced generator-risk response, not by direct string matching.',
        'primary_bottleneck': primary,
        'primary_aligned_groups_by_net_drift': aligned[:8],
        'top_positive_drift_groups': sorted(rows, key=lambda r: _safe_float(r.get('net_risk_drift_mass', 0.0)), reverse=True)[:10],
        'top_negative_drift_groups': sorted(rows, key=lambda r: _safe_float(r.get('net_risk_drift_mass', 0.0)))[:10],
    }


def run_doob_design_guidance(cfg: dict, params, structural_summary: dict, doob_report: dict | None, failure_geometry_report: dict | None = None, path_tapes: Any | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    dg = deepcopy(cfg.get('doob_screening', cfg.get('doob_design_guidance', {})))
    if not bool(dg.get('enable', False)):
        return {'enabled': False, 'status': 'disabled'}
    use_lgbm_primary = _lgbm_primary_enabled(cfg, dg)
    doob_ok = bool(doob_report and str(doob_report.get('status', '')).startswith('ok'))
    if (not doob_ok) and (not use_lgbm_primary):
        return {'enabled': True, 'status': 'skipped_no_valid_doob_report'}
    failure_geometry_report = failure_geometry_report or {}
    print('[Doob-Guidance] building confidence gate and stable group table ...')
    gate = _confidence_gate(doob_report, dg) if doob_ok else {
        'level': 'low',
        'allow_doob_primary_scoring': False,
        'force_doob_primary_scoring': False,
        'reasons': ['doob_report_unavailable_or_invalid'],
        'risk_weight_ess': 0.0,
        'required_ess': float(dg.get('min_ess_abs', 500.0)),
        'objective_val': None,
        'min_validation_objective': float(dg.get('min_validation_objective', -1e-3)),
        'max_abs_delta': None,
        'max_abs_delta_allowed': float(dg.get('max_abs_delta_allowed', 3.0)),
        'successor_mode_exact': False,
        'optimizer_success': False,
    }
    groups = _group_rows(doob_report, dg) if doob_ok else []
    stable_groups = [g for g in groups if g.get('stable_for_design', False)]
    if (not groups) and (not use_lgbm_primary):
        return {'enabled': True, 'status': 'skipped_empty_group_tilts', 'doob_confidence_gate': gate}
    print(f"[Doob-Guidance] confidence={gate['level']} allow_primary={gate['allow_doob_primary_scoring']} ESS={gate['risk_weight_ess']:.1f}/{gate['required_ess']:.1f} stable_groups={len(stable_groups)}/{len(groups)}")
    print('[Doob-Guidance] generating mechanism-aware atomic and graph-neighborhood candidates ...')
    candidates, gen_summary = _mechanism_candidate_actions(cfg, structural_summary, failure_geometry_report, dg)
    print(f"[Doob-Guidance] generated_candidates={len(candidates)} top_stages={gen_summary.get('top_stages')} top_edges={gen_summary.get('top_edges')}")
    rows: list[dict[str, Any]] = []
    if use_lgbm_primary:
        print('[Doob-Guidance] LightGBM surrogate is configured as the primary learned guidance model.')
        lgbm_report = _lgbm_primary_guidance_report(
            cfg=cfg,
            structural_summary=structural_summary,
            candidates=candidates,
            gen_summary=gen_summary,
            gate=gate,
            groups=groups,
            stable_groups=stable_groups,
            dg=dg,
            path_tapes=path_tapes,
            t0=t0,
        )
        if lgbm_report is not None:
            return lgbm_report
        print('[Doob-Guidance] LightGBM surrogate scoring unavailable; falling back to Doob/structural flow.')
    use_doob_primary = bool(gate.get('allow_doob_primary_scoring', False))
    if not use_doob_primary:
        print(f"[Doob-Guidance] skipping exact Doob action scoring because confidence gate failed: {gate.get('reasons', [])}")
        lgbm_path_risk = _try_lgbm_path_risk(path_tapes, cfg)
        if lgbm_path_risk is not None:
            print(f'[Doob-Guidance] LightGBM surrogate path risk={lgbm_path_risk:.4f} (used as doob_screening_score fallback)')
        for action in candidates:
            apply = dict(action.get('apply', {}))
            rel = float(structural_relevance(apply, structural_summary))
            surrogate_score = float(lgbm_path_risk * rel) if lgbm_path_risk is not None else None
            rows.append({
                'name': str(action.get('name', _action_name(apply))),
                'cost': float(action.get('cost', 1.0)),
                'source': str(action.get('source', 'unknown')),
                'generation_reason': str(action.get('generation_reason', '')),
                'benchmark_reference': bool(action.get('benchmark_reference', False)),
                'benchmark_reason': str(action.get('benchmark_reason', '')),
                'apply': deepcopy(apply),
                'is_atomic_action': bool(is_atomic_action(apply)),
                'action_magnitude': float(action_magnitude(apply)),
                'structural_relevance': rel,
                'doob_screening_score': surrogate_score,
                'lgbm_path_risk': lgbm_path_risk,
                'guidance_mode': 'lgbm_surrogate_path_risk' if lgbm_path_risk is not None else 'doob_confidence_gate_failed_mechanism_candidate_only',
                'risk_mechanism_interpretation': 'LightGBM surrogate path-level shortfall risk, weighted by structural relevance of action.' if lgbm_path_risk is not None else 'Doob validation/ESS/delta diagnostics failed the primary-scoring gate; candidate is retained only as a physical mechanism candidate.',
            })
        if lgbm_path_risk is not None:
            rows.sort(key=lambda r: (-float(r.get('doob_screening_score') or 0.0), float(r.get('cost', 0.0))))
            ranking_fields = ['doob_screening_score', 'cost']
        else:
            rows.sort(key=lambda r: (-float(r.get('structural_relevance', 0.0)), float(r.get('cost', 0.0))))
            ranking_fields = ['structural_relevance', 'cost']
        k = int(dg.get('use_doob_top_k', dg.get('report_top_actions', 10)))
        top = [r for r in rows if float(r.get('action_magnitude', 0.0)) > 0.0][:max(1, min(k, len(rows)))]
        return {
            'enabled': True,
            'status': 'skipped_low_confidence_doob_report',
            'screening_mode': 'lgbm_surrogate_path_risk' if lgbm_path_risk is not None else 'mechanism_candidates_only_confidence_gate_failed',
            'doob_diagnostics_only': gate,
            'doob_used_for_scoring': False,
            'lgbm_surrogate_path_risk': lgbm_path_risk,
            'stable_group_summary': {
                'group_count_total': int(len(groups)),
                'stable_group_count': int(len(stable_groups)),
                'stable_groups_top': stable_groups[:int(dg.get('top_group_count', 8))],
            },
            'candidate_generation_summary': gen_summary,
            'top_groups_used': stable_groups[:int(dg.get('top_group_count', 8))],
            'action_guidance': rows,
            'benchmark_actions': [r for r in rows if bool(r.get('benchmark_reference', False))],
            'recommended_actions': top,
            'screening_summary': {
                'candidate_count_total': len(candidates),
                'candidate_count_after_pareto': len(rows),
                'pareto_pruned_count': 0,
                'returned_top_k': len(top),
                'ranking_fields': ranking_fields,
                'diagnostics_are_gates': True,
                'skip_reason': list(gate.get('reasons', [])),
            },
            'theory_note': 'Doob exact action scoring was skipped; LightGBM surrogate path-level shortfall risk used as fallback ranking signal.' if lgbm_path_risk is not None else 'Doob exact action scoring was skipped because the fitted potential did not pass validation/ESS/delta quality gates. Mechanism candidates remain available for structural fallback screening.',
            'timing': {'elapsed_sec': float(time.perf_counter() - t0)},
        }
    print('[Doob-Guidance] exact local-generator finite-difference scoring is enabled after confidence gate passed.')
    force_primary = bool(dg.get('force_doob_primary_scoring', False))
    try:
        exact_map = evaluate_exact_action_response(params=params, cfg=cfg, path_tapes=path_tapes, actions=candidates, doob_report=doob_report, structural_summary=structural_summary) if path_tapes is not None else {}
    except Exception as e:
        if force_primary:
            raise
        exact_map = {}
        exact_error = str(e)
    else:
        exact_error = ''
    if (not exact_map) or all(int(v.get('evaluated_slices', 0)) <= 0 for v in exact_map.values()):
        if force_primary:
            raise RuntimeError('Doob-primary scoring was requested but exact action scoring returned no evaluated slices.')
        # Keep mechanism candidates visible instead of returning an empty guidance
        # table, but mark the experiment as not Doob-scored.
        fallback_rows = []
        for action in candidates:
            apply = dict(action.get('apply', {}))
            rel = float(structural_relevance(apply, structural_summary))
            fallback_rows.append({
                'action_id': str(action.get('id', '')),
                'name': str(action.get('name', _action_name(apply))),
                'cost': float(action.get('cost', 1.0)),
                'source': str(action.get('source', 'unknown')),
                'generation_reason': str(action.get('generation_reason', '')),
                'benchmark_reference': bool(action.get('benchmark_reference', False)),
                'benchmark_reason': str(action.get('benchmark_reason', '')),
                'apply': deepcopy(apply),
                'is_atomic_action': bool(is_atomic_action(apply)),
                'action_magnitude': float(action_magnitude(apply)),
                'structural_relevance': rel,
                'doob_screening_score': None,
                'guidance_mode': 'exact_doob_scoring_unavailable_mechanism_candidate_only',
                'risk_mechanism_interpretation': 'Doob h-critic passed diagnostics, but exact Delta-L-h action scoring returned no usable compact-state contexts. Candidate is retained only for structural/benchmark fallback.',
            })
        fallback_rows.sort(key=lambda r: (-float(r.get('structural_relevance', 0.0)), float(r.get('cost', 0.0))))
        k = int(dg.get('use_doob_top_k', dg.get('report_top_actions', 10)))
        top = [r for r in fallback_rows if float(r.get('action_magnitude', 0.0)) > 0.0][:max(1, min(k, len(fallback_rows)))]
        return {
            'enabled': True,
            'status': 'exact_scoring_unavailable_mechanism_fallback',
            'screening_mode': 'mechanism_candidates_only_exact_doob_unavailable',
            'doob_diagnostics_only': gate,
            'doob_used_for_scoring': False,
            'exact_action_error': exact_error,
            'candidate_generation_summary': gen_summary,
            'recommended_actions': top,
            'action_guidance': fallback_rows,
            'screening_summary': {
                'candidate_count_total': len(candidates),
                'candidate_count_after_pareto': len(fallback_rows),
                'pareto_pruned_count': 0,
                'returned_top_k': len(top),
                'ranking_fields': ['structural_relevance', 'cost'],
                'exact_doob_primary_ranking': False,
                'skip_reason': ['exact_action_scoring_returned_no_evaluated_slices'],
            },
            'theory_note': 'Exact Delta-L-h scoring did not produce usable slice evaluations. This run is not valid as a Doob-primary action-ranking experiment unless force_doob_primary_scoring=True passes.',
        }
    for idx, action in enumerate(candidates, start=1):
        if idx == 1 or idx % max(1, int(dg.get('progress_every_actions', 20))) == 0 or idx == len(candidates):
            print(f'[Doob-Guidance] assembling exact action row {idx}/{len(candidates)} ...')
        apply = dict(action.get('apply', {}))
        key = _canonical_apply(apply)
        ex = exact_map.get(key)
        if not ex or int(ex.get('evaluated_slices', 0)) <= 0:
            continue
        cost = float(action.get('cost', 1.0))
        score_fields = canonical_exact_action_score_fields(ex)
        delta_exact = float(score_fields['doob_generator_delta_exact'])
        total_delta_exact = float(score_fields['doob_local_response_exact'])
        robust_delta = float(score_fields['doob_local_response_robust'])
        benefit_exact = _safe_float(ex.get('doob_benefit_exact', -delta_exact))
        benefit_total_exact = float(-total_delta_exact)
        benefit_per_cost = float(benefit_exact / (cost + 1e-9))
        benefit_total_per_cost = float(benefit_total_exact / (cost + 1e-9))
        robust_benefit = float(max(0.0, -robust_delta))
        robust_benefit_per_cost = float(robust_benefit / (cost + 1e-9))
        row = {
            'action_id': str(action.get('id', '')),
            'name': str(action.get('name', _action_name(apply))),
            'cost': cost,
            'source': str(action.get('source', 'unknown')),
            'generation_reason': str(action.get('generation_reason', '')),
            'benchmark_reference': bool(action.get('benchmark_reference', False)),
            'benchmark_reason': str(action.get('benchmark_reason', '')),
            'apply': deepcopy(apply),
            'is_atomic_action': bool(is_atomic_action(apply)),
            'action_magnitude': float(action_magnitude(apply)),
            'structural_relevance': float(structural_relevance(apply, structural_summary)),
            'screening_rank_key': robust_delta,
            **score_fields,
            'doob_screening_score': robust_benefit,
            'doob_screening_score_raw': float(-delta_exact),
            'doob_benefit_exact': benefit_exact,
            'doob_mechanism_score_exact': benefit_total_exact,
            'doob_benefit_per_cost_exact': benefit_per_cost,
            'doob_mechanism_score_per_cost_exact': benefit_total_per_cost,
            'doob_benefit_robust': robust_benefit,
            'doob_benefit_per_cost_robust': robust_benefit_per_cost,
            'baseline_gamma_dt_sum': _safe_float(ex.get('baseline_gamma_dt_sum', 0.0)),
            'candidate_gamma_dt_sum': _safe_float(ex.get('candidate_gamma_dt_sum', 0.0)),
            'baseline_precompute_sec': _safe_float(ex.get('baseline_precompute_sec', 0.0)),
            'baseline_precompute_errors': int(ex.get('baseline_precompute_errors', 0) or 0),
            'evaluated_slices': int(ex.get('evaluated_slices', 0)),
            'exact_slice_refs_hash': str(ex.get('exact_slice_refs_hash', '')),
            'exact_scoring_errors': int(ex.get('errors', 0)),
            'top_event_contributions': ex.get('top_event_contributions', []),
            'bootstrap': ex.get('bootstrap', {}),
            'bootstrap_local_response': ex.get('bootstrap_local_response', {}),
            'bootstrap_closure_delta': ex.get('bootstrap_closure_delta', {}),
            'compact_state_reconstruction_diagnostics': ex.get('compact_state_reconstruction_diagnostics', {}),
            'guidance_mode': 'candidate_minus_baseline_closure_delta_plus_exact_local_generator',
            'risk_mechanism_interpretation': 'doob_local_response = (V_candidate - V_baseline) + generator_delta; smaller is better and doob_mechanism_score is its negative.',
            # Legacy/proxy fields retained only for backward-compatible consumers; not used for ranking.
            'failure_proxy_score': 0.0,
            'response_score': 0.0,
            'doob_supporting_groups': ex.get('top_event_contributions', []),
            'main_reduced_groups': ex.get('top_event_contributions', []),
        }
        rows.append(row)
    benchmark_rows = [r for r in rows if str(r.get('source','')) == 'benchmark_action' or bool(r.get('benchmark_reference', False))]
    baseline_rows = [r for r in rows if float(r.get('action_magnitude', 0.0)) <= 0.0]
    design_rows = [r for r in rows if float(r.get('action_magnitude', 0.0)) > 0.0]
    if bool(dg.get('disable_pareto_pruning', False)):
        design_rows = sorted(design_rows, key=lambda r: (_ranking_delta(r), float(r.get('cost', 0.0))))
        pruned = 0
    else:
        design_rows, pruned = _pareto_prune(design_rows)
    rows = baseline_rows + design_rows
    k = int(dg.get('use_doob_top_k', dg.get('report_top_actions', 10)))
    top = design_rows[:max(1, min(k, len(design_rows)))] if design_rows else []
    print(f'[Doob-Guidance] Pareto-pruned={pruned}, returned_top={len(top)}, elapsed={time.perf_counter()-t0:.2f}s')
    if top:
        print('[Doob-Guidance] Top recommended actions:')
        for i, a in enumerate(top[:min(8, len(top))], start=1):
            print(f"  #{i}: {a.get('name')} | local_robust={_ranking_delta(a):.6g} | local_raw={float(a.get('doob_local_response_exact', a.get('doob_generator_delta_exact',0.0))):.6g} | gen_only={float(a.get('doob_generator_delta_exact',0.0)):.6g} | closure_delta={float(a.get('doob_closure_value_delta',0.0)):.6g} | cost={float(a.get('cost',0.0)):.4g} | slices={int(a.get('evaluated_slices',0))}")
    return {
        'enabled': True,
        'status': 'ok',
        'screening_mode': 'candidate_minus_baseline_closure_delta_plus_exact_local_generator',
        'doob_diagnostics_only': gate,
        'doob_used_for_scoring': True,
        'stable_group_summary': {
            'group_count_total': int(len(groups)),
            'stable_group_count': int(len(stable_groups)),
            'stable_groups_top': stable_groups[:int(dg.get('top_group_count', 8))],
        },
        'candidate_generation_summary': gen_summary,
        'top_groups_used': stable_groups[:int(dg.get('top_group_count', 8))],
        'action_guidance': rows,
        'benchmark_actions': sorted(benchmark_rows, key=lambda r: (_ranking_delta(r), float(r.get('cost', 0.0)))),
        'recommended_actions': top,
        'screening_summary': {
            'candidate_count_total': len(candidates),
            'candidate_count_after_pareto': len(rows),
            'pareto_pruned_count': int(pruned),
            'returned_top_k': len(top),
            'ranking_fields': ['doob_local_response_robust', 'doob_local_response_exact', 'doob_generator_delta_robust', 'cost'],
            'diagnostics_are_gates': True,
        },
        'theory_note': 'Actions are scored by candidate-minus-baseline closure value delta plus exact local generator finite differences. Recommendations use the bootstrap p95 upper confidence local response when available; generator-only and closure-only components remain reported for audit.',
        'timing': {'elapsed_sec': float(time.perf_counter() - t0)},
    }
