
"""统一路径库采集与派生摘要。

Phase A 重构目标：
- 主仿真与路径空间层共享同一批 PH-CTMC 路径；
- 一次采样同时产出风险统计、state snapshot bank 与 raw path tapes；
- 后续 auto-regime / gap-selection / pathspace ELBO 均在同一路径库上离线完成。
"""

from __future__ import annotations

from typing import Any
import numpy as np

from .parallel_runner import run_simulation_batch
from .path_tape import path_tape_count
from .regime_features import build_auto_regime_feature_order


def build_unified_path_bank_spec(params, cfg_ps: dict[str, Any]) -> dict[str, Any]:
    configured_feature_names = cfg_ps.get('feature_names')
    feature_names = list(
        build_auto_regime_feature_order(params, cfg_ps)
        if configured_feature_names is None
        else configured_feature_names
    )
    return {
        'mode': 'regime_discovery_state_bank',
        'record_path_tapes': True,
        'record_doob_successors': bool(cfg_ps.get('record_doob_successors', True)),
        'record_doob_transition_tape': bool(cfg_ps.get('record_doob_transition_tape', cfg_ps.get('record_doob_successors', True))),
        'doob_successor_mode': str(cfg_ps.get('doob_successor_mode', 'exact_event_csr_debug')),
        'doob_successor_stride': int(cfg_ps.get('doob_successor_stride', 1)),
        'doob_successor_record_prob': float(cfg_ps.get('doob_successor_record_prob', 0.0)),
        'doob_max_successor_slices_per_path': int(cfg_ps.get('doob_max_successor_slices_per_path', 220)),
        'doob_min_slice_dt': float(cfg_ps.get('doob_min_slice_dt', 1e-9)),
        'record_doob_state_payload': bool(cfg_ps.get('record_doob_state_payload', cfg_ps.get('record_doob_action_state', False))),
        'record_doob_compact_action_state': bool(cfg_ps.get('record_doob_compact_action_state', True)),
        'record_doob_short_trajectory_state': bool(cfg_ps.get('record_doob_short_trajectory_state', False)),
        'doob_short_trajectory_block_length': int(cfg_ps.get('doob_short_trajectory_block_length', 0)),
        'doob_short_trajectory_target_fractions': list(cfg_ps.get('doob_short_trajectory_target_fractions', [])),
        'require_full_successor_state': bool(cfg_ps.get('require_full_successor_state', False)),
        'doob_information_structure': str(cfg_ps.get('doob_information_structure', 'conditioned_calendar')),
        'doob_successors_on_short_trajectory_state': bool(cfg_ps.get('doob_successors_on_short_trajectory_state', False)),
        'feature_names': feature_names,
        'near_due_window_min': float(cfg_ps.get('near_due_window_min', 20.0)),
        'snapshot_stride': int(cfg_ps.get('snapshot_stride', 2)),
        'max_snapshots_per_rep': int(cfg_ps.get('max_snapshots_per_rep', 256)),
        'failure_weight': float(cfg_ps.get('failure_weight', 3.0)),
        'due_pressure_weight': float(cfg_ps.get('due_pressure_weight', 0.6)),
        'stage_load_weight': float(cfg_ps.get('stage_load_weight', 0.4)),
        'transport_load_weight': float(cfg_ps.get('transport_load_weight', 0.25)),
    }


def collect_unified_path_bank(
    params,
    cfg_ps: dict[str, Any],
    *,
    n_rep: int,
    tau_min: float,
    seed: int,
    execution_cfg: dict[str, Any] | None = None,
    section_name: str = 'Unified primary path bank',
) -> dict[str, Any]:
    spec = build_unified_path_bank_spec(params, cfg_ps)
    sim_res = run_simulation_batch(
        params=params,
        tau_min=float(tau_min),
        n_rep=int(n_rep),
        base_seed=int(seed),
        feature_spec=None,
        pathspace_spec=spec,
        execution_cfg=params.execution if execution_cfg is None else execution_cfg,
        section_name=section_name,
    )
    return {
        'spec': spec,
        'succ': np.asarray(sim_res['succ'], dtype=np.uint8),
        'shortfall': np.asarray(sim_res['shortfall'], dtype=np.float32),
        'lateness': np.asarray(sim_res['lateness'], dtype=np.float32),
        'util_stage': np.asarray(sim_res['util_stage'], dtype=np.float32),
        'util_agv': np.asarray(sim_res['util_agv'], dtype=np.float32),
        'block_sum': np.asarray(sim_res['block_sum'], dtype=np.float32),
        'avg_W': np.asarray(sim_res['avg_W'], dtype=np.float32),
        'state_features': None if sim_res['pathspace_state_features'] is None else np.asarray(sim_res['pathspace_state_features'], dtype=np.float32),
        'state_weights': None if sim_res['pathspace_state_weights'] is None else np.asarray(sim_res['pathspace_state_weights'], dtype=np.float32),
        'state_feature_order': list(sim_res.get('pathspace_state_feature_order') or feature_names_from_spec(spec)),
        'path_tapes': sim_res.get('pathspace_path_tapes') or [],
        'timing': dict(sim_res.get('timing', {})),
    }


def feature_names_from_spec(spec: dict[str, Any]) -> list[str]:
    return list(spec.get('feature_names', []))


def summarize_primary_bank(primary_bank: dict[str, Any]) -> dict[str, Any]:
    succ = np.asarray(primary_bank['succ'], dtype=int)
    shortfall = np.asarray(primary_bank['shortfall'], dtype=int)
    lateness = np.asarray(primary_bank['lateness'], dtype=float)
    util_stage = np.asarray(primary_bank['util_stage'], dtype=float)
    util_agv = np.asarray(primary_bank['util_agv'], dtype=float)
    block_sum = np.asarray(primary_bank['block_sum'], dtype=float)
    avg_W = np.asarray(primary_bank['avg_W'], dtype=float)
    return {
        'n_rep': int(succ.size),
        'p_success_hat': float(np.mean(succ)) if succ.size else 0.0,
        'shortfall_mean': float(np.mean(shortfall)) if shortfall.size else 0.0,
        'lateness_mean': float(np.mean(lateness)) if lateness.size else 0.0,
        'lateness_p95': float(np.quantile(lateness, 0.95)) if lateness.size else 0.0,
        'util_stage_mean': util_stage.mean(axis=0).tolist() if util_stage.size else [],
        'util_agv_mean': float(util_agv.mean()) if util_agv.size else 0.0,
        'block_sum_mean': block_sum.mean(axis=0).tolist() if block_sum.size else [],
        'avg_W_mean': avg_W.mean(axis=0).tolist() if avg_W.size else [],
        'state_snapshot_count': int(0 if primary_bank.get('state_features') is None else primary_bank['state_features'].shape[0]),
        'path_tape_count': int(path_tape_count(primary_bank.get('path_tapes'))),
    }
