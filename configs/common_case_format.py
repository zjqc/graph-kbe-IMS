"""Shared configuration utilities for manufacturing-island cases.

All public case files use the same format:

    CASE_ID
    CASE_OPTIONS
    _BASE_CONFIG
    get_config(...)
    CONFIG

Only _BASE_CONFIG changes across cases.  This file centralizes phase/smoke/profile
logic and all switch defaults so that eta/Doob screening options have identical
names and semantics in every case.
"""

from __future__ import annotations

from copy import deepcopy


def _deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = deepcopy(v)
    return dst


def ensure_common_switches(cfg: dict) -> dict:
    cfg.setdefault('runtime_report', {})
    cfg['runtime_report'].update({
        'stream_report_json': True,
        'separate_progress_file': False,
        'report_filename': 'report.json',
        'write_after_each_module': True,
    })

    cfg.setdefault('pathspace_variational', {})
    cfg['pathspace_variational'].setdefault('enable', True)
    cfg['pathspace_variational'].setdefault('mode', 'auto_regime_event_kernel')
    cfg['pathspace_variational'].setdefault('reuse_primary_path_bank', True)
    cfg['pathspace_variational'].setdefault('record_doob_successors', True)
    cfg['pathspace_variational'].setdefault('record_doob_transition_tape', True)
    cfg['pathspace_variational'].setdefault('doob_successor_mode', 'exact_event_csr_debug')
    cfg['pathspace_variational'].setdefault('doob_successor_stride', 1)
    cfg['pathspace_variational'].setdefault('doob_successor_record_prob', 0.0025)
    cfg['pathspace_variational'].setdefault('doob_max_successor_slices_per_path', 12)
    cfg['pathspace_variational'].setdefault('doob_min_slice_dt', 1e-9)
    cfg['pathspace_variational'].setdefault('record_doob_state_payload', False)
    cfg['pathspace_variational'].setdefault('record_doob_compact_action_state', True)
    cfg['pathspace_variational'].setdefault('skip_eta_fit', True)
    cfg['pathspace_variational'].setdefault('compute_device', 'cpu')
    cfg['pathspace_variational'].setdefault('eta_return_best_seen', True)
    cfg['pathspace_variational'].setdefault('eta_diagnose_grad', True)

    cfg.setdefault('eta_variational', {})
    cfg['eta_variational'].setdefault('enable', False)

    cfg.setdefault('doob_variational', {})
    _deep_update(cfg['doob_variational'], {
        'enable': bool(cfg['doob_variational'].get('enable', True)),
        'use_exact_successors': True,
        'risk_weight_mode': cfg['doob_variational'].get('risk_weight_mode', 'failure_shortfall'),
        'risk_temperature_list': cfg['doob_variational'].get('risk_temperature_list', [0.25, 0.5, 1.0, float(cfg['doob_variational'].get('risk_temperature', 2.0))]),
        'optimizer': 'AdamW',
        'potential_model': cfg['doob_variational'].get('potential_model', 'gnn'),
        'fallback_to_linear_on_bad_gnn_validation': bool(cfg['doob_variational'].get('fallback_to_linear_on_bad_gnn_validation', True)),
        'augment_failure_geometry_features': bool(cfg['doob_variational'].get('augment_failure_geometry_features', True)),
        'require_realized_event': bool(cfg['doob_variational'].get('require_realized_event', True)),
        'numerical_exp_clip': float(cfg['doob_variational'].get('numerical_exp_clip', cfg['doob_variational'].get('exp_clip', 12.0))),
        'theta_bound': float(cfg['doob_variational'].get('theta_bound', 8.0)),
        'augment_graph_interaction_features': bool(cfg['doob_variational'].get('augment_graph_interaction_features', False)),
        'interaction_features': cfg['doob_variational'].get('interaction_features', {'augment_graph_interactions': False}),
        'gnn': cfg['doob_variational'].get('gnn', {'hidden_dim': 48, 'message_steps': 2, 'epochs': 80, 'batch_rows': 512, 'lr': 3e-4, 'weight_decay': 1e-4, 'dropout': 0.05, 'early_stopping': True, 'patience': 10, 'early_stop_eval_every': 5}),
    })
    cfg['doob_variational'].setdefault('gnn', {})
    cfg['doob_variational']['gnn'].setdefault('objective_scale', 'auto')
    cfg['doob_variational']['gnn'].setdefault('min_usable_val_objective', 0.0)
    cfg['doob_variational']['gnn'].setdefault('min_usable_val_objective_per_row', 0.0)
    cfg['doob_variational']['gnn'].setdefault('residual_scale', 0.25)
    cfg['doob_variational']['gnn'].setdefault('use_layer_norm', True)
    cfg['doob_variational']['gnn'].setdefault('output_scale', 0.0)
    cfg['doob_variational']['gnn'].setdefault('delta_l2_reg', 0.0)
    cfg['doob_variational']['gnn'].setdefault('terminal_anchor_weight', 1e-4)
    cfg['doob_variational']['gnn'].setdefault('terminal_time_power', 2.0)
    cfg['doob_variational']['gnn'].setdefault('terminal_time_floor', 0.05)
    cfg['doob_variational']['gnn'].setdefault('generator_residual_reg', 1e-5)
    cfg['doob_variational']['gnn'].setdefault('delta_excess_reg', 1e-4)
    cfg['doob_variational']['gnn'].setdefault('delta_excess_threshold', 0.75)
    cfg['doob_variational']['gnn'].setdefault('early_stop_min_delta', 1e-8)
    cfg['doob_variational']['gnn'].setdefault('min_epochs_before_early_stop', max(10, int(cfg['doob_variational']['gnn'].get('patience', 10)) * int(cfg['doob_variational']['gnn'].get('early_stop_eval_every', 5))))

    cfg.setdefault('design_guidance', {})
    cfg['design_guidance'].setdefault('enable', False)
    cfg['design_guidance'].setdefault('enable_eta_guidance', False)
    cfg['design_guidance'].setdefault('force_eta_guidance', False)
    cfg['design_guidance'].setdefault('merge_existing_actions', True)

    cfg.setdefault('doob_screening', {})
    cfg['doob_screening'].setdefault('enable', True)
    cfg['doob_screening'].setdefault('merge_existing_actions', True)
    cfg['doob_screening'].setdefault('report_top_actions', 12)
    cfg['doob_screening'].setdefault('exact_action_max_slices', 1200)
    cfg['doob_screening'].setdefault('exact_action_progress_every', 100)
    cfg['doob_screening'].setdefault('exact_action_consistency_checks', True)
    cfg['doob_screening'].setdefault('exact_action_consistency_max_checks', 128)
    cfg['doob_screening'].setdefault('exact_action_bootstrap_reps', 200)
    cfg['doob_screening'].setdefault('closure_value_jump_weight', 1.0)
    cfg['doob_screening'].setdefault('rank_by_closure_plus_generator', True)
    cfg['doob_screening'].setdefault('max_generated_candidates', 0)
    cfg['doob_screening'].setdefault('mechanism_combo_max', 1000000)

    cfg.setdefault('optimization', {})
    cfg['optimization'].setdefault('enable', True)
    cfg['optimization'].setdefault('evaluate_screened_actions', False)
    cfg['optimization'].setdefault('screen_only_mode', not bool(cfg['optimization'].get('evaluate_screened_actions', False)))
    cfg['optimization'].setdefault('eta_screen_weight', 1.0)
    cfg['optimization'].setdefault('doob_screen_weight', 1.0)
    cfg['optimization'].setdefault('response_screen_weight', 0.4)
    cfg['optimization'].setdefault('cost_screen_weight', 0.08)
    cfg['optimization'].setdefault('preserve_benchmark_top_k', 4)

    cfg.setdefault('failure_geometry', {})
    cfg['failure_geometry'].setdefault('enable', True)
    cfg['failure_geometry'].setdefault('gnn_input_policy', 'physical_continuous_only')
    cfg['failure_geometry'].setdefault('diagnostic_fields_as_model_inputs', False)
    cfg['failure_geometry'].setdefault('augment_regime_features', True)
    cfg['failure_geometry'].setdefault('enrich_event_groups', True)

    cfg.setdefault('legacy_duration_elbo', {'enable': False})
    cfg.setdefault('alignment', {})
    cfg['alignment'].setdefault('emit_theory_registry', True)
    cfg['alignment'].setdefault('emit_alignment_index', True)
    cfg['alignment'].setdefault('emit_paper_code_output_alignment', True)
    return cfg


def apply_phase(cfg: dict, phase: str) -> dict:
    ph = str(phase).strip().lower()
    if ph in {'a', 'phasea'}:
        cfg['failure_geometry']['enable'] = False
        cfg['pathspace_variational'].pop('failure_geometry', None)
    elif ph in {'b', 'phaseb'}:
        cfg['failure_geometry']['enable'] = False
        cfg['pathspace_variational'].pop('failure_geometry', None)
        cfg['optimization']['max_eval_actions'] = max(8, int(cfg['optimization'].get('max_eval_actions', 6)))
    elif ph in {'c', 'phasec'}:
        cfg['failure_geometry'].update({'enable': True, 'augment_regime_features': True, 'enrich_event_groups': True})
        cfg['pathspace_variational']['failure_geometry'] = deepcopy(cfg['failure_geometry'])
        cfg['optimization']['max_eval_actions'] = max(8, int(cfg['optimization'].get('max_eval_actions', 6)))
    else:
        cfg['failure_geometry'].update({'enable': True})
        cfg['pathspace_variational']['failure_geometry'] = deepcopy(cfg['failure_geometry'])
    return cfg


def apply_profile(cfg: dict, profile: str) -> dict:
    pf = str(profile or 'production').strip().lower()
    if pf in {'production', 'prod', 'default'}:
        return cfg
    if pf in {'eta_only'}:
        cfg['doob_variational']['enable'] = False
        cfg['doob_screening']['enable'] = False
        cfg['design_guidance']['enable'] = True
        return cfg
    if pf in {'doob_only'}:
        cfg['pathspace_variational']['enable'] = True
        cfg['pathspace_variational']['skip_eta_fit'] = True
        cfg['eta_variational']['enable'] = False
        cfg['design_guidance']['enable'] = False
        cfg['design_guidance']['enable_eta_guidance'] = False
        cfg['design_guidance']['force_eta_guidance'] = False
        cfg['doob_variational']['enable'] = True
        cfg['doob_screening']['enable'] = True
        return cfg
    if pf in {'eta_doob', 'both'}:
        cfg['pathspace_variational']['enable'] = True
        cfg['design_guidance']['enable'] = True
        cfg['doob_variational']['enable'] = True
        cfg['doob_screening']['enable'] = True
        return cfg
    if pf in {'screen_only'}:
        cfg['optimization']['enable'] = True
        cfg['optimization']['evaluate_screened_actions'] = False
        cfg['optimization']['screen_only_mode'] = True
        return cfg
    if pf in {'full_eval', 'evaluate'}:
        cfg['optimization']['enable'] = True
        cfg['optimization']['evaluate_screened_actions'] = True
        cfg['optimization']['screen_only_mode'] = False
        return cfg
    raise ValueError(f'未知 profile: {profile}')


def apply_smoke(cfg: dict) -> dict:
    cfg['analysis']['n_rep'] = 320
    cfg['pathspace_variational']['n_rep_bank'] = 320
    cfg['pathspace_variational']['max_snapshot_total'] = 1200
    cfg['pathspace_variational']['coarse_subset_max'] = 256
    cfg['pathspace_variational']['coarse_top_k'] = 2
    cfg['pathspace_variational']['kmedoids_max_iter'] = 8
    cfg['pathspace_variational']['candidate_restarts_per_k'] = 1
    cfg['pathspace_variational']['max_iter'] = 80
    cfg['pathspace_variational']['eta_debug_path_subset_max'] = 0
    cfg['pathspace_variational']['eta_grad_check_dims'] = 0
    cfg['pathspace_variational']['doob_max_successor_slices_per_path'] = 8
    cfg['pathspace_variational']['doob_successor_stride'] = 1
    cfg['pathspace_variational']['doob_successor_record_prob'] = 0.003
    cfg['doob_variational']['max_fit_slices'] = 30000
    cfg['doob_variational']['max_slices_per_path'] = 80
    cfg['doob_variational']['max_iter'] = 80
    cfg['doob_variational'].setdefault('gnn', {})
    cfg['doob_variational']['gnn']['epochs'] = 3
    cfg['doob_variational']['gnn']['batch_rows'] = 128
    cfg['doob_variational']['gnn']['hidden_dim'] = 32
    cfg['doob_variational']['gnn']['message_steps'] = 2
    cfg['doob_screening']['exact_action_max_slices'] = 60
    cfg['doob_screening']['exact_action_max_actions'] = 20
    cfg['doob_screening']['exact_action_progress_every'] = 10
    cfg['optimization']['evaluate_screened_actions'] = False
    cfg['optimization']['screen_only_mode'] = True
    cfg['optimization']['n_rep_eval'] = 200
    cfg['optimization']['max_eval_actions'] = min(4, int(cfg['optimization'].get('max_eval_actions', 6)))
    return cfg


def build_case_config(base_config: dict, case_options: dict, *, phase: str | None = None, smoke: bool | None = None, profile: str | None = None) -> dict:
    opts = dict(case_options or {})
    phase = opts.get('phase', 'D') if phase is None else phase
    smoke = bool(opts.get('smoke', False) if smoke is None else smoke)
    profile = opts.get('profile', 'production') if profile is None else profile
    cfg = deepcopy(base_config)
    cfg = ensure_common_switches(cfg)
    cfg = apply_phase(cfg, str(phase))
    cfg = apply_profile(cfg, str(profile))
    if smoke:
        cfg = apply_smoke(cfg)
    cfg['case_options_resolved'] = {'phase': str(phase), 'smoke': bool(smoke), 'profile': str(profile)}
    return cfg
