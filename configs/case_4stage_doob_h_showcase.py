"""Doob-calibrated h-learning version of the 4-stage economic design showcase.

Run:
    python run_case.py configs/case_4stage_doob_h_showcase.py artifacts/runs/doob_h_gnn
Smoke:
    python run_case.py "configs/case_4stage_doob_h_showcase.py::smoke=True" artifacts/runs/doob_h_gnn_smoke
"""
from __future__ import annotations

from copy import deepcopy
from configs.case_4stage_doob_showcase import get_config as _get_base_config


def _deep_update(dst: dict, src: dict) -> dict:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _deep_update(dst[key], value)
        else:
            dst[key] = deepcopy(value)
    return dst


def get_config(*, phase: str | None = None, smoke: bool | None = None, profile: str | None = None) -> dict:
    cfg = deepcopy(_get_base_config(phase=phase, smoke=smoke, profile=profile))
    _deep_update(cfg, {
        "case_id": "case_4stage_doob_h_showcase_dag",
        "case_description": "Acyclic 4-stage economic design showcase with projected hybrid-boundary Doob h-learning as primary guidance",
        "learned_risk_model": {
            "primary": "doob_h_gnn_martingale",
            "auxiliary": ["lgbm_surrogate"],
            "final_acceptance_gate": "paired_crn_economic_reliability_design",
            "ablation_models": ["doob_h_mlp", "legacy_v_gnn_doob", "lgbm_surrogate", "heuristics"],
        },
        "doob_variational": {
            "enable": True,
            "train_mode": "doob_h_martingale",
            "potential_model": "doob_h_gnn",
            "use_exact_successors": True,
            "max_fit_slices": 80000,
            "max_slices_per_path": 120,
            "risk_weight_mode": "failure_shortfall",
            "risk_temperature": 1.0,
        },
        "doob_h_learning": {
            "enable": True,
            "train_mode": "doob_h_martingale",
            "potential_model": "doob_h_gnn",
            "hidden_dim": 96,
            "message_steps": 2,
            "n_layers": 2,
            "dropout": 0.05,
            "h_eps": 1e-4,
            "residual_scale": 0.25,
            "use_layer_norm": True,
            "output_scale": 0.0,
            "epochs": 60,
            "warmup_epochs": 12,
            "batch_slices": 1024,
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "lambda_bce": 1.0,
            "lambda_generator": 0.10,
            "lambda_terminal_boundary": 1.0,
            "lambda_interface_consistency": 1.0,
            "lambda_calibration": 5.0,
            "bce_weight_mode": "unweighted",
            "generator_weight_mode": "risk",
            "selection_ece_weight": 0.5,
            "selection_residual_weight": 0.2,
            "selection_calibration_gap_weight": 0.5,
            "grad_clip_norm": 5.0,
            "print_every_epoch": 3,
            "use_cuda": True,
            "eval_residual_max_slices": 4096,
            "group_eval_max_enabled": 300000,
        },
        "lgbm_surrogate": {
            "enable": True,
            "use_as_primary_guidance": False,
            "use_as_teacher": False,
            "artifact_dir": "experiments/results/X1_lgbm_10k",
            "slice_artifact_dir": "experiments/results/X3_slice_auc",
        },
        "doob_screening": {
            "primary_model": "doob_h_martingale",
            "force_doob_primary_scoring": True,
            "min_validation_objective": -1.0,
            "max_abs_delta_allowed": 4.0,
            "allow_buffer_contraction": True,
            "buffer_contraction_steps": [1, 2],
            "min_buffer_capacity": 1,
            "exact_action_max_slices": 1200,
            "exact_action_n_jobs": 12,
            "use_doob_top_k": 12,
            "report_top_actions": 15,
        },
        "runtime_report": {
            "experiment_family": "doob_h_martingale_economic_design",
            "comparison_baseline_output": "artifacts/results/evidence/lgbm_economic_design_20260605",
        },
    })
    if bool(smoke):
        cfg["execution"]["n_jobs"] = min(int(cfg["execution"].get("n_jobs", 54)), 4)
        cfg["execution"]["chunk_size"] = min(int(cfg["execution"].get("chunk_size", 32)), 8)
        cfg["execution"]["path_tape_max_workers"] = min(int(cfg["execution"].get("path_tape_max_workers", 54)), 4)
        cfg["execution"]["path_tape_max_inflight_rep"] = min(int(cfg["execution"].get("path_tape_max_inflight_rep", 108)), 8)
        cfg["execution"]["state_bank_max_workers"] = min(int(cfg["execution"].get("state_bank_max_workers", 54)), 4)
        cfg["execution"]["state_bank_max_inflight_rep"] = min(int(cfg["execution"].get("state_bank_max_inflight_rep", 162)), 12)
        cfg["analysis"]["n_rep"] = min(int(cfg["analysis"].get("n_rep", 2400)), 160)
        cfg["pathspace_variational"]["n_rep_bank"] = cfg["analysis"]["n_rep"]
        cfg["pathspace_variational"]["max_snapshot_total"] = 1200
        cfg["pathspace_variational"]["doob_successor_record_prob"] = 0.02
        cfg["pathspace_variational"]["doob_max_successor_slices_per_path"] = 8
        cfg["doob_variational"]["max_fit_slices"] = 6000
        cfg["doob_variational"]["max_slices_per_path"] = 40
        cfg["doob_h_learning"]["epochs"] = 6
        cfg["doob_h_learning"]["warmup_epochs"] = 2
        cfg["doob_h_learning"]["batch_slices"] = 256
        cfg["doob_h_learning"]["hidden_dim"] = 48
        cfg["doob_h_learning"]["message_steps"] = 1
        cfg["doob_h_learning"]["n_layers"] = 2
        cfg["doob_h_learning"]["eval_residual_max_slices"] = 512
        cfg["doob_h_learning"]["group_eval_max_enabled"] = 40000
        cfg["doob_screening"]["exact_action_max_slices"] = 96
        cfg["doob_screening"]["force_doob_primary_scoring"] = True
        cfg["optimization"]["n_rep_eval"] = 40
        cfg["optimization"]["eval_action_total_workers"] = min(int(cfg["optimization"].get("eval_action_total_workers", 54)), 8)
        cfg["optimization"]["eval_action_inner_n_jobs"] = min(int(cfg["optimization"].get("eval_action_inner_n_jobs", 5)), 2)
        cfg["optimization"]["max_eval_actions"] = 6
    return cfg


CONFIG = get_config()
