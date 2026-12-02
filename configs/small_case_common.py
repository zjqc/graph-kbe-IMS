"""Shared configuration builder for compact four-stage validation cases."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from configs.case_4stage_doob_h_showcase import get_config as _get_base_config
from configs.common_case_format import _deep_update


CASE_SPECS: dict[str, dict[str, Any]] = {
    "mini_terminal_g": {
        "case_index": 1,
        "description": "Compact terminal-G convergence case",
        "demand": {"A": 5, "B": 8, "C": 6, "D": 6, "E": 5},
        "release": 60.0,
        "due": {"A": 235.0, "B": 247.0, "C": 233.0, "D": 245.0, "E": 237.0},
        "due_buckets": [-10, 0, 10],
        "horizon": 340.0,
        "buffer_in": {"T": 5, "M": 5, "D": 5, "G": 4},
        "buffer_out": {"T": 2, "M": 2, "D": 2, "G": 999999},
        "g_mean_multiplier": 1.10,
    },
    "mini_transport_agv": {
        "case_index": 2,
        "description": "Compact shared-AGV transport-pressure case",
        "demand": {"A": 5, "B": 7, "C": 6, "D": 5, "E": 5},
        "release": 55.0,
        "due": {"A": 224.0, "B": 236.0, "C": 224.0, "D": 234.0, "E": 228.0},
        "due_buckets": [-10, 0, 10],
        "horizon": 350.0,
        "buffer_in": {"T": 5, "M": 5, "D": 5, "G": 4},
        "buffer_out": {"T": 2, "M": 2, "D": 2, "G": 999999},
        "layout": {"speed_m_per_min": 14.0, "load_min": 1.4, "unload_min": 1.4, "transport_cv": 0.45},
    },
    "mini_buffer_propagation": {
        "case_index": 3,
        "description": "Compact finite-buffer propagation case",
        "demand": {"A": 6, "B": 8, "C": 6, "D": 7, "E": 5},
        "release": 50.0,
        "due": {"A": 232.0, "B": 246.0, "C": 232.0, "D": 244.0, "E": 236.0},
        "due_buckets": [-8, 0, 8],
        "horizon": 350.0,
        "buffer_in": {"T": 4, "M": 3, "D": 3, "G": 2},
        "buffer_out": {"T": 2, "M": 1, "D": 1, "G": 999999},
    },
}


def _seed_bundle(case_index: int, replicate: int) -> dict[str, int]:
    root = 2026061800 + int(case_index) * 10000 + (int(replicate) + 2) * 100
    return {
        "simulation": root + 11,
        "path_bank": root + 21,
        "split": root + 22,
        "model": root + 31,
        "model_split": root + 32,
        "crn": root + 41,
    }


def _case_actions(case_name: str) -> list[dict[str, Any]]:
    common = [
        {"name": "G列机器 +1", "cost": 1.0, "apply": {"machines_per_stage": {"G": 1}}},
        {"name": "G输入缓冲 +1", "cost": 0.08, "apply": {"buffer_in_capacity": {"G": 1}}},
        {"name": "AGV +1", "cost": 0.9, "apply": {"agv_count": 1}},
        {"name": "D输出缓冲 +1", "cost": 0.11, "apply": {"buffer_out_capacity": {"D": 1}}},
    ]
    if case_name == "mini_terminal_g":
        return common + [
            {
                "name": "G列机器 +1 且 G输入缓冲 +1",
                "cost": 1.08,
                "apply": {"machines_per_stage": {"G": 1}, "buffer_in_capacity": {"G": 1}},
            },
            {"name": "M输出缓冲 +1", "cost": 0.11, "apply": {"buffer_out_capacity": {"M": 1}}},
        ]
    if case_name == "mini_transport_agv":
        return common + [
            {"name": "M输出缓冲 +1", "cost": 0.11, "apply": {"buffer_out_capacity": {"M": 1}}},
            {
                "name": "AGV +1 且 D输出缓冲 +1",
                "cost": 1.01,
                "apply": {"agv_count": 1, "buffer_out_capacity": {"D": 1}},
            },
        ]
    return common + [
        {"name": "M输入缓冲 -1", "cost": -0.08, "apply": {"buffer_in_capacity": {"M": -1}}},
        {"name": "D输入缓冲 +2", "cost": 0.16, "apply": {"buffer_in_capacity": {"D": 2}}},
        {"name": "M输出缓冲 -1", "cost": -0.11, "apply": {"buffer_out_capacity": {"M": -1}}},
        {"name": "D输出缓冲 +2", "cost": 0.22, "apply": {"buffer_out_capacity": {"D": 2}}},
    ]


def _apply_profile(cfg: dict[str, Any], profile: str) -> None:
    if profile == "calibration":
        cfg["analysis"]["n_rep"] = 192
        cfg["pathspace_variational"]["enable"] = False
        cfg["doob_variational"]["enable"] = False
        cfg["doob_h_learning"]["enable"] = False
        cfg["doob_screening"]["enable"] = False
        cfg["optimization"]["enable"] = False
        cfg["economic_design"]["enable"] = False
        cfg["failure_geometry"]["enable"] = False
        return
    if profile == "smoke":
        cfg["analysis"]["n_rep"] = 16
        cfg["pathspace_variational"].update({"n_rep_bank": 16, "max_snapshot_total": 128})
        cfg["doob_variational"].update({"max_fit_slices": 256, "max_slices_per_path": 8})
        cfg["doob_h_learning"].update(
            {
                "epochs": 2,
                "warmup_epochs": 1,
                "early_stopping": False,
                "max_fit_slices": 256,
                "max_slices_per_path": 8,
                "eval_residual_max_slices": 64,
                "group_eval_max_enabled": 2000,
            }
        )
        cfg["doob_screening"].update(
            {
                "exact_action_max_slices": 8,
                "exact_action_bootstrap_reps": 4,
                "exact_action_consistency_max_checks": 4,
                "max_generated_candidates": 8,
            }
        )
        cfg["optimization"].update({"n_rep_eval": 8, "max_eval_actions": 2, "eval_action_total_workers": 2})
        return
    if profile != "validation":
        raise ValueError(f"unknown small-case profile: {profile}")


def build_small_case(
    case_name: str,
    *,
    phase: str | None = None,
    smoke: bool | None = None,
    profile: str | None = None,
    replicate: int = 0,
    due_shift_min: float = 0.0,
) -> dict[str, Any]:
    if case_name not in CASE_SPECS:
        raise ValueError(f"unknown small case: {case_name}")
    resolved_profile = "smoke" if bool(smoke) else str(profile or "validation").lower()
    cfg = deepcopy(_get_base_config(phase=phase, smoke=False, profile="doob_only"))
    spec = deepcopy(CASE_SPECS[case_name])
    seeds = _seed_bundle(spec["case_index"], replicate)
    _deep_update(
        cfg,
        {
            "case_id": case_name,
            "case_description": spec["description"],
            "time": {"horizon_min": spec["horizon"]},
            "resources": {
                "machines_per_stage": {"T": 2, "M": 2, "D": 2, "G": 2},
                "agv_count": 2,
                "buffer_in_capacity": spec["buffer_in"],
                "buffer_out_capacity": spec["buffer_out"],
            },
            "demand": {
                "counts": spec["demand"],
                "release_window_min": spec["release"],
                "due_base_min": {key: value + float(due_shift_min) for key, value in spec["due"].items()},
                "due_buckets_min": spec["due_buckets"],
            },
            "analysis": {"n_rep": 480},
            "execution": {
                "n_jobs": 12,
                "path_tape_max_workers": 12,
                "path_tape_max_inflight_rep": 24,
                "state_bank_max_workers": 12,
                "state_bank_chunk_size": 12,
                "state_bank_max_inflight_rep": 36,
                "path_tape_temp_dir": f"./_path_tape_cache/small/{case_name}/replicate_{replicate}",
            },
            "random_seed": seeds["simulation"],
            "pathspace_variational": {
                "n_rep_bank": 480,
                "seed": seeds["path_bank"],
                "split_seed": seeds["split"],
                "doob_successor_record_prob": 0.03,
                "doob_max_successor_slices_per_path": 8,
                "max_snapshot_total": 4000,
            },
            "doob_variational": {"max_fit_slices": 12000, "max_slices_per_path": 32},
            "doob_h_learning": {
                "enable": True,
                "potential_model": "doob_h_gnn",
                "seed": seeds["model"],
                "split_seed": seeds["model_split"],
                "hidden_dim": 32,
                "message_steps": 1,
                "n_layers": 2,
                "epochs": 60,
                "warmup_epochs": 6,
                "early_stopping": True,
                "min_epochs_before_early_stop": 18,
                "early_stop_patience": 8,
                "early_stop_min_delta": 5e-5,
                "stratify_split_by_outcome": True,
                "batch_slices": 256,
                "lr": 3e-4,
                "weight_decay": 1e-4,
                "lambda_bce": 1.0,
                "lambda_generator": 0.10,
                "lambda_terminal_boundary": 1.0,
                "lambda_interface_consistency": 1.0,
                "lambda_calibration": 5.0,
                "grad_clip_norm": 5.0,
                "max_fit_slices": 12000,
                "max_slices_per_path": 32,
                "use_cuda": True,
                "action_device": "cpu",
            },
            "doob_screening": {
                "exact_action_max_slices": 160,
                "exact_action_n_jobs": 4,
                "exact_action_bootstrap_reps": 64,
                "exact_action_consistency_max_checks": 32,
                "max_generated_candidates": 20,
                "mechanism_combo_max": 2,
            },
            "optimization": {
                "seed": seeds["crn"],
                "n_rep_eval": 120,
                "max_eval_actions": 6,
                "eval_action_n_jobs": 1,
                "eval_action_outer_serial": True,
                "eval_action_total_workers": 12,
                "eval_action_inner_n_jobs": 12,
                "include_noop_in_evaluations": True,
                "actions": _case_actions(case_name),
            },
            "case_options_resolved": {
                "phase": str(phase or "D"),
                "smoke": bool(smoke),
                "profile": resolved_profile,
                "replicate": int(replicate),
                "due_shift_min": float(due_shift_min),
            },
            "case_design_rationale": {
                "purpose": spec["description"],
                "development_replicate": -1,
                "final_replicates": [0, 1],
                "reverse_design_attempt_cap": 6,
            },
        },
    )
    if "layout" in spec:
        _deep_update(cfg["layout"], spec["layout"])
    if "g_mean_multiplier" in spec:
        multiplier = float(spec["g_mean_multiplier"])
        for by_stage in cfg["products"]["proc_time_normal_min"].values():
            if "G" in by_stage:
                by_stage["G"][0] = float(by_stage["G"][0]) * multiplier
    _apply_profile(cfg, resolved_profile)
    return cfg
