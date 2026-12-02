"""Frozen contract for V15 production-design law mapping.

The contract separates proposal scores from paired-CRN uplift evidence and
keeps the historical G5/G5B/OA10 boundaries closed.  This module is deliberately
standard-library only so contract validation is an E0 operation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_VERSION = "v15-production-design-law-mapping-contract-v4"
STATUS = "e1_evidence_stop_frozen"

STAGE_IDS = [
    "PDS0_evidence_lock",
    "PDS1_intuition_contract",
    "PDS2_exact_small_system",
    "PDS3_risk_action_bridge",
    "PDS3B_scoped_applicability_verification",
    "PDS4_sensitivity_boundary_map",
    "PDS4B_operating_sensitivity_boundary_map",
    "PDS5_economic_frontier",
    "PDS6_root_cause_iteration",
    "PDS7_claim_synthesis",
]
RUNTIME_ROOT = "artifacts/runs/main/production_design_law_mapping"
TRACKED_ROOT = "artifacts/results/current/production_design_law_mapping"

EXPECTED_PARAMETER_DOMAINS = {
    "anchor_regimes": [
        "nominal",
        "due_tight_m8",
        "load_high_110",
        "mix_full_route_heavy",
        "transport_route_extreme",
        "transport_tight_route_extreme",
        "transport_load_route_extreme",
    ],
    "demand_multiplier": [0.90, 1.00, 1.10, 1.25],
    "due_shift_min": [8, 0, -8, -16],
    "process_time_multiplier": [0.90, 1.00, 1.10],
    "transport_time_multiplier": [0.85, 1.00, 1.15],
    "benefit_per_success": [0.5, 1, 2, 4, 5, 10, 20, 30, 80],
    "cost_scale": [0.5, 0.75, 1.0, 1.25, 1.5],
}
EXPECTED_ACTION_FAMILIES = [
    "no_action",
    "machine_capacity",
    "buffer_capacity",
    "agv_capacity",
    "combined_capacity",
]
EXPECTED_ACTION_FAMILY_MEMBERS = {
    "no_action": ["no_action"],
    "machine_capacity": ["single_stage_machine_plus_1"],
    "buffer_capacity": [
        "single_stage_input_buffer_plus_1",
        "single_stage_output_buffer_plus_1",
    ],
    "agv_capacity": ["agv_plus_1"],
    "combined_capacity": [
        "machine_buffer_plus_1",
        "machine_agv_plus_1",
        "buffer_agv_plus_1",
    ],
}
EXPECTED_COST_CONTRACT = {
    "normalized_cost_unit": "dimensionless_normalized_cost",
    "normalized_cost_use": "method_comparison_and_sensitivity_only",
    "cost_scale_unit": "dimensionless_multiplier",
    "real_unit_cost_status": "unavailable_until_traceable_inputs",
    "real_unit_cost_required_inputs": [
        "purchase",
        "installation",
        "floor_space",
        "maintenance",
        "energy",
        "analysis_horizon",
    ],
}
EXPECTED_BENEFIT_CONTRACT = {
    "benefit_unit": "normalized_value_per_successful_path",
    "utility_unit": "normalized_value_per_path",
    "benefit_grid_is_algebraic_recompute_only": True,
}
EXPECTED_ENDPOINTS = {
    "primary": {
        "name": "all_jobs_complete_by_due",
        "type": "binary",
        "statistical_unit": "path",
    },
    "secondary": [
        "makespan_min",
        "positive_lateness_min",
        "blocking_min",
        "starvation_min",
        "wip_job_min",
        "resource_utilization_fraction",
        "agv_busy_min",
        "agv_blocked_unload_min",
    ],
    "secondary_cannot_replace_primary_after_outcome_look": True,
}
EXPECTED_ESTIMANDS = {
    "risk_model_role": "proposal_only",
    "realized_success_uplift": "paired_crn_delta_p",
    "paired_difference_support": [-1, 0, 1],
}
EXPECTED_SEED_CONTRACT = {
    "paired_seed_namespace": (
        "v15_production_design_law_mapping/v1/paired_crn"
    ),
    "baseline_and_actions_share_path_tape": True,
    "namespace_stable_across_adaptive_waves": True,
}
EXPECTED_COMPUTE_CONTRACT = {
    "logical_cpu_count": 56,
    "logical_cpu_reserve": 4,
    "max_outer_units": 3,
    "max_inner_workers_per_unit": 16,
    "inner_worker_rule": "min(16,floor(52/outer_units))",
    "native_threads": 1,
    "parallel_scope": "within_same_preregistered_wave_only",
    "adaptive_waves_sequential": True,
}
EXPECTED_DECISION_CONTRACT = {
    "uplift_source": "paired_crn_only",
    "required_evidence": [
        "cost",
        "simultaneous_confidence_bound",
        "utility",
        "pareto",
        "regret_certificate",
    ],
    "selection_rule": (
        "largest_simultaneous_utility_lcb_within_robust_pareto_"
        "and_regret_admissible_set_else_unresolved"
    ),
    "no_action_fallback_required": False,
    "no_action_requires_regret_certificate": True,
    "empty_admissible_set_status": "unresolved_regret",
    "reported_regret_signs": [
        "regret_nonnegative",
        "economic_regret_hat_nonpositive",
    ],
}
EXPECTED_STAGE_OUTPUTS = {
    "runtime_root": RUNTIME_ROOT,
    "tracked_root": TRACKED_ROOT,
    "stage_ids": STAGE_IDS,
    "runtime_paths": {
        stage_id: f"{RUNTIME_ROOT}/{stage_id}" for stage_id in STAGE_IDS
    },
    "tracked_paths": {
        stage_id: f"{TRACKED_ROOT}/{stage_id}" for stage_id in STAGE_IDS
    },
    "required_summary_files": [
        "stage_result.json",
        "gate_result.json",
        "stage_summary.md",
        "sha256_manifest.json",
    ],
    "raw_paired_vectors_format": "npz_allow_pickle_false",
}
EXPECTED_NEGATIVE_RESULT_LEDGER = {
    "required": True,
    "path": (
        f"{RUNTIME_ROOT}/PDS6_root_cause_iteration/hypothesis_ledger.json"
    ),
    "workflow": [
        "observed_bad_result",
        "reproduce_same_identity",
        "minimize_case",
        "classify_root_cause",
        "discriminating_test",
        "repair_or_scope_revision",
        "rerun_development_only",
        "independent_check_if_claim_requires",
    ],
    "allowed_terminal_states": [
        "resolved_by_code_repair",
        "resolved_by_model_or_target_repair",
        "resolved_as_valid_policy_mechanism",
        "resolved_as_valid_economic_negative",
        "resolved_as_nonidentifying_boundary",
        "resolved_as_applicability_boundary",
        "resolved_by_claim_scope_revision",
    ],
    "forbidden_dispositions": [
        "unexplained_but_ignored",
        "delete_result",
        "change_seed_for_favorable_result",
        "relax_threshold_after_outcome",
    ],
}
EXPECTED_SCOPED_APPLICABILITY = {
    "stage_id": "PDS3B_scoped_applicability_verification",
    "status": "preregistered_before_development_scouting",
    "primary_proposal": "G2_KBE_1",
    "proposal_comparators": [
        "projected_ridge",
        "bottleneck_heuristic",
        "no_action",
    ],
    "proposal_ablations": {
        "RA_G2_025": {
            "graph_weight": 0.25,
            "retune_allowed": False,
        }
    },
    "primary_endpoint": "all_jobs_complete_by_due",
    "primary_estimand": "paired_crn_delta_p",
    "candidate_cell_count": 12,
    "maximum_scoped_cells": 4,
    "maximum_cells_per_family": 2,
    "minimum_verified_cells_same_family": 2,
    "scout_paths_per_action": 128,
    "verification_paths_per_action": 512,
    "scout_seed_formula": (
        "202612000000 + 1000*cell_index + pair_index"
    ),
    "verification_seed_formula": (
        "202613000000 + 1000*scoped_index + pair_index"
    ),
    "pair_index_origin": 1,
    "regret_tolerance": 0.03,
    "family_alpha": 0.05,
    "planned_non_no_action_count": 6,
    "simultaneous_action_family_fixed_before_outcomes": True,
    "regret_units": "absolute_success_probability_equivalent",
    "regret_region_rule": (
        "exists_preregistered_region_with_positive_utility_lcb_"
        "and_regret_ucb_le_0.03"
    ),
    "joint_confidence_claim": (
        "two_marginal_95_percent_families_joint_coverage_"
        "lower_bound_0.90"
    ),
    "selected_config_embedded_in_committed_freeze": True,
    "verification_seed_hash_required": True,
    "maximum_discriminating_tests_per_failed_family": 1,
    "maximum_development_repairs_per_failed_family": 1,
    "seed_expansion_rescue_allowed": False,
    "ra_weight_retune_allowed": False,
    "cell_replacement_after_freeze_allowed": False,
    "scout_verification_pooling_allowed": False,
    "scoped_claim_rule": (
        "two_frozen_cells_in_one_mechanism_family_must_pass"
    ),
}
EXPECTED_SAME_BUDGET_DISCOVERY = {
    "stage_id": "PDS5_economic_frontier",
    "analysis_role": (
        "retrospective_heldout_ranking_discovery_not_online_early_stopping"
    ),
    "source_scoped_stage": "PDS3B_scoped_applicability_verification",
    "source_pairwise_stage": "PDS4_sensitivity_boundary_map",
    "source_operating_stage": "PDS4B_operating_sensitivity_boundary_map",
    "paper_main_family": "terminal_machine",
    "boundary_families": ["transport_agv"],
    "primary_methods": [
        "G2_KBE_1",
        "projected_ridge",
        "structural_bottleneck",
    ],
    "ablation_methods": ["RA_G2_025"],
    "descriptive_methods": [
        "G2_score_per_cost",
        "seeded_random",
    ],
    "proposal_aliases": {
        "top_proposal_score": "G2_KBE_1",
    },
    "fixed_policy_references": {
        "no_action": "no_action",
        "always_machine": "g_machine_plus_1",
        "always_input_buffer": "g_input_buffer_plus_4",
        "always_output_buffer": "d_output_buffer_plus_2",
        "always_agv": "agv_plus_1",
    },
    "oracle_reference": "exhaustive_all_actions",
    "excluded_equal_budget_comparators": {
        "finite_difference_local_search": {
            "reason": (
                "no_preverification_neighborhood_or_search_operator_and_"
                "requires_development_action_outcomes"
            ),
            "development_information_budget_paths_per_cell": 896,
            "primary_fairness_claim_allowed": False,
        }
    },
    "non_no_action_count": 6,
    "top_k_grid": [0, 1, 2, 3, 4, 5, 6],
    "random_ranking_seed": 2026072901,
    "score_per_cost_floor": 0.1,
    "ranking_tie_break": "descending_score_then_action_id",
    "structural_full_ranking_status": (
        "postspecified_from_preverification_covariates"
    ),
    "no_action_role": "always_available_reference_not_ranked",
    "verification_outcomes_allowed_for_ranking": False,
    "development_action_outcomes_allowed_for_primary_ranking": False,
    "full_action_certificate_only_at_k": 6,
    "verification_paths_per_action": 512,
    "paired_contrast_budget_formula": "k*512",
    "simulator_path_budget_formula": (
        "(k+1)*512_including_shared_no_action"
    ),
    "primary_estimand": (
        "finite_grid_rate_prefix_contains_full_contract_"
        "admissible_intervention"
    ),
    "secondary_estimand": "rank_of_full_final_action",
    "primary_comparison_rule": (
        "finite_grid_pareto_compare_higher_discovery_auc_and_lower_"
        "mean_first_rank_without_inferential_ci"
    ),
    "regret_tolerance": 0.03,
    "method_rate_confidence_intervals_authorized": False,
    "claim_scope": (
        "conditional_on_G2_development_selected_scoped_applicability"
    ),
    "broad_model_superiority_claim_authorized": False,
}
EXPECTED_EVIDENCE_STOP_DECISION = {
    "schema_version": "v15-production-design-evidence-stop-decision-v1",
    "decision_id": "Task8_E1_evidence_stop",
    "decision_date": "2026-07-29",
    "decision": "E1_stop",
    "decision_basis": "minimum_sufficient_scoped_claim_set_supported",
    "contract_role": "downstream_stop_amendment_not_evidence_rewrite",
    "evidence_base": {
        "contract_schema_version": (
            "v15-production-design-law-mapping-contract-v3"
        ),
        "contract_status": "pds1_contract_frozen",
        "contract_sha256": (
            "c2c05273a5d5cd7e69a1ef493d02fbccf50751aa5a6c202a811db22604661efa"
        ),
        "result_commit": "1d431b6c57716e0241a77feb343a38b5d52037bc",
        "decision_base_commit": (
            "b8d8048dd4781533e284c3f9c955b9607c4757ba"
        ),
        "v4_amendment_commit_binding": "git_commit_containing_this_contract",
        "source_artifacts_remain_bound_to_v3": True,
    },
    "evidence_manifest_file_sha256": {
        "PDS3B_scoped_applicability_verification": (
            "b4e4f8fd20f2b6a5f7d7baf247b2b3f4dce33511e571c35bd18b574e59fe6de8"
        ),
        "PDS4_sensitivity_boundary_map": (
            "a665b85236afe6238c38ab27430273d99d45e5cd0f7b33135f00bd0cf7ddb7c4"
        ),
        "PDS4B_operating_sensitivity_boundary_map": (
            "9cfaa35d59d3ab9513e8e31513e5ae5ed22fc4dd89492ea0bbb1ef5fb43e5d5d"
        ),
        "PDS5_economic_frontier": (
            "1173c40c958f7a3f6ef79abcc2898454ed91e436b91cde570a49db96bb050814"
        ),
    },
    "current_claim_set_requires_selection_independent_holdout": False,
    "holdout_preregistration_required": False,
    "confirmation_bank_authorized": False,
    "wave3_1600_authorized": False,
    "claim_scope": {
        "paper_main_family": "terminal_machine",
        "paper_main_status": "two_of_two_scoped_cells_verified",
        "transport_agv_status": (
            "one_of_two_scoped_cells_verified_applicability_boundary"
        ),
        "buffer_status": "development_boundary_not_opened_in_task4b",
        "proposal_increment_status": (
            "primary_comparator_finite_grid_descriptively_dominates_G2"
        ),
        "population_model_superiority_authorized": False,
        "cross_topology_generalization_authorized": False,
        "exact_high_load_robustness_authorized": False,
    },
    "allowed_claim_ids": [
        "proposal_to_paired_certified_decision_chain",
        "terminal_machine_two_cell_scoped_design_law",
        "normalized_cost_success_operating_boundary",
        "transport_agv_applicability_boundary",
        "buffer_applicability_boundary",
        "historical_ra_directional_risk_background_only",
        "negative_result_and_claim_contraction_governance",
    ],
    "forbidden_claim_ids": [
        "ra_action_ranking_superiority_over_ridge",
        "three_action_family_generalization",
        "cross_topology_population_generalization",
        "exact_high_load_economic_robustness",
        "g2_or_structural_population_superiority",
        "universal_machine_agv_synergy",
        "online_k_less_than_6_final_action_certificate",
        "real_currency_cost_optimality",
    ],
    "e2_claim_triggers": {
        "ra_action_ranking_superiority_over_ridge": {
            "claim_requested": False,
            "trigger_met": False,
            "current_evidence_status": (
                "RA_does_not_descriptively_outperform_ridge"
            ),
            "selection_independent_holdout_required_if_added": True,
            "new_development_version_required_if_added": False,
        },
        "three_action_family_generalization": {
            "claim_requested": False,
            "trigger_met": False,
            "current_evidence_status": (
                "terminal_main_transport_boundary_buffer_boundary"
            ),
            "selection_independent_holdout_required_if_added": True,
            "new_development_version_required_if_added": True,
        },
        "cross_topology_population_generalization": {
            "claim_requested": False,
            "trigger_met": False,
            "current_evidence_status": "G2_development_selected_cells_only",
            "selection_independent_holdout_required_if_added": True,
            "new_development_version_required_if_added": False,
        },
        "exact_high_load_economic_robustness": {
            "claim_requested": False,
            "trigger_met": False,
            "current_evidence_status": (
                "load_response_not_identified_as_family_level_law"
            ),
            "selection_independent_holdout_required_if_added": True,
            "new_development_version_required_if_added": True,
        },
    },
    "execution_locks": {
        "new_simulation_allowed": False,
        "new_seed_allowed": False,
        "new_training_fit_allowed": False,
        "development_scouting_reopen_allowed": False,
        "buffer_development_allowed": False,
        "historical_qualify_d1_allowed": False,
        "g5_reopen_allowed": False,
        "g5b_contrast_read_allowed": False,
        "oa10_open_allowed": False,
    },
    "future_e2_reopen_contract": {
        "new_contract_version_required": True,
        "single_explicit_new_claim_required": True,
        "selection_independent_topology_regime_clusters_required": True,
        "frozen_predictor_action_cells_cost_benefit_estimand_required": True,
        "disjoint_seed_namespace_required": True,
        "alpha_margin_max_n_looks_stop_rule_required": True,
        "simultaneous_margin_feasibility_required_before_run": True,
        "same_version_reopen_after_failure_allowed": False,
        "historical_partitions_reusable": False,
    },
}

EXPECTED_TOP_LEVEL_FIELDS = {
    "schema_version",
    "status",
    "evidence_scope",
    "historical_qualify_d1_allowed",
    "new_training_fit_allowed",
    "e2_allowed",
    "g5_reopen_allowed",
    "g5b_contrast_read_allowed",
    "oa10_open_allowed",
    "no_fit_default",
    "parameter_domains",
    "action_families",
    "action_family_members",
    "cost_contract",
    "benefit_contract",
    "endpoints",
    "statistical_unit",
    "estimands",
    "seed_contract",
    "paired_crn_budgets",
    "max_wave3_cells",
    "compute_contract",
    "decision_contract",
    "stage_outputs",
    "negative_result_ledger",
    "scoped_applicability",
    "same_budget_discovery",
    "evidence_stop_decision",
}


def _plain(value: Any, *, path: str = "contract") -> Any:
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"{path} keys must be strings")
        return {
            key: _plain(child, path=f"{path}.{key}")
            for key, child in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return [
            _plain(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a nonfinite float")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, str):
        return value
    raise ValueError(f"{path} contains unsupported type {type(value).__name__}")


def _validate_exact(actual: Any, expected: Any, *, path: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise ValueError(f"{path} must be an object")
        actual_keys = set(actual)
        expected_keys = set(expected)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"{path} fields differ; missing={missing}, extra={extra}"
            )
        for key, expected_child in expected.items():
            _validate_exact(
                actual[key],
                expected_child,
                path=f"{path}.{key}",
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise ValueError(f"{path} must be a list")
        if len(actual) != len(expected):
            raise ValueError(
                f"{path} length must be {len(expected)}, got {len(actual)}"
            )
        for index, (actual_child, expected_child) in enumerate(
            zip(actual, expected, strict=True)
        ):
            _validate_exact(
                actual_child,
                expected_child,
                path=f"{path}[{index}]",
            )
        return
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path} must equal frozen value {expected!r}")


def _contains_forbidden_learned_uplift(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            key == "learned_delta_p"
            or _contains_forbidden_learned_uplift(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_learned_uplift(child) for child in value)
    return False


def validate_production_design_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a normalized frozen contract or raise ``ValueError``."""

    if not isinstance(contract, Mapping):
        raise ValueError("production-design contract must be a mapping")
    normalized = _plain(contract)
    if _contains_forbidden_learned_uplift(normalized):
        raise ValueError(
            "learned delta-p fields are forbidden; realized uplift must come "
            "from paired CRN"
        )
    if set(normalized) != EXPECTED_TOP_LEVEL_FIELDS:
        missing = sorted(EXPECTED_TOP_LEVEL_FIELDS - set(normalized))
        extra = sorted(set(normalized) - EXPECTED_TOP_LEVEL_FIELDS)
        raise ValueError(
            "production-design top-level fields differ; "
            f"missing={missing}, extra={extra}"
        )

    frozen_sections = {
        "schema_version": SCHEMA_VERSION,
        "status": STATUS,
        "evidence_scope": "E0_E1_only",
        "historical_qualify_d1_allowed": False,
        "new_training_fit_allowed": False,
        "e2_allowed": False,
        "g5_reopen_allowed": False,
        "g5b_contrast_read_allowed": False,
        "oa10_open_allowed": False,
        "no_fit_default": True,
        "parameter_domains": EXPECTED_PARAMETER_DOMAINS,
        "action_families": EXPECTED_ACTION_FAMILIES,
        "action_family_members": EXPECTED_ACTION_FAMILY_MEMBERS,
        "cost_contract": EXPECTED_COST_CONTRACT,
        "benefit_contract": EXPECTED_BENEFIT_CONTRACT,
        "endpoints": EXPECTED_ENDPOINTS,
        "statistical_unit": "path",
        "estimands": EXPECTED_ESTIMANDS,
        "seed_contract": EXPECTED_SEED_CONTRACT,
        "paired_crn_budgets": [128, 512, 1600],
        "max_wave3_cells": 6,
        "compute_contract": EXPECTED_COMPUTE_CONTRACT,
        "decision_contract": EXPECTED_DECISION_CONTRACT,
        "stage_outputs": EXPECTED_STAGE_OUTPUTS,
        "negative_result_ledger": EXPECTED_NEGATIVE_RESULT_LEDGER,
        "scoped_applicability": EXPECTED_SCOPED_APPLICABILITY,
        "same_budget_discovery": EXPECTED_SAME_BUDGET_DISCOVERY,
        "evidence_stop_decision": EXPECTED_EVIDENCE_STOP_DECISION,
    }
    for field, expected in frozen_sections.items():
        _validate_exact(normalized[field], expected, path=field)
    return normalized


def canonical_contract_sha256(contract: Mapping[str, Any]) -> str:
    """Hash the validated contract as strict sorted UTF-8 JSON."""

    normalized = validate_production_design_contract(contract)
    payload = json.dumps(
        normalized,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
