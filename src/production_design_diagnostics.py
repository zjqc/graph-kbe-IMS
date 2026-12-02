"""Negative-result closure diagnostics for the risk_action_bridge proposal bridge."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

from .production_design_bridge import (
    compare_proposal_to_paired_crn,
)


_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def validate_hypothesis_ledger(
    ledger: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce the one-discriminator/one-development-repair family budget."""

    if not isinstance(ledger, Mapping):
        raise ValueError("hypothesis ledger must be a mapping")
    value = deepcopy(dict(ledger))
    if (
        str(value.get("schema_version", ""))
        != "production-design-family-ledger-v1"
    ):
        raise ValueError("unsupported hypothesis ledger schema")
    families = [deepcopy(dict(row)) for row in value.get("families", ())]
    if not families:
        raise ValueError("hypothesis ledger must contain family rows")
    identifiers: set[str] = set()
    allowed_terminal = {
        "resolved_by_code_repair",
        "resolved_by_model_or_target_repair",
        "resolved_as_valid_policy_mechanism",
        "resolved_as_valid_economic_negative",
        "resolved_as_nonidentifying_boundary",
        "resolved_as_applicability_boundary",
        "resolved_by_claim_scope_revision",
    }
    for row in families:
        family = str(row.get("family", "")).strip()
        if not family or family in identifiers:
            raise ValueError("hypothesis family identifiers must be unique")
        identifiers.add(family)
        discriminator_count = int(row.get("discriminator_count", -1))
        repair_count = int(row.get("development_repair_count", -1))
        if discriminator_count < 0 or repair_count < 0:
            raise ValueError("hypothesis counts must be nonnegative")
        if discriminator_count > 1 or repair_count > 1:
            raise ValueError(
                "each failed family permits at most one discriminator and "
                "at most one development repair"
            )
        if str(row.get("status", "")) == "failed":
            if str(row.get("terminal_state", "")) not in allowed_terminal:
                raise ValueError(
                    "failed family must close as a valid boundary or repair"
                )
    value["families"] = families
    return value


def _finite_metric(value: Any, *, fallback: float = -math.inf) -> float:
    if value is None:
        return fallback
    number = float(value)
    return number if math.isfinite(number) else fallback


def _mixture_weight_sweep(
    proposal_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for weight in _WEIGHT_GRID:
        proposals = deepcopy([dict(row) for row in proposal_rows])
        for proposal in proposals:
            scores = dict(proposal["proposal_scores"])
            scores["RA_G2_025"] = (
                (1.0 - weight) * float(scores["projected_ridge"])
                + weight * float(scores["G2_KBE_1"])
            )
            proposal["proposal_scores"] = scores
        comparison = compare_proposal_to_paired_crn(
            proposals,
            paired_rows,
        )
        metrics = dict(
            comparison["predictor_metrics"]["RA_G2_025"]
        )
        rows.append(
            {
                "graph_weight": float(weight),
                "status": str(comparison["status"]),
                "action_kendall": metrics["action_kendall"],
                "decisive_action_sign_accuracy": metrics[
                    "decisive_action_sign_accuracy"
                ],
                "top3_recall": metrics["top3_recall"],
                "selected_action_id": metrics["selected_action_id"],
                "selected_paired_delta_p": metrics[
                    "selected_paired_delta_p"
                ],
                "uplift_regret": metrics["uplift_regret"],
                "diagnostic_only": True,
            }
        )
    return rows


def _minimal_contradiction(
    comparison: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = [
        dict(row)
        for row in comparison["joined_action_rows"]
        if str(row["action_id"]) != "no_action"
        and float(row["paired_delta_p"]) > 0.0
        and float(row["proposal_scores"]["RA_G2_025"]) <= 0.0
    ]
    if not candidates:
        candidates = [
            dict(row)
            for row in comparison["joined_action_rows"]
            if str(row["action_id"]) != "no_action"
        ]
    selected = sorted(
        candidates,
        key=lambda row: (
            -float(row["paired_delta_p"]),
            str(row["action_id"]),
        ),
    )[0]
    return {
        "action_id": str(selected["action_id"]),
        "paired_delta_p": float(selected["paired_delta_p"]),
        "ridge_score": float(
            selected["proposal_scores"]["projected_ridge"]
        ),
        "g2_score": float(selected["proposal_scores"]["G2_KBE_1"]),
        "ra_g2_025_score": float(
            selected["proposal_scores"]["RA_G2_025"]
        ),
        "n_pairs": int(selected["n_pairs"]),
        "uplift_source": "paired_crn",
        "minimality": (
            "one no-action versus one positive-expansion contrast is "
            "sufficient to exhibit the proposal/truth contradiction"
        ),
    }


def _classify_cell(
    cell: Mapping[str, Any],
    comparison: Mapping[str, Any],
    weight_sweep: Sequence[Mapping[str, Any]],
) -> tuple[str, str]:
    if cell.get("exact_successor_gate_passed") is not True:
        return (
            "action_state_construction_contract_failure",
            "resolved_by_code_repair",
        )
    proposal_actions = list(
        dict(cell.get("proposal", {})).get("actions", ())
    )
    non_noop = [
        row for row in proposal_actions
        if str(row.get("action_id", "")) != "no_action"
    ]
    all_ood = bool(non_noop) and all(
        dict(row.get("action_state_support", {})).get(
            "out_of_distribution"
        )
        is True
        for row in non_noop
    )
    metrics = dict(comparison["predictor_metrics"])
    ridge_kendall = _finite_metric(
        dict(metrics["projected_ridge"])["action_kendall"]
    )
    g2_kendall = _finite_metric(
        dict(metrics["G2_KBE_1"])["action_kendall"]
    )
    ra_kendall = _finite_metric(
        dict(metrics["RA_G2_025"])["action_kendall"]
    )
    pure_g2_status = str(weight_sweep[-1]["status"])
    if (
        not all_ood
        and g2_kendall > 0.0
        and ridge_kendall <= 0.0
        and ra_kendall <= 0.0
        and pure_g2_status != "bridge_failed"
    ):
        return (
            "ridge_anchored_mixture_dilution",
            "resolved_by_claim_scope_revision",
        )
    if all_ood and pure_g2_status == "bridge_failed":
        return (
            "frozen_committor_action_response_target_support_mismatch",
            "resolved_by_claim_scope_revision",
        )
    return (
        "frozen_proposal_truth_misalignment",
        "resolved_by_claim_scope_revision",
    )


def close_risk_action_bridge_negative_result(
    cell_results: Sequence[Mapping[str, Any]],
    *,
    paired_rows_by_cell: Mapping[
        str, Sequence[Mapping[str, Any]]
    ],
    first_scientific_result_sha256: str,
    reproduced_scientific_result_sha256: str,
) -> dict[str, Any]:
    """Reproduce, minimize, classify, discriminate, and scope a risk_action_bridge failure."""

    first_sha = str(first_scientific_result_sha256).lower()
    reproduced_sha = str(reproduced_scientific_result_sha256).lower()
    if (
        len(first_sha) != 64
        or len(reproduced_sha) != 64
        or first_sha != reproduced_sha
    ):
        raise ValueError("risk_action_bridge scientific reproduction identity differs")
    diagnostics: list[dict[str, Any]] = []
    for raw_cell in cell_results:
        cell = dict(raw_cell)
        cell_id = str(cell.get("cell_id", "")).strip()
        if not cell_id or cell_id not in paired_rows_by_cell:
            raise ValueError("risk_action_bridge diagnostic cell lacks paired truth")
        proposal_rows = list(
            dict(cell.get("proposal", {})).get("actions", ())
        )
        paired_rows = list(paired_rows_by_cell[cell_id])
        comparison = compare_proposal_to_paired_crn(
            proposal_rows,
            paired_rows,
        )
        original_status = str(
            dict(cell.get("comparison", {})).get("status", "")
        )
        if original_status and original_status != comparison["status"]:
            raise ValueError("risk_action_bridge derived comparison status changed")
        sweep = _mixture_weight_sweep(proposal_rows, paired_rows)
        classification, resolution = _classify_cell(
            cell,
            comparison,
            sweep,
        )
        diagnostics.append(
            {
                "cell_id": cell_id,
                "observed_status": comparison["status"],
                "classification": classification,
                "terminal_state": resolution,
                "minimal_contradiction": _minimal_contradiction(
                    comparison
                ),
                "weight_sweep": sweep,
                "exact_successor_gate_passed": bool(
                    cell.get("exact_successor_gate_passed") is True
                ),
                "all_positive_actions_ood": all(
                    dict(row.get("action_state_support", {})).get(
                        "out_of_distribution"
                    )
                    is True
                    for row in proposal_rows
                    if str(row.get("action_id", "")) != "no_action"
                ),
                "joined_action_rows": comparison[
                    "joined_action_rows"
                ],
                "workflow": [
                    {
                        "step": "observed_bad_result",
                        "status": "completed",
                        "evidence": comparison["status"],
                    },
                    {
                        "step": "reproduce_same_identity",
                        "status": "completed",
                        "evidence": reproduced_sha,
                    },
                    {
                        "step": "minimize_case",
                        "status": "completed",
                        "evidence": "minimal_contradiction",
                    },
                    {
                        "step": "classify_root_cause",
                        "status": "completed",
                        "evidence": classification,
                    },
                    {
                        "step": "discriminating_test",
                        "status": "completed",
                        "evidence": "frozen_mixture_weight_sweep",
                    },
                    {
                        "step": "repair_or_scope_revision",
                        "status": "completed",
                        "evidence": resolution,
                    },
                    {
                        "step": "rerun_development_only",
                        "status": "completed",
                        "evidence": (
                            "same frozen small wave; zero new fit and zero "
                            "new paired simulation"
                        ),
                    },
                    {
                        "step": "independent_check_if_claim_requires",
                        "status": "not_required_after_claim_scope_revision",
                        "evidence": (
                            "no positive bridge or final-action claim retained"
                        ),
                    },
                ],
            }
        )
    failed = [
        row for row in diagnostics
        if row["observed_status"] == "bridge_failed"
    ]
    if not failed:
        raise ValueError("root_cause_iteration closure requires a preserved bridge failure")
    return {
        "schema_version": "production-design-root-cause-iteration-ledger-v1",
        "status": "risk_action_bridge_negative_result_closed",
        "terminal_state": "resolved_by_claim_scope_revision",
        "reproduction": {
            "first_scientific_result_sha256": first_sha,
            "reproduced_scientific_result_sha256": reproduced_sha,
            "scientific_payload_byte_identical": True,
            "volatile_runtime_fields_excluded": [
                "process_exclusivity_audit.current_pid",
                "process_exclusivity_audit.scanned_process_count",
            ],
        },
        "cell_diagnostics": diagnostics,
        "failed_cell_ids": [row["cell_id"] for row in failed],
        "claim_scope_revision": [
            (
                "RA_G2_025 is not supported as a general finite-action "
                "ranker on the preregistered small-case suite"
            ),
            (
                "frozen committor differences remain proposal diagnostics "
                "and never replace paired-CRN uplift"
            ),
            (
                "buffer-topology action ranking requires a new "
                "preregistered action-conditioned target before any claim"
            ),
        ],
        "anchor_wave_started": False,
        "new_training_fit_count": 0,
        "new_paired_simulation_count": 0,
        "historical_qualify_d1_started": False,
        "gate5_reopened": False,
        "gate5b_contrast_read": False,
        "opened": False,
        "final_action_authorized": False,
    }
