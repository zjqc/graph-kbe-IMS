"""Scoped applicability contracts and paired-CRN certificates for scoped_applicability.

Development scouting may select a mechanism/parameter applicability domain,
but it cannot contribute observations to the frozen verification wave.  The
learned risk models are proposal mechanisms only; every uplift and decision
certificate in this module consumes paired outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import beta

SCOprospective_design_SCHEMA_VERSION = "production-design-scoped-applicability-v1"
SCOprospective_design_WAVE_SCHEMA_VERSION = "production-design-scoped-wave-v1"
PRIMARY_PROPOSAL = "G2_KBE_1"
REGRET_TOLERANCE = 0.03
FAMILY_ALPHA = 0.05
SCOUT_PATHS = 128
VERIFICATION_PATHS = 512
UTILITY_CANDIDATE_SELECTION_RULE = (
    "largest_positive_simultaneous_utility_lcb_among_"
    "robustly_nondominated_actions_else_no_action_candidate"
)
FINAL_SELECTION_RULE = (
    "largest_simultaneous_utility_lcb_within_robust_pareto_"
    "and_regret_admissible_set_else_unresolved"
)
MACHINE_ACTION = "g_machine_plus_1"
AGV_ACTION = "agv_plus_1"
MACHINE_AGV_ACTION = "g_machine_plus_1_and_agv_plus_1"

_EXPECTED_COMPARATORS = [
    "projected_ridge",
    "bottleneck_heuristic",
    "no_action",
]
_EXPECTED_FAILURE_BUDGET = {
    "maximum_discriminating_tests_per_family": 1,
    "maximum_development_repairs_per_family": 1,
    "seed_expansion_rescue_allowed": False,
    "ra_weight_retune_allowed": False,
    "cell_replacement_after_freeze_allowed": False,
}
_EXPECTED_RUNTIME = {
    "logical_cpu_count": 56,
    "logical_cpu_reserve": 4,
    "maximum_outer_units": 3,
    "native_threads": 1,
    "adaptive_waves_sequential": True,
}
_EXPECTED_FIELDS = {
    "schema_version",
    "evidence_scope",
    "primary_proposal",
    "proposal_comparators",
    "proposal_ablations",
    "primary_endpoint",
    "primary_estimand",
    "scout_paths_per_action",
    "verification_paths_per_action",
    "maximum_candidate_cells",
    "maximum_scoped_cells",
    "maximum_cells_per_family",
    "minimum_verified_cells_same_family",
    "regret_tolerance",
    "family_alpha",
    "planned_non_no_action_count",
    "simultaneous_action_family_fixed_before_outcomes",
    "regret_units",
    "regret_region_rule",
    "joint_confidence_claim",
    "selected_config_embedded_in_committed_freeze",
    "verification_seed_hash_required",
    "scout_seed_namespace",
    "verification_seed_namespace",
    "failure_budget",
    "runtime",
}


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _clopper_pearson_interval(
    count: int,
    n: int,
    *,
    interval_alpha: float,
) -> tuple[float, float]:
    lower = (
        0.0
        if int(count) == 0
        else float(
            beta.ppf(
                interval_alpha / 2.0,
                int(count),
                int(n) - int(count) + 1,
            )
        )
    )
    upper = (
        1.0
        if int(count) == int(n)
        else float(
            beta.ppf(
                1.0 - interval_alpha / 2.0,
                int(count) + 1,
                int(n) - int(count),
            )
        )
    )
    return lower, upper


def _simultaneous_paired_bernoulli_interval(
    paired_differences: np.ndarray,
    *,
    candidate_count: int,
    family_alpha: float,
) -> dict[str, Any]:
    values = np.asarray(paired_differences, dtype=int).reshape(-1)
    if (
        values.size == 0
        or not np.all(np.isin(values, (-1, 0, 1)))
    ):
        raise ValueError(
            "paired Bernoulli differences must contain only -1, 0, or 1"
        )
    candidates = int(candidate_count)
    alpha = float(family_alpha)
    if candidates <= 0:
        raise ValueError("candidate_count must be positive")
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    n = int(values.size)
    plus_count = int(np.sum(values == 1))
    minus_count = int(np.sum(values == -1))
    component_interval_alpha = float(alpha / (2.0 * candidates))
    plus_lcb, plus_ucb = _clopper_pearson_interval(
        plus_count,
        n,
        interval_alpha=component_interval_alpha,
    )
    minus_lcb, minus_ucb = _clopper_pearson_interval(
        minus_count,
        n,
        interval_alpha=component_interval_alpha,
    )
    return {
        "n_pairs": n,
        "candidate_count": candidates,
        "planned_look_count": 1,
        "confidence_delta": alpha,
        "component_interval_alpha": component_interval_alpha,
        "plus_count": plus_count,
        "minus_count": minus_count,
        "tie_count": int(n - plus_count - minus_count),
        "plus_probability_lcb": plus_lcb,
        "plus_probability_ucb": plus_ucb,
        "minus_probability_lcb": minus_lcb,
        "minus_probability_ucb": minus_ucb,
        "delta_p_hat": float((plus_count - minus_count) / n),
        "delta_p_lcb": float(plus_lcb - minus_ucb),
        "delta_p_ucb": float(plus_ucb - minus_lcb),
    }


def _normalized_seed_namespace(
    raw: Any,
    *,
    expected_formula: str,
    label: str,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} seed namespace must be a mapping")
    value = deepcopy(dict(raw))
    if set(value) != {"formula", "pair_index_origin", "seeds"}:
        raise ValueError(f"{label} seed namespace fields differ")
    if str(value["formula"]) != expected_formula:
        raise ValueError(f"{label} seed formula differs from the freeze")
    if int(value["pair_index_origin"]) != 1:
        raise ValueError(f"{label} pair_index must start at one")
    seeds = list(value["seeds"])
    if (
        not seeds
        or any(isinstance(seed, bool) or int(seed) != seed for seed in seeds)
        or len(set(int(seed) for seed in seeds)) != len(seeds)
    ):
        raise ValueError(f"{label} seeds must be unique integers")
    value["pair_index_origin"] = 1
    value["seeds"] = [int(seed) for seed in seeds]
    return value


def validate_scoped_applicability_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate development/verification separation and one-repair stop rules."""

    if not isinstance(contract, Mapping):
        raise ValueError("scoped applicability contract must be a mapping")
    value = deepcopy(dict(contract))
    if set(value) != _EXPECTED_FIELDS:
        raise ValueError("scoped applicability contract fields differ")
    exact = {
        "schema_version": SCOprospective_design_SCHEMA_VERSION,
        "evidence_scope": "E0_E1_only",
        "primary_proposal": PRIMARY_PROPOSAL,
        "proposal_comparators": _EXPECTED_COMPARATORS,
        "proposal_ablations": {
            "RA_G2_025": {
                "graph_weight": 0.25,
                "retune_allowed": False,
            }
        },
        "primary_endpoint": "all_jobs_complete_by_due",
        "primary_estimand": "paired_crn_delta_p",
        "scout_paths_per_action": SCOUT_PATHS,
        "verification_paths_per_action": VERIFICATION_PATHS,
        "maximum_candidate_cells": 12,
        "maximum_scoped_cells": 4,
        "maximum_cells_per_family": 2,
        "minimum_verified_cells_same_family": 2,
        "regret_tolerance": REGRET_TOLERANCE,
        "family_alpha": FAMILY_ALPHA,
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
        "failure_budget": _EXPECTED_FAILURE_BUDGET,
        "runtime": _EXPECTED_RUNTIME,
    }
    for key, expected in exact.items():
        if value[key] != expected:
            label = "RA_G2_025" if key == "proposal_ablations" else key
            raise ValueError(f"{label} differs from the frozen scoped contract")
    scout = _normalized_seed_namespace(
        value["scout_seed_namespace"],
        expected_formula=(
            "202612000000 + 1000*cell_index + pair_index"
        ),
        label="scout",
    )
    verification = _normalized_seed_namespace(
        value["verification_seed_namespace"],
        expected_formula=(
            "202613000000 + 1000*scoped_index + pair_index"
        ),
        label="verification",
    )
    if not set(scout["seeds"]).isdisjoint(verification["seeds"]):
        raise ValueError(
            "development scout and frozen verification seeds must be disjoint"
        )
    value["scout_seed_namespace"] = scout
    value["verification_seed_namespace"] = verification
    return value


def classify_baseline_mechanism(
    baseline_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify a pre-action mechanism without reading action outcomes.

    Each input row is one whole-path unit and may carry stage blocking,
    utilization, AGV utilization, and a failure indicator.  Classification is
    deliberately conditional: a mechanism is eligible only when failures vary
    and its leading pressure exceeds the frozen margin.
    """

    rows = [dict(row) for row in baseline_rows]
    if not rows:
        raise ValueError("baseline mechanism rows must not be empty")
    outcomes = np.asarray(
        [float(row.get("failure", math.nan)) for row in rows],
        dtype=float,
    )
    if (
        not np.all(np.isfinite(outcomes))
        or not np.all(np.isin(outcomes, (0.0, 1.0)))
    ):
        raise ValueError("baseline failure outcomes must be binary")
    pressure = {
        "terminal_machine": float(
            np.mean(
                [
                    float(row.get("terminal_machine_pressure", 0.0))
                    for row in rows
                ]
            )
        ),
        "transport_agv": float(
            np.mean(
                [float(row.get("transport_agv_pressure", 0.0)) for row in rows]
            )
        ),
        "buffer_spillback": float(
            np.mean(
                [float(row.get("buffer_spillback_pressure", 0.0)) for row in rows]
            )
        ),
    }
    if not all(math.isfinite(value) and value >= 0.0 for value in pressure.values()):
        raise ValueError("baseline pressure metrics must be finite and nonnegative")
    ranked = sorted(pressure, key=lambda key: (-pressure[key], key))
    leading = ranked[0]
    margin = float(pressure[ranked[0]] - pressure[ranked[1]])
    outcome_identified = bool(np.unique(outcomes).size == 2)
    eligible = bool(
        outcome_identified
        and pressure[leading] > 0.0
        and margin >= 0.02
    )
    return {
        "schema_version": "production-design-baseline-mechanism-v1",
        "statistical_unit": "whole_path",
        "outcome_identified": outcome_identified,
        "pressure_by_family": pressure,
        "leading_family": leading if eligible else "inactive_or_ambiguous",
        "leading_margin": margin,
        "mechanism_eligible": eligible,
        "uses_action_outcomes": False,
    }


def _scout_rejection_reasons(
    row: Mapping[str, Any],
    *,
    primary_proposal: str,
    regret_tolerance: float,
) -> list[str]:
    reasons: list[str] = []
    if row.get("mechanism_eligible") is not True:
        reasons.append("baseline_mechanism_not_eligible")
    if row.get("endpoint_identified") is not True:
        reasons.append("primary_endpoint_not_identified")
    if str(row.get("primary_proposal", "")) != primary_proposal:
        reasons.append("primary_proposal_mismatch")
    action_id = str(row.get("selected_action_id", "")).strip()
    if not action_id or action_id == "no_action":
        reasons.append("no_positive_proposal_action")
    delta = float(row.get("selected_delta_p_hat", math.nan))
    if not math.isfinite(delta) or delta <= 0.0:
        reasons.append("development_uplift_not_positive")
    regret = float(row.get("selected_regret_hat", math.nan))
    if not math.isfinite(regret) or regret > float(regret_tolerance):
        reasons.append("development_regret_exceeds_tolerance")
    if row.get("mechanism_direction_consistent") is not True:
        reasons.append("mechanism_direction_not_consistent")
    if row.get("single_seed_driven") is not False:
        reasons.append("single_seed_driven_or_unidentified")
    return reasons


def freeze_scoped_case_set(
    scouting_rows: Sequence[Mapping[str, Any]],
    *,
    primary_proposal: str,
    regret_tolerance: float,
) -> dict[str, Any]:
    """Freeze at most two cells per family and preserve every rejected row."""

    proposal = str(primary_proposal)
    tolerance = float(regret_tolerance)
    if proposal != PRIMARY_PROPOSAL:
        raise ValueError("scoped freeze primary proposal must be G2_KBE_1")
    if not math.isclose(tolerance, REGRET_TOLERANCE, abs_tol=1e-12):
        raise ValueError("scoped freeze regret tolerance must remain 0.03")
    rows = [deepcopy(dict(row)) for row in scouting_rows]
    if not rows:
        raise ValueError("scouting rows must not be empty")
    ids = [str(row.get("cell_id", "")).strip() for row in rows]
    if any(not cell_id for cell_id in ids) or len(set(ids)) != len(ids):
        raise ValueError("scouting cell identifiers must be unique")
    for row, cell_id in zip(rows, ids, strict=True):
        row["cell_id"] = cell_id
        family = str(row.get("family", "")).strip()
        if not family:
            raise ValueError("every scouting row requires a mechanism family")
        row["family"] = family
        row["rejection_reasons"] = _scout_rejection_reasons(
            row,
            primary_proposal=proposal,
            regret_tolerance=tolerance,
        )

    eligible_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not row["rejection_reasons"]:
            eligible_by_family[row["family"]].append(row)
    for family_rows in eligible_by_family.values():
        family_rows.sort(
            key=lambda row: (
                -float(row["selected_delta_p_hat"]),
                float(row["selected_regret_hat"]),
                str(row["cell_id"]),
            )
        )

    family_order = sorted(
        eligible_by_family,
        key=lambda family: (
            -min(2, len(eligible_by_family[family])),
            -float(eligible_by_family[family][0]["selected_delta_p_hat"]),
            family,
        ),
    )
    selected: list[dict[str, Any]] = []
    for family in family_order:
        if len(selected) >= 4:
            break
        capacity = min(2, 4 - len(selected))
        selected.extend(eligible_by_family[family][:capacity])
    selected_ids = {row["cell_id"] for row in selected}

    unselected: list[dict[str, Any]] = []
    for row in rows:
        if row["cell_id"] in selected_ids:
            continue
        preserved = deepcopy(row)
        if not preserved["rejection_reasons"]:
            preserved["rejection_reasons"] = [
                "frozen_scope_capacity_reached"
            ]
        unselected.append(preserved)
    selected = sorted(selected, key=lambda row: row["cell_id"])
    unselected.sort(key=lambda row: row["cell_id"])
    verification_seed_commitments = []
    for scoped_index, row in enumerate(selected):
        first_seed = 202_613_000_000 + 1_000 * scoped_index + 1
        seeds = np.arange(
            first_seed,
            first_seed + VERIFICATION_PATHS,
            dtype=np.int64,
        )
        verification_seed_commitments.append(
            {
                "cell_id": row["cell_id"],
                "scoped_index": scoped_index,
                "formula": (
                    "202613000000 + 1000*scoped_index + pair_index"
                ),
                "pair_index_origin": 1,
                "n_pairs": VERIFICATION_PATHS,
                "first_seed": int(seeds[0]),
                "last_seed": int(seeds[-1]),
                "seed_vector_sha256": hashlib.sha256(
                    seeds.astype("<i8", copy=False).tobytes()
                ).hexdigest(),
            }
        )

    families = sorted({row["family"] for row in rows})
    selected_counts = {
        family: sum(row["family"] == family for row in selected)
        for family in families
    }
    dispositions = {
        family: (
            "frozen_for_scoped_verification"
            if selected_counts[family] > 0
            else "applicability_boundary"
        )
        for family in families
    }
    payload = {
        "schema_version": "production-design-scoped-freeze-v1",
        "status": "scoped_set_frozen_before_verification",
        "primary_proposal": proposal,
        "regret_tolerance": tolerance,
        "selected_cell_ids": [row["cell_id"] for row in selected],
        "selected_families": sorted(
            {row["family"] for row in selected}
        ),
        "selected_cells": selected,
        "unselected_cells": unselected,
        "family_dispositions": dispositions,
        "maximum_cells_per_family": 2,
        "maximum_scoped_cells": 4,
        "verification_outcomes_read": False,
        "cell_replacement_after_freeze_allowed": False,
        "verification_seed_commitments": verification_seed_commitments,
    }
    payload["freeze_sha256"] = _canonical_sha256(payload)
    return payload


def verify_scoped_wave(
    frozen: Mapping[str, Any],
    verification_wave: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify that a disjoint wave uses exactly the already-frozen cell set."""

    frozen_value = deepcopy(dict(frozen))
    wave = deepcopy(dict(verification_wave))
    if str(wave.get("schema_version", "")) != SCOprospective_design_WAVE_SCHEMA_VERSION:
        raise ValueError("unsupported scoped verification wave schema")
    if wave.get("scout_rows_pooled") is not False:
        raise ValueError("scouting rows cannot be pooled into verification")
    rows = [dict(row) for row in wave.get("cells", ())]
    observed = [str(row.get("cell_id", "")).strip() for row in rows]
    expected = [str(value) for value in frozen_value.get("selected_cell_ids", ())]
    if sorted(observed) != sorted(expected) or len(observed) != len(set(observed)):
        raise ValueError(
            "verification cells differ from the frozen scoped set"
        )
    if any(int(row.get("n_pairs", 0)) != VERIFICATION_PATHS for row in rows):
        raise ValueError("scoped verification requires exactly 512 new pairs")
    commitments = {
        str(row.get("cell_id", "")): dict(row)
        for row in frozen_value.get("verification_seed_commitments", ())
    }
    if set(commitments) != set(expected):
        raise ValueError("frozen scoped set seed commitments are incomplete")
    for row in rows:
        cell_id = str(row["cell_id"])
        observed_hash = str(row.get("seed_vector_sha256", ""))
        expected_hash = str(commitments[cell_id]["seed_vector_sha256"])
        if observed_hash != expected_hash:
            raise ValueError(
                "scoped verification seed identity differs from the "
                "frozen scoped set"
            )
    return {
        "schema_version": "production-design-scoped-wave-check-v1",
        "status": "frozen_scoped_wave_verified",
        "freeze_sha256": str(frozen_value.get("freeze_sha256", "")),
        "cell_ids": sorted(observed),
        "scout_rows_pooled": False,
        "cell_replacement_count": 0,
    }


def _binary_vector(values: Any, *, name: str) -> np.ndarray:
    raw = np.asarray(values).reshape(-1)
    if (
        raw.size == 0
        or not np.all(np.isfinite(raw))
        or not np.all(np.isin(raw, (0, 1)))
    ):
        raise ValueError(f"{name} must be a nonempty binary vector")
    return raw.astype(np.uint8, copy=False)


def recensor_deadline_success(
    lateness_at_zero_shift: np.ndarray,
    *,
    due_shift_min: float,
) -> np.ndarray:
    """Re-evaluate a uniform deadline shift on one frozen physical trace."""

    lateness = np.asarray(
        lateness_at_zero_shift,
        dtype=float,
    ).reshape(-1)
    shift = float(due_shift_min)
    if (
        lateness.size == 0
        or not np.all(np.isfinite(lateness))
        or not math.isfinite(shift)
    ):
        raise ValueError(
            "deadline recensoring requires finite lateness and due shift"
        )
    return np.asarray(lateness <= shift, dtype=np.uint8)


def _ordered_finite_difference(
    *,
    estimate: float,
    lower: float,
    upper: float,
    parameter_span: float,
) -> tuple[float, float, float]:
    span = float(parameter_span)
    if not math.isfinite(span) or abs(span) <= 1e-15:
        raise ValueError("sensitivity parameter span must be nonzero")
    estimate_value = float(estimate) / span
    endpoints = (float(lower) / span, float(upper) / span)
    return estimate_value, min(endpoints), max(endpoints)


def paired_local_sensitivity(
    lower: np.ndarray,
    upper: np.ndarray,
    parameter_lower: float,
    parameter_upper: float,
    *,
    pairing_identity_lower: str,
    pairing_identity_upper: str,
    family_alpha: float = FAMILY_ALPHA,
) -> dict[str, Any]:
    """Return a paired success slope only for one physical-trace identity."""

    lower_values = _binary_vector(lower, name="lower")
    upper_values = _binary_vector(upper, name="upper")
    if lower_values.size != upper_values.size:
        raise ValueError("paired sensitivity vectors must be aligned")
    lower_identity = str(pairing_identity_lower).strip()
    upper_identity = str(pairing_identity_upper).strip()
    if not lower_identity or lower_identity != upper_identity:
        raise ValueError(
            "paired local sensitivity requires one pairing identity"
        )
    alpha = float(family_alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    parameter_low = float(parameter_lower)
    parameter_high = float(parameter_upper)
    if not math.isfinite(parameter_low) or not math.isfinite(parameter_high):
        raise ValueError("sensitivity parameters must be finite")
    span = float(parameter_high - parameter_low)
    differences = upper_values.astype(int) - lower_values.astype(int)
    interval = _simultaneous_paired_bernoulli_interval(
        differences,
        candidate_count=1,
        family_alpha=alpha,
    )
    slope_hat, slope_lcb, slope_ucb = _ordered_finite_difference(
        estimate=float(interval["delta_p_hat"]),
        lower=float(interval["delta_p_lcb"]),
        upper=float(interval["delta_p_ucb"]),
        parameter_span=span,
    )
    standard_error = (
        float(
            np.std(differences.astype(float), ddof=1)
            / math.sqrt(differences.size)
            / abs(span)
        )
        if differences.size > 1
        else 0.0
    )
    lower_rate = float(np.mean(lower_values))
    elasticity = (
        None
        if lower_rate <= 0.0 or abs(parameter_low) <= 1e-15
        else float(slope_hat * parameter_low / lower_rate)
    )
    return {
        "schema_version": (
            "production-design-paired-local-sensitivity-v1"
        ),
        "estimand": "pathwise_paired_success_probability_finite_difference",
        "pairing_identity": lower_identity,
        "pathwise_paired_claim_authorized": True,
        "n_pairs": int(lower_values.size),
        "parameter_lower": parameter_low,
        "parameter_upper": parameter_high,
        "parameter_span": span,
        "success_lower_hat": lower_rate,
        "success_upper_hat": float(np.mean(upper_values)),
        "paired_difference_hat": float(interval["delta_p_hat"]),
        "paired_difference_lcb": float(interval["delta_p_lcb"]),
        "paired_difference_ucb": float(interval["delta_p_ucb"]),
        "slope_hat": slope_hat,
        "slope_lcb": slope_lcb,
        "slope_ucb": slope_ucb,
        "slope_standard_error": standard_error,
        "elasticity_at_lower": elasticity,
        "paired_interval": interval,
    }


def _normalized_delta_interval(
    value: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} interval must be a mapping")
    normalized = {
        key: float(value.get(key, math.nan))
        for key in ("delta_p_hat", "delta_p_lcb", "delta_p_ucb")
    }
    if (
        not all(math.isfinite(item) for item in normalized.values())
        or not (
            -1.0
            <= normalized["delta_p_lcb"]
            <= normalized["delta_p_hat"]
            <= normalized["delta_p_ucb"]
            <= 1.0
        )
    ):
        raise ValueError(f"{label} paired interval is invalid")
    return normalized


def _uplift_interval_sensitivity(
    lower_interval: Mapping[str, Any],
    upper_interval: Mapping[str, Any],
    parameter_lower: float,
    parameter_upper: float,
) -> dict[str, Any]:
    lower = _normalized_delta_interval(
        lower_interval,
        label="lower-cell",
    )
    upper = _normalized_delta_interval(
        upper_interval,
        label="upper-cell",
    )
    parameter_low = float(parameter_lower)
    parameter_high = float(parameter_upper)
    if not math.isfinite(parameter_low) or not math.isfinite(parameter_high):
        raise ValueError("sensitivity parameters must be finite")
    span = float(parameter_high - parameter_low)
    contrast_hat = float(upper["delta_p_hat"] - lower["delta_p_hat"])
    contrast_lcb = float(upper["delta_p_lcb"] - lower["delta_p_ucb"])
    contrast_ucb = float(upper["delta_p_ucb"] - lower["delta_p_lcb"])
    slope_hat, slope_lcb, slope_ucb = _ordered_finite_difference(
        estimate=contrast_hat,
        lower=contrast_lcb,
        upper=contrast_ucb,
        parameter_span=span,
    )
    return {
        "parameter_lower": parameter_low,
        "parameter_upper": parameter_high,
        "parameter_span": span,
        "contrast_hat": contrast_hat,
        "contrast_lcb": contrast_lcb,
        "contrast_ucb": contrast_ucb,
        "slope_hat": slope_hat,
        "slope_lcb": slope_lcb,
        "slope_ucb": slope_ucb,
        "lower_interval": lower,
        "upper_interval": upper,
    }


def independent_cell_uplift_sensitivity(
    lower_interval: Mapping[str, Any],
    upper_interval: Mapping[str, Any],
    parameter_lower: float,
    parameter_upper: float,
) -> dict[str, Any]:
    """Contrast cellwise paired uplifts without inventing pathwise pairing."""

    return {
        "schema_version": (
            "production-design-independent-cell-uplift-sensitivity-v1"
        ),
        "estimand": "difference_of_cellwise_paired_action_uplifts",
        "within_cell_action_uplifts_paired": True,
        "pathwise_paired_claim_authorized": False,
        "cross_cell_interval_method": (
            "simultaneous_interval_arithmetic_without_index_pairing"
        ),
        **_uplift_interval_sensitivity(
            lower_interval,
            upper_interval,
            parameter_lower,
            parameter_upper,
        ),
    }


def same_trace_uplift_sensitivity(
    lower_interval: Mapping[str, Any],
    upper_interval: Mapping[str, Any],
    parameter_lower: float,
    parameter_upper: float,
    *,
    pairing_identity_lower: str,
    pairing_identity_upper: str,
) -> dict[str, Any]:
    """Contrast action uplift across recensorings of one physical trace."""

    lower_identity = str(pairing_identity_lower).strip()
    upper_identity = str(pairing_identity_upper).strip()
    if not lower_identity or lower_identity != upper_identity:
        raise ValueError(
            "same-trace uplift sensitivity requires one pairing identity"
        )
    return {
        "schema_version": (
            "production-design-same-trace-uplift-sensitivity-v1"
        ),
        "estimand": "same_trace_paired_action_uplift_finite_difference",
        "within_cell_action_uplifts_paired": True,
        "pathwise_paired_claim_authorized": True,
        "cross_cell_interval_method": (
            "same_trace_simultaneous_interval_arithmetic"
        ),
        "pairing_identity": lower_identity,
        **_uplift_interval_sensitivity(
            lower_interval,
            upper_interval,
            parameter_lower,
            parameter_upper,
        ),
    }


def refine_boundary(
    evaluated_cells: Sequence[Mapping[str, Any]],
    axis: str,
    max_depth: int = 1,
) -> dict[str, Any]:
    """Bracket observed status changes without inventing an exact threshold."""

    axis_name = str(axis).strip()
    depth_limit = int(max_depth)
    if not axis_name or depth_limit < 0 or depth_limit != max_depth:
        raise ValueError("boundary axis or max_depth is invalid")
    rows = [deepcopy(dict(row)) for row in evaluated_cells]
    if not rows:
        raise ValueError("boundary refinement requires evaluated cells")
    unique: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        cell_id = str(row.get("cell_id", "")).strip()
        state_id = str(row.get("realized_state_id", "")).strip()
        status = str(row.get("boundary_status", "")).strip()
        value = float(row.get(axis_name, math.nan))
        depth = int(row.get("refinement_depth", 0))
        if (
            not cell_id
            or not state_id
            or not status
            or not math.isfinite(value)
            or depth < 0
        ):
            raise ValueError("boundary cell identity is incomplete")
        normalized = {
            **row,
            "cell_id": cell_id,
            "realized_state_id": state_id,
            "boundary_status": status,
            axis_name: value,
            "refinement_depth": depth,
        }
        if state_id in unique:
            previous = unique[state_id]
            if (
                float(previous[axis_name]) != value
                or str(previous["boundary_status"]) != status
            ):
                raise ValueError(
                    "duplicate realized state has conflicting boundary identity"
                )
            duplicates += 1
            continue
        unique[state_id] = normalized
    ordered = sorted(
        unique.values(),
        key=lambda row: (
            float(row[axis_name]),
            str(row["realized_state_id"]),
        ),
    )
    intervals = []
    for lower_row, upper_row in zip(ordered, ordered[1:], strict=False):
        lower_value = float(lower_row[axis_name])
        upper_value = float(upper_row[axis_name])
        if (
            lower_value >= upper_value
            or str(lower_row["boundary_status"])
            == str(upper_row["boundary_status"])
        ):
            continue
        intervals.append(
            {
                "axis": axis_name,
                "lower": lower_value,
                "upper": upper_value,
                "interval_width": float(upper_value - lower_value),
                "lower_status": str(lower_row["boundary_status"]),
                "upper_status": str(upper_row["boundary_status"]),
                "exact_threshold_claimed": False,
            }
        )
    refinement_count = max(
        (int(row["refinement_depth"]) for row in ordered),
        default=0,
    )
    return {
        "schema_version": "production-design-bounded-boundary-v1",
        "axis": axis_name,
        "status": (
            "boundary_bracketed"
            if intervals
            else "no_boundary_observed_on_unique_realized_states"
        ),
        "input_cell_count": len(rows),
        "unique_realized_state_count": len(ordered),
        "duplicate_realized_state_count": duplicates,
        "refinement_run_count": refinement_count,
        "maximum_refinement_depth": depth_limit,
        "refinement_budget_exhausted": refinement_count >= depth_limit,
        "exact_threshold_claimed": False,
        "boundary_intervals": intervals,
        "evaluated_unique_states": ordered,
    }


def action_interaction(
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    delta_ab: np.ndarray,
    *,
    family_alpha: float = FAMILY_ALPHA,
) -> dict[str, Any]:
    """Return a secondary whole-path interaction diagnostic."""

    arrays = [
        np.asarray(values, dtype=float).reshape(-1)
        for values in (delta_a, delta_b, delta_ab)
    ]
    if (
        any(values.size == 0 for values in arrays)
        or len({values.size for values in arrays}) != 1
        or any(not np.all(np.isfinite(values)) for values in arrays)
        or any(
            not np.all(np.isin(values, (-1.0, 0.0, 1.0)))
            for values in arrays
        )
    ):
        raise ValueError(
            "interaction inputs must be aligned paired action differences"
        )
    alpha = float(family_alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    interaction = arrays[2] - arrays[0] - arrays[1]
    if np.any(interaction < -2.0) or np.any(interaction > 2.0):
        raise ValueError("paired action differences are factorially inconsistent")
    n_pairs = int(interaction.size)
    estimate = float(np.mean(interaction))
    standard_error = (
        float(np.std(interaction, ddof=1) / math.sqrt(n_pairs))
        if n_pairs > 1
        else 0.0
    )
    radius = float(
        4.0 * math.sqrt(math.log(2.0 / alpha) / (2.0 * n_pairs))
    )
    lower_bound = float(max(-2.0, estimate - radius))
    upper_bound = float(min(2.0, estimate + radius))
    if upper_bound < 0.0:
        status = "substitutive_interaction_secondary_supported"
    elif lower_bound > 0.0:
        status = "complementary_interaction_secondary_supported"
    else:
        status = "interaction_secondary_statistically_nonidentified"
    return {
        "schema_version": (
            "production-design-whole-path-interaction-secondary-v1"
        ),
        "analysis_role": (
            "secondary_whole_path_interaction_not_primary_simultaneous_gate"
        ),
        "interval_method": "bounded_hoeffding_range_minus2_plus2",
        "family_alpha": alpha,
        "n_pairs": n_pairs,
        "interaction_hat": estimate,
        "interaction_standard_error": standard_error,
        "interaction_lcb": lower_bound,
        "interaction_ucb": upper_bound,
        "status": status,
    }


def simultaneous_discordance_intervals(
    baseline_success: np.ndarray,
    action_success: Mapping[str, np.ndarray],
    *,
    family_alpha: float,
) -> dict[str, Mapping[str, Any]]:
    """Bonferroni intervals from positive/negative paired discordance counts."""

    baseline = _binary_vector(baseline_success, name="baseline_success")
    if not action_success:
        raise ValueError("action_success must not be empty")
    alpha = float(family_alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    arrays = {
        str(action_id): _binary_vector(
            values,
            name=f"action_success[{action_id!r}]",
        )
        for action_id, values in action_success.items()
    }
    if any(array.size != baseline.size for array in arrays.values()):
        raise ValueError("all paired success vectors must have equal length")
    if "no_action" not in arrays:
        raise ValueError("planned action family requires no_action")
    if not np.array_equal(arrays["no_action"], baseline):
        raise ValueError("no_action must equal the paired baseline vector")
    candidate_count = len(arrays) - 1
    if candidate_count <= 0:
        raise ValueError("planned action family requires a non-no_action")
    planned_action_ids = sorted(
        action_id for action_id in arrays if action_id != "no_action"
    )
    output: dict[str, Mapping[str, Any]] = {}
    for action_id, action in sorted(arrays.items()):
        differences = action.astype(int) - baseline.astype(int)
        if action_id == "no_action":
            output[action_id] = {
                "n_pairs": int(baseline.size),
                "candidate_count": candidate_count,
                "planned_look_count": 1,
                "confidence_delta": alpha,
                "planned_action_ids": planned_action_ids,
                "plus_count": 0,
                "minus_count": 0,
                "tie_count": int(baseline.size),
                "delta_p_hat": 0.0,
                "delta_p_lcb": 0.0,
                "delta_p_ucb": 0.0,
            }
        else:
            output[action_id] = {
                **_simultaneous_paired_bernoulli_interval(
                    differences,
                    candidate_count=candidate_count,
                    family_alpha=alpha,
                ),
                "planned_action_ids": planned_action_ids,
            }
    return output


def scoped_regret_certificate(
    paired_utilities: Mapping[str, np.ndarray],
    selected_action_id: str,
    *,
    family_alpha: float,
    deterministic_offsets: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return max simultaneous UCB of ``U(a)-U(selected)``.

    The stochastic component is one paired binary-success vector per action.
    Deterministic probability-equivalent cost offsets may be supplied for a
    frozen benefit/cost region.  Exact discordance intervals are simultaneous
    over every predeclared competitor; observed ties never shrink the family.
    """

    selected = str(selected_action_id)
    if selected not in paired_utilities:
        raise ValueError("selected action is absent from paired utilities")
    alpha = float(family_alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must be in (0, 1)")
    arrays = {
        str(action_id): _binary_vector(
            values,
            name=f"paired_utilities[{action_id!r}]",
        )
        for action_id, values in paired_utilities.items()
    }
    if (
        len(arrays) < 2
        or len({array.size for array in arrays.values()}) != 1
    ):
        raise ValueError(
            "paired utility vectors must include aligned selected/competitor "
            "binary outcomes"
        )
    offsets = (
        {action_id: 0.0 for action_id in arrays}
        if deterministic_offsets is None
        else {
            str(action_id): float(value)
            for action_id, value in deterministic_offsets.items()
        }
    )
    if (
        set(offsets) != set(arrays)
        or any(not math.isfinite(value) for value in offsets.values())
    ):
        raise ValueError(
            "deterministic utility offsets must align and be finite"
        )
    selected_values = arrays[selected]
    comparison_count = len(arrays) - 1
    planned_action_ids = sorted(
        action_id for action_id in arrays if action_id != selected
    )
    rows: list[dict[str, Any]] = []
    for action_id, values in sorted(arrays.items()):
        offset_difference = float(
            offsets[action_id] - offsets[selected]
        )
        if action_id == selected:
            interval = {
                "n_pairs": int(values.size),
                "candidate_count": comparison_count,
                "planned_look_count": 1,
                "confidence_delta": alpha,
                "plus_count": 0,
                "minus_count": 0,
                "tie_count": int(values.size),
                "delta_p_hat": 0.0,
                "delta_p_lcb": 0.0,
                "delta_p_ucb": 0.0,
            }
        else:
            interval = _simultaneous_paired_bernoulli_interval(
                values.astype(int) - selected_values.astype(int),
                candidate_count=comparison_count,
                family_alpha=alpha,
            )
        estimate = float(interval["delta_p_hat"] + offset_difference)
        lower = float(interval["delta_p_lcb"] + offset_difference)
        upper = float(interval["delta_p_ucb"] + offset_difference)
        rows.append(
            {
                "action_id": action_id,
                "n_pairs": int(values.size),
                "paired_success_difference": interval,
                "deterministic_offset_difference": offset_difference,
                "probability_equivalent_utility_difference_hat": estimate,
                "probability_equivalent_utility_difference_lcb": lower,
                "probability_equivalent_utility_difference_ucb": upper,
            }
        )
    regret_hat = max(
        0.0,
        max(
            float(
                row["probability_equivalent_utility_difference_hat"]
            )
            for row in rows
        ),
    )
    regret_ucb = max(
        0.0,
        max(
            float(
                row["probability_equivalent_utility_difference_ucb"]
            )
            for row in rows
        ),
    )
    return {
        "schema_version": "production-design-scoped-regret-v1",
        "selected_action_id": selected,
        "confidence_method": (
            "bonferroni_clopper_pearson_paired_success_with_"
            "deterministic_cost_offsets"
        ),
        "units": "absolute_success_probability_equivalent",
        "confidence_delta": alpha,
        "comparison_count": comparison_count,
        "planned_competitor_action_ids": planned_action_ids,
        "regret_hat": regret_hat,
        "regret_ucb": regret_ucb,
        "regret_nonnegative_hat": regret_hat,
        "regret_nonnegative_ucb": regret_ucb,
        "economic_regret_hat": float(-regret_hat),
        "action_rows": rows,
    }


def audit_seed_collisions(
    *,
    scout_seeds: Sequence[int],
    verification_seeds: Sequence[int],
    historical_seed_sources: Mapping[str, Sequence[int]],
) -> dict[str, Any]:
    """Block reuse across development, reserved verification, and history."""

    scout = [int(value) for value in scout_seeds]
    verification = [int(value) for value in verification_seeds]
    if (
        not scout
        or not verification
        or len(set(scout)) != len(scout)
        or len(set(verification)) != len(verification)
    ):
        raise ValueError("prospective seed vectors must be nonempty and unique")
    history = {
        str(source): [int(value) for value in values]
        for source, values in historical_seed_sources.items()
    }
    if any(not source for source in history):
        raise ValueError("historical seed source names must be nonempty")
    collisions: list[dict[str, Any]] = []
    overlap = sorted(set(scout) & set(verification))
    collisions.extend(
        {
            "seed": seed,
            "left": "development_scout",
            "right": "reserved_scoped_verification",
        }
        for seed in overlap
    )
    for source, values in history.items():
        observed = set(values)
        collisions.extend(
            {
                "seed": seed,
                "left": "development_scout",
                "right": source,
            }
            for seed in sorted(set(scout) & observed)
        )
        collisions.extend(
            {
                "seed": seed,
                "left": "reserved_scoped_verification",
                "right": source,
            }
            for seed in sorted(set(verification) & observed)
        )
    if collisions:
        raise ValueError(
            f"seed collision audit failed with {len(collisions)} collision(s)"
        )
    source_rows = [
        {
            "source": source,
            "seed_count": len(values),
            "minimum_seed": min(values) if values else None,
            "maximum_seed": max(values) if values else None,
            "seed_vector_sha256": _canonical_sha256(values),
        }
        for source, values in sorted(history.items())
    ]
    return {
        "schema_version": "production-design-seed-collision-audit-v1",
        "status": "passed",
        "collision_count": 0,
        "scout_verification_disjoint": True,
        "scout_seed_count": len(scout),
        "verification_seed_count": len(verification),
        "scout_seed_vector_sha256": _canonical_sha256(scout),
        "verification_seed_vector_sha256": _canonical_sha256(verification),
        "historical_sources": source_rows,
    }


def build_scoped_decision_certificate(
    *,
    baseline_success: np.ndarray,
    action_success: Mapping[str, np.ndarray],
    action_costs: Mapping[str, float],
    selected_action_id: str,
    benefit_grid: Sequence[float],
    cost_scale_grid: Sequence[float],
    family_alpha: float,
    simultaneous_scope_count: int,
    regret_tolerance: float,
) -> dict[str, Any]:
    """Certify one frozen proposal under frozen-set-wide alpha allocation.

    ``family_alpha`` is the marginal alpha for each global certificate family.
    It is divided across ``simultaneous_scope_count`` frozen cells before the
    fixed within-cell action multiplicity is handled.
    """

    selected = str(selected_action_id)
    if selected not in action_success or set(action_success) != set(action_costs):
        raise ValueError("selected action, paired vectors, and costs must align")
    costs = {str(key): float(value) for key, value in action_costs.items()}
    if (
        "no_action" not in costs
        or costs["no_action"] != 0.0
        or any(not math.isfinite(value) or value < 0.0 for value in costs.values())
    ):
        raise ValueError("action costs require a zero-cost no_action")
    benefits = sorted({float(value) for value in benefit_grid})
    scales = sorted({float(value) for value in cost_scale_grid})
    if (
        not benefits
        or not scales
        or any(not math.isfinite(value) or value <= 0.0 for value in benefits)
        or any(not math.isfinite(value) or value <= 0.0 for value in scales)
    ):
        raise ValueError("benefit and cost grids must be finite and positive")
    tolerance = float(regret_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("regret tolerance must be finite and nonnegative")
    global_family_alpha = float(family_alpha)
    scope_count = int(simultaneous_scope_count)
    if (
        not math.isfinite(global_family_alpha)
        or not 0.0 < global_family_alpha < 1.0
    ):
        raise ValueError("family_alpha must be in (0, 1)")
    if scope_count <= 0 or scope_count != simultaneous_scope_count:
        raise ValueError("simultaneous_scope_count must be a positive integer")
    cell_family_alpha = float(global_family_alpha / scope_count)

    intervals = simultaneous_discordance_intervals(
        baseline_success,
        action_success,
        family_alpha=cell_family_alpha,
    )
    action_rows: list[dict[str, Any]] = []
    for action_id in sorted(
        action_success,
        key=lambda value: (0 if value == "no_action" else 1, value),
    ):
        interval = dict(intervals[action_id])
        regions = [
            {
                "benefit_per_success": benefit,
                "cost_scale": scale,
                "utility_hat": float(
                    benefit * float(interval["delta_p_hat"])
                    - scale * costs[action_id]
                ),
                "utility_lcb": float(
                    benefit * float(interval["delta_p_lcb"])
                    - scale * costs[action_id]
                ),
                "utility_ucb": float(
                    benefit * float(interval["delta_p_ucb"])
                    - scale * costs[action_id]
                ),
            }
            for benefit in benefits
            for scale in scales
        ]
        action_rows.append(
            {
                "action_id": action_id,
                "cost": costs[action_id],
                "paired_interval": interval,
                "utility_regions": regions,
                "maximum_utility_lcb": max(
                    float(row["utility_lcb"]) for row in regions
                ),
            }
        )
    rows_by_action = {
        str(row["action_id"]): row for row in action_rows
    }
    selected_row = rows_by_action[selected]
    selected_interval = dict(selected_row["paired_interval"])
    dominators = [
        action_id
        for action_id, row in rows_by_action.items()
        if action_id != selected
        and float(row["cost"]) <= float(selected_row["cost"])
        and float(row["paired_interval"]["delta_p_lcb"])
        > float(selected_interval["delta_p_ucb"])
    ]
    paired_successes = {
        action_id: _binary_vector(values, name=action_id)
        for action_id, values in action_success.items()
    }
    region_certificates = []
    selected_regions = {
        (
            float(row["benefit_per_success"]),
            float(row["cost_scale"]),
        ): dict(row)
        for row in selected_row["utility_regions"]
    }
    for benefit in benefits:
        for scale in scales:
            regret = scoped_regret_certificate(
                paired_successes,
                selected,
                family_alpha=cell_family_alpha,
                deterministic_offsets={
                    action_id: float(-scale * costs[action_id] / benefit)
                    for action_id in paired_successes
                },
            )
            selected_region = selected_regions[(benefit, scale)]
            region_certificates.append(
                {
                    "benefit_per_success": benefit,
                    "cost_scale": scale,
                    "selected_utility_hat": float(
                        selected_region["utility_hat"]
                    ),
                    "selected_utility_lcb": float(
                        selected_region["utility_lcb"]
                    ),
                    "probability_equivalent_regret_hat": float(
                        regret["regret_hat"]
                    ),
                    "probability_equivalent_regret_ucb": float(
                        regret["regret_ucb"]
                    ),
                    "utility_regret_ucb": float(
                        benefit * regret["regret_ucb"]
                    ),
                    "regret_nonnegative_hat": float(
                        regret["regret_nonnegative_hat"]
                    ),
                    "economic_regret_hat": float(
                        regret["economic_regret_hat"]
                    ),
                    "region_certified": bool(
                        float(selected_region["utility_lcb"]) > 0.0
                        and float(regret["regret_ucb"]) <= tolerance
                    ),
                    "paired_regret": regret,
                }
            )
    positive_utility_regions = [
        row for row in region_certificates
        if float(row["selected_utility_lcb"]) > 0.0
    ]
    certified_regions = [
        row for row in region_certificates if row["region_certified"]
    ]
    regret = {
        "schema_version": (
            "production-design-scoped-regret-regions-v1"
        ),
        "selected_action_id": selected,
        "units": "absolute_success_probability_equivalent",
        "regret_tolerance": tolerance,
        "confidence_method": (
            "one_action-simultaneous_exact_event_transformed_over_"
            "all_preregistered_cost_regions"
        ),
        "region_multiplicity_note": (
            "benefit/cost transforms are deterministic functions of the "
            "same action-simultaneous paired intervals"
        ),
        "region_certificates": region_certificates,
        "positive_utility_region_count": len(positive_utility_regions),
        "certified_region_count": len(certified_regions),
        "regret_hat": (
            None
            if not positive_utility_regions
            else min(
                float(row["probability_equivalent_regret_hat"])
                for row in positive_utility_regions
            )
        ),
        "regret_ucb": (
            None
            if not positive_utility_regions
            else min(
                float(row["probability_equivalent_regret_ucb"])
                for row in positive_utility_regions
            )
        ),
        "economic_regret_hat": (
            None
            if not positive_utility_regions
            else max(
                float(row["economic_regret_hat"])
                for row in positive_utility_regions
            )
        ),
        "certified_regions": [
            {
                key: value
                for key, value in row.items()
                if key != "paired_regret"
            }
            for row in certified_regions
        ],
    }
    selected_certified = bool(
        float(selected_interval["delta_p_lcb"]) > 0.0
        and not dominators
        and certified_regions
    )
    return {
        "schema_version": "production-design-scoped-decision-v1",
        "paired_truth_source": "paired_crn_only",
        "selected_action_id": selected,
        "required_evidence": [
            "cost",
            "simultaneous_confidence_bound",
            "utility",
            "pareto",
            "regret_certificate",
        ],
        "family_alpha": global_family_alpha,
        "cell_family_alpha": cell_family_alpha,
        "simultaneous_confidence_scope": {
            "allocation_unit": "all_frozen_cells_before_outcomes",
            "frozen_cell_count": scope_count,
            "per_cell_primary_uplift_family_alpha": cell_family_alpha,
            "per_cell_regret_family_alpha": cell_family_alpha,
            "global_primary_uplift_family_alpha": global_family_alpha,
            "global_regret_family_alpha": global_family_alpha,
            "primary_uplift_family_alpha": global_family_alpha,
            "regret_family_alpha": global_family_alpha,
            "joint_coverage_lower_bound": float(
                max(0.0, 1.0 - 2.0 * global_family_alpha)
            ),
            "joint_95_percent_claim_authorized": False,
            "post_outcome_family_selection_covered": True,
        },
        "regret_tolerance": tolerance,
        "selected_action": {
            **deepcopy(selected_row),
            "robustly_dominated": bool(dominators),
            "robust_dominator_action_ids": dominators,
        },
        "regret_certificate": regret,
        "action_rows": action_rows,
        "selected_action_certified": selected_certified,
    }


def _normalized_decision_actions(
    actions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = [deepcopy(dict(row)) for row in actions]
    if not rows:
        raise ValueError("decision actions must not be empty")
    identifiers = [str(row.get("action_id", "")).strip() for row in rows]
    if (
        any(not action_id for action_id in identifiers)
        or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError("decision action identifiers must be unique")
    normalized = []
    for row, action_id in zip(rows, identifiers, strict=True):
        cost = float(row.get("cost", math.nan))
        interval = deepcopy(dict(row.get("paired_interval", {})))
        values = {
            key: float(interval.get(key, math.nan))
            for key in ("delta_p_hat", "delta_p_lcb", "delta_p_ucb")
        }
        if (
            not math.isfinite(cost)
            or cost < 0.0
            or not all(math.isfinite(value) for value in values.values())
            or not (
                -1.0 <= values["delta_p_lcb"]
                <= values["delta_p_hat"]
                <= values["delta_p_ucb"]
                <= 1.0
            )
        ):
            raise ValueError("decision action cost or paired interval is invalid")
        normalized.append(
            {
                **row,
                "action_id": action_id,
                "cost": cost,
                "paired_interval": {
                    **interval,
                    **values,
                },
            }
        )
    by_id = {row["action_id"]: row for row in normalized}
    if (
        "no_action" not in by_id
        or by_id["no_action"]["cost"] != 0.0
        or any(
            by_id["no_action"]["paired_interval"][key] != 0.0
            for key in ("delta_p_hat", "delta_p_lcb", "delta_p_ucb")
        )
    ):
        raise ValueError("decision actions require an exact zero no_action")
    return normalized


def simultaneous_pairwise_action_intervals(
    action_success: Mapping[str, np.ndarray],
    *,
    family_alpha: float,
    simultaneous_scope_count: int,
) -> dict[str, Any]:
    """Cover every frozen action pair before outcome-based final selection."""

    arrays = {
        str(action_id): _binary_vector(
            values,
            name=f"action_success[{action_id!r}]",
        )
        for action_id, values in action_success.items()
    }
    if (
        len(arrays) < 2
        or len({array.size for array in arrays.values()}) != 1
    ):
        raise ValueError("pairwise action vectors must be aligned")
    alpha = float(family_alpha)
    scope_count = int(simultaneous_scope_count)
    if (
        not math.isfinite(alpha)
        or not 0.0 < alpha < 1.0
        or scope_count <= 0
        or scope_count != simultaneous_scope_count
    ):
        raise ValueError("pairwise simultaneous confidence scope is invalid")
    cell_alpha = float(alpha / scope_count)
    action_ids = sorted(arrays)
    action_pairs = list(combinations(action_ids, 2))
    pair_count = len(action_pairs)
    rows = []
    for left_action_id, right_action_id in action_pairs:
        interval = _simultaneous_paired_bernoulli_interval(
            arrays[right_action_id].astype(int)
            - arrays[left_action_id].astype(int),
            candidate_count=pair_count,
            family_alpha=cell_alpha,
        )
        rows.append(
            {
                "left_action_id": left_action_id,
                "right_action_id": right_action_id,
                "contrast": "right_minus_left",
                "paired_interval": interval,
            }
        )
    return {
        "schema_version": (
            "production-design-all-pairwise-action-intervals-v1"
        ),
        "confidence_method": (
            "bonferroni_clopper_pearson_all_unordered_paired_"
            "action_contrasts"
        ),
        "global_family_alpha": alpha,
        "cell_family_alpha": cell_alpha,
        "frozen_cell_count": scope_count,
        "action_count": len(action_ids),
        "pair_count_per_cell": pair_count,
        "post_outcome_action_selection_covered": True,
        "action_ids": action_ids,
        "rows": rows,
    }


def _oriented_pairwise_interval(
    pairwise_intervals: Mapping[str, Any],
    *,
    numerator_action_id: str,
    denominator_action_id: str,
) -> dict[str, Any]:
    numerator = str(numerator_action_id)
    denominator = str(denominator_action_id)
    if numerator == denominator:
        return {
            "delta_p_hat": 0.0,
            "delta_p_lcb": 0.0,
            "delta_p_ucb": 0.0,
        }
    for raw in pairwise_intervals.get("rows", ()):
        row = dict(raw)
        left = str(row.get("left_action_id", ""))
        right = str(row.get("right_action_id", ""))
        interval = deepcopy(dict(row.get("paired_interval", {})))
        if numerator == right and denominator == left:
            return interval
        if numerator == left and denominator == right:
            lower = -float(interval["delta_p_ucb"])
            estimate = -float(interval["delta_p_hat"])
            upper = -float(interval["delta_p_lcb"])
            return {
                **interval,
                "plus_count": int(interval["minus_count"]),
                "minus_count": int(interval["plus_count"]),
                "plus_probability_lcb": float(
                    interval["minus_probability_lcb"]
                ),
                "plus_probability_ucb": float(
                    interval["minus_probability_ucb"]
                ),
                "minus_probability_lcb": float(
                    interval["plus_probability_lcb"]
                ),
                "minus_probability_ucb": float(
                    interval["plus_probability_ucb"]
                ),
                "delta_p_hat": estimate,
                "delta_p_lcb": lower,
                "delta_p_ucb": upper,
            }
    raise ValueError(
        f"pairwise interval is absent for {numerator!r}-{denominator!r}"
    )


def robust_pareto_frontier(
    actions: Sequence[Mapping[str, Any]],
    *,
    pairwise_intervals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Retain actions not confidently worse at weakly greater exact cost."""

    rows = _normalized_decision_actions(actions)
    dominators: dict[str, list[str]] = {}
    for candidate in rows:
        candidate_id = str(candidate["action_id"])
        candidate_interval = dict(candidate["paired_interval"])
        dominating_ids = []
        for other in rows:
            other_id = str(other["action_id"])
            if (
                other_id == candidate_id
                or float(other["cost"]) > float(candidate["cost"])
            ):
                continue
            if pairwise_intervals is None:
                success_dominates = bool(
                    float(other["paired_interval"]["delta_p_lcb"])
                    > float(candidate_interval["delta_p_ucb"])
                )
            else:
                success_dominates = bool(
                    float(
                        _oriented_pairwise_interval(
                            pairwise_intervals,
                            numerator_action_id=other_id,
                            denominator_action_id=candidate_id,
                        )["delta_p_lcb"]
                    )
                    > 0.0
                )
            if success_dominates:
                dominating_ids.append(other_id)
        dominators[candidate_id] = sorted(dominating_ids)
    retained = sorted(
        action_id for action_id, values in dominators.items() if not values
    )
    return {
        "schema_version": "production-design-robust-pareto-v1",
        "confidence_basis": (
            "all_pairwise_simultaneous_intervals"
            if pairwise_intervals is not None
            else "baseline_simultaneous_interval_separation"
        ),
        "retained_action_ids": retained,
        "dominated_action_ids": sorted(
            action_id for action_id, values in dominators.items() if values
        ),
        "robust_dominator_action_ids": dominators,
    }


def robust_utility_candidate(
    actions: Sequence[Mapping[str, Any]],
    *,
    benefit: float,
    cost_scale: float,
    pairwise_intervals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Choose a provisional utility candidate before the regret gate."""

    rows = _normalized_decision_actions(actions)
    benefit_value = float(benefit)
    scale_value = float(cost_scale)
    if (
        not math.isfinite(benefit_value)
        or benefit_value <= 0.0
        or not math.isfinite(scale_value)
        or scale_value <= 0.0
    ):
        raise ValueError("benefit and cost scale must be finite and positive")
    frontier = robust_pareto_frontier(
        rows,
        pairwise_intervals=pairwise_intervals,
    )
    retained = set(frontier["retained_action_ids"])
    utility_rows = []
    for row in rows:
        interval = dict(row["paired_interval"])
        utility_rows.append(
            {
                "action_id": str(row["action_id"]),
                "cost": float(row["cost"]),
                "robustly_nondominated": str(row["action_id"]) in retained,
                "utility_hat": float(
                    benefit_value * float(interval["delta_p_hat"])
                    - scale_value * float(row["cost"])
                ),
                "utility_lcb": float(
                    benefit_value * float(interval["delta_p_lcb"])
                    - scale_value * float(row["cost"])
                ),
                "utility_ucb": float(
                    benefit_value * float(interval["delta_p_ucb"])
                    - scale_value * float(row["cost"])
                ),
            }
        )
    positive = [
        row
        for row in utility_rows
        if row["robustly_nondominated"]
        and float(row["utility_lcb"]) > 0.0
    ]
    if positive:
        selected_row = min(
            positive,
            key=lambda row: (
                -float(row["utility_lcb"]),
                float(row["cost"]),
                str(row["action_id"]),
            ),
        )
    else:
        selected_row = next(
            row for row in utility_rows if row["action_id"] == "no_action"
        )
    return {
        "schema_version": "production-design-robust-decision-v1",
        "selection_rule": UTILITY_CANDIDATE_SELECTION_RULE,
        "benefit_per_success": benefit_value,
        "cost_scale": scale_value,
        "selected_action_id": str(selected_row["action_id"]),
        "selected_utility_hat": float(selected_row["utility_hat"]),
        "selected_utility_lcb": float(selected_row["utility_lcb"]),
        "selected_utility_ucb": float(selected_row["utility_ucb"]),
        "no_action_candidate_used": not positive,
        "robust_pareto": frontier,
        "action_utility_rows": utility_rows,
    }


def select_regret_certified_action(
    *,
    action_utility_rows: Sequence[Mapping[str, Any]],
    regret_certificates: Mapping[str, Mapping[str, Any]],
    regret_tolerance: float,
) -> dict[str, Any]:
    """Select only from the Pareto/utility/regret-admissible action set."""

    rows = [deepcopy(dict(row)) for row in action_utility_rows]
    tolerance = float(regret_tolerance)
    if (
        not rows
        or not math.isfinite(tolerance)
        or tolerance < 0.0
    ):
        raise ValueError("regret-constrained action selection is invalid")
    row_by_id = {
        str(row.get("action_id", "")).strip(): row for row in rows
    }
    if (
        "" in row_by_id
        or len(row_by_id) != len(rows)
        or "no_action" not in row_by_id
        or set(row_by_id) != {
            str(action_id) for action_id in regret_certificates
        }
    ):
        raise ValueError("utility and regret action families differ")
    normalized_regrets = {
        action_id: deepcopy(dict(regret_certificates[action_id]))
        for action_id in row_by_id
    }
    rejection_rows = []
    admissible_rows = []
    eligible_before_regret = []
    for action_id, row in sorted(row_by_id.items()):
        cost = float(row.get("cost", math.nan))
        utility_hat = float(row.get("utility_hat", math.nan))
        utility_lcb = float(row.get("utility_lcb", math.nan))
        utility_ucb = float(row.get("utility_ucb", math.nan))
        regret = normalized_regrets[action_id]
        regret_hat = float(regret.get("regret_hat", math.nan))
        regret_ucb = float(regret.get("regret_ucb", math.nan))
        if (
            not all(
                math.isfinite(value)
                for value in (
                    cost,
                    utility_hat,
                    utility_lcb,
                    utility_ucb,
                    regret_hat,
                    regret_ucb,
                )
            )
            or cost < 0.0
            or regret_hat < 0.0
            or regret_ucb < regret_hat
            or not utility_lcb <= utility_hat <= utility_ucb
        ):
            raise ValueError("utility or regret certificate is invalid")
        reasons = []
        if row.get("robustly_nondominated") is not True:
            reasons.append("not_robustly_nondominated")
        if action_id == "no_action":
            if cost != 0.0 or abs(utility_lcb) > 1e-12:
                reasons.append("no_action_identity_invalid")
        elif utility_lcb <= 0.0:
            reasons.append("utility_lcb_not_positive")
        if not reasons:
            eligible_before_regret.append(action_id)
            if regret_ucb > tolerance:
                reasons.append("regret_ucb_exceeds_tolerance")
        rejection_rows.append(
            {
                "action_id": action_id,
                "regret_hat": regret_hat,
                "regret_ucb": regret_ucb,
                "rejection_reasons": reasons,
            }
        )
        if not reasons:
            admissible_rows.append(
                {
                    **row,
                    "regret_certificate": regret,
                }
            )
    selected_row = (
        min(
            admissible_rows,
            key=lambda row: (
                -float(row["utility_lcb"]),
                float(row["cost"]),
                str(row["action_id"]),
            ),
        )
        if admissible_rows
        else None
    )
    final_action_id = (
        None if selected_row is None else str(selected_row["action_id"])
    )
    if final_action_id is None:
        status = "no_action_or_intervention_meets_regret_tolerance"
        label = "unresolved_regret"
    elif final_action_id == "no_action":
        status = "regret_certified_no_action"
        label = "no_action"
    else:
        status = "regret_certified_non_no_action"
        label = final_action_id
    return {
        "schema_version": (
            "production-design-regret-constrained-action-selector-v1"
        ),
        "regret_tolerance": tolerance,
        "eligible_before_regret_action_ids": sorted(
            eligible_before_regret
        ),
        "regret_admissible_action_ids": sorted(
            str(row["action_id"]) for row in admissible_rows
        ),
        "action_rejections": rejection_rows,
        "final_action_id": final_action_id,
        "final_decision_label": label,
        "final_decision_status": status,
        "final_action_certificate_passed": selected_row is not None,
        "final_non_no_action_recommendation_authorized": (
            final_action_id not in {None, "no_action"}
        ),
        "selected_utility_row": (
            None
            if selected_row is None
            else {
                key: value
                for key, value in selected_row.items()
                if key != "regret_certificate"
            }
        ),
        "selected_regret_certificate": (
            None
            if selected_row is None
            else deepcopy(dict(selected_row["regret_certificate"]))
        ),
    }


def _selected_regret_from_pairwise_family(
    *,
    action_ids: Sequence[str],
    selected_action_id: str,
    action_costs: Mapping[str, float],
    benefit: float,
    cost_scale: float,
    pairwise_intervals: Mapping[str, Any],
) -> dict[str, Any]:
    selected = str(selected_action_id)
    rows = []
    for action_id in sorted(str(value) for value in action_ids):
        interval = _oriented_pairwise_interval(
            pairwise_intervals,
            numerator_action_id=action_id,
            denominator_action_id=selected,
        )
        cost_offset = float(
            -float(cost_scale)
            * (
                float(action_costs[action_id])
                - float(action_costs[selected])
            )
            / float(benefit)
        )
        rows.append(
            {
                "action_id": action_id,
                "paired_success_difference": interval,
                "deterministic_probability_equivalent_cost_offset": cost_offset,
                "probability_equivalent_utility_difference_hat": float(
                    float(interval["delta_p_hat"]) + cost_offset
                ),
                "probability_equivalent_utility_difference_lcb": float(
                    float(interval["delta_p_lcb"]) + cost_offset
                ),
                "probability_equivalent_utility_difference_ucb": float(
                    float(interval["delta_p_ucb"]) + cost_offset
                ),
            }
        )
    regret_hat = max(
        0.0,
        max(
            float(row["probability_equivalent_utility_difference_hat"])
            for row in rows
        ),
    )
    regret_ucb = max(
        0.0,
        max(
            float(row["probability_equivalent_utility_difference_ucb"])
            for row in rows
        ),
    )
    return {
        "schema_version": (
            "production-design-postselection-pairwise-regret-v1"
        ),
        "selected_action_id": selected,
        "units": "absolute_success_probability_equivalent",
        "simultaneous_family": (
            "all_frozen_cells_times_all_unordered_action_pairs"
        ),
        "post_outcome_action_selection_covered": True,
        "regret_hat": regret_hat,
        "regret_ucb": regret_ucb,
        "regret_nonnegative_hat": regret_hat,
        "economic_regret_hat": float(-regret_hat),
        "action_rows": rows,
    }


def robust_decision(
    actions: Sequence[Mapping[str, Any]],
    *,
    benefit: float,
    cost_scale: float,
    regret_tolerance: float,
    pairwise_intervals: Mapping[str, Any] | None = None,
    regret_certificates: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Apply the full Pareto, utility, and regret-admissible decision rule."""

    candidate = robust_utility_candidate(
        actions,
        benefit=benefit,
        cost_scale=cost_scale,
        pairwise_intervals=pairwise_intervals,
    )
    rows = _normalized_decision_actions(actions)
    action_ids = [str(row["action_id"]) for row in rows]
    costs = {
        str(row["action_id"]): float(row["cost"]) for row in rows
    }
    if regret_certificates is None:
        if pairwise_intervals is None:
            raise ValueError(
                "full robust decision requires pairwise intervals or "
                "precomputed regret certificates"
            )
        regrets = {
            action_id: _selected_regret_from_pairwise_family(
                action_ids=action_ids,
                selected_action_id=action_id,
                action_costs=costs,
                benefit=float(benefit),
                cost_scale=float(cost_scale),
                pairwise_intervals=pairwise_intervals,
            )
            for action_id in action_ids
        }
    else:
        regrets = {
            str(action_id): deepcopy(dict(value))
            for action_id, value in regret_certificates.items()
        }
    selection = select_regret_certified_action(
        action_utility_rows=candidate["action_utility_rows"],
        regret_certificates=regrets,
        regret_tolerance=float(regret_tolerance),
    )
    return {
        "schema_version": "production-design-robust-decision-v2",
        "selection_rule": FINAL_SELECTION_RULE,
        "utility_candidate_rule": UTILITY_CANDIDATE_SELECTION_RULE,
        "benefit_per_success": float(benefit),
        "cost_scale": float(cost_scale),
        "regret_tolerance": float(regret_tolerance),
        "utility_candidate_action_id": str(
            candidate["selected_action_id"]
        ),
        "utility_candidate": candidate,
        "regret_certificates": regrets,
        **selection,
    }


def _production_action_levers(action: Mapping[str, Any]) -> set[str]:
    apply = dict(action.get("apply", {}))
    levers: set[str] = set()
    if dict(apply.get("machines_per_stage", {})):
        levers.add("terminal_machine")
    if "agv_count" in apply:
        levers.add("transport_agv")
    if (
        dict(apply.get("buffer_in_capacity", {}))
        or dict(apply.get("buffer_out_capacity", {}))
    ):
        levers.add("buffer_spillback")
    return levers


def _ranking_freeze_digest(payload: Mapping[str, Any]) -> str:
    normalized = {
        key: value
        for key, value in payload.items()
        if key != "ranking_freeze_sha256"
    }
    return _canonical_sha256(normalized)


def freeze_same_budget_proposal_rankings(
    *,
    scoped_freeze: Mapping[str, Any],
    scouting_results: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    discovery_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze Task 6 rankings without reading verification outcomes."""

    frozen = deepcopy(dict(scoped_freeze))
    scouting = deepcopy(dict(scouting_results))
    contract = deepcopy(dict(discovery_contract))
    if frozen.get("verification_outcomes_read") is not False:
        raise ValueError(
            "proposal rankings require verification outcomes to remain unread"
        )
    if frozen.get("cell_replacement_after_freeze_allowed") is not False:
        raise ValueError("proposal ranking cells must remain immutable")
    selected_ids = [
        str(value) for value in frozen.get("selected_cell_ids", ())
    ]
    if not selected_ids or len(set(selected_ids)) != len(selected_ids):
        raise ValueError("proposal ranking cell ids are invalid")
    selected_rows = {
        str(row.get("cell_id", "")): dict(row)
        for row in frozen.get("selected_cells", ())
    }
    scouting_rows = {
        str(row.get("cell_id", "")): dict(row)
        for row in scouting.get("cells", ())
    }
    if (
        set(selected_rows) != set(selected_ids)
        or not set(selected_ids).issubset(scouting_rows)
    ):
        raise ValueError("scoped freeze and scouting cells differ")

    action_rows = [deepcopy(dict(row)) for row in actions]
    action_by_id = {
        str(row.get("action_id", "")): row for row in action_rows
    }
    if (
        "" in action_by_id
        or len(action_by_id) != len(action_rows)
        or "no_action" not in action_by_id
        or float(action_by_id["no_action"].get("cost", math.nan)) != 0.0
    ):
        raise ValueError("proposal ranking action catalog is invalid")
    non_no_ids = sorted(
        action_id for action_id in action_by_id if action_id != "no_action"
    )
    expected_count = int(contract.get("non_no_action_count", 0))
    if len(non_no_ids) != expected_count or expected_count <= 0:
        raise ValueError("proposal ranking action count differs")

    primary_methods = [
        str(value) for value in contract.get("primary_methods", ())
    ]
    ablation_methods = [
        str(value) for value in contract.get("ablation_methods", ())
    ]
    descriptive_methods = [
        str(value) for value in contract.get("descriptive_methods", ())
    ]
    method_ids = primary_methods + ablation_methods + descriptive_methods
    expected_methods = {
        "G2_KBE_1",
        "projected_ridge",
        "structural_bottleneck",
        "RA_G2_025",
        "G2_score_per_cost",
        "seeded_random",
    }
    if set(method_ids) != expected_methods or len(method_ids) != len(
        expected_methods
    ):
        raise ValueError("same-budget ranking methods differ")
    if (
        contract.get("verification_outcomes_allowed_for_ranking") is not False
        or contract.get(
            "development_action_outcomes_allowed_for_primary_ranking"
        )
        is not False
    ):
        raise ValueError("outcome-dependent primary ranking is forbidden")
    random_seed = int(contract.get("random_ranking_seed", -1))
    cost_floor = float(contract.get("score_per_cost_floor", math.nan))
    if random_seed < 0 or not math.isfinite(cost_floor) or cost_floor <= 0.0:
        raise ValueError("same-budget ranking constants are invalid")

    cells = []
    for cell_id in selected_ids:
        selected = selected_rows[cell_id]
        scout = scouting_rows[cell_id]
        proposal = dict(scout.get("proposal", {}))
        mechanism = dict(scout.get("baseline_mechanism", {}))
        if (
            proposal.get("score_semantics") != "proposal_only"
            or proposal.get("decision_authorized") is not False
            or proposal.get("exact_successor_gate_passed") is not True
            or mechanism.get("uses_action_outcomes") is not False
        ):
            raise ValueError("proposal or baseline-mechanism role changed")
        proposal_actions = {
            str(row.get("action_id", "")): dict(row)
            for row in proposal.get("actions", ())
        }
        if set(proposal_actions) != set(action_by_id):
            raise ValueError("proposal ranking action support differs")
        for action_id, row in proposal_actions.items():
            if (
                row.get("exact_successor_valid") is not True
                or float(row.get("cost", math.nan))
                != float(action_by_id[action_id].get("cost", math.nan))
            ):
                raise ValueError("proposal action identity or cost differs")
        no_action_scores = dict(
            proposal_actions["no_action"].get("proposal_scores", {})
        )
        if any(
            float(no_action_scores.get(method, math.nan)) != 0.0
            for method in ("G2_KBE_1", "projected_ridge", "RA_G2_025")
        ):
            raise ValueError("no_action proposal identity differs")

        rankings: dict[str, dict[str, Any]] = {}
        for method_id in ("G2_KBE_1", "projected_ridge", "RA_G2_025"):
            scored = [
                {
                    "action_id": action_id,
                    "ranking_score": float(
                        dict(
                            proposal_actions[action_id].get(
                                "proposal_scores",
                                {},
                            )
                        ).get(method_id, math.nan)
                    ),
                }
                for action_id in non_no_ids
            ]
            if any(
                not math.isfinite(float(row["ranking_score"]))
                for row in scored
            ):
                raise ValueError("proposal ranking score is invalid")
            ordered = sorted(
                scored,
                key=lambda row: (
                    -float(row["ranking_score"]),
                    str(row["action_id"]),
                ),
            )
            rankings[method_id] = {
                "method_role": (
                    "primary"
                    if method_id in primary_methods
                    else "ablation"
                ),
                "ranking_source": "preverification_proposal_score",
                "tie_break": "descending_score_then_action_id",
                "action_ids": [
                    str(row["action_id"]) for row in ordered
                ],
                "ranking_rows": ordered,
            }

        cost_scored = []
        for action_id in non_no_ids:
            score = float(
                proposal_actions[action_id]["proposal_scores"]["G2_KBE_1"]
            )
            cost = float(action_by_id[action_id]["cost"])
            cost_scored.append(
                {
                    "action_id": action_id,
                    "ranking_score": float(
                        score / max(cost, cost_floor)
                    ),
                    "proposal_score": score,
                    "cost": cost,
                }
            )
        cost_ordered = sorted(
            cost_scored,
            key=lambda row: (
                -float(row["ranking_score"]),
                str(row["action_id"]),
            ),
        )
        rankings["G2_score_per_cost"] = {
            "method_role": "descriptive",
            "ranking_source": "preverification_G2_score_and_frozen_cost",
            "cost_floor": cost_floor,
            "tie_break": "descending_score_then_action_id",
            "action_ids": [
                str(row["action_id"]) for row in cost_ordered
            ],
            "ranking_rows": cost_ordered,
        }

        bottleneck_action_id = str(
            selected.get("bottleneck_heuristic_action_id", "")
        )
        leading_family = str(mechanism.get("leading_family", ""))
        if (
            bottleneck_action_id not in non_no_ids
            or leading_family
            not in {"terminal_machine", "transport_agv", "buffer_spillback"}
            or leading_family
            not in _production_action_levers(
                action_by_id[bottleneck_action_id]
            )
        ):
            raise ValueError("structural bottleneck identity differs")
        structural_tail = sorted(
            (
                action_id
                for action_id in non_no_ids
                if action_id != bottleneck_action_id
            ),
            key=lambda action_id: (
                0
                if leading_family
                in _production_action_levers(action_by_id[action_id])
                else 1,
                len(_production_action_levers(action_by_id[action_id])),
                float(action_by_id[action_id]["cost"]),
                action_id,
            ),
        )
        structural_order = [bottleneck_action_id, *structural_tail]
        rankings["structural_bottleneck"] = {
            "method_role": "primary",
            "ranking_source": (
                "frozen_top1_plus_postspecified_preverification_"
                "covariate_extension"
            ),
            "historical_top1_action_id": bottleneck_action_id,
            "leading_family": leading_family,
            "full_ranking_status": contract[
                "structural_full_ranking_status"
            ],
            "extension_rule": (
                "top1_then_touches_leading_family_then_lever_count_"
                "then_cost_then_action_id"
            ),
            "action_ids": structural_order,
            "ranking_rows": [
                {
                    "action_id": action_id,
                    "touches_leading_family": leading_family
                    in _production_action_levers(action_by_id[action_id]),
                    "lever_count": len(
                        _production_action_levers(action_by_id[action_id])
                    ),
                    "cost": float(action_by_id[action_id]["cost"]),
                }
                for action_id in structural_order
            ],
        }

        random_rows = [
            {
                "action_id": action_id,
                "ranking_hash": hashlib.sha256(
                    (
                        f"{random_seed}|{cell_id}|{action_id}"
                    ).encode()
                ).hexdigest(),
            }
            for action_id in non_no_ids
        ]
        random_ordered = sorted(
            random_rows,
            key=lambda row: (
                str(row["ranking_hash"]),
                str(row["action_id"]),
            ),
        )
        rankings["seeded_random"] = {
            "method_role": "descriptive",
            "ranking_source": "frozen_hash_order",
            "random_seed": random_seed,
            "tie_break": "ascending_sha256_then_action_id",
            "action_ids": [
                str(row["action_id"]) for row in random_ordered
            ],
            "ranking_rows": random_ordered,
        }
        if set(rankings) != set(method_ids) or any(
            len(set(row["action_ids"])) != expected_count
            or set(row["action_ids"]) != set(non_no_ids)
            for row in rankings.values()
        ):
            raise ValueError("proposal ranking coverage differs")
        cells.append(
            {
                "cell_id": cell_id,
                "family": str(selected.get("family", scout.get("family", ""))),
                "predictor_identities": deepcopy(
                    dict(proposal.get("predictor_identities", {}))
                ),
                "rankings": rankings,
            }
        )

    payload = {
        "schema_version": (
            "production-design-same-budget-ranking-freeze-v1"
        ),
        "status": "same_budget_rankings_frozen_before_evaluation",
        "analysis_role": str(contract["analysis_role"]),
        "claim_scope": str(contract["claim_scope"]),
        "scoped_freeze_sha256": str(frozen.get("freeze_sha256", "")),
        "selected_cell_ids": selected_ids,
        "action_ids": ["no_action", *non_no_ids],
        "non_no_action_ids": non_no_ids,
        "no_action_role": str(contract["no_action_role"]),
        "method_ids": method_ids,
        "primary_methods": primary_methods,
        "ablation_methods": ablation_methods,
        "descriptive_methods": descriptive_methods,
        "proposal_aliases": deepcopy(dict(contract["proposal_aliases"])),
        "fixed_policy_references": deepcopy(
            dict(contract["fixed_policy_references"])
        ),
        "oracle_reference": str(contract["oracle_reference"]),
        "excluded_equal_budget_comparators": deepcopy(
            dict(contract["excluded_equal_budget_comparators"])
        ),
        "random_ranking_seed": random_seed,
        "verification_artifact_read": False,
        "verification_outcomes_allowed_for_ranking": False,
        "development_action_outcomes_used_for_primary_ranking": False,
        "cells": cells,
    }
    payload["ranking_freeze_sha256"] = _ranking_freeze_digest(payload)
    return payload


def build_same_budget_discovery_benchmark(
    *,
    cells: Sequence[Mapping[str, Any]],
    ranking_freeze: Mapping[str, Any],
    benefit_grid: Sequence[float],
    cost_scale_grid: Sequence[float],
    discovery_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Score frozen rankings against full-action held-out decision labels."""

    frozen = deepcopy(dict(ranking_freeze))
    contract = deepcopy(dict(discovery_contract))
    if (
        frozen.get("verification_artifact_read") is not False
        or str(frozen.get("ranking_freeze_sha256", ""))
        != _ranking_freeze_digest(frozen)
    ):
        raise ValueError("same-budget ranking freeze identity differs")
    benefits = sorted({float(value) for value in benefit_grid})
    scales = sorted({float(value) for value in cost_scale_grid})
    if (
        not benefits
        or not scales
        or any(not math.isfinite(value) or value <= 0.0 for value in benefits)
        or any(not math.isfinite(value) or value <= 0.0 for value in scales)
    ):
        raise ValueError("same-budget economic grid is invalid")
    top_k_grid = [int(value) for value in contract.get("top_k_grid", ())]
    non_no_count = int(contract.get("non_no_action_count", 0))
    if top_k_grid != list(range(non_no_count + 1)):
        raise ValueError("same-budget top-k grid differs")
    verification_paths = int(
        contract.get("verification_paths_per_action", 0)
    )
    if verification_paths <= 0:
        raise ValueError("same-budget verification path count is invalid")
    tolerance = float(contract.get("regret_tolerance", math.nan))
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("same-budget regret tolerance is invalid")
    main_family = str(contract.get("paper_main_family", ""))
    boundary_families = {
        str(value) for value in contract.get("boundary_families", ())
    }
    method_ids = [
        *[str(value) for value in contract.get("primary_methods", ())],
        *[str(value) for value in contract.get("ablation_methods", ())],
        *[str(value) for value in contract.get("descriptive_methods", ())],
    ]
    ranking_cells = {
        str(row.get("cell_id", "")): dict(row)
        for row in frozen.get("cells", ())
    }
    input_cells = [deepcopy(dict(row)) for row in cells]
    cell_ids = [str(row.get("cell_id", "")) for row in input_cells]
    if (
        not input_cells
        or len(set(cell_ids)) != len(cell_ids)
        or set(cell_ids) != set(ranking_cells)
    ):
        raise ValueError("same-budget cell support differs")

    discovery_rows = []
    full_decision_rows = []
    fixed_policy_rows = []
    region_records = []
    for cell in sorted(input_cells, key=lambda row: str(row["cell_id"])):
        cell_id = str(cell["cell_id"])
        family = str(cell.get("family", ""))
        if family == main_family:
            stratum = "paper_main"
        elif family in boundary_families:
            stratum = "boundary"
        else:
            raise ValueError("same-budget cell family is outside scope")
        if int(cell.get("n_pairs", 0)) != verification_paths:
            raise ValueError("same-budget verification path count differs")
        action_rows = [
            deepcopy(dict(row)) for row in cell.get("action_rows", ())
        ]
        pairwise = deepcopy(
            dict(cell.get("all_pairwise_intervals", {}))
        )
        normalized = _normalized_decision_actions(action_rows)
        action_ids = [str(row["action_id"]) for row in normalized]
        non_no_ids = {
            action_id for action_id in action_ids if action_id != "no_action"
        }
        if (
            len(non_no_ids) != non_no_count
            or set(pairwise.get("action_ids", ())) != set(action_ids)
        ):
            raise ValueError("same-budget pairwise action family differs")
        if int(pairwise.get("frozen_cell_count", 0)) != len(input_cells):
            raise ValueError(
                "same-budget simultaneous scope must cover all frozen cells"
            )
        rank_cell = ranking_cells[cell_id]
        rankings = {
            str(method_id): dict(value)
            for method_id, value in dict(
                rank_cell.get("rankings", {})
            ).items()
        }
        if set(rankings) != set(method_ids) or any(
            set(row.get("action_ids", ())) != non_no_ids
            or len(row.get("action_ids", ())) != non_no_count
            for row in rankings.values()
        ):
            raise ValueError("same-budget method ranking coverage differs")

        for benefit in benefits:
            for scale in scales:
                full = robust_decision(
                    normalized,
                    benefit=benefit,
                    cost_scale=scale,
                    regret_tolerance=tolerance,
                    pairwise_intervals=pairwise,
                )
                admissible = set(full["regret_admissible_action_ids"])
                admissible_interventions = sorted(
                    admissible - {"no_action"}
                )
                final_action_id = full["final_action_id"]
                full_row = {
                    "cell_id": cell_id,
                    "family": family,
                    "stratum": stratum,
                    "benefit_per_success": benefit,
                    "cost_scale": scale,
                    "full_admissible_action_ids": sorted(admissible),
                    "full_admissible_intervention_ids": (
                        admissible_interventions
                    ),
                    "full_final_action_id": final_action_id,
                    "full_final_decision_label": str(
                        full["final_decision_label"]
                    ),
                    "full_final_decision_status": str(
                        full["final_decision_status"]
                    ),
                    "full_action_certificate_passed": bool(
                        full["final_action_certificate_passed"]
                    ),
                    "utility_candidate_action_id": str(
                        full["utility_candidate_action_id"]
                    ),
                }
                full_decision_rows.append(full_row)
                region_records.append(full_row)

                for method_id in method_ids:
                    ranking = [
                        str(value)
                        for value in rankings[method_id]["action_ids"]
                    ]
                    for top_k in top_k_grid:
                        prefix = ranking[:top_k]
                        discovered = [
                            action_id
                            for action_id in prefix
                            if action_id in admissible_interventions
                        ]
                        discovery_rows.append(
                            {
                                **full_row,
                                "method_id": method_id,
                                "method_role": str(
                                    rankings[method_id]["method_role"]
                                ),
                                "top_k": top_k,
                                "evaluated_intervention_ids": prefix,
                                "prefix_contains_admissible_intervention": bool(
                                    discovered
                                ),
                                "first_discovered_action_id": (
                                    discovered[0] if discovered else None
                                ),
                                "prefix_contains_full_final_intervention": (
                                    final_action_id in prefix
                                    if final_action_id
                                    not in {None, "no_action"}
                                    else False
                                ),
                                "no_action_is_full_admissible": (
                                    "no_action" in admissible
                                ),
                                "full_admissible_set_empty": not admissible,
                                "paired_contrast_path_budget": (
                                    top_k * verification_paths
                                ),
                                "simulator_path_budget_including_shared_no_action": (
                                    (top_k + 1) * verification_paths
                                ),
                                "full_action_certificate_authorized": (
                                    top_k
                                    == int(
                                        contract[
                                            "full_action_certificate_only_at_k"
                                        ]
                                    )
                                ),
                                "retrospective_label_not_online_certificate": (
                                    True
                                ),
                                "label_budget_action_count": non_no_count,
                                "analysis_role": str(
                                    contract["analysis_role"]
                                ),
                            }
                        )

                for policy_id, action_id in dict(
                    contract.get("fixed_policy_references", {})
                ).items():
                    action = str(action_id)
                    if action not in set(action_ids):
                        raise ValueError("fixed policy action is absent")
                    top_k = 0 if action == "no_action" else 1
                    fixed_policy_rows.append(
                        {
                            **full_row,
                            "policy_id": str(policy_id),
                            "action_id": action,
                            "action_is_full_admissible": action in admissible,
                            "action_is_full_final": action == final_action_id,
                            "paired_contrast_path_budget": (
                                top_k * verification_paths
                            ),
                            "simulator_path_budget_including_shared_no_action": (
                                (top_k + 1) * verification_paths
                            ),
                        }
                    )

    method_summary = []
    for stratum in ("paper_main", "boundary"):
        stratum_regions = [
            row for row in region_records if row["stratum"] == stratum
        ]
        if not stratum_regions:
            continue
        region_count = len(stratum_regions)
        intervention_resolvable = sum(
            bool(row["full_admissible_intervention_ids"])
            for row in stratum_regions
        )
        for method_id in method_ids:
            method_rows = [
                row
                for row in discovery_rows
                if row["stratum"] == stratum
                and row["method_id"] == method_id
            ]
            curve = []
            for top_k in top_k_grid:
                rows_at_k = [
                    row for row in method_rows if row["top_k"] == top_k
                ]
                discovered = sum(
                    row["prefix_contains_admissible_intervention"] is True
                    for row in rows_at_k
                )
                final_hits = sum(
                    row["prefix_contains_full_final_intervention"] is True
                    for row in rows_at_k
                )
                curve.append(
                    {
                        "top_k": top_k,
                        "region_count": region_count,
                        "intervention_resolvable_region_count": (
                            intervention_resolvable
                        ),
                        "discovery_count": discovered,
                        "unconditional_discovery_rate": float(
                            discovered / region_count
                        ),
                        "conditional_intervention_discovery_rate": (
                            None
                            if intervention_resolvable == 0
                            else float(discovered / intervention_resolvable)
                        ),
                        "full_final_intervention_hit_count": final_hits,
                        "full_final_intervention_hit_rate": float(
                            final_hits / region_count
                        ),
                    }
                )
            first_ranks = []
            for cell_id, benefit, scale in {
                (
                    str(row["cell_id"]),
                    float(row["benefit_per_success"]),
                    float(row["cost_scale"]),
                )
                for row in method_rows
            }:
                region = [
                    row
                    for row in method_rows
                    if row["cell_id"] == cell_id
                    and float(row["benefit_per_success"]) == benefit
                    and float(row["cost_scale"]) == scale
                ]
                if not region[0]["full_admissible_intervention_ids"]:
                    continue
                first_ranks.append(
                    min(
                        int(row["top_k"])
                        for row in region
                        if row[
                            "prefix_contains_admissible_intervention"
                        ]
                        is True
                    )
                )
            method_summary.append(
                {
                    "stratum": stratum,
                    "method_id": method_id,
                    "method_role": str(method_rows[0]["method_role"]),
                    "region_count": region_count,
                    "intervention_resolvable_region_count": (
                        intervention_resolvable
                    ),
                    "mean_first_admissible_intervention_rank": (
                        None
                        if not first_ranks
                        else float(sum(first_ranks) / len(first_ranks))
                    ),
                    "discovery_auc_over_k1_to_k6": float(
                        sum(
                            row["unconditional_discovery_rate"]
                            for row in curve
                            if int(row["top_k"]) > 0
                        )
                        / non_no_count
                    ),
                    "curve": curve,
                }
            )

    stratum_summary = []
    for stratum in ("paper_main", "boundary"):
        rows = [
            row for row in full_decision_rows if row["stratum"] == stratum
        ]
        if not rows:
            continue
        cell_set = {str(row["cell_id"]) for row in rows}
        decision_counts = {
            label: sum(
                str(row["full_final_decision_label"]) == label
                for row in rows
            )
            for label in sorted(
                {
                    str(row["full_final_decision_label"])
                    for row in rows
                }
            )
        }
        stratum_summary.append(
            {
                "stratum": stratum,
                "cell_count": len(cell_set),
                "cell_ids": sorted(cell_set),
                "economic_region_count": len(rows),
                "full_final_decision_counts": decision_counts,
                "full_admissible_set_empty_count": sum(
                    not row["full_admissible_action_ids"] for row in rows
                ),
                "intervention_resolvable_region_count": sum(
                    bool(row["full_admissible_intervention_ids"])
                    for row in rows
                ),
            }
        )
    if any(
        curve_row["conditional_intervention_discovery_rate"] != 1.0
        for row in method_summary
        for curve_row in row["curve"]
        if curve_row["top_k"] == non_no_count
        and curve_row["intervention_resolvable_region_count"] > 0
    ):
        raise ValueError("full-budget ranking methods did not converge")
    return {
        "schema_version": (
            "production-design-same-budget-discovery-benchmark-v1"
        ),
        "status": "same_budget_discovery_benchmark_completed",
        "analysis_role": str(contract["analysis_role"]),
        "claim_scope": str(contract["claim_scope"]),
        "primary_estimand": str(contract["primary_estimand"]),
        "secondary_estimand": str(contract["secondary_estimand"]),
        "proposal_role": "ranking_only",
        "paired_truth_source": (
            "existing_sensitivity_boundary_map_all_pairwise_intervals_from_frozen_"
            "scoped_applicability_verification"
        ),
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "method_rate_confidence_intervals_authorized": False,
        "ranking_freeze_sha256": str(
            frozen["ranking_freeze_sha256"]
        ),
        "benefit_grid": benefits,
        "cost_scale_grid": scales,
        "top_k_grid": top_k_grid,
        "verification_paths_per_action": verification_paths,
        "regret_tolerance": tolerance,
        "discovery_rows": discovery_rows,
        "full_decision_rows": full_decision_rows,
        "fixed_policy_rows": fixed_policy_rows,
        "method_summary": method_summary,
        "stratum_summary": stratum_summary,
        "proposal_aliases": deepcopy(dict(contract["proposal_aliases"])),
        "oracle_reference": {
            "method_id": str(contract["oracle_reference"]),
            "role": "full_action_audit_reference_not_competitor",
            "evaluation_top_k": non_no_count,
        },
        "excluded_equal_budget_comparators": deepcopy(
            dict(contract["excluded_equal_budget_comparators"])
        ),
        "broad_model_superiority_claim_authorized": False,
    }


def _machine_agv_factorial_diagnostic(
    *,
    family: str,
    action_success: Mapping[str, np.ndarray],
    pairwise_intervals: Mapping[str, Any],
) -> dict[str, Any]:
    required = {
        "no_action",
        MACHINE_ACTION,
        AGV_ACTION,
        MACHINE_AGV_ACTION,
    }
    if not required.issubset(action_success):
        raise ValueError("machine-AGV factorial action support is incomplete")
    rates = {
        action_id: float(np.mean(np.asarray(action_success[action_id])))
        for action_id in sorted(required)
    }

    def contrast(numerator: str, denominator: str) -> dict[str, Any]:
        interval = _oriented_pairwise_interval(
            pairwise_intervals,
            numerator_action_id=numerator,
            denominator_action_id=denominator,
        )
        return {
            "numerator_action_id": numerator,
            "denominator_action_id": denominator,
            **interval,
            "identified": bool(
                float(interval["delta_p_lcb"]) > 0.0
                or float(interval["delta_p_ucb"]) < 0.0
            ),
            "positive_supported": bool(
                float(interval["delta_p_lcb"]) > 0.0
            ),
        }

    machine_main = contrast(MACHINE_ACTION, "no_action")
    agv_main = contrast(AGV_ACTION, "no_action")
    agv_given_machine = contrast(MACHINE_AGV_ACTION, MACHINE_ACTION)
    machine_given_agv = contrast(MACHINE_AGV_ACTION, AGV_ACTION)
    interaction_hat = float(
        rates[MACHINE_AGV_ACTION]
        - rates[MACHINE_ACTION]
        - rates[AGV_ACTION]
        + rates["no_action"]
    )
    interaction_lcb = float(
        float(agv_given_machine["delta_p_lcb"])
        - float(agv_main["delta_p_ucb"])
    )
    interaction_ucb = float(
        float(agv_given_machine["delta_p_ucb"])
        - float(agv_main["delta_p_lcb"])
    )
    family_value = str(family)
    if family_value == "terminal_machine":
        dominant_resource = "machine"
        dominant_action_id = MACHINE_ACTION
        other_single_action_id = AGV_ACTION
        conditional = agv_given_machine
    elif family_value == "transport_agv":
        dominant_resource = "agv"
        dominant_action_id = AGV_ACTION
        other_single_action_id = MACHINE_ACTION
        conditional = machine_given_agv
    else:
        raise ValueError("machine-AGV diagnostic supports terminal/transport only")
    dominant_over_other = contrast(
        dominant_action_id,
        other_single_action_id,
    )
    dominant_supported = bool(
        dominant_over_other["positive_supported"]
        and (
            machine_main["positive_supported"]
            if dominant_resource == "machine"
            else agv_main["positive_supported"]
        )
    )
    if dominant_supported and not conditional["identified"]:
        logic_status = (
            "dominant_resource_supported_bundle_increment_not_identified"
        )
    elif dominant_supported and conditional["positive_supported"]:
        logic_status = "dominant_resource_and_bundle_increment_supported"
    elif dominant_supported and float(conditional["delta_p_ucb"]) < 0.0:
        logic_status = "dominant_resource_supported_bundle_harm_supported"
    else:
        logic_status = "dominant_resource_not_simultaneously_identified"
    if interaction_ucb < 0.0:
        interaction_status = "substitutive_interaction_supported"
    elif interaction_lcb > 0.0:
        interaction_status = "complementary_interaction_supported"
    elif interaction_hat < 0.0:
        interaction_status = (
            "diminishing_returns_point_estimate_statistically_nonidentified"
        )
    else:
        interaction_status = "interaction_statistically_nonidentified"
    return {
        "schema_version": (
            "production-design-machine-agv-factorial-diagnostic-v1"
        ),
        "analysis_role": (
            "post_task4b_mechanism_diagnostic_not_task4b_claim_upgrade"
        ),
        "success_rate_by_action": rates,
        "machine_main_effect": machine_main,
        "agv_main_effect": agv_main,
        "agv_increment_given_machine": agv_given_machine,
        "machine_increment_given_agv": machine_given_agv,
        "dominant_resource": dominant_resource,
        "dominant_action_id": dominant_action_id,
        "dominant_over_other_single_resource": dominant_over_other,
        "dominant_resource_supported": dominant_supported,
        "conditional_bundle_increment": conditional,
        "interaction": {
            "definition": (
                "p_machine_agv-p_machine-p_agv+p_no_action"
            ),
            "delta_p_hat": interaction_hat,
            "delta_p_lcb": interaction_lcb,
            "delta_p_ucb": interaction_ucb,
            "interval_method": (
                "simultaneous_pairwise_component_interval_arithmetic"
            ),
            "status": interaction_status,
        },
        "logic_status": logic_status,
        "mechanism_logic_coherent": bool(dominant_supported),
    }


def _selection_boundary_intervals(
    phase_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [dict(row) for row in phase_rows]
    scales = sorted({float(row["cost_scale"]) for row in rows})
    boundaries = []
    coverage = []
    for scale in scales:
        ordered = sorted(
            (
                row for row in rows
                if float(row["cost_scale"]) == scale
            ),
            key=lambda row: float(row["benefit_per_success"]),
        )
        switches = []
        for left, right in zip(ordered, ordered[1:], strict=False):
            if str(left["final_decision_label"]) == str(
                right["final_decision_label"]
            ):
                continue
            switches.append(
                {
                    "cost_scale": scale,
                    "benefit_lower": float(left["benefit_per_success"]),
                    "benefit_upper": float(right["benefit_per_success"]),
                    "lower_decision_label": str(
                        left["final_decision_label"]
                    ),
                    "upper_decision_label": str(
                        right["final_decision_label"]
                    ),
                    "exact_threshold_claimed": False,
                }
            )
        boundaries.extend(switches)
        coverage.append(
            {
                "cost_scale": scale,
                "minimum_benefit": float(ordered[0]["benefit_per_success"]),
                "maximum_benefit": float(ordered[-1]["benefit_per_success"]),
                "switch_count": len(switches),
                "status": (
                    "selection_boundary_bracketed"
                    if switches
                    else "no_boundary_observed_on_frozen_grid"
                ),
            }
        )
    return {
        "schema_version": "production-design-selection-boundaries-v1",
        "axis": "benefit_per_success",
        "refinement_run_count": 0,
        "exact_threshold_claimed": False,
        "boundary_intervals": boundaries,
        "grid_coverage": coverage,
    }


def build_machine_agv_decision_reconciliation(
    *,
    cells: Sequence[Mapping[str, Any]],
    action_costs: Mapping[str, float],
    benefit_grid: Sequence[float],
    cost_scale_grid: Sequence[float],
    family_alpha: float,
    regret_tolerance: float,
) -> dict[str, Any]:
    """Reconcile proposal and final decisions using existing frozen CRN only."""

    cell_rows = [deepcopy(dict(row)) for row in cells]
    if not cell_rows:
        raise ValueError("machine-AGV reconciliation requires frozen cells")
    cell_ids = [str(row.get("cell_id", "")).strip() for row in cell_rows]
    if any(not value for value in cell_ids) or len(set(cell_ids)) != len(cell_ids):
        raise ValueError("machine-AGV reconciliation cell ids must be unique")
    costs = {str(key): float(value) for key, value in action_costs.items()}
    if (
        "no_action" not in costs
        or costs["no_action"] != 0.0
        or any(not math.isfinite(value) or value < 0.0 for value in costs.values())
    ):
        raise ValueError("machine-AGV reconciliation costs are invalid")
    benefits = sorted({float(value) for value in benefit_grid})
    scales = sorted({float(value) for value in cost_scale_grid})
    if (
        not benefits
        or not scales
        or any(not math.isfinite(value) or value <= 0.0 for value in benefits)
        or any(not math.isfinite(value) or value <= 0.0 for value in scales)
    ):
        raise ValueError("machine-AGV reconciliation grid is invalid")
    alpha = float(family_alpha)
    tolerance = float(regret_tolerance)
    if (
        not math.isfinite(alpha)
        or not 0.0 < alpha < 1.0
        or not math.isfinite(tolerance)
        or tolerance < 0.0
    ):
        raise ValueError("machine-AGV reconciliation confidence rule is invalid")
    scope_count = len(cell_rows)
    expected_action_ids: set[str] | None = None
    normalized_cells = []
    for cell in cell_rows:
        family = str(cell.get("family", "")).strip()
        arrays = {
            str(action_id): _binary_vector(
                values,
                name=f"{cell['cell_id']}[{action_id}]",
            )
            for action_id, values in dict(
                cell.get("action_success", {})
            ).items()
        }
        if (
            family not in {"terminal_machine", "transport_agv"}
            or len({array.size for array in arrays.values()}) != 1
            or not {
                "no_action",
                MACHINE_ACTION,
                AGV_ACTION,
                MACHINE_AGV_ACTION,
            }.issubset(arrays)
            or set(arrays) != set(costs)
        ):
            raise ValueError(
                "machine-AGV reconciliation cell/action support differs"
            )
        if expected_action_ids is None:
            expected_action_ids = set(arrays)
        elif set(arrays) != expected_action_ids:
            raise ValueError("frozen cells do not share one action family")
        normalized_cells.append(
            {
                **cell,
                "cell_id": str(cell["cell_id"]),
                "family": family,
                "action_success": arrays,
            }
        )

    output_cells = []
    for cell in sorted(normalized_cells, key=lambda row: row["cell_id"]):
        arrays = dict(cell["action_success"])
        primary_intervals = simultaneous_discordance_intervals(
            arrays["no_action"],
            arrays,
            family_alpha=float(alpha / scope_count),
        )
        action_rows = [
            {
                "action_id": action_id,
                "cost": costs[action_id],
                "paired_interval": deepcopy(dict(primary_intervals[action_id])),
            }
            for action_id in sorted(
                arrays,
                key=lambda value: (0 if value == "no_action" else 1, value),
            )
        ]
        pairwise = simultaneous_pairwise_action_intervals(
            arrays,
            family_alpha=alpha,
            simultaneous_scope_count=scope_count,
        )
        pareto = robust_pareto_frontier(
            action_rows,
            pairwise_intervals=pairwise,
        )
        phase_rows = []
        for benefit in benefits:
            for scale in scales:
                decision = robust_utility_candidate(
                    action_rows,
                    benefit=benefit,
                    cost_scale=scale,
                    pairwise_intervals=pairwise,
                )
                utility_candidate = str(decision["selected_action_id"])
                regret_by_action = {
                    action_id: _selected_regret_from_pairwise_family(
                        action_ids=sorted(arrays),
                        selected_action_id=action_id,
                        action_costs=costs,
                        benefit=benefit,
                        cost_scale=scale,
                        pairwise_intervals=pairwise,
                    )
                    for action_id in sorted(arrays)
                }
                selection = select_regret_certified_action(
                    action_utility_rows=decision["action_utility_rows"],
                    regret_certificates=regret_by_action,
                    regret_tolerance=tolerance,
                )
                final_action = selection["final_action_id"]
                final_utility = selection["selected_utility_row"]
                final_regret = selection["selected_regret_certificate"]
                utility_candidate_regret = regret_by_action[
                    utility_candidate
                ]
                phase_rows.append(
                    {
                        "benefit_per_success": benefit,
                        "cost_scale": scale,
                        "utility_candidate_action_id": utility_candidate,
                        "utility_candidate_utility_hat": float(
                            decision["selected_utility_hat"]
                        ),
                        "utility_candidate_utility_lcb": float(
                            decision["selected_utility_lcb"]
                        ),
                        "utility_candidate_utility_ucb": float(
                            decision["selected_utility_ucb"]
                        ),
                        "utility_candidate_regret_hat": float(
                            utility_candidate_regret["regret_hat"]
                        ),
                        "utility_candidate_regret_ucb": float(
                            utility_candidate_regret["regret_ucb"]
                        ),
                        "final_action_id": final_action,
                        "final_decision_label": str(
                            selection["final_decision_label"]
                        ),
                        "selected_action_id": final_action,
                        "selected_utility_hat": (
                            None
                            if final_utility is None
                            else float(final_utility["utility_hat"])
                        ),
                        "selected_utility_lcb": (
                            None
                            if final_utility is None
                            else float(final_utility["utility_lcb"])
                        ),
                        "selected_utility_ucb": (
                            None
                            if final_utility is None
                            else float(final_utility["utility_ucb"])
                        ),
                        "probability_equivalent_regret_hat": (
                            None
                            if final_regret is None
                            else float(final_regret["regret_hat"])
                        ),
                        "probability_equivalent_regret_ucb": (
                            None
                            if final_regret is None
                            else float(final_regret["regret_ucb"])
                        ),
                        "economic_regret_hat": (
                            None
                            if final_regret is None
                            else float(final_regret["economic_regret_hat"])
                        ),
                        "decision_status": str(
                            selection["final_decision_status"]
                        ),
                        "selected_action_certified": bool(
                            selection[
                                "final_action_certificate_passed"
                            ]
                        ),
                        "final_non_no_action_recommendation_authorized": bool(
                            selection[
                                "final_non_no_action_recommendation_authorized"
                            ]
                        ),
                        "eligible_before_regret_action_ids": list(
                            selection[
                                "eligible_before_regret_action_ids"
                            ]
                        ),
                        "regret_admissible_action_ids": list(
                            selection[
                                "regret_admissible_action_ids"
                            ]
                        ),
                        "action_rejections": list(
                            selection["action_rejections"]
                        ),
                        "utility_candidate_regret_certificate": (
                            utility_candidate_regret
                        ),
                        "regret_certificate": final_regret,
                    }
                )
        counts = {
            decision_label: sum(
                str(row["final_decision_label"]) == decision_label
                for row in phase_rows
            )
            for decision_label in sorted(
                {
                    str(row["final_decision_label"])
                    for row in phase_rows
                }
            )
        }
        factorial = _machine_agv_factorial_diagnostic(
            family=str(cell["family"]),
            action_success=arrays,
            pairwise_intervals=pairwise,
        )
        break_even_rows = []
        for action in action_rows:
            action_id = str(action["action_id"])
            interval = dict(action["paired_interval"])
            if action_id == "no_action":
                continue
            for scale in scales:
                break_even_rows.append(
                    {
                        "action_id": action_id,
                        "cost_scale": scale,
                        "point_break_even_benefit": (
                            None
                            if float(interval["delta_p_hat"]) <= 0.0
                            else float(
                                scale
                                * float(action["cost"])
                                / float(interval["delta_p_hat"])
                            )
                        ),
                        "robust_break_even_benefit": (
                            None
                            if float(interval["delta_p_lcb"]) <= 0.0
                            else float(
                                scale
                                * float(action["cost"])
                                / float(interval["delta_p_lcb"])
                            )
                        ),
                    }
                )
        output_cells.append(
            {
                "cell_id": str(cell["cell_id"]),
                "family": str(cell["family"]),
                "source_task4b": deepcopy(
                    dict(cell.get("source_task4b", {}))
                ),
                "n_pairs": int(next(iter(arrays.values())).size),
                "action_rows": action_rows,
                "all_pairwise_intervals": pairwise,
                "robust_pareto": pareto,
                "factorial_diagnostic": factorial,
                "phase_rows": phase_rows,
                "selection_counts": counts,
                "utility_candidate_selection_counts": {
                    action_id: sum(
                        str(row["utility_candidate_action_id"])
                        == action_id
                        for row in phase_rows
                    )
                    for action_id in sorted(arrays)
                    if any(
                        str(row["utility_candidate_action_id"])
                        == action_id
                        for row in phase_rows
                    )
                },
                "certified_region_count": sum(
                    row[
                        "final_non_no_action_recommendation_authorized"
                    ]
                    is True
                    for row in phase_rows
                ),
                "no_action_region_count": sum(
                    row["final_action_id"] == "no_action"
                    for row in phase_rows
                ),
                "unresolved_region_count": sum(
                    row["final_action_id"] is None
                    for row in phase_rows
                ),
                "uncertified_selected_region_count": sum(
                    row["final_action_id"] is None
                    for row in phase_rows
                ),
                "final_action_certificate_contract_passed": all(
                    row["final_action_id"] is None
                    or row["selected_action_certified"] is True
                    for row in phase_rows
                ),
                "break_even_rows": break_even_rows,
                "selection_boundaries": _selection_boundary_intervals(
                    phase_rows
                ),
            }
        )
    coherent = all(
        row["factorial_diagnostic"]["mechanism_logic_coherent"]
        for row in output_cells
    )
    economic_support = all(
        int(row["certified_region_count"]) > 0 for row in output_cells
    )
    status = (
        "machine_agv_decision_logic_reconciled"
        if coherent and economic_support
        else "machine_agv_decision_logic_partially_identified"
    )
    failed_task4b_cells = [
        row["cell_id"]
        for row in output_cells
        if row["source_task4b"].get("cell_passed") is False
    ]
    return {
        "schema_version": (
            "production-design-machine-agv-reconciliation-v1"
        ),
        "status": status,
        "analysis_role": (
            "post_task4b_decision_contract_repair_and_mechanism_diagnostic"
        ),
        "paired_truth_source": "existing_frozen_paired_crn_only",
        "proposal_role": "proposal_only",
        "final_selection_rule": FINAL_SELECTION_RULE,
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "family_alpha": alpha,
        "regret_tolerance": tolerance,
        "simultaneous_pairwise_scope": {
            "global_family_alpha": alpha,
            "frozen_cell_count": scope_count,
            "action_count": len(costs),
            "pair_count_per_cell": len(costs) * (len(costs) - 1) // 2,
            "allocation_unit": (
                "all_frozen_cells_times_all_unordered_action_pairs"
            ),
            "post_outcome_action_selection_covered": True,
        },
        "benefit_grid": benefits,
        "cost_scale_grid": scales,
        "cells": output_cells,
        "gate": {
            "status": status,
            "all_cell_mechanism_logic_coherent": coherent,
            "all_cells_have_a_certified_economic_region": economic_support,
            "task4b_results_reclassified": False,
            "task4b_failed_cells_preserved": failed_task4b_cells,
            "failed_family_seed_expansion_used": False,
            "failed_family_ra_retune_used": False,
            "failed_family_cell_replacement_used": False,
            "broad_cross_topology_claim_authorized": False,
            "paper_claim": (
                "Within the four frozen terminal/transport cells, the "
                "bottleneck-specific single resource is the dominant lever; "
                "machine-AGV bundling is conditional on the frozen economic "
                "region and receives no universal synergy claim."
            ),
        },
    }


def _deadline_shift_cell_id(shift: float) -> str:
    value = float(shift)
    if abs(value) <= 1e-12:
        label = "zero"
    elif value < 0.0:
        label = f"m{abs(value):g}".replace(".", "p")
    else:
        label = f"p{value:g}".replace(".", "p")
    return f"terminal_machine__deadline_recensored_{label}"


def _deadline_selection_boundaries(
    cells: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    ordered = sorted(
        (deepcopy(dict(row)) for row in cells),
        key=lambda row: float(row["due_shift_min"]),
    )
    phase_by_cell = {
        str(row["cell_id"]): {
            (
                float(phase["benefit_per_success"]),
                float(phase["cost_scale"]),
            ): dict(phase)
            for phase in row["phase_rows"]
        }
        for row in ordered
    }
    boundaries = []
    for lower, upper in zip(ordered, ordered[1:], strict=False):
        lower_phases = phase_by_cell[str(lower["cell_id"])]
        upper_phases = phase_by_cell[str(upper["cell_id"])]
        if set(lower_phases) != set(upper_phases):
            raise ValueError("deadline phase grids differ")
        for region in sorted(lower_phases):
            lower_phase = lower_phases[region]
            upper_phase = upper_phases[region]
            if str(lower_phase["final_decision_label"]) == str(
                upper_phase["final_decision_label"]
            ):
                continue
            boundaries.append(
                {
                    "axis": "due_shift_min",
                    "benefit_per_success": region[0],
                    "cost_scale": region[1],
                    "lower": float(lower["due_shift_min"]),
                    "upper": float(upper["due_shift_min"]),
                    "lower_decision_label": str(
                        lower_phase["final_decision_label"]
                    ),
                    "upper_decision_label": str(
                        upper_phase["final_decision_label"]
                    ),
                    "decision_semantics": (
                        "regret_certified_action_or_explicit_unresolved"
                    ),
                    "exact_threshold_claimed": False,
                }
            )
    return boundaries


def build_terminal_operating_boundary_map(
    *,
    base_action_lateness: Mapping[str, np.ndarray],
    base_action_success: Mapping[str, np.ndarray],
    base_source_lock: Mapping[str, Any],
    action_costs: Mapping[str, float],
    due_shifts: Sequence[float],
    load_cells: Sequence[Mapping[str, Any]],
    benefit_grid: Sequence[float],
    cost_scale_grid: Sequence[float],
    family_alpha: float,
    regret_tolerance: float,
) -> dict[str, Any]:
    """Map terminal deadline/load boundaries without cross-cell false pairing."""

    costs = {str(key): float(value) for key, value in action_costs.items()}
    lateness = {
        str(action_id): np.asarray(values, dtype=float).reshape(-1)
        for action_id, values in base_action_lateness.items()
    }
    observed_success = {
        str(action_id): _binary_vector(
            values,
            name=f"base_action_success[{action_id!r}]",
        )
        for action_id, values in base_action_success.items()
    }
    if not isinstance(base_source_lock, Mapping):
        raise ValueError("terminal deadline source lock must be a mapping")
    base_source = {
        "cell_id": str(base_source_lock.get("cell_id", "")).strip(),
        "raw_npz_sha256": str(
            base_source_lock.get("raw_npz_sha256", "")
        ).strip(),
        "seed_vector_sha256": str(
            base_source_lock.get("seed_vector_sha256", "")
        ).strip(),
        "n_pairs": int(base_source_lock.get("n_pairs", 0)),
    }
    pairing_identity = base_source["seed_vector_sha256"]
    lateness_sizes = {values.size for values in lateness.values()}
    success_sizes = {values.size for values in observed_success.values()}
    if (
        not costs
        or set(lateness) != set(costs)
        or set(observed_success) != set(costs)
        or len(lateness_sizes) != 1
        or len(success_sizes) != 1
        or lateness_sizes != success_sizes
        or any(not np.all(np.isfinite(values)) for values in lateness.values())
        or not all(
            (
                base_source["cell_id"],
                base_source["raw_npz_sha256"],
                pairing_identity,
            )
        )
    ):
        raise ValueError("terminal deadline source vectors are inconsistent")
    if base_source["n_pairs"] != next(iter(lateness_sizes)):
        raise ValueError("terminal deadline source pair count differs")
    for action_id in sorted(costs):
        if not np.array_equal(
            recensor_deadline_success(
                lateness[action_id],
                due_shift_min=0.0,
            ),
            observed_success[action_id],
        ):
            raise ValueError(
                "zero-shift deadline recensoring differs from frozen success"
            )
    shifts = sorted({float(value) for value in due_shifts})
    if (
        len(shifts) < 2
        or 0.0 not in shifts
        or any(not math.isfinite(value) for value in shifts)
    ):
        raise ValueError("deadline shifts must be finite and include zero")
    deadline_arrays = {
        shift: {
            action_id: recensor_deadline_success(
                lateness[action_id],
                due_shift_min=shift,
            )
            for action_id in sorted(costs)
        }
        for shift in shifts
    }
    reconciliation = build_machine_agv_decision_reconciliation(
        cells=[
            {
                "cell_id": _deadline_shift_cell_id(shift),
                "family": "terminal_machine",
                "action_success": deadline_arrays[shift],
                "source_task4b": {
                    "cell_passed": True if shift in (-8.0, 0.0) else None,
                    "evidence_role": (
                        "same_trace_deadline_recensoring_not_task4b_upgrade"
                    ),
                },
            }
            for shift in shifts
        ],
        action_costs=costs,
        benefit_grid=benefit_grid,
        cost_scale_grid=cost_scale_grid,
        family_alpha=family_alpha,
        regret_tolerance=regret_tolerance,
    )
    shift_by_id = {
        _deadline_shift_cell_id(shift): shift for shift in shifts
    }
    reconciled_by_shift = {
        shift_by_id[str(row["cell_id"])]: deepcopy(dict(row))
        for row in reconciliation["cells"]
    }
    deadline_cells = []
    for shift in shifts:
        row = reconciled_by_shift[shift]
        row["due_shift_min"] = shift
        row["realized_parameter_value"] = shift
        row["evidence_role"] = "same_physical_trace_deadline_recensoring"
        row["pathwise_pairing_authorized"] = True
        row["source_pairing_identity"] = pairing_identity
        row["source_cell_id"] = base_source["cell_id"]
        row["source_raw_npz_sha256"] = base_source["raw_npz_sha256"]
        row["source_seed_vector_sha256"] = pairing_identity
        row["success_rate_by_action"] = {
            action_id: float(np.mean(values))
            for action_id, values in deadline_arrays[shift].items()
        }
        deadline_cells.append(row)
    deadline_sensitivity_rows = []
    deadline_success_contrast_count = (len(shifts) - 1) * len(costs)
    if deadline_success_contrast_count <= 0:
        raise ValueError("deadline sensitivity family is empty")
    deadline_success_contrast_alpha = float(
        family_alpha / deadline_success_contrast_count
    )
    for lower_shift, upper_shift in zip(shifts, shifts[1:], strict=False):
        lower_cell = reconciled_by_shift[lower_shift]
        upper_cell = reconciled_by_shift[upper_shift]
        lower_intervals = {
            str(row["action_id"]): dict(row["paired_interval"])
            for row in lower_cell["action_rows"]
        }
        upper_intervals = {
            str(row["action_id"]): dict(row["paired_interval"])
            for row in upper_cell["action_rows"]
        }
        for action_id in sorted(costs):
            success_sensitivity = paired_local_sensitivity(
                deadline_arrays[lower_shift][action_id],
                deadline_arrays[upper_shift][action_id],
                lower_shift,
                upper_shift,
                pairing_identity_lower=pairing_identity,
                pairing_identity_upper=pairing_identity,
                family_alpha=deadline_success_contrast_alpha,
            )
            success_sensitivity["analysis_role"] = (
                "secondary_absolute_success_sensitivity_"
                "familywise_bonferroni"
            )
            success_sensitivity["global_family_alpha"] = float(
                family_alpha
            )
            success_sensitivity["simultaneous_contrast_count"] = (
                deadline_success_contrast_count
            )
            uplift_sensitivity = same_trace_uplift_sensitivity(
                lower_intervals[action_id],
                upper_intervals[action_id],
                lower_shift,
                upper_shift,
                pairing_identity_lower=pairing_identity,
                pairing_identity_upper=pairing_identity,
            )
            deadline_sensitivity_rows.append(
                {
                    "axis": "due_shift_min",
                    "action_id": action_id,
                    "parameter_lower": lower_shift,
                    "parameter_upper": upper_shift,
                    "realized_parameter_value": [
                        lower_shift,
                        upper_shift,
                    ],
                    "evidence_role": (
                        "same_physical_trace_deadline_recensoring"
                    ),
                    "pathwise_pairing_authorized": True,
                    "source_cell_id": base_source["cell_id"],
                    "source_raw_npz_sha256": base_source[
                        "raw_npz_sha256"
                    ],
                    "source_seed_vector_sha256": pairing_identity,
                    "success_sensitivity": success_sensitivity,
                    "uplift_sensitivity": uplift_sensitivity,
                }
            )

    normalized_load_cells = []
    load_scope_count = len(load_cells)
    if load_scope_count < 2:
        raise ValueError("load boundary requires at least two cells")
    for source in load_cells:
        row = deepcopy(dict(source))
        action_success = {
            str(action_id): _binary_vector(
                values,
                name=f"{row.get('cell_id')}[{action_id}]",
            )
            for action_id, values in dict(
                row.get("action_success", {})
            ).items()
        }
        demand_vector = [
            int(value) for value in row.get("demand_count_vector", ())
        ]
        seed_identity = str(row.get("seed_vector_sha256", "")).strip()
        raw_identity = str(row.get("raw_npz_sha256", "")).strip()
        source_cell_id = str(row.get("source_cell_id", "")).strip()
        if (
            set(action_success) != set(costs)
            or len({values.size for values in action_success.values()}) != 1
            or not demand_vector
            or sum(demand_vector)
            != int(row.get("realized_total_jobs", -1))
            or not seed_identity
            or not raw_identity
            or not source_cell_id
        ):
            raise ValueError("load boundary cell identity is incomplete")
        intervals = simultaneous_discordance_intervals(
            action_success["no_action"],
            action_success,
            family_alpha=float(family_alpha / load_scope_count),
        )
        normalized_load_cells.append(
            {
                **row,
                "due_shift_min": float(row["due_shift_min"]),
                "realized_total_jobs": int(row["realized_total_jobs"]),
                "demand_count_vector": demand_vector,
                "seed_vector_sha256": seed_identity,
                "raw_npz_sha256": raw_identity,
                "source_cell_id": source_cell_id,
                "action_success": action_success,
                "paired_intervals": intervals,
            }
        )
    load_sensitivity_rows = []
    load_boundaries = []
    due_contexts = sorted(
        {float(row["due_shift_min"]) for row in normalized_load_cells}
    )
    for due_shift in due_contexts:
        context_cells = sorted(
            (
                row for row in normalized_load_cells
                if float(row["due_shift_min"]) == due_shift
            ),
            key=lambda row: int(row["realized_total_jobs"]),
        )
        if len(context_cells) < 2:
            raise ValueError("each load context requires two realized states")
        lower_cell = context_cells[0]
        upper_cell = context_cells[-1]
        if (
            str(lower_cell["seed_vector_sha256"])
            == str(upper_cell["seed_vector_sha256"])
        ):
            raise ValueError(
                "load cells unexpectedly share a cross-cell seed identity"
            )
        for action_id in sorted(costs):
            result = independent_cell_uplift_sensitivity(
                lower_cell["paired_intervals"][action_id],
                upper_cell["paired_intervals"][action_id],
                float(lower_cell["realized_total_jobs"]),
                float(upper_cell["realized_total_jobs"]),
            )
            load_sensitivity_rows.append(
                {
                    "axis": "realized_total_jobs",
                    "due_shift_min": due_shift,
                    "action_id": action_id,
                    "lower_cell_id": str(lower_cell["cell_id"]),
                    "upper_cell_id": str(upper_cell["cell_id"]),
                    "lower_demand_count_vector": list(
                        lower_cell["demand_count_vector"]
                    ),
                    "upper_demand_count_vector": list(
                        upper_cell["demand_count_vector"]
                    ),
                    "lower_seed_vector_sha256": str(
                        lower_cell["seed_vector_sha256"]
                    ),
                    "upper_seed_vector_sha256": str(
                        upper_cell["seed_vector_sha256"]
                    ),
                    "lower_raw_npz_sha256": str(
                        lower_cell["raw_npz_sha256"]
                    ),
                    "upper_raw_npz_sha256": str(
                        upper_cell["raw_npz_sha256"]
                    ),
                    "lower_source_cell_id": str(
                        lower_cell["source_cell_id"]
                    ),
                    "upper_source_cell_id": str(
                        upper_cell["source_cell_id"]
                    ),
                    "evidence_role": (
                        "independent_cells_with_within_cell_paired_crn"
                    ),
                    **result,
                }
            )
        load_boundaries.append(
            refine_boundary(
                [
                    {
                        "cell_id": str(row["cell_id"]),
                        "realized_total_jobs": int(
                            row["realized_total_jobs"]
                        ),
                        "realized_state_id": ",".join(
                            str(value)
                            for value in row["demand_count_vector"]
                        ),
                        "boundary_status": str(row["boundary_status"]),
                        "refinement_depth": 0,
                        "source_cell_id": str(row["source_cell_id"]),
                        "source_raw_npz_sha256": str(
                            row["raw_npz_sha256"]
                        ),
                        "source_seed_vector_sha256": str(
                            row["seed_vector_sha256"]
                        ),
                    }
                    for row in context_cells
                ],
                axis="realized_total_jobs",
                max_depth=1,
            )
        )
        load_boundaries[-1]["due_shift_min"] = due_shift
    non_identifying = [
        {
            "cell_id": str(row["cell_id"]),
            "due_shift_min": float(row["due_shift_min"]),
            "realized_total_jobs": int(row["realized_total_jobs"]),
            "boundary_status": str(row["boundary_status"]),
            "source_cell_id": str(row["source_cell_id"]),
            "source_raw_npz_sha256": str(row["raw_npz_sha256"]),
            "source_seed_vector_sha256": str(
                row["seed_vector_sha256"]
            ),
            "retained": True,
            "task4b_reclassified": False,
        }
        for row in normalized_load_cells
        if str(row["boundary_status"]) != "supported"
    ]
    due_boundaries = _deadline_selection_boundaries(deadline_cells)
    unresolved_decision_region_count = sum(
        int(row["unresolved_region_count"]) for row in deadline_cells
    )
    for row in due_boundaries:
        row["source_cell_id"] = base_source["cell_id"]
        row["source_raw_npz_sha256"] = base_source["raw_npz_sha256"]
        row["source_seed_vector_sha256"] = pairing_identity
    return {
        "schema_version": (
            "production-design-terminal-operating-boundary-map-v1"
        ),
        "status": "terminal_operating_boundary_mapped",
        "analysis_role": (
            "post_task4b_scoped_terminal_design_law_not_claim_upgrade"
        ),
        "proposal_role": "proposal_only",
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "task4b_results_reclassified": False,
        "deadline_physical_trace_invariant": True,
        "deadline_pairing_identity": pairing_identity,
        "deadline_source_lock": base_source,
        "deadline_success_simultaneous_scope": {
            "global_family_alpha": float(family_alpha),
            "contrast_count": deadline_success_contrast_count,
            "per_contrast_family_alpha": deadline_success_contrast_alpha,
            "allocation_unit": (
                "adjacent_deadline_interval_times_action"
            ),
        },
        "deadline_cells": deadline_cells,
        "deadline_sensitivity_rows": deadline_sensitivity_rows,
        "load_cells": [
            {
                key: value
                for key, value in row.items()
                if key not in {"action_success"}
            }
            for row in normalized_load_cells
        ],
        "load_sensitivity_rows": load_sensitivity_rows,
        "deadline_selection_boundaries": due_boundaries,
        "load_boundaries": load_boundaries,
        "non_identifying_cells": non_identifying,
        "unresolved_decision_region_count": (
            unresolved_decision_region_count
        ),
        "deadline_decision_reconciliation": reconciliation,
        "gate": {
            "status": "terminal_operating_boundary_mapped",
            "deadline_recensoring_contract_passed": True,
            "deadline_pathwise_pairing_authorized": True,
            "load_pathwise_pairing_authorized": False,
            "exact_load_threshold_claimed": False,
            "load_refinement_run_count": 0,
            "final_action_certificate_contract_passed": all(
                row["final_action_certificate_contract_passed"]
                for row in deadline_cells
            ),
            "unresolved_decision_region_count": (
                unresolved_decision_region_count
            ),
            "all_grid_regions_resolved": (
                unresolved_decision_region_count == 0
            ),
            "no_action_requires_regret_certificate": True,
            "uncertified_candidate_is_final_action": False,
            "task4b_results_reclassified": False,
            "transport_family_promoted": False,
            "buffer_development_performed": False,
            "broad_cross_topology_claim_authorized": False,
        },
    }
