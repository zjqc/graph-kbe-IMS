"""Independent paired-DES companion case for bidirectional right-sizing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

for _native_thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_native_thread_variable] = "1"

import numpy as np
from scipy.stats import beta

from configs.small_case_common import build_small_case

from .artifact_storage import PROJECT_ROOT
from .case_3x4_delta5 import build_case_from_config
from .parallel_runner import run_simulation_batch
from .tail_risk import evaluate_tail_metric
from .signed_graph_kbe import (
    compile_signed_graph_action_catalog,
    validate_signed_graph_protocol,
)

PROTOCOL_SCHEMA_VERSION = "bidirectional-rightsizing-protocol-round2"
FREEZE_SCHEMA_VERSION = "bidirectional-rightsizing-freeze-round2"
RESULT_SCHEMA_VERSION = "bidirectional-rightsizing-results-round2"
GATE_SCHEMA_VERSION = "bidirectional-rightsizing-gate-round2"
ACTION_ORDER = (
    "no_action",
    "g_machine_plus_1",
    "g_machine_minus_1",
    "agv_plus_1",
    "agv_minus_1",
)
SOURCE_FILES = (
    "configs/bidirectional_rightsizing.json",
    "configs/small_case_common.py",
    "src/bidirectional_rightsizing.py",
    "src/case_3x4_delta5.py",
    "src/parallel_runner.py",
    "src/tail_risk.py",
    "src/signed_graph_kbe.py",
    "tests/test_bidirectional_rightsizing.py",
)
DEVELOPMENT_EVIDENCE_FILES = (
    (
        "artifacts/results/current/bidirectional_rightsizing/"
        "development_pilot/development_pilot.json"
    ),
    (
        "artifacts/results/current/bidirectional_rightsizing/"
        "development_pilot/development_success_vectors.npz"
    ),
)


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return deepcopy(dict(value))


def _finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def validation_seed(replicate_index: int, round_index: int, pair_index: int) -> int:
    """Return a seed from the validation-only namespace."""

    replicate = int(replicate_index)
    round_value = int(round_index)
    pair = int(pair_index)
    if (
        replicate < 0
        or round_value < 0
        or pair < 1
        or replicate != replicate_index
        or round_value != round_index
        or pair != pair_index
    ):
        raise ValueError("validation seed indices must be nonnegative/one-based integers")
    return 202_731_000_000 + 1_000_000 * replicate + 10_000 * round_value + pair


def apply_signed_action(
    baseline_resources: Mapping[str, Any],
    action: Mapping[str, Any],
    hard_constraints: Mapping[str, Any],
) -> dict[str, int]:
    """Apply one atomic signed module subject to frozen integer bounds."""

    resources = {
        "g_machines": int(baseline_resources["g_machines"]),
        "agv_count": int(baseline_resources["agv_count"]),
    }
    apply = _mapping(action.get("apply", {}), name="action.apply")
    if set(apply) - {"g_machines", "agv_count"}:
        raise ValueError("signed action contains an undeclared resource")
    nonzero = [(key, int(value)) for key, value in apply.items() if int(value) != 0]
    if len(nonzero) > 1:
        raise ValueError("signed right-sizing actions must be atomic")
    if nonzero and abs(nonzero[0][1]) != 1:
        raise ValueError("signed right-sizing module step must be one")
    for key, delta in nonzero:
        resources[key] += delta

    constraints = _mapping(hard_constraints, name="hard_constraints")
    bounds = {
        "g_machines": (
            int(constraints["minimum_g_machines"]),
            int(constraints["maximum_g_machines"]),
        ),
        "agv_count": (
            int(constraints["minimum_agv_count"]),
            int(constraints["maximum_agv_count"]),
        ),
    }
    for key, (lower, upper) in bounds.items():
        if not lower <= resources[key] <= upper:
            raise ValueError(f"{key} violates the frozen hard bounds")
    return resources


def compile_round_actions(
    protocol: Mapping[str, Any], round_spec: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Compile the complete admissible catalog for one frozen round."""

    validated = _mapping(protocol, name="protocol")
    output = compile_signed_graph_action_catalog(validated, round_spec)["actions"]
    expected_order = [action_id for action_id in ACTION_ORDER if any(
        row["action_id"] == action_id for row in output
    )]
    if [row["action_id"] for row in output] != expected_order:
        raise RuntimeError("compiled right-sizing action order changed")
    return output


def validate_rightsizing_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the fixed companion-case protocol without reading outcomes."""

    value = _mapping(protocol, name="protocol")
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("bidirectional right-sizing protocol schema differs")
    if value.get("status") != "frozen_after_development_before_validation_outcomes":
        raise ValueError("bidirectional right-sizing protocol status differs")

    scope = _mapping(value.get("scope"), name="scope")
    if (
        scope.get("catalog_complete_relative_to_declared_grammar") is not True
        or scope.get("buffer_removal_in_scope") is not False
        or scope.get("graph_kbe_negative_transform_in_scope") is not True
        or scope.get("real_plant_feasibility_verified") is not False
    ):
        raise ValueError("right-sizing claim scope changed")
    validate_signed_graph_protocol(value)
    chronology = _mapping(value.get("chronology"), name="chronology")
    development_evidence = _mapping(
        chronology.get("development_evidence"),
        name="chronology.development_evidence",
    )
    if (
        chronology.get("development_vectors_poolable_with_validation") is not False
        or chronology.get("validation_outcomes_opened") is not False
        or chronology.get("post_validation_retuning_allowed") is not False
        or chronology.get("failed_or_unresolved_validation_retained") is not True
        or development_evidence.get("status")
        != "retrospective_reproduction_of_development_pilot"
        or development_evidence.get("claim_role")
        != "case_and_path_selection_only_not_confirmation"
        or int(development_evidence.get("pairs_per_action_round", 0)) != 64
        or development_evidence.get("seed_formula")
        != "2027100000 + 10000*round_index + pair_index_minus_one"
        or tuple(development_evidence.get("files", []))
        != DEVELOPMENT_EVIDENCE_FILES
    ):
        raise ValueError("right-sizing chronology changed")

    case = _mapping(value.get("case"), name="case")
    if (
        case.get("base_case_id") != "mini_buffer_propagation"
        or case.get("profile") != "validation"
        or int(case.get("replicate", -1)) != 0
        or float(case.get("due_shift_min", math.nan)) != -8.0
        or case.get("demand_counts") != {"A": 4, "B": 5, "C": 4, "D": 5, "E": 4}
        or case.get("fixed_machines_per_stage") != {"T": 3, "M": 3, "D": 3}
    ):
        raise ValueError("right-sizing operating context changed")

    constraints = _mapping(value.get("hard_constraints"), name="hard_constraints")
    if (
        constraints.get("decision_epoch")
        != "between_production_horizons_with_zero_wip_and_idle_resources"
        or constraints.get("atomic_single_module_only") is not True
        or int(constraints.get("minimum_g_machines", 0)) != 1
        or int(constraints.get("maximum_g_machines", 0)) != 4
        or int(constraints.get("minimum_agv_count", 0)) != 1
        or int(constraints.get("maximum_agv_count", 0)) != 4
        or constraints.get("layout_unchanged") is not True
        or constraints.get("control_policy_unchanged") is not True
    ):
        raise ValueError("right-sizing hard constraints changed")

    grammar = _mapping(value.get("action_grammar"), name="action_grammar")
    if list(grammar.get("expected_action_ids", [])) != list(ACTION_ORDER):
        raise ValueError("right-sizing action identifiers changed")
    for family_name, gross_cost in (("g_machine", 1.0), ("agv", 0.9)):
        family = _mapping(grammar.get(family_name), name=f"action_grammar.{family_name}")
        transition_fraction = _finite_float(
            family.get("contraction_transition_fraction"),
            name=f"{family_name}.contraction_transition_fraction",
        )
        released_value = _finite_float(
            family.get("released_capacity_value"),
            name=f"{family_name}.released_capacity_value",
        )
        net_contraction = _finite_float(
            family.get("contraction_net_cost"),
            name=f"{family_name}.contraction_net_cost",
        )
        if (
            int(family.get("module_step", 0)) != 1
            or float(family.get("expansion_net_cost", math.nan)) != gross_cost
            or released_value != gross_cost
            or transition_fraction != 0.1
            or not math.isclose(
                net_contraction,
                -released_value * (1.0 - transition_fraction),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(f"{family_name} signed net-cost contract changed")

    rounds = [
        _mapping(row, name="round") for row in list(value.get("rounds", []))
    ]
    expected_path = list(value.get("expected_decision_path", []))
    expected_baselines = [
        {"g_machines": 3, "agv_count": 3},
        {"g_machines": 2, "agv_count": 3},
        {"g_machines": 2, "agv_count": 2},
    ]
    if (
        len(rounds) != 3
        or [int(row.get("round_index", -1)) for row in rounds] != [0, 1, 2]
        or [row.get("baseline_resources") for row in rounds] != expected_baselines
        or [row.get("expected_decision") for row in rounds] != expected_path
        or expected_path != ["g_machine_minus_1", "agv_minus_1", "no_action"]
    ):
        raise ValueError("right-sizing iteration path changed")
    for index, row in enumerate(rounds):
        actions = compile_round_actions(value, row)
        if [action["action_id"] for action in actions] != list(ACTION_ORDER):
            raise ValueError("a frozen round no longer compiles the complete catalog")
        if index < len(rounds) - 1:
            selected = next(
                action for action in actions if action["action_id"] == expected_path[index]
            )
            if selected["target_resources"] != rounds[index + 1]["baseline_resources"]:
                raise ValueError("frozen iteration baselines do not follow the expected action")

    sampling = _mapping(value.get("sampling"), name="sampling")
    if (
        int(sampling.get("validation_replicates", 0)) != 2
        or int(sampling.get("pairs_per_action_round", 0)) != 256
        or int(sampling.get("fixed_look_count", 0)) != 1
        or int(sampling.get("simultaneous_scope_count", 0)) != len(rounds) * 2
        or float(sampling.get("global_alpha", math.nan)) != 0.05
        or float(sampling.get("paired_all_action_pairs_family_alpha", math.nan)) != 0.025
        or float(sampling.get("absolute_service_family_alpha", math.nan)) != 0.025
        or int(sampling.get("pair_index_origin", 0)) != 1
        or sampling.get("validation_seed_formula")
        != "202731000000 + 1000000*replicate_index + 10000*round_index + pair_index"
    ):
        raise ValueError("right-sizing validation sampling contract changed")
    if not math.isclose(
        float(sampling["paired_all_action_pairs_family_alpha"])
        + float(sampling["absolute_service_family_alpha"]),
        float(sampling["global_alpha"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("right-sizing family alpha allocation changed")

    economics = _mapping(value.get("economics"), name="economics")
    if (
        float(economics.get("business_value_per_success_probability", math.nan)) != 10.0
        or float(economics.get("cost_scale", math.nan)) != 1.0
        or float(economics.get("minimum_contraction_success_probability", math.nan)) != 0.95
        or float(economics.get("probability_equivalent_regret_tolerance", math.nan)) != 0.03
        or economics.get("currency_claim_authorized") is not False
    ):
        raise ValueError("right-sizing economic decision contract changed")

    value["rounds"] = rounds
    value["expected_decision_path"] = expected_path
    return value


def _binary_vector(values: Sequence[int | bool], *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.uint8).reshape(-1)
    if array.size == 0 or not np.all(np.isin(array, (0, 1))):
        raise ValueError(f"{name} must be a nonempty binary vector")
    return array


def _clopper_pearson_interval(
    count: int, n: int, *, interval_alpha: float
) -> tuple[float, float]:
    if n <= 0 or count < 0 or count > n or not 0.0 < interval_alpha < 1.0:
        raise ValueError("Clopper-Pearson inputs are invalid")
    lower = (
        0.0
        if count == 0
        else float(beta.ppf(interval_alpha / 2.0, count, n - count + 1))
    )
    upper = (
        1.0
        if count == n
        else float(beta.ppf(1.0 - interval_alpha / 2.0, count + 1, n - count))
    )
    return lower, upper


def _one_sided_binomial_lcb(count: int, n: int, *, interval_alpha: float) -> float:
    if n <= 0 or count < 0 or count > n or not 0.0 < interval_alpha < 1.0:
        raise ValueError("one-sided binomial inputs are invalid")
    if count == 0:
        return 0.0
    return float(beta.ppf(interval_alpha, count, n - count + 1))


def _paired_interval(differences: np.ndarray, *, component_interval_alpha: float) -> dict[str, Any]:
    values = np.asarray(differences, dtype=int).reshape(-1)
    if values.size == 0 or not np.all(np.isin(values, (-1, 0, 1))):
        raise ValueError("paired differences must contain only -1, 0, or 1")
    plus_count = int(np.sum(values == 1))
    minus_count = int(np.sum(values == -1))
    plus_lcb, plus_ucb = _clopper_pearson_interval(
        plus_count,
        int(values.size),
        interval_alpha=component_interval_alpha,
    )
    minus_lcb, minus_ucb = _clopper_pearson_interval(
        minus_count,
        int(values.size),
        interval_alpha=component_interval_alpha,
    )
    return {
        "n_pairs": int(values.size),
        "plus_count": plus_count,
        "minus_count": minus_count,
        "tie_count": int(values.size - plus_count - minus_count),
        "plus_probability_lcb": plus_lcb,
        "plus_probability_ucb": plus_ucb,
        "minus_probability_lcb": minus_lcb,
        "minus_probability_ucb": minus_ucb,
        "delta_p_hat": float((plus_count - minus_count) / values.size),
        "delta_p_lcb": float(plus_lcb - minus_ucb),
        "delta_p_ucb": float(plus_ucb - minus_lcb),
    }


def _pairwise_intervals(
    success_by_action: Mapping[str, np.ndarray],
    *,
    family_alpha: float,
    simultaneous_scope_count: int,
) -> dict[str, Any]:
    action_ids = sorted(success_by_action)
    pairs = list(combinations(action_ids, 2))
    pair_count = len(pairs)
    component_alpha = float(
        family_alpha / (2.0 * simultaneous_scope_count * pair_count)
    )
    rows = []
    for left_action_id, right_action_id in pairs:
        interval = _paired_interval(
            success_by_action[right_action_id].astype(int)
            - success_by_action[left_action_id].astype(int),
            component_interval_alpha=component_alpha,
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
        "confidence_method": "bonferroni_clopper_pearson_all_unordered_paired_action_contrasts",
        "global_family_alpha": float(family_alpha),
        "frozen_cell_count": int(simultaneous_scope_count),
        "pair_count_per_cell": pair_count,
        "component_interval_alpha": component_alpha,
        "rows": rows,
    }


def _oriented_interval(
    pairwise: Mapping[str, Any],
    *,
    numerator_action_id: str,
    denominator_action_id: str,
) -> dict[str, Any]:
    numerator = str(numerator_action_id)
    denominator = str(denominator_action_id)
    if numerator == denominator:
        return {
            "n_pairs": int(dict(pairwise["rows"][0])["paired_interval"]["n_pairs"]),
            "plus_count": 0,
            "minus_count": 0,
            "tie_count": int(dict(pairwise["rows"][0])["paired_interval"]["n_pairs"]),
            "delta_p_hat": 0.0,
            "delta_p_lcb": 0.0,
            "delta_p_ucb": 0.0,
        }
    for raw_row in pairwise.get("rows", []):
        row = dict(raw_row)
        left = str(row["left_action_id"])
        right = str(row["right_action_id"])
        interval = deepcopy(dict(row["paired_interval"]))
        if numerator == right and denominator == left:
            return interval
        if numerator == left and denominator == right:
            return {
                **interval,
                "plus_count": int(interval["minus_count"]),
                "minus_count": int(interval["plus_count"]),
                "delta_p_hat": -float(interval["delta_p_hat"]),
                "delta_p_lcb": -float(interval["delta_p_ucb"]),
                "delta_p_ucb": -float(interval["delta_p_lcb"]),
            }
    raise ValueError(f"paired interval is absent for {numerator!r}-{denominator!r}")


def build_round_certificate(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    success_by_action: Mapping[str, Sequence[int | bool]],
) -> dict[str, Any]:
    """Apply the signed utility, safety, Pareto, regret, and stop gates."""

    validated = validate_rightsizing_protocol(protocol)
    round_value = _mapping(round_spec, name="round_spec")
    round_index = int(round_value.get("round_index", -1))
    if round_index not in range(len(validated["rounds"])):
        raise ValueError("round index is outside the frozen protocol")
    if round_value != validated["rounds"][round_index]:
        raise ValueError("round specification differs from the freeze")
    graph_catalog = compile_signed_graph_action_catalog(validated, round_value)
    actions = graph_catalog["actions"]
    action_ids = [row["action_id"] for row in actions]
    if set(success_by_action) != set(action_ids):
        raise ValueError("paired outcomes do not cover the complete round catalog")
    arrays = {
        action_id: _binary_vector(success_by_action[action_id], name=action_id)
        for action_id in action_ids
    }
    lengths = {int(array.size) for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("paired action outcome vectors must have equal length")
    n_pairs = lengths.pop()

    sampling = _mapping(validated["sampling"], name="sampling")
    economics = _mapping(validated["economics"], name="economics")
    scope_count = int(sampling["simultaneous_scope_count"])
    paired_alpha = float(sampling["paired_all_action_pairs_family_alpha"])
    service_alpha = float(sampling["absolute_service_family_alpha"])
    pairwise = _pairwise_intervals(
        arrays,
        family_alpha=paired_alpha,
        simultaneous_scope_count=scope_count,
    )
    business_value = float(economics["business_value_per_success_probability"])
    cost_scale = float(economics["cost_scale"])
    reliability_threshold = float(economics["minimum_contraction_success_probability"])
    regret_tolerance = float(economics["probability_equivalent_regret_tolerance"])
    service_action_count = len(action_ids)
    service_component_alpha = float(
        service_alpha / (scope_count * service_action_count)
    )
    costs = {row["action_id"]: float(row["net_cost_delta"]) for row in actions}
    action_by_id = {row["action_id"]: row for row in actions}

    rows: list[dict[str, Any]] = []
    for action_id in action_ids:
        action = action_by_id[action_id]
        interval = _oriented_interval(
            pairwise,
            numerator_action_id=action_id,
            denominator_action_id="no_action",
        )
        successes = int(np.sum(arrays[action_id]))
        reliability_lcb = _one_sided_binomial_lcb(
            successes,
            n_pairs,
            interval_alpha=service_component_alpha,
        )
        utility_hat = float(
            business_value * float(interval["delta_p_hat"])
            - cost_scale * costs[action_id]
        )
        utility_lcb = float(
            business_value * float(interval["delta_p_lcb"])
            - cost_scale * costs[action_id]
        )
        utility_ucb = float(
            business_value * float(interval["delta_p_ucb"])
            - cost_scale * costs[action_id]
        )
        rows.append(
            {
                "action_id": action_id,
                "action_type": action["action_type"],
                "resource_family": action["resource_family"],
                "apply": deepcopy(action["apply"]),
                "target_resources": deepcopy(action["target_resources"]),
                "net_cost_delta": costs[action_id],
                "graph_kbe_proposal": deepcopy(action["graph_kbe"]),
                "success_hat": float(successes / n_pairs),
                "candidate_reliability_lcb": reliability_lcb,
                "paired_interval_vs_no_action": interval,
                "utility_hat": utility_hat,
                "utility_lcb": utility_lcb,
                "utility_ucb": utility_ucb,
            }
        )

    rows_by_id = {row["action_id"]: row for row in rows}
    for action_id, row in rows_by_id.items():
        regret_rows = []
        for competitor_id in action_ids:
            interval = _oriented_interval(
                pairwise,
                numerator_action_id=competitor_id,
                denominator_action_id=action_id,
            )
            offset = float(
                -cost_scale * (costs[competitor_id] - costs[action_id])
                / business_value
            )
            regret_rows.append(
                {
                    "competitor_action_id": competitor_id,
                    "deterministic_cost_offset": offset,
                    "probability_equivalent_utility_difference_hat": float(
                        interval["delta_p_hat"] + offset
                    ),
                    "probability_equivalent_utility_difference_ucb": float(
                        interval["delta_p_ucb"] + offset
                    ),
                }
            )
        row["regret_hat"] = float(
            max(0.0, max(item["probability_equivalent_utility_difference_hat"] for item in regret_rows))
        )
        row["regret_ucb"] = float(
            max(0.0, max(item["probability_equivalent_utility_difference_ucb"] for item in regret_rows))
        )
        row["regret_rows"] = regret_rows

    for action_id, row in rows_by_id.items():
        dominators = []
        for competitor_id in action_ids:
            if competitor_id == action_id or costs[competitor_id] > costs[action_id]:
                continue
            interval = _oriented_interval(
                pairwise,
                numerator_action_id=competitor_id,
                denominator_action_id=action_id,
            )
            if float(interval["delta_p_lcb"]) > 0.0:
                dominators.append(competitor_id)
        row["robust_dominator_action_ids"] = sorted(dominators)
        row["robustly_nondominated"] = not dominators
        reasons: list[str] = []
        if action_id != "no_action":
            if row["action_type"] == "expansion" and float(
                row["paired_interval_vs_no_action"]["delta_p_lcb"]
            ) <= 0.0:
                reasons.append("service_effect_lcb_nonpositive")
            if (
                row["action_type"] == "contraction"
                and float(row["candidate_reliability_lcb"]) < reliability_threshold
            ):
                reasons.append("candidate_reliability_lcb_below_threshold")
            if float(row["utility_lcb"]) <= 0.0:
                reasons.append("utility_lcb_nonpositive")
            if not row["robustly_nondominated"]:
                reasons.append("robustly_dominated")
            if float(row["regret_ucb"]) > regret_tolerance:
                reasons.append("regret_ucb_above_tolerance")
        row["rejection_reasons"] = reasons
        row["eligible_for_implementation"] = bool(
            action_id != "no_action" and not reasons
        )

    eligible = [row for row in rows if row["eligible_for_implementation"]]
    no_action = rows_by_id["no_action"]
    no_action_reasons = []
    if float(no_action["candidate_reliability_lcb"]) < reliability_threshold:
        no_action_reasons.append("baseline_reliability_lcb_below_threshold")
    if not no_action["robustly_nondominated"]:
        no_action_reasons.append("robustly_dominated")
    if float(no_action["regret_ucb"]) > regret_tolerance:
        no_action_reasons.append("regret_ucb_above_tolerance")
    no_action["rejection_reasons"] = no_action_reasons

    if eligible:
        selected = min(
            eligible,
            key=lambda row: (
                -float(row["utility_lcb"]),
                float(row["regret_ucb"]),
                float(row["net_cost_delta"]),
                str(row["action_id"]),
            ),
        )
        decision = "certified_action"
        selected_action_id: str | None = str(selected["action_id"])
    elif not no_action_reasons:
        decision = "certified_no_change"
        selected_action_id = "no_action"
    else:
        decision = "unresolved_evidence"
        selected_action_id = None

    expected = str(round_value["expected_decision"])
    return {
        "schema_version": "bidirectional-rightsizing-round-certificate-round2",
        "round_index": round_index,
        "round_id": str(round_value["round_id"]),
        "baseline_resources": deepcopy(round_value["baseline_resources"]),
        "n_pairs": n_pairs,
        "all_declared_actions_evaluated": True,
        "declared_action_ids": action_ids,
        "graph_kbe_screening": deepcopy(graph_catalog["screen"]),
        "decision": decision,
        "selected_action_id": selected_action_id,
        "expected_action_id": expected,
        "expected_path_match": selected_action_id == expected,
        "stopping_rule_triggered": decision == "certified_no_change",
        "decision_rule": {
            "business_value_per_success_probability": business_value,
            "cost_scale": cost_scale,
            "minimum_contraction_success_probability": reliability_threshold,
            "probability_equivalent_regret_tolerance": regret_tolerance,
            "signed_cost_convention": "positive_net_cost_negative_net_saving",
        },
        "confidence_scope": {
            "global_alpha": float(sampling["global_alpha"]),
            "paired_all_action_pairs_family_alpha": paired_alpha,
            "absolute_service_family_alpha": service_alpha,
            "simultaneous_scope_count": scope_count,
            "joint_coverage_lower_bound": float(1.0 - paired_alpha - service_alpha),
            "service_component_interval_alpha": service_component_alpha,
            "paired_interval_family": pairwise,
        },
        "actions": rows,
    }


def build_case_gate(
    protocol: Mapping[str, Any], replicate_results: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Require replicated contraction, boundary rejection, and final stop."""

    validated = validate_rightsizing_protocol(protocol)
    expected_path = list(validated["expected_decision_path"])
    expected_replicates = int(validated["sampling"]["validation_replicates"])
    expected_pairs = int(validated["sampling"]["pairs_per_action_round"])
    rows = [_mapping(row, name="replicate_result") for row in replicate_results]
    failures: list[str] = []
    if len(rows) != expected_replicates:
        failures.append("validation_replicate_count_mismatch")
    replicate_ids = [str(row.get("replicate_id", "")) for row in rows]
    if any(not value for value in replicate_ids) or len(set(replicate_ids)) != len(replicate_ids):
        failures.append("validation_replicate_identity_invalid")

    path_rows = []
    for replicate in rows:
        rounds = [_mapping(row, name="round_result") for row in replicate.get("rounds", [])]
        selected_path = [row.get("selected_action_id") for row in rounds]
        decisions = [str(row.get("decision", "")) for row in rounds]
        replicate_failures = []
        if len(rounds) != len(expected_path):
            replicate_failures.append("round_count_mismatch")
        if selected_path != expected_path:
            replicate_failures.append("decision_path_mismatch")
        if decisions != ["certified_action", "certified_action", "certified_no_change"]:
            replicate_failures.append("decision_status_path_mismatch")
        for round_index, round_result in enumerate(rounds):
            if round_result.get("all_declared_actions_evaluated") is not True:
                replicate_failures.append(f"round_{round_index}_catalog_incomplete")
            screening = round_result.get("graph_kbe_screening")
            if not isinstance(screening, Mapping):
                replicate_failures.append(f"round_{round_index}_graph_screen_missing")
            else:
                if screening.get("outcome_blind") is not True:
                    replicate_failures.append(f"round_{round_index}_graph_screen_not_outcome_blind")
                if screening.get("all_declared_transforms_valid") is not True:
                    replicate_failures.append(f"round_{round_index}_graph_transform_invalid")
                if list(screening.get("candidate_action_ids", [])) != list(
                    round_result.get("declared_action_ids", [])
                ):
                    replicate_failures.append(f"round_{round_index}_graph_catalog_mismatch")
            if int(round_result.get("n_pairs", -1)) != expected_pairs:
                replicate_failures.append(f"round_{round_index}_pair_count_mismatch")
            if round_result.get("expected_path_match") is not True:
                replicate_failures.append(f"round_{round_index}_expected_path_failed")
        if len(rounds) == len(expected_path):
            final_actions = {
                str(row.get("action_id", "")): dict(row)
                for row in rounds[-1].get("actions", [])
            }
            for action_id in ("g_machine_minus_1", "agv_minus_1"):
                reasons = list(final_actions.get(action_id, {}).get("rejection_reasons", []))
                if "candidate_reliability_lcb_below_threshold" not in reasons:
                    replicate_failures.append(f"{action_id}_unsafe_boundary_not_shown")
            for action_id in ("g_machine_plus_1", "agv_plus_1"):
                reasons = list(final_actions.get(action_id, {}).get("rejection_reasons", []))
                if "utility_lcb_nonpositive" not in reasons:
                    replicate_failures.append(f"{action_id}_economic_rejection_not_shown")
            if rounds[-1].get("stopping_rule_triggered") is not True:
                replicate_failures.append("final_no_change_stop_not_triggered")
        if replicate_failures:
            failures.extend(
                f"{replicate.get('replicate_id', 'unknown')}:{reason}"
                for reason in replicate_failures
            )
        path_rows.append(
            {
                "replicate_id": str(replicate.get("replicate_id", "")),
                "selected_action_path": selected_path,
                "decision_status_path": decisions,
                "failures": replicate_failures,
            }
        )

    passed = not failures
    return {
        "schema_version": GATE_SCHEMA_VERSION,
        "status": (
            "bidirectional_case_supported"
            if passed
            else "bidirectional_case_unresolved"
        ),
        "manuscript_claim_gate_passed": passed,
        "supported_claim": (
            "Within the frozen signed resource-graph grammar, outcome-blind candidate generation and direct paired DES support two safe contractions followed by certified no change."
            if passed
            else None
        ),
        "unsupported_claims": [
            "negative expansion scores prove excess capacity",
            "Graph-KBE supports arbitrary negative state transforms",
            "buffer contraction is validated",
            "the synthetic result is a real-plant decommissioning certificate",
        ],
        "expected_decision_path": expected_path,
        "replicate_paths": path_rows,
        "failure_reasons": failures,
    }


def _build_simulation_config(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    action: Mapping[str, Any],
) -> dict[str, Any]:
    case = _mapping(protocol["case"], name="case")
    target = _mapping(action["target_resources"], name="target_resources")
    config = build_small_case(
        str(case["base_case_id"]),
        profile=str(case["profile"]),
        replicate=int(case["replicate"]),
        due_shift_min=float(case["due_shift_min"]),
    )
    config["case_id"] = "bidirectional_rightsizing"
    config["case_description"] = "Frozen market-downturn machine/AGV right-sizing companion"
    config["demand"]["counts"] = deepcopy(case["demand_counts"])
    config["resources"]["machines_per_stage"] = {
        **deepcopy(case["fixed_machines_per_stage"]),
        "G": int(target["g_machines"]),
    }
    config["resources"]["agv_count"] = int(target["agv_count"])
    config["resources"]["buffer_in_capacity"] = deepcopy(case["buffer_in_capacity"])
    config["resources"]["buffer_out_capacity"] = deepcopy(case["buffer_out_capacity"])
    config["analysis"]["n_rep"] = int(protocol["sampling"]["pairs_per_action_round"])
    config["execution"].update(deepcopy(protocol["runtime"]))
    config["execution"].pop("native_threads_per_worker", None)
    config["bidirectional_rightsizing_identity"] = {
        "round_id": str(round_spec["round_id"]),
        "action_id": str(action["action_id"]),
        "baseline_resources": deepcopy(round_spec["baseline_resources"]),
        "target_resources": target,
    }
    return config


def _git_state(repo_root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    return {
        "branch": run("branch", "--show-current"),
        "head": run("rev-parse", "HEAD"),
        "status_porcelain": run("status", "--porcelain=v1"),
        "origin_main_divergence": run(
            "rev-list", "--left-right", "--count", "origin/main...HEAD"
        ),
    }


def build_protocol_freeze(
    protocol_path: str | Path, *, repo_root: str | Path = PROJECT_ROOT
) -> dict[str, Any]:
    """Bind protocol, source bytes, catalogs, configs, and validation seeds."""

    root = Path(repo_root).resolve()
    path = Path(protocol_path).resolve()
    protocol = validate_rightsizing_protocol(
        json.loads(path.read_text(encoding="utf-8"))
    )
    source_files = []
    for relative in (*SOURCE_FILES, *DEVELOPMENT_EVIDENCE_FILES):
        source = root / relative
        if not source.is_file():
            raise FileNotFoundError(f"freeze source is absent: {relative}")
        source_files.append(
            {
                "path": relative,
                "bytes": int(source.stat().st_size),
                "sha256": _sha256_path(source),
            }
        )
    n_pairs = int(protocol["sampling"]["pairs_per_action_round"])
    validation_replicates = int(protocol["sampling"]["validation_replicates"])
    seed_rows = []
    all_seeds: list[int] = []
    round_rows = []
    for replicate_index in range(validation_replicates):
        for round_spec in protocol["rounds"]:
            round_index = int(round_spec["round_index"])
            seeds = [
                validation_seed(replicate_index, round_index, pair_index)
                for pair_index in range(1, n_pairs + 1)
            ]
            all_seeds.extend(seeds)
            seed_rows.append(
                {
                    "replicate_index": replicate_index,
                    "round_index": round_index,
                    "seed_count": len(seeds),
                    "seed_vector_sha256": _canonical_sha256(seeds),
                    "first_seed": seeds[0],
                    "last_seed": seeds[-1],
                }
            )
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("validation seed namespace contains collisions")
    for round_spec in protocol["rounds"]:
        graph_catalog = compile_signed_graph_action_catalog(protocol, round_spec)
        actions = graph_catalog["actions"]
        round_rows.append(
            {
                "round_index": int(round_spec["round_index"]),
                "round_id": str(round_spec["round_id"]),
                "baseline_resources": deepcopy(round_spec["baseline_resources"]),
                "action_catalog": actions,
                "action_catalog_sha256": _canonical_sha256(actions),
                "graph_kbe_screening": graph_catalog["screen"],
                "graph_kbe_screening_sha256": _canonical_sha256(
                    graph_catalog["screen"]
                ),
                "simulation_config_sha256_by_action": {
                    action["action_id"]: _canonical_sha256(
                        _build_simulation_config(protocol, round_spec, action)
                    )
                    for action in actions
                },
            }
        )
    freeze = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "frozen_before_validation_outcomes",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_path": path.relative_to(root).as_posix(),
        "protocol_file_sha256": _sha256_path(path),
        "protocol_canonical_sha256": _canonical_sha256(protocol),
        "source_git_state": _git_state(root),
        "source_files": source_files,
        "rounds": round_rows,
        "validation_seed_rows": seed_rows,
        "validation_seed_count": len(all_seeds),
        "validation_seed_vector_sha256": _canonical_sha256(all_seeds),
        "development_validation_pooling_allowed": False,
    }
    freeze["freeze_identity_sha256"] = _canonical_sha256(freeze)
    return freeze


def write_protocol_freeze(
    protocol_path: str | Path,
    output_path: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    freeze = build_protocol_freeze(protocol_path, repo_root=repo_root)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"protocol freeze already exists: {output}")
    _write_json(output, freeze)
    return freeze


def _verify_protocol_freeze(
    protocol_path: Path,
    freeze_path: Path,
    *,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = validate_rightsizing_protocol(
        json.loads(protocol_path.read_text(encoding="utf-8"))
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("schema_version") != FREEZE_SCHEMA_VERSION:
        raise ValueError("right-sizing freeze schema differs")
    identity = str(freeze.get("freeze_identity_sha256", ""))
    without_identity = {key: value for key, value in freeze.items() if key != "freeze_identity_sha256"}
    if _canonical_sha256(without_identity) != identity:
        raise ValueError("right-sizing freeze identity differs")
    if (
        freeze.get("protocol_file_sha256") != _sha256_path(protocol_path)
        or freeze.get("protocol_canonical_sha256") != _canonical_sha256(protocol)
    ):
        raise ValueError("right-sizing protocol differs from the freeze")
    for row in freeze.get("source_files", []):
        source = repo_root / str(row["path"])
        if not source.is_file() or _sha256_path(source) != str(row["sha256"]):
            raise ValueError(f"right-sizing source differs from freeze: {row['path']}")
    if freeze.get("source_git_state") != _git_state(repo_root):
        raise ValueError("right-sizing git state differs from freeze")
    return protocol, freeze


def _save_raw_round(
    path: Path,
    arrays_by_action: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for action_id, arrays in arrays_by_action.items():
        for name in (
            "success",
            "lateness",
            "shortfall",
            "util_stage",
            "util_agv",
            "seeds",
        ):
            payload[f"{action_id}__{name}"] = np.asarray(arrays[name])
    np.savez_compressed(path, **payload)
    with np.load(path, allow_pickle=False) as loaded:
        if set(loaded.files) != set(payload):
            raise RuntimeError("saved raw paired-vector fields differ")
        for key, expected in payload.items():
            if not np.array_equal(loaded[key], expected):
                raise RuntimeError(f"saved raw paired vector differs: {key}")
    return {
        "path": path.as_posix(),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_path(path),
        "array_count": len(payload),
        "allow_pickle": False,
    }


def _action_metric_rows(
    actions: Sequence[Mapping[str, Any]],
    arrays_by_action: Mapping[str, Mapping[str, np.ndarray]],
) -> list[dict[str, Any]]:
    baseline = np.asarray(arrays_by_action["no_action"]["success"], dtype=int)
    rows = []
    for action in actions:
        action_id = str(action["action_id"])
        arrays = arrays_by_action[action_id]
        success = np.asarray(arrays["success"], dtype=int)
        differences = success - baseline
        tail = evaluate_tail_metric(
            arrays["lateness"],
            arrays["shortfall"],
            beta=0.95,
            mode="positive_part_lateness",
            tau0=0.0,
        )
        rows.append(
            {
                "action_id": action_id,
                "action_type": str(action["action_type"]),
                "target_resources": deepcopy(action["target_resources"]),
                "net_cost_delta": float(action["net_cost_delta"]),
                "success_hat": float(np.mean(success)),
                "paired_delta_p_hat": float(np.mean(differences)),
                "positive_discordance_count": int(np.sum(differences == 1)),
                "negative_discordance_count": int(np.sum(differences == -1)),
                "tie_count": int(np.sum(differences == 0)),
                "lateness_p95_min": float(np.quantile(arrays["lateness"], 0.95)),
                "positive_lateness_cvar95_min": float(tail["tail_metric_cvar"]),
                "shortfall_mean": float(np.mean(arrays["shortfall"])),
                "terminal_G_utilization_mean": float(
                    np.mean(np.asarray(arrays["util_stage"], dtype=float), axis=0)[3]
                ),
                "agv_utilization_mean": float(np.mean(arrays["util_agv"])),
            }
        )
    return rows


def _manifest_rows(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == "sha256_manifest.json":
            continue
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": int(path.stat().st_size),
                "sha256": _sha256_path(path),
            }
        )
    return rows


def _render_summary(results: Mapping[str, Any], gate: Mapping[str, Any]) -> str:
    lines = [
        "# Bidirectional Right-Sizing Companion",
        "",
        f"- Gate: `{gate['status']}`",
        f"- Claim gate passed: `{str(gate['manuscript_claim_gate_passed']).lower()}`",
        "- Scope: outcome-blind signed resource-graph generation for terminal G-machine and shared-AGV atomic +/-1 modules.",
        "- Graph-KBE role: proposal-only state-pressure contrast; paired DES remains the action-effect estimator.",
        "- Decision evidence: paired CRN, exact simultaneous discordance intervals, exact service lower bounds, signed normalized net cost, utility, Pareto, and regret.",
        "",
        "| Replicate | Round | Baseline (G, AGV) | Selected | Decision |",
        "|---|---|---:|---|---|",
    ]
    for replicate in results["replicates"]:
        for round_result in replicate["rounds"]:
            baseline = round_result["baseline_resources"]
            lines.append(
                "| {replicate} | {round_id} | ({g}, {agv}) | {selected} | {decision} |".format(
                    replicate=replicate["replicate_id"],
                    round_id=round_result["round_id"],
                    g=baseline["g_machines"],
                    agv=baseline["agv_count"],
                    selected=round_result["selected_action_id"],
                    decision=round_result["decision"],
                )
            )
    lines.extend(
        [
            "",
            "The result does not validate buffer removal, arbitrary Graph-KBE deletion transforms, or field decommissioning.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_validation(
    protocol_path: str | Path,
    freeze_path: str | Path,
    output_root: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
    evidence_output: str | Path | None = None,
) -> dict[str, Any]:
    """Run both fixed validation replicates and emit authenticated evidence."""

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path).resolve()
    freeze_file = Path(freeze_path).resolve()
    output = Path(output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"validation output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol, freeze = _verify_protocol_freeze(
        protocol_file,
        freeze_file,
        repo_root=root,
    )
    _write_json(output / "protocol_freeze.json", freeze)

    sampling = protocol["sampling"]
    n_pairs = int(sampling["pairs_per_action_round"])
    validation_replicates = int(sampling["validation_replicates"])
    replicate_results = []
    for replicate_index in range(validation_replicates):
        round_results = []
        for round_spec in protocol["rounds"]:
            round_index = int(round_spec["round_index"])
            base_seed = validation_seed(replicate_index, round_index, 1)
            expected_seeds = np.arange(base_seed, base_seed + n_pairs, dtype=np.int64)
            graph_catalog = compile_signed_graph_action_catalog(protocol, round_spec)
            actions = graph_catalog["actions"]
            arrays_by_action: dict[str, dict[str, np.ndarray]] = {}
            for action in actions:
                config = _build_simulation_config(protocol, round_spec, action)
                result = run_simulation_batch(
                    params=build_case_from_config(config),
                    tau_min=0.0,
                    n_rep=n_pairs,
                    base_seed=base_seed,
                    feature_spec=None,
                    execution_cfg=config["execution"],
                    section_name=(
                        f"BR_rep{replicate_index}_round{round_index}_{action['action_id']}"
                    ),
                )
                arrays = {
                    "success": np.asarray(result["succ"], dtype=np.uint8),
                    "lateness": np.asarray(result["lateness"], dtype=np.float32),
                    "shortfall": np.asarray(result["shortfall"], dtype=np.float32),
                    "util_stage": np.asarray(result["util_stage"], dtype=np.float32),
                    "util_agv": np.asarray(result["util_agv"], dtype=np.float32),
                    "seeds": np.asarray(result["seeds"], dtype=np.int64),
                }
                if not np.array_equal(arrays["seeds"], expected_seeds):
                    raise RuntimeError("paired validation seed vector changed")
                arrays_by_action[str(action["action_id"])] = arrays
            success_by_action = {
                action_id: arrays["success"]
                for action_id, arrays in arrays_by_action.items()
            }
            certificate = build_round_certificate(
                protocol,
                round_spec,
                success_by_action,
            )
            raw = _save_raw_round(
                output
                / "raw"
                / f"validation_{replicate_index}"
                / f"round_{round_index}_paired_vectors.npz",
                arrays_by_action,
            )
            round_results.append(
                {
                    **certificate,
                    "base_seed": base_seed,
                    "seed_vector_sha256": _canonical_sha256(expected_seeds.tolist()),
                    "action_metrics": _action_metric_rows(actions, arrays_by_action),
                    "raw_vectors": {
                        **raw,
                        "path": Path(raw["path"]).relative_to(output).as_posix(),
                    },
                }
            )
        replicate_results.append(
            {
                "replicate_id": f"validation_{replicate_index}",
                "replicate_index": replicate_index,
                "rounds": round_results,
            }
        )

    protocol_after_run, freeze_after_run = _verify_protocol_freeze(
        protocol_file,
        freeze_file,
        repo_root=root,
    )
    if (
        protocol_after_run != protocol
        or freeze_after_run["freeze_identity_sha256"]
        != freeze["freeze_identity_sha256"]
    ):
        raise RuntimeError("right-sizing freeze changed during validation")

    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "validation_complete",
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "source_git_state_at_freeze": freeze["source_git_state"],
        "source_git_state_after_run": deepcopy(freeze_after_run["source_git_state"]),
        "source_git_state_after_run_verified_equal_to_freeze": True,
        "replicates": replicate_results,
        "additional_training_fit_count": 0,
        "graph_kbe_negative_transform_execution_count": (
            validation_replicates
            * len(protocol["rounds"])
            * sum(1 for action_id in ACTION_ORDER if "minus" in action_id)
        ),
        "graph_kbe_signed_transform_execution_count": (
            validation_replicates * len(protocol["rounds"]) * len(ACTION_ORDER)
        ),
        "development_vectors_pooled_count": 0,
    }
    gate = build_case_gate(protocol, replicate_results)
    _write_json(output / "validation_results.json", results)
    _write_json(output / "case_gate.json", gate)
    (output / "case_summary.md").write_text(
        _render_summary(results, gate), encoding="utf-8"
    )
    manifest = {
        "schema_version": "bidirectional-rightsizing-manifest-round2",
        "verified": True,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "files": _manifest_rows(output),
    }
    _write_json(output / "sha256_manifest.json", manifest)

    if evidence_output is not None:
        evidence = Path(evidence_output).resolve()
        if evidence.exists() and any(evidence.iterdir()):
            raise FileExistsError(f"evidence output directory is not empty: {evidence}")
        evidence.mkdir(parents=True, exist_ok=True)
        for name in (
            "protocol_freeze.json",
            "validation_results.json",
            "case_gate.json",
            "case_summary.md",
        ):
            (evidence / name).write_bytes((output / name).read_bytes())
        evidence_manifest = {
            "schema_version": "bidirectional-rightsizing-evidence-manifest-round2",
            "verified": True,
            "runtime_output": str(output),
            "runtime_manifest_sha256": _sha256_path(output / "sha256_manifest.json"),
            "files": _manifest_rows(evidence),
        }
        _write_json(evidence / "sha256_manifest.json", evidence_manifest)
    return {"results": results, "gate": gate, "manifest": manifest}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Freeze or run the bidirectional right-sizing companion case"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--repo-root", default=str(PROJECT_ROOT))
    run = subparsers.add_parser("run")
    run.add_argument("--protocol", required=True)
    run.add_argument("--freeze", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--evidence-output")
    run.add_argument("--repo-root", default=str(PROJECT_ROOT))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "freeze":
        freeze = write_protocol_freeze(
            args.protocol,
            args.output,
            repo_root=args.repo_root,
        )
        print(
            json.dumps(
                {
                    "status": freeze["status"],
                    "freeze_identity_sha256": freeze["freeze_identity_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0
    completed = run_validation(
        args.protocol,
        args.freeze,
        args.output,
        repo_root=args.repo_root,
        evidence_output=args.evidence_output,
    )
    print(json.dumps(completed["gate"], ensure_ascii=True, sort_keys=True))
    return 0 if completed["gate"]["manuscript_claim_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
