"""Prospective replication seed-replication protocol after the original negative gate.

budgeted2 and original outcomes are development evidence in this module.  The module
builds proposal-only mechanism-stratified rankings, evaluates a practically
tie-aware shortlist metric, and freezes a disjoint-seed one-look replication.
It does not run simulation or load raw truth while constructing rankings.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

REPLICATION_FREEZE_SCHEMA_VERSION = "budgeted-action-ranking-replication-freeze-v1"
MECHANISM_STRATIFIED_METHOD_ID = "G2_KBE_1_mechanism_stratified_epsilon_cost"
PRACTICAL_TOP5_METRIC_ID = "practical_top5_coverage_at_10"
REPLICATION_PRIMARY_METRIC_IDS = (
    PRACTICAL_TOP5_METRIC_ID,
    "ndcg_at_10",
    "selected_action_uplift_regret",
)
REPLICATION_SECONDARY_METRIC_IDS = (
    "oracle_top5_recall_at_10",
    "kendall_tau_b",
    "spearman_rho",
)
_HEX = set("0123456789abcdef")
_PROPOSAL_FORBIDDEN_KEY_FRAGMENTS = (
    "paired_crn",
    "paired_delta",
    "truth",
    "delta_p",
    "success_hat",
    "observed_outcome",
    "utility",
    "regret",
)


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in _HEX for character in digest):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _budget_key(value: float) -> str:
    return format(float(value), ".12g")


def _reject_proposal_outcomes(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _PROPOSAL_FORBIDDEN_KEY_FRAGMENTS):
                raise ValueError(
                    f"proposal payload contains outcome-dependent field {path}.{raw_key}"
                )
            _reject_proposal_outcomes(nested, path=f"{path}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_proposal_outcomes(nested, path=f"{path}[{index}]")


def capacity_backbone(action: Mapping[str, Any]) -> str:
    """Return the frozen coarse capacity mechanism for one engineering action."""

    apply = _mapping(action.get("apply", {}), name="action apply")
    machine = "machines_per_stage" in apply
    agv = "agv_count" in apply
    if machine and agv:
        return "G_machine_and_AGV"
    if machine:
        return "G_machine"
    if agv:
        return "AGV"
    return "buffer_or_no_capacity"


def build_mechanism_stratified_budget_rankings(
    *,
    actions: Sequence[Mapping[str, Any]],
    proposal_rows: Sequence[Mapping[str, Any]],
    budget_levels: Sequence[float],
    epsilon_fraction: float,
) -> dict[str, list[str]]:
    """Interleave capacity backbones inside each raw-G2 practical score band.

    Raw G2 defines the bands and its best admissible action remains first.
    Within a band, the already represented top-action backbone yields to other
    backbones before receiving another slot.  Cost and action ID break ties
    only inside a backbone, preventing cheap magnitude variants from evicting
    a distinct near-score capacity mechanism from the shortlist.
    """

    _reject_proposal_outcomes(proposal_rows, path="proposal_rows")
    epsilon = float(epsilon_fraction)
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise ValueError(
            "epsilon fraction must be finite and strictly between zero and one"
        )
    action_by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="replication action")))
        action_id = str(action.get("action_id", ""))
        cost = float(action.get("cost", math.nan))
        if (
            not action_id
            or action_id in action_by_id
            or not math.isfinite(cost)
            or cost < 0.0
        ):
            raise ValueError("replication actions require unique IDs and finite costs")
        _mapping(action.get("apply", {}), name="replication action apply")
        action["cost"] = cost
        action_by_id[action_id] = action
    if not action_by_id or "no_action" not in action_by_id:
        raise ValueError("replication ranking requires no_action")
    score_by_id: dict[str, float] = {}
    for raw in proposal_rows:
        row = _mapping(raw, name="replication proposal row")
        action_id = str(row.get("action_id", ""))
        scores = _mapping(
            row.get("proposal_scores"), name="replication proposal scores"
        )
        score = float(scores.get("G2_KBE_1", math.nan))
        if not action_id or action_id in score_by_id or not math.isfinite(score):
            raise ValueError(
                "replication proposal rows require unique finite G2 scores"
            )
        score_by_id[action_id] = score
    if set(score_by_id) != set(action_by_id):
        raise ValueError("replication action and proposal support differ")
    budgets = [float(value) for value in budget_levels]
    if (
        not budgets
        or budgets != sorted(set(budgets))
        or any(not math.isfinite(value) or value < 0.0 for value in budgets)
    ):
        raise ValueError("replication budgets must be finite, unique, and increasing")

    def score_order(action_ids: set[str]) -> list[str]:
        return sorted(
            action_ids,
            key=lambda action_id: (
                -score_by_id[action_id],
                action_by_id[action_id]["cost"],
                action_id,
            ),
        )

    output: dict[str, list[str]] = {}
    previous: set[str] = set()
    all_ids = set(action_by_id)
    for budget in budgets:
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        if "no_action" not in admissible or not previous.issubset(admissible):
            raise ValueError("replication budget supports must be nested")
        previous = admissible
        raw = score_order(admissible)
        top = raw[0]
        top_backbone = capacity_backbone(action_by_id[top])
        score_range = max(score_by_id[value] for value in admissible) - min(
            score_by_id[value] for value in admissible
        )
        width = max(1e-15, epsilon * score_range)
        remaining = set(admissible)
        remaining.remove(top)
        emitted = [top]
        first_band = True
        while remaining:
            current_max = max(score_by_id[value] for value in remaining)
            band = {
                action_id
                for action_id in remaining
                if score_by_id[action_id] >= current_max - width - 1e-15
            }
            grouped: dict[str, list[str]] = defaultdict(list)
            for action_id in band:
                grouped[capacity_backbone(action_by_id[action_id])].append(action_id)
            backbone_order = sorted(
                grouped,
                key=lambda backbone: (
                    -max(score_by_id[value] for value in grouped[backbone]),
                    backbone,
                ),
            )
            if first_band and top_backbone in backbone_order:
                backbone_order = [
                    *[value for value in backbone_order if value != top_backbone],
                    top_backbone,
                ]
            for backbone, backbone_actions in grouped.items():
                backbone_actions.sort(
                    key=lambda action_id: (
                        action_by_id[action_id]["cost"],
                        -score_by_id[action_id],
                        action_id,
                    )
                )
            while any(grouped.values()):
                for backbone in backbone_order:
                    if grouped[backbone]:
                        selected = grouped[backbone].pop(0)
                        emitted.append(selected)
                        remaining.remove(selected)
            first_band = False
        complete = [*emitted, *score_order(all_ids - admissible)]
        if len(complete) != len(all_ids) or set(complete) != all_ids:
            raise RuntimeError("mechanism-stratified ranking lost action support")
        output[_budget_key(budget)] = complete
    return output


def _rank_correlation(
    proposal_order: Sequence[str],
    truth_delta: Mapping[str, float],
) -> tuple[float | None, float | None]:
    try:
        from scipy.stats import kendalltau, spearmanr
    except ModuleNotFoundError:
        return None, None
    rank = {action_id: index for index, action_id in enumerate(proposal_order)}
    action_ids = sorted(truth_delta)
    proposal_values = np.asarray([-rank[action_id] for action_id in action_ids])
    truth_values = np.asarray([truth_delta[action_id] for action_id in action_ids])
    kendall = float(kendalltau(proposal_values, truth_values).statistic)
    spearman = float(spearmanr(proposal_values, truth_values).statistic)
    return (
        None if not math.isfinite(kendall) else kendall,
        None if not math.isfinite(spearman) else spearman,
    )


def _ndcg_at_k(
    proposal_order: Sequence[str],
    truth_order: Sequence[str],
    truth_delta: Mapping[str, float],
    *,
    k: int,
) -> float:
    minimum = min(float(value) for value in truth_delta.values())

    def dcg(order: Sequence[str]) -> float:
        return float(
            sum(
                (2.0 ** max(float(truth_delta[action_id]) - minimum, 0.0) - 1.0)
                / math.log2(index + 2.0)
                for index, action_id in enumerate(order[:k])
            )
        )

    ideal = dcg(truth_order)
    if ideal <= 1e-15:
        return 1.0
    return min(1.0, max(0.0, dcg(proposal_order) / ideal))


def evaluate_replication_context_rankings(
    *,
    actions: Sequence[Mapping[str, Any]],
    truth_rows: Sequence[Mapping[str, Any]],
    rankings: Mapping[str, Sequence[str]],
    budget_levels: Sequence[float],
    oracle_top_k: int,
    proposal_top_k: int,
    practical_tolerance: float,
) -> list[dict[str, Any]]:
    """Evaluate strict and practical-equivalence-aware nested-budget metrics."""

    tolerance = float(practical_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("practical tolerance must be finite and nonnegative")
    action_by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="metric action")))
        action_id = str(action.get("action_id", ""))
        cost = float(action.get("cost", math.nan))
        if not action_id or action_id in action_by_id or not math.isfinite(cost):
            raise ValueError("metric actions require unique IDs and finite costs")
        action["cost"] = cost
        action_by_id[action_id] = action
    truth_delta: dict[str, float] = {}
    for raw in truth_rows:
        row = _mapping(raw, name="replication truth row")
        action_id = str(row.get("action_id", ""))
        delta = float(row.get("delta_p_hat", math.nan))
        if not action_id or action_id in truth_delta or not math.isfinite(delta):
            raise ValueError("replication truth rows require unique finite effects")
        truth_delta[action_id] = delta
    if set(truth_delta) != set(action_by_id):
        raise ValueError("replication truth and action support differ")
    expected = set(action_by_id)
    normalized: dict[str, list[str]] = {}
    for method_id, raw_order in rankings.items():
        order = [str(value) for value in raw_order]
        if len(order) != len(expected) or set(order) != expected:
            raise ValueError("replication ranking must cover every action once")
        normalized[str(method_id)] = order
    top_truth_count = int(oracle_top_k)
    top_proposal_count = int(proposal_top_k)
    if min(top_truth_count, top_proposal_count) <= 0:
        raise ValueError("replication top-k values must be positive")
    results = []
    previous: set[str] = set()
    for budget_raw in budget_levels:
        budget = float(budget_raw)
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        if not previous.issubset(admissible):
            raise ValueError("replication budget supports must be nested")
        previous = admissible
        truth_order = sorted(
            admissible,
            key=lambda action_id: (
                -truth_delta[action_id],
                action_by_id[action_id]["cost"],
                action_id,
            ),
        )
        oracle_count = min(top_truth_count, len(truth_order))
        strict_oracle = set(truth_order[:oracle_count])
        cutoff = float(truth_delta[truth_order[oracle_count - 1]])
        practical_relevance = {
            action_id
            for action_id in admissible
            if float(truth_delta[action_id]) >= cutoff - tolerance - 1e-15
        }
        budget_truth = {value: truth_delta[value] for value in admissible}
        method_rows = {}
        for method_id, full_order in normalized.items():
            order = [value for value in full_order if value in admissible]
            proposal_count = min(top_proposal_count, len(order))
            shortlist = set(order[:proposal_count])
            selected = order[0]
            oracle = truth_order[0]
            kendall, spearman = _rank_correlation(order, budget_truth)
            method_rows[method_id] = {
                "oracle_top5_recall_at_10": float(
                    len(strict_oracle.intersection(shortlist)) / oracle_count
                ),
                PRACTICAL_TOP5_METRIC_ID: float(
                    min(oracle_count, len(practical_relevance.intersection(shortlist)))
                    / oracle_count
                ),
                "practical_tolerance_delta_p": tolerance,
                "practical_relevance_set_size": len(practical_relevance),
                "oracle_top5_cutoff_delta_p_hat": cutoff,
                "ndcg_at_10": _ndcg_at_k(
                    order,
                    truth_order,
                    budget_truth,
                    k=proposal_count,
                ),
                "selected_action_uplift_regret": max(
                    0.0,
                    truth_delta[oracle] - truth_delta[selected],
                ),
                "selected_action_id": selected,
                "oracle_action_id": oracle,
                "selected_action_delta_p_hat": truth_delta[selected],
                "oracle_action_delta_p_hat": truth_delta[oracle],
                "kendall_tau_b": kendall,
                "spearman_rho": spearman,
                "proposal_order": order,
                "truth_order": truth_order,
            }
        results.append(
            {
                "budget_level": budget,
                "evaluated_action_count": len(admissible),
                "methods": method_rows,
            }
        )
    return results


def summarize_replication_metrics(
    context_budget_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Macro-average all context-budget units, retaining strict recall as secondary."""

    rows = [
        deepcopy(dict(_mapping(row, name="replication metric row")))
        for row in context_budget_rows
    ]
    if not rows:
        raise ValueError("replication summary requires context-budget rows")
    metric_ids = (*REPLICATION_PRIMARY_METRIC_IDS, "oracle_top5_recall_at_10")
    method_ids: list[str] | None = None
    seen: set[tuple[str, float]] = set()
    accumulators: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        context_id = str(row.get("analysis_context_id", ""))
        budget = float(row.get("budget_level", math.nan))
        methods = _mapping(row.get("methods"), name="replication row methods")
        unit = (context_id, budget)
        if not context_id or not math.isfinite(budget) or unit in seen:
            raise ValueError("replication context-budget identity is invalid")
        seen.add(unit)
        current = [str(value) for value in methods]
        if method_ids is None:
            method_ids = current
            accumulators = {
                method_id: {metric: [] for metric in metric_ids}
                for method_id in current
            }
        elif current != method_ids:
            raise ValueError("replication method order differs across units")
        for method_id in current:
            values = _mapping(methods[method_id], name="replication method metrics")
            for metric in metric_ids:
                observed = float(values.get(metric, math.nan))
                if not math.isfinite(observed):
                    raise ValueError("replication metric must be finite")
                accumulators[method_id][metric].append(observed)
    return {
        "macro_average_unit": "replication_context_by_budget",
        "context_budget_unit_count": len(rows),
        "all_context_budget_units_retained": True,
        "methods": {
            method_id: {
                f"mean_{metric}": float(np.mean(values))
                for metric, values in metrics.items()
            }
            for method_id, metrics in accumulators.items()
        },
    }


def evaluate_replication_gate(
    summary: Mapping[str, Any],
    *,
    primary_method_id: str,
    gate_contract: Mapping[str, Any],
    seeded_random_95_percentiles: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate the prospectively frozen practical-coverage replication gate."""

    methods = _mapping(summary.get("methods"), name="replication summary methods")
    primary_id = str(primary_method_id)
    if primary_id not in methods:
        raise ValueError("replication primary method is absent")
    primary = _mapping(methods[primary_id], name="replication primary metrics")
    checks = {
        "minimum_mean_practical_top5_coverage_at_10": (
            float(primary["mean_practical_top5_coverage_at_10"])
            >= float(gate_contract["minimum_mean_practical_top5_coverage_at_10"])
        ),
        "minimum_mean_ndcg_at_10": (
            float(primary["mean_ndcg_at_10"])
            >= float(gate_contract["minimum_mean_ndcg_at_10"])
        ),
        "maximum_mean_selected_action_uplift_regret": (
            float(primary["mean_selected_action_uplift_regret"])
            <= float(gate_contract["maximum_mean_selected_action_uplift_regret"])
        ),
    }
    for raw_metric in gate_contract.get(
        "must_exceed_seeded_random_95_percentile_for",
        (),
    ):
        metric = str(raw_metric)
        checks[f"exceeds_seeded_random_95_percentile_{metric}"] = float(
            primary[f"mean_{metric}"]
        ) > float(seeded_random_95_percentiles[metric])
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "passed": bool(all(checks.values())),
        "checks": checks,
        "primary_method_id": primary_id,
        "primary_macro_metrics": deepcopy(dict(primary)),
        "strict_identity_recall_is_secondary": True,
        "seeded_random_95_percentiles": {
            str(key): float(value)
            for key, value in seeded_random_95_percentiles.items()
        },
        "thresholds_frozen_before_replication_truth": True,
    }


def build_replication_freeze_payload(
    *,
    protocol_freeze_identity_sha256: str,
    source_artifact_sha256: Mapping[str, str],
    action_ids: Sequence[str],
    physical_cell_ids: Sequence[str],
    budget_levels: Sequence[float],
    prior_truth_seed_ranges: Sequence[tuple[int, int]],
    replication_truth_seed_root: int,
    seed_stride: int,
    truth_pairs_per_action_cell: int,
    worker_plan: Mapping[str, int],
) -> dict[str, Any]:
    """Freeze replication method, metrics, workload, and disjoint seeds before truth."""

    required_sources = {
        "development_proposal",
        "confirmation_proposal",
        "development_truth",
        "confirmation_truth",
    }
    sources = {
        str(key): _require_sha256(value, name=f"{key} artifact")
        for key, value in source_artifact_sha256.items()
    }
    if set(sources) != required_sources:
        raise ValueError(
            "replication source artifacts differ from the required evidence"
        )
    ids = [str(value) for value in action_ids]
    cells = [str(value) for value in physical_cell_ids]
    budgets = [float(value) for value in budget_levels]
    if (
        not ids
        or len(ids) > 100
        or len(set(ids)) != len(ids)
        or "no_action" not in ids
        or not cells
        or len(set(cells)) != len(cells)
        or not budgets
        or budgets != sorted(set(budgets))
    ):
        raise ValueError("replication catalog, cells, or budgets are invalid")
    pairs = int(truth_pairs_per_action_cell)
    stride = int(seed_stride)
    root = int(replication_truth_seed_root)
    if pairs <= 0 or stride < pairs:
        raise ValueError("replication pair count must fit inside the seed stride")
    prior = [(int(start), int(end)) for start, end in prior_truth_seed_ranges]
    if any(end < start for start, end in prior):
        raise ValueError("prior truth seed range is invalid")
    seed_rows = []
    for index, cell_id in enumerate(cells):
        start = root + index * stride
        end = start + pairs - 1
        if any(
            not (end < prior_start or start > prior_end)
            for prior_start, prior_end in prior
        ):
            raise ValueError("replication truth seeds overlap prior evidence")
        seed_rows.append(
            {
                "physical_cell_id": cell_id,
                "base_seed": start,
                "last_seed": end,
                "n_pairs": pairs,
            }
        )
    plan = {
        "worker_slots": int(worker_plan.get("worker_slots", 0)),
        "outer_action_units": int(worker_plan.get("outer_action_units", 0)),
        "inner_workers_per_unit": int(worker_plan.get("inner_workers_per_unit", 0)),
    }
    if (
        min(plan.values()) <= 0
        or plan["outer_action_units"] * plan["inner_workers_per_unit"]
        != plan["worker_slots"]
    ):
        raise ValueError("replication worker arithmetic is invalid")
    payload: dict[str, Any] = {
        "schema_version": REPLICATION_FREEZE_SCHEMA_VERSION,
        "status": "replication_method_metrics_seeds_frozen_before_replication_truth",
        "protocol_freeze_identity_sha256": _require_sha256(
            protocol_freeze_identity_sha256,
            name="protocol freeze identity",
        ),
        "source_artifact_sha256": sources,
        "all_prior_truth_used_for_method_development": True,
        "original_confirmation_retained_as_negative_evidence": True,
        "original_confirmation_reused_as_unseen_evidence": False,
        "action_count": len(ids),
        "action_ids": ids,
        "maximum_action_count": 100,
        "budget_levels": budgets,
        "physical_cell_ids": cells,
        "analysis_deadline_contexts_min": [0.0, -8.0],
        "analysis_context_count": 2 * len(cells),
        "primary_method_id": MECHANISM_STRATIFIED_METHOD_ID,
        "source_score_id": "G2_KBE_1",
        "epsilon_fraction": 0.025,
        "epsilon_scale": "within_budget_G2_score_range",
        "score_band_policy": "preserve_raw_top1_then_round_robin_capacity_backbones",
        "capacity_backbones": [
            "buffer_or_no_capacity",
            "AGV",
            "G_machine",
            "G_machine_and_AGV",
        ],
        "within_backbone_tie_break": ["lower_normalized_cost", "action_id"],
        "cross_backbone_cost_tie_break_allowed": False,
        "practical_tolerance_delta_p": 0.02,
        "oracle_top_k": 5,
        "proposal_top_k": 10,
        "primary_metric_ids": list(REPLICATION_PRIMARY_METRIC_IDS),
        "secondary_metric_ids": list(REPLICATION_SECONDARY_METRIC_IDS),
        "random_permutation_replicates": 1000,
        "random_seed_root": 202636000000,
        "gate_contract": {
            "minimum_mean_practical_top5_coverage_at_10": 0.9,
            "minimum_mean_ndcg_at_10": 0.85,
            "maximum_mean_selected_action_uplift_regret": 0.05,
            "must_exceed_seeded_random_95_percentile_for": [
                PRACTICAL_TOP5_METRIC_ID,
                "ndcg_at_10",
            ],
        },
        "truth_pairs_per_action_cell": pairs,
        "replication_truth_seed_root": root,
        "seed_stride": stride,
        "truth_seed_ranges": seed_rows,
        "selected_truth_worker_plan": plan,
        "replication_fixed_look_count": 1,
        "adaptive_sample_size_allowed": False,
        "cell_replacement_allowed": False,
        "post_replication_truth_retuning_allowed": False,
        "proposal_fit_reexecution_count": 0,
        "proposal_state_scoring_reexecution_count": 0,
        "claim_boundary": {
            "evidence_role": "independent_seed_replication_on_previously_studied_contexts",
            "untouched_context_confirmation_claimed": False,
            "complete_only_within_declared_budgeted_synthetic_grammar": True,
            "global_engineering_feasible_domain_complete": False,
            "real_plant_feasibility_verified": False,
            "simulator_replacement_claimed": False,
        },
    }
    payload["replication_freeze_identity_sha256"] = canonical_sha256(payload)
    return payload


def verify_replication_freeze(freeze: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on any replication method, metric, seed, or claim drift."""

    value = deepcopy(dict(freeze))
    identity = _require_sha256(
        value.pop("replication_freeze_identity_sha256", ""),
        name="replication freeze identity",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("replication freeze identity differs")
    value["replication_freeze_identity_sha256"] = identity
    if (
        value.get("schema_version") != REPLICATION_FREEZE_SCHEMA_VERSION
        or value.get("status")
        != "replication_method_metrics_seeds_frozen_before_replication_truth"
        or value.get("primary_method_id") != MECHANISM_STRATIFIED_METHOD_ID
        or value.get("all_prior_truth_used_for_method_development") is not True
        or value.get("original_confirmation_retained_as_negative_evidence") is not True
        or value.get("original_confirmation_reused_as_unseen_evidence") is not False
        or not math.isclose(
            float(value.get("epsilon_fraction", math.nan)),
            0.025,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        or not math.isclose(
            float(value.get("practical_tolerance_delta_p", math.nan)),
            0.02,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        or value.get("primary_metric_ids") != list(REPLICATION_PRIMARY_METRIC_IDS)
        or int(value.get("oracle_top_k", -1)) != 5
        or int(value.get("proposal_top_k", -1)) != 10
        or int(value.get("random_permutation_replicates", -1)) != 1000
        or int(value.get("random_seed_root", -1)) != 202636000000
        or int(value.get("replication_fixed_look_count", -1)) != 1
        or value.get("adaptive_sample_size_allowed") is not False
        or value.get("cell_replacement_allowed") is not False
        or value.get("post_replication_truth_retuning_allowed") is not False
        or int(value.get("proposal_fit_reexecution_count", -1)) != 0
        or int(value.get("proposal_state_scoring_reexecution_count", -1)) != 0
    ):
        raise ValueError("replication freeze semantics differ")
    _require_sha256(
        value.get("protocol_freeze_identity_sha256"), name="protocol freeze identity"
    )
    sources = _mapping(value.get("source_artifact_sha256"), name="replication sources")
    for key, digest in sources.items():
        _require_sha256(digest, name=f"{key} artifact")
    return value
