"""Torch-free contracts for the ridge-anchored Graph-KBE successor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy import stats

from .full_state_graph_contract import canonical_sha256


SUCCESSOR_SCHEMA = "ridge_anchored_graph_kbe_successor_v1"
SUCCESSOR_GATE_SCHEMA = "successor_D1_gate_v1"
SUCCESSOR_SEED_AUDIT_SCHEMA = "successor_seed_namespace_audit_v1"
SUCCESSOR_V2_SIZE_SCHEMA = "successor_V2_size_plan_v1"
_FROZEN_CANDIDATES = (
    ("RA_G2_025", 0.25, 0.0035),
    ("RA_G2_050", 0.50, 0.0045),
)
_TOLERANCE = 1e-15


def _finite_vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be nonempty and finite")
    return array


def _probability_vector(value: Any, name: str) -> np.ndarray:
    array = _finite_vector(value, name)
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(f"{name} must lie in [0,1]")
    return array


def _binary_outcomes(value: Any) -> np.ndarray:
    outcomes = _finite_vector(value, "successor outcomes")
    if np.any((outcomes != 0.0) & (outcomes != 1.0)):
        raise ValueError("successor outcomes must be binary")
    return outcomes


def _integer_path_ids(value: Any) -> np.ndarray:
    raw = np.asarray(value)
    paths = raw.reshape(-1)
    if (
        paths.size == 0
        or raw.dtype.kind not in "iu"
        or np.any(paths < 0)
    ):
        raise ValueError("successor path IDs must be nonnegative integers")
    return paths.astype(np.int64, copy=False)


def _require_aligned(*values: np.ndarray) -> None:
    sizes = {int(value.size) for value in values}
    if len(sizes) != 1:
        raise ValueError("successor vectors are row-misaligned")


def _path_balanced_binary_metrics(
    outcomes: np.ndarray,
    predictions: np.ndarray,
    path_ids: np.ndarray,
    *,
    reference_probability: Any,
    calibration_bins: int,
) -> dict[str, Any]:
    """Torch-free copy of the frozen path-balanced binary metric contract."""

    targets = _binary_outcomes(outcomes)
    prediction = np.clip(
        _probability_vector(predictions, "successor metric predictions"),
        1e-7,
        1.0 - 1e-7,
    )
    paths = _integer_path_ids(path_ids)
    _require_aligned(targets, prediction, paths)
    unique_paths, inverse, counts = np.unique(
        paths, return_inverse=True, return_counts=True
    )
    weights = 1.0 / (
        float(unique_paths.size) * counts[inverse].astype(np.float64)
    )
    brier = float(np.sum(weights * (targets - prediction) ** 2))
    calibration_gap = float(np.sum(weights * (prediction - targets)))
    log_loss = float(
        -np.sum(
            weights
            * (
                targets * np.log(prediction)
                + (1.0 - targets) * np.log(1.0 - prediction)
            )
        )
    )
    raw_reference = np.asarray(reference_probability, dtype=np.float64)
    if raw_reference.ndim == 0:
        scalar = float(raw_reference.reshape(()).item())
        if not math.isfinite(scalar):
            raise ValueError(
                "successor metric reference probability must be finite"
            )
        reference = np.full(
            targets.size,
            np.clip(scalar, 1e-7, 1.0 - 1e-7),
            dtype=np.float64,
        )
        reported_reference: float | None = float(reference[0])
        reference_mode = "scalar_training_climatology"
    else:
        reference = _probability_vector(
            raw_reference, "successor metric reference predictions"
        )
        _require_aligned(targets, reference)
        reference = np.clip(reference, 1e-7, 1.0 - 1e-7)
        reported_reference = None
        reference_mode = "row_aligned_cross_fitted"
    reference_brier = float(
        np.sum(weights * (targets - reference) ** 2)
    )
    skill = (
        None
        if reference_brier <= 1e-15
        else float(1.0 - brier / reference_brier)
    )
    bins = int(calibration_bins)
    if bins < 2:
        raise ValueError("successor calibration bin count is invalid")
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (
                (prediction >= edges[index])
                & (prediction <= edges[index + 1])
            )
        else:
            mask = (
                (prediction >= edges[index])
                & (prediction < edges[index + 1])
            )
        if not np.any(mask):
            continue
        bin_weight = float(np.sum(weights[mask]))
        mean_prediction = float(
            np.sum(weights[mask] * prediction[mask]) / bin_weight
        )
        mean_target = float(
            np.sum(weights[mask] * targets[mask]) / bin_weight
        )
        ece += bin_weight * abs(mean_prediction - mean_target)
    return {
        "n_rows": int(targets.size),
        "n_independent_path_clusters": int(unique_paths.size),
        "brier": brier,
        "ece": float(ece),
        "calibration_gap": calibration_gap,
        "absolute_calibration_gap": abs(calibration_gap),
        "log_loss": log_loss,
        "reference_probability": reported_reference,
        "reference_mode": reference_mode,
        "reference_brier": reference_brier,
        "brier_skill_vs_reference": skill,
        "predictive_checkpoint_metric": float(
            brier + 0.5 * ece + 0.5 * abs(calibration_gap)
        ),
    }


def convex_successor_predictions(
    projected_ridge: Any,
    graph_kbe: Any,
    *,
    weight: float,
) -> np.ndarray:
    """Return the exact finite convex ridge residual for one frozen weight."""

    ridge = _probability_vector(projected_ridge, "projected ridge")
    graph = _probability_vector(graph_kbe, "Graph-KBE")
    _require_aligned(ridge, graph)
    value = float(weight)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("successor weight must be finite in [0,1]")
    if value == 0.0:
        return ridge.copy()
    result = ridge + value * (graph - ridge)
    return _probability_vector(result, "ridge-anchored successor")


def path_cluster_brier_contrast(
    outcomes: Any,
    comparator_predictions: Any,
    candidate_predictions: Any,
    path_ids: Any,
) -> dict[str, Any]:
    """Aggregate comparator-minus-candidate Brier differences by path."""

    targets = _binary_outcomes(outcomes)
    comparator = _probability_vector(
        comparator_predictions, "successor comparator predictions"
    )
    candidate = _probability_vector(
        candidate_predictions, "successor candidate predictions"
    )
    paths = _integer_path_ids(path_ids)
    _require_aligned(targets, comparator, candidate, paths)
    row_values = (targets - comparator) ** 2 - (targets - candidate) ** 2
    unique_paths = np.unique(paths)
    contributions = np.asarray(
        [
            float(np.mean(row_values[paths == path_id]))
            for path_id in unique_paths
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(contributions)):
        raise FloatingPointError(
            "successor path Brier contributions are nonfinite"
        )
    path_sd = (
        float(np.std(contributions, ddof=1))
        if contributions.size > 1
        else math.nan
    )
    return {
        "path_count": int(unique_paths.size),
        "path_ids": unique_paths,
        "path_contributions": contributions,
        "estimate": float(np.mean(contributions)),
        "path_sd": path_sd,
    }


def one_sided_simultaneous_cluster_interval(
    path_contributions: Any,
    *,
    family_alpha: float,
    family_size: int,
) -> dict[str, Any]:
    """Student lower interval with Bonferroni protection over candidates."""

    values = _finite_vector(path_contributions, "path contributions")
    alpha = float(family_alpha)
    count = int(family_size)
    if (
        values.size < 2
        or not math.isfinite(alpha)
        or not 0.0 < alpha < 0.5
        or count <= 0
    ):
        raise ValueError("simultaneous cluster interval contract is invalid")
    per_candidate_alpha = alpha / count
    critical = float(
        stats.t.ppf(1.0 - per_candidate_alpha, values.size - 1)
    )
    estimate = float(np.mean(values))
    path_sd = float(np.std(values, ddof=1))
    standard_error = path_sd / math.sqrt(values.size)
    lower_bound = estimate - critical * standard_error
    if not all(
        math.isfinite(value)
        for value in (critical, estimate, path_sd, standard_error, lower_bound)
    ):
        raise FloatingPointError("successor cluster interval is nonfinite")
    return {
        "path_count": int(values.size),
        "family_alpha": alpha,
        "family_size": count,
        "per_candidate_alpha": per_candidate_alpha,
        "critical_quantile": critical,
        "estimate": estimate,
        "path_sd": path_sd,
        "standard_error": standard_error,
        "lower_bound": lower_bound,
    }


def _validated_candidate_family(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    values = [dict(value) for value in candidates]
    observed = tuple(
        (
            str(value.get("id", "")),
            float(value.get("weight", math.nan)),
            float(value.get("design_alternative", math.nan)),
        )
        for value in values
    )
    if observed != _FROZEN_CANDIDATES:
        raise ValueError("successor candidate family differs from the freeze")
    return values


def _validated_gate_policy(
    policy: Mapping[str, Any],
    *,
    candidate_count: int,
) -> dict[str, Any]:
    required = {
        "family_alpha",
        "family_size",
        "gate5a_null_margin",
        "gate5b_null_margin",
        "minimum_brier_skill",
        "maximum_ece",
        "maximum_absolute_calibration_gap",
        "calibration_bins",
        "selection_rule",
    }
    value = dict(policy)
    if set(value) != required:
        raise ValueError("successor development gate field set changed")
    if (
        int(value["family_size"]) != candidate_count
        or value["selection_rule"]
        != "maximum_gate5a_lower_then_smaller_weight"
    ):
        raise ValueError("successor development selection contract changed")
    numeric = np.asarray(
        [
            value["family_alpha"],
            value["gate5a_null_margin"],
            value["gate5b_null_margin"],
            value["minimum_brier_skill"],
            value["maximum_ece"],
            value["maximum_absolute_calibration_gap"],
        ],
        dtype=np.float64,
    )
    if (
        not np.all(np.isfinite(numeric))
        or not 0.0 < float(value["family_alpha"]) < 0.5
        or float(value["gate5a_null_margin"]) < 0.0
        or float(value["gate5b_null_margin"]) != 0.0
        or not 0.0 <= float(value["minimum_brier_skill"]) <= 1.0
        or float(value["maximum_ece"]) < 0.0
        or float(value["maximum_absolute_calibration_gap"]) < 0.0
        or int(value["calibration_bins"]) < 2
    ):
        raise ValueError("successor development gate values are invalid")
    return value


def select_successor_candidate(
    candidate_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    eligible = [
        dict(report)
        for report in candidate_reports
        if report.get("eligible") is True
    ]
    if not eligible:
        return None
    eligible.sort(
        key=lambda report: (
            -float(
                dict(report["projected_minus_candidate"])["lower_bound"]
            ),
            float(report["weight"]),
            str(report["candidate_id"]),
        )
    )
    return eligible[0]


def evaluate_successor_development_gate(
    *,
    outcomes: Any,
    path_ids: Any,
    projected_ridge: Any,
    graph_kbe: Any,
    endpoint: Any,
    reference_probability: Any,
    candidates: Sequence[Mapping[str, Any]],
    gate_policy: Mapping[str, Any],
    integrity_error_count: int = 0,
) -> dict[str, Any]:
    """Evaluate the frozen two-candidate D1 selection-aware gate."""

    targets = _binary_outcomes(outcomes)
    paths = _integer_path_ids(path_ids)
    ridge = _probability_vector(projected_ridge, "D1 projected ridge")
    graph = _probability_vector(graph_kbe, "D1 Graph-KBE")
    endpoint_values = _probability_vector(endpoint, "D1 endpoint")
    raw_reference = np.asarray(reference_probability, dtype=np.float64)
    reference = (
        raw_reference.reshape(())
        if raw_reference.ndim == 0
        else _probability_vector(raw_reference, "D1 skill reference")
    )
    aligned = [targets, paths, ridge, graph, endpoint_values]
    if np.asarray(reference).ndim != 0:
        aligned.append(np.asarray(reference))
    _require_aligned(*aligned)
    family = _validated_candidate_family(candidates)
    policy = _validated_gate_policy(
        gate_policy, candidate_count=len(family)
    )
    errors = int(integrity_error_count)
    if errors < 0:
        raise ValueError("successor integrity error count is invalid")

    reports: list[dict[str, Any]] = []
    for candidate in family:
        prediction = convex_successor_predictions(
            ridge, graph, weight=float(candidate["weight"])
        )
        projected_contrast = path_cluster_brier_contrast(
            targets, ridge, prediction, paths
        )
        endpoint_contrast = path_cluster_brier_contrast(
            targets, endpoint_values, prediction, paths
        )
        projected_interval = one_sided_simultaneous_cluster_interval(
            projected_contrast["path_contributions"],
            family_alpha=float(policy["family_alpha"]),
            family_size=int(policy["family_size"]),
        )
        endpoint_interval = one_sided_simultaneous_cluster_interval(
            endpoint_contrast["path_contributions"],
            family_alpha=float(policy["family_alpha"]),
            family_size=int(policy["family_size"]),
        )
        metrics = _path_balanced_binary_metrics(
            targets,
            prediction,
            paths,
            reference_probability=reference,
            calibration_bins=int(policy["calibration_bins"]),
        )
        skill = metrics["brier_skill_vs_reference"]
        predicates = {
            "estimate_positive": (
                projected_interval["estimate"] > 0.0
            ),
            "estimate_meets_design_alternative": (
                projected_interval["estimate"]
                + _TOLERANCE
                >= float(candidate["design_alternative"])
            ),
            "projected_minus_candidate_lower_strict": (
                projected_interval["lower_bound"]
                > float(policy["gate5a_null_margin"])
            ),
            "minimum_brier_skill": (
                skill is not None
                and float(skill) + _TOLERANCE
                >= float(policy["minimum_brier_skill"])
            ),
            "maximum_ece": (
                float(metrics["ece"])
                <= float(policy["maximum_ece"]) + _TOLERANCE
            ),
            "maximum_absolute_calibration_gap": (
                abs(float(metrics["calibration_gap"]))
                <= float(policy["maximum_absolute_calibration_gap"])
                + _TOLERANCE
            ),
            "endpoint_minus_candidate_lower_strict": (
                endpoint_interval["lower_bound"]
                > float(policy["gate5b_null_margin"])
            ),
            "integrity_error_count_zero": errors == 0,
        }
        reports.append(
            {
                "candidate_id": str(candidate["id"]),
                "weight": float(candidate["weight"]),
                "design_alternative": float(
                    candidate["design_alternative"]
                ),
                "predictions": prediction,
                "metrics": metrics,
                "projected_minus_candidate": projected_interval,
                "endpoint_minus_candidate": endpoint_interval,
                "predicates": predicates,
                "failed_predicates": [
                    name for name, passed in predicates.items() if not passed
                ],
                "eligible": all(predicates.values()),
            }
        )
    selected = select_successor_candidate(reports)
    base = {
        "schema": SUCCESSOR_GATE_SCHEMA,
        "candidate_reports": reports,
        "integrity_error_count": errors,
        "confirmation_outcomes_used": False,
        "completed_validation_partition_read_count": 0,
        "successor_validation_generation_allowed": False,
    }
    if selected is None:
        return {
            **base,
            "status": "terminal_D1_no_eligible_successor",
            "development_gate_passed": False,
            "selected_candidate_id": None,
            "full_refit_allowed": False,
        }
    return {
        **base,
        "status": "D1_successor_selected",
        "development_gate_passed": True,
        "selected_candidate_id": str(selected["candidate_id"]),
        "full_refit_allowed": True,
    }


def validate_successor_seed_namespaces(
    namespaces: Mapping[str, Any],
) -> dict[str, Any]:
    """Reject every scalar/range collision before D1 generation."""

    if not isinstance(namespaces, Mapping) or not namespaces:
        raise ValueError("successor seed namespaces are absent")
    intervals: list[dict[str, Any]] = []
    for name, raw_value in namespaces.items():
        if not isinstance(raw_value, Mapping):
            raise ValueError(f"successor seed namespace {name} is invalid")
        value = dict(raw_value)
        expected_fields = {"first", "last", "count"}
        optional_fields = {"seed_values_sha256", "partition"}
        if not expected_fields.issubset(value) or not set(value).issubset(
            expected_fields | optional_fields
        ):
            raise ValueError(
                f"successor seed namespace {name} field set changed"
            )
        if any(
            isinstance(value[field], (bool, np.bool_))
            for field in expected_fields
        ):
            raise ValueError(f"successor seed namespace {name} is invalid")
        first = int(value["first"])
        last = int(value["last"])
        count = int(value["count"])
        if (
            first < 0
            or last < first
            or count != last - first + 1
            or any(
                float(value[field]) != float(int(value[field]))
                for field in expected_fields
            )
        ):
            raise ValueError(f"successor seed namespace {name} is invalid")
        observed_sha = canonical_sha256(list(range(first, last + 1)))
        declared_sha = value.get("seed_values_sha256")
        if declared_sha is not None and str(declared_sha) != observed_sha:
            raise ValueError(
                f"successor seed hash mismatch: {name}"
            )
        intervals.append(
            {
                "name": str(name),
                "first": first,
                "last": last,
                "count": count,
                "partition": str(value.get("partition", "")),
                "declared_sha256": (
                    None if declared_sha is None else str(declared_sha)
                ),
                "observed_sha256": observed_sha,
            }
        )
    intervals.sort(key=lambda row: (row["first"], row["last"], row["name"]))
    for index, left in enumerate(intervals):
        for right in intervals[index + 1 :]:
            if right["first"] > left["last"]:
                break
            if max(left["first"], right["first"]) <= min(
                left["last"], right["last"]
            ):
                raise ValueError(
                    "successor seed namespace overlap: "
                    f"{left['name']} / {right['name']}"
                )
    identity_rows = [
        {
            key: value
            for key, value in row.items()
            if key != "observed_sha256"
        }
        for row in intervals
    ]
    return {
        "schema": SUCCESSOR_SEED_AUDIT_SCHEMA,
        "interval_count": len(intervals),
        "intervals": intervals,
        "overlap_count": 0,
        "identity_sha256": canonical_sha256(identity_rows),
    }


def _required_one_sided_n(
    *,
    path_sd: float,
    null_margin: float,
    alternative: float,
    alpha: float,
    power: float,
) -> int:
    values = np.asarray(
        [path_sd, null_margin, alternative, alpha, power],
        dtype=np.float64,
    )
    gap = float(alternative) - float(null_margin)
    if (
        not np.all(np.isfinite(values))
        or float(path_sd) <= 0.0
        or gap <= 0.0
        or not 0.0 < float(alpha) < 0.5
        or not 0.5 < float(power) < 1.0
    ):
        raise ValueError("successor validation size inputs are invalid")
    normal = NormalDist()
    critical = normal.inv_cdf(1.0 - float(alpha))
    powered = normal.inv_cdf(float(power))
    return int(
        math.ceil(
            ((critical + powered) * float(path_sd) / gap) ** 2
        )
    )


def plan_successor_validation_size(
    *,
    selected_candidate: Mapping[str, Any],
    gate5a_path_sd: float,
    gate5b_path_sd: float,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Plan the one-look V2 prefix and block instead of capping."""

    selected = dict(selected_candidate)
    candidate_id = str(
        selected.get("candidate_id", selected.get("id", ""))
    )
    frozen = {
        candidate[0]: candidate[2] for candidate in _FROZEN_CANDIDATES
    }
    if (
        candidate_id not in frozen
        or float(selected.get("design_alternative", math.nan))
        != frozen[candidate_id]
    ):
        raise ValueError("selected successor candidate differs from the freeze")
    endpoint_report = dict(
        selected.get("endpoint_minus_candidate", {})
    )
    endpoint_alternative = float(endpoint_report.get("estimate", math.nan))
    required_fields = {
        "one_sided_alpha",
        "power",
        "inflation",
        "round_to",
        "minimum_n",
        "maximum_n",
        "validation_seed_first",
    }
    value = dict(policy)
    if set(value) != required_fields:
        raise ValueError("successor V2 sizing policy field set changed")
    alpha = float(value["one_sided_alpha"])
    power = float(value["power"])
    inflation = float(value["inflation"])
    round_to = int(value["round_to"])
    minimum = int(value["minimum_n"])
    maximum = int(value["maximum_n"])
    seed_first = int(value["validation_seed_first"])
    if (
        not math.isfinite(inflation)
        or inflation < 1.0
        or round_to <= 0
        or minimum <= 0
        or maximum < minimum
        or seed_first < 0
    ):
        raise ValueError("successor V2 sizing policy is invalid")
    raw_gate5a = _required_one_sided_n(
        path_sd=float(gate5a_path_sd),
        null_margin=0.0025,
        alternative=frozen[candidate_id],
        alpha=alpha,
        power=power,
    )
    raw_gate5b = _required_one_sided_n(
        path_sd=float(gate5b_path_sd),
        null_margin=0.0,
        alternative=endpoint_alternative,
        alpha=alpha,
        power=power,
    )

    def inflated_rounded(raw: int) -> int:
        return int(
            math.ceil(float(raw) * inflation / round_to) * round_to
        )

    gate5a_required = inflated_rounded(raw_gate5a)
    gate5b_required = inflated_rounded(raw_gate5b)
    planned = max(minimum, gate5a_required, gate5b_required)
    base = {
        "schema": SUCCESSOR_V2_SIZE_SCHEMA,
        "selected_candidate_id": candidate_id,
        "gate5a_path_sd": float(gate5a_path_sd),
        "gate5b_path_sd": float(gate5b_path_sd),
        "gate5a_design_alternative": frozen[candidate_id],
        "gate5b_design_alternative": endpoint_alternative,
        "gate5a_raw_required_n": raw_gate5a,
        "gate5b_raw_required_n": raw_gate5b,
        "gate5a_required_n": gate5a_required,
        "gate5b_required_n": gate5b_required,
        "inflation": inflation,
        "round_to": round_to,
        "minimum_n": minimum,
        "maximum_n": maximum,
    }
    if planned > maximum:
        result = {
            **base,
            "status": "blocked_V2_precision_infeasible",
            "n_rep": None,
            "seed_range": None,
            "seed_values_sha256": None,
        }
    else:
        seeds = list(range(seed_first, seed_first + planned))
        result = {
            **base,
            "status": "V2_size_feasible",
            "n_rep": planned,
            "seed_range": [seeds[0], seeds[-1]],
            "seed_values_sha256": canonical_sha256(seeds),
        }
    result["identity_sha256"] = canonical_sha256(result)
    return result
