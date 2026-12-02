"""Independent precision replication for the bidirectional right-sizing case."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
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

from . import bidirectional_rightsizing as round2
from .artifact_storage import PROJECT_ROOT
from .case_3x4_delta5 import build_case_from_config
from .parallel_runner import run_simulation_batch
from .signed_graph_kbe import compile_signed_graph_action_catalog

PROTOCOL_SCHEMA_VERSION = "bidirectional-rightsizing-protocol-round3"
FREEZE_SCHEMA_VERSION = "bidirectional-rightsizing-freeze-round3"
RESULT_SCHEMA_VERSION = "bidirectional-rightsizing-results-round3"
GATE_SCHEMA_VERSION = "bidirectional-rightsizing-gate-round3"
ROUND_CERTIFICATE_SCHEMA_VERSION = "bidirectional-rightsizing-round-certificate-round3"
ACTION_ORDER = round2.ACTION_ORDER
ROUND2_PROTOCOL_PATH = "configs/bidirectional_rightsizing.json"
DEVELOPMENT_EVIDENCE_FILES = round2.DEVELOPMENT_EVIDENCE_FILES
REFERENCE_EVIDENCE_FILES = (
    "artifacts/results/current/bidirectional_rightsizing_round2/protocol_freeze.json",
    "artifacts/results/current/bidirectional_rightsizing_round2/validation_results.json",
    "artifacts/results/current/bidirectional_rightsizing_round2/case_gate.json",
)
SOURCE_FILES = (
    "configs/bidirectional_rightsizing_round3.json",
    "configs/bidirectional_rightsizing.json",
    "configs/small_case_common.py",
    "src/bidirectional_rightsizing_round3.py",
    "src/bidirectional_rightsizing.py",
    "src/case_3x4_delta5.py",
    "src/parallel_runner.py",
    "src/tail_risk.py",
    "src/signed_graph_kbe.py",
    "tests/test_bidirectional_rightsizing_round3.py",
)

_json_bytes = round2._json_bytes
_canonical_sha256 = round2._canonical_sha256
_sha256_path = round2._sha256_path
_write_json = round2._write_json
_mapping = round2._mapping
_finite_float = round2._finite_float
_binary_vector = round2._binary_vector
_one_sided_binomial_lcb = round2._one_sided_binomial_lcb
_pairwise_intervals = round2._pairwise_intervals
_oriented_interval = round2._oriented_interval
_action_metric_rows = round2._action_metric_rows
_manifest_rows = round2._manifest_rows
_save_raw_round = round2._save_raw_round
_git_state = round2._git_state
_build_base_simulation_config = round2._build_simulation_config


def validation_seed(replicate_index: int, round_index: int, pair_index: int) -> int:
    """Return a seed from the disjoint round3 validation namespace."""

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
    return 202_741_000_000 + 1_000_000 * replicate + 10_000 * round_value + pair


def _context_projection(config: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only run-size/runtime metadata from a simulator configuration."""

    projected = deepcopy(dict(config))
    projected.pop("analysis", None)
    projected.pop("execution", None)
    projected.pop("bidirectional_rightsizing_identity", None)
    return projected


def _build_simulation_config(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    action: Mapping[str, Any],
) -> dict[str, Any]:
    config = _build_base_simulation_config(protocol, round_spec, action)
    config["bidirectional_rightsizing_identity"]["protocol_schema_version"] = (
        PROTOCOL_SCHEMA_VERSION
    )
    return config


def _context_identity(protocol: Mapping[str, Any]) -> str:
    rows = []
    for round_spec in protocol["rounds"]:
        actions = compile_signed_graph_action_catalog(protocol, round_spec)["actions"]
        for action in actions:
            rows.append(
                {
                    "round_id": str(round_spec["round_id"]),
                    "action_id": str(action["action_id"]),
                    "context": _context_projection(
                        _build_simulation_config(protocol, round_spec, action)
                    ),
                }
            )
    return _canonical_sha256(rows)


def _precision_diagnostics(protocol: Mapping[str, Any]) -> dict[str, Any]:
    sampling = _mapping(protocol["sampling"], name="sampling")
    n_pairs = int(sampling["pairs_per_action_round"])
    scope_count = int(sampling["simultaneous_scope_count"])
    action_count = len(ACTION_ORDER)
    pair_count = action_count * (action_count - 1) // 2
    paired_family_alpha = float(sampling["paired_all_action_pairs_family_alpha"])
    service_family_alpha = float(sampling["absolute_service_family_alpha"])
    component_alpha = paired_family_alpha / (2.0 * scope_count * pair_count)
    service_component_alpha = service_family_alpha / (scope_count * action_count)
    all_tie_radius = float(beta.ppf(1.0 - component_alpha / 2.0, 1, n_pairs))
    all_success_service_lcb = float(
        beta.ppf(service_component_alpha, n_pairs, 1)
    )
    hoeffding_radius = float(
        math.sqrt(
            2.0
            * math.log(2.0 * scope_count * pair_count / paired_family_alpha)
            / n_pairs
        )
    )
    return {
        "n_pairs": n_pairs,
        "simultaneous_scope_count": scope_count,
        "action_count": action_count,
        "unordered_action_pair_count": pair_count,
        "paired_component_alpha": component_alpha,
        "service_component_alpha": service_component_alpha,
        "exact_cp_all_tie_delta_resolution_radius": all_tie_radius,
        "exact_cp_all_success_service_lcb": all_success_service_lcb,
        "hoeffding_simultaneous_reference_radius": hoeffding_radius,
        "primary_bound": "exact_paired_discordance_clopper_pearson_bonferroni",
        "primary_bound_interpretation": (
            "all-tie resolution diagnostic, not a universal maximum interval width"
        ),
        "hoeffding_role": "secondary_reference_not_a_decision_gate",
        "joint_coverage_lower_bound": float(
            1.0 - paired_family_alpha - service_family_alpha
        ),
    }


def _runtime_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "logical_cpu_count": int(os.cpu_count() or 1),
        "native_thread_environment": {
            name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    try:
        import psutil

        memory = psutil.virtual_memory()
        snapshot["physical_memory_bytes"] = int(memory.total)
        snapshot["available_memory_bytes"] = int(memory.available)
        snapshot["memory_percent"] = float(memory.percent)
        snapshot["cpu_percent"] = float(psutil.cpu_percent(interval=0.2))
    except ImportError:
        snapshot["psutil_available"] = False
    else:
        snapshot["psutil_available"] = True
    return snapshot


def _validate_runtime_profile(protocol: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _mapping(protocol["runtime"], name="runtime")
    logical_expected = int(runtime["logical_cpu_count_expected"])
    reserve = int(runtime["reserved_logical_cpus"])
    n_jobs = int(runtime["n_jobs"])
    if (
        n_jobs != logical_expected - reserve
        or logical_expected < 1
        or reserve < 1
        or n_jobs < 1
        or int(runtime["native_threads_per_worker"]) != 1
        or bool(runtime["fallback_to_serial"])
        or int(runtime["chunk_size"]) < 1
        or int(runtime["max_pending_chunks"]) < n_jobs
    ):
        raise ValueError("round3 runtime profile violates the reserved-CPU contract")
    actual = int(os.cpu_count() or 1)
    if actual < logical_expected:
        raise RuntimeError(
            f"host exposes {actual} logical CPUs; round3 requires {logical_expected}"
        )
    return {
        "requested_n_jobs": n_jobs,
        "logical_cpu_count_expected": logical_expected,
        "reserved_logical_cpus": reserve,
        "native_threads_per_worker": 1,
        "outer_action_concurrency": 1,
        "worker_slots": n_jobs,
        "actual_logical_cpu_count": actual,
    }


def validate_rightsizing_protocol_round3(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the round3 precision replication without reading outcomes."""

    value = _mapping(protocol, name="protocol")
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("round3 right-sizing protocol schema differs")
    if value.get("status") != "frozen_after_development_before_validation_outcomes":
        raise ValueError("round3 right-sizing protocol status differs")

    scope = _mapping(value.get("scope"), name="scope")
    if (
        scope.get("catalog_complete_relative_to_declared_grammar") is not True
        or scope.get("buffer_removal_in_scope") is not False
        or scope.get("graph_kbe_negative_transform_in_scope") is not True
        or scope.get("real_plant_feasibility_verified") is not False
    ):
        raise ValueError("round3 right-sizing claim scope changed")
    round2.validate_rightsizing_protocol(
        {
            **value,
            "schema_version": round2.PROTOCOL_SCHEMA_VERSION,
            "sampling": {
                **value["sampling"],
                "pairs_per_action_round": 256,
                "validation_seed_formula": (
                    "202731000000 + 1000000*replicate_index + "
                    "10000*round_index + pair_index"
                ),
            },
            "runtime": {
                **value["runtime"],
                "n_jobs": 12,
                "chunk_size": 16,
                "show_progress": False,
                "fallback_to_serial": False,
                "native_threads_per_worker": 1,
            },
            "artifact_contract": {
                **value["artifact_contract"],
                "runtime_root": "artifacts/runs/bidirectional_rightsizing/round2",
                "evidence_root": "artifacts/results/current/bidirectional_rightsizing_round2",
            },
        }
    )

    sampling = _mapping(value["sampling"], name="sampling")
    if (
        int(sampling.get("validation_replicates", 0)) != 2
        or int(sampling.get("pairs_per_action_round", 0)) != 2048
        or int(sampling.get("fixed_look_count", 0)) != 1
        or int(sampling.get("simultaneous_scope_count", 0)) != 6
        or float(sampling.get("global_alpha", math.nan)) != 0.05
        or float(sampling.get("paired_all_action_pairs_family_alpha", math.nan)) != 0.025
        or float(sampling.get("absolute_service_family_alpha", math.nan)) != 0.025
        or int(sampling.get("pair_index_origin", 0)) != 1
        or sampling.get("validation_seed_formula")
        != "202741000000 + 1000000*replicate_index + 10000*round_index + pair_index"
    ):
        raise ValueError("round3 validation sampling contract changed")
    if not math.isclose(
        float(sampling["paired_all_action_pairs_family_alpha"])
        + float(sampling["absolute_service_family_alpha"]),
        float(sampling["global_alpha"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("round3 family alpha allocation changed")

    precision = _mapping(value.get("precision"), name="precision")
    diagnostics = _precision_diagnostics(value)
    if (
        precision.get("primary_bound") != diagnostics["primary_bound"]
        or float(precision.get("target_all_tie_radius", math.nan))
        < diagnostics["exact_cp_all_tie_delta_resolution_radius"]
        or float(precision.get("target_all_tie_radius", math.nan)) > 0.005
    ):
        raise ValueError("round3 precision target is not the declared exact bound")

    context_contract = _mapping(value.get("context_contract"), name="context_contract")
    if (
        context_contract.get("reference_protocol") != "round2"
        or context_contract.get("context_mutations_allowed")
        != ["analysis.n_rep", "execution"]
        or context_contract.get("context_configuration_changed") is not False
    ):
        raise ValueError("round3 context contract changed")

    runtime = _validate_runtime_profile(value)
    value["rounds"] = [_mapping(row, name="round") for row in value["rounds"]]
    value["expected_decision_path"] = list(value["expected_decision_path"])
    value["runtime_profile"] = runtime
    return value


def build_round_certificate_round3(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    success_by_action: Mapping[str, Sequence[int | bool]],
) -> dict[str, Any]:
    """Apply the unchanged round2 decision rule to the larger round3 sample."""

    validated = validate_rightsizing_protocol_round3(protocol)
    round_value = _mapping(round_spec, name="round_spec")
    round_index = int(round_value.get("round_index", -1))
    if round_index not in range(len(validated["rounds"])):
        raise ValueError("round index is outside the round3 protocol")
    if round_value != validated["rounds"][round_index]:
        raise ValueError("round specification differs from the round3 freeze")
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
    service_component_alpha = service_alpha / (scope_count * len(action_ids))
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
        utility_hat = business_value * interval["delta_p_hat"] - cost_scale * costs[action_id]
        utility_lcb = business_value * interval["delta_p_lcb"] - cost_scale * costs[action_id]
        utility_ucb = business_value * interval["delta_p_ucb"] - cost_scale * costs[action_id]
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
                "candidate_reliability_lcb": float(reliability_lcb),
                "paired_interval_vs_no_action": interval,
                "utility_hat": float(utility_hat),
                "utility_lcb": float(utility_lcb),
                "utility_ucb": float(utility_ucb),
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
            offset = -cost_scale * (costs[competitor_id] - costs[action_id]) / business_value
            regret_rows.append(
                {
                    "competitor_action_id": competitor_id,
                    "deterministic_cost_offset": float(offset),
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
        "schema_version": ROUND_CERTIFICATE_SCHEMA_VERSION,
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


def build_case_gate_round3(
    protocol: Mapping[str, Any], replicate_results: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    validated = validate_rightsizing_protocol_round3(protocol)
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
            if int(round_result.get("n_pairs", -1)) != expected_pairs:
                replicate_failures.append(f"round_{round_index}_pair_count_mismatch")
            if round_result.get("expected_path_match") is not True:
                replicate_failures.append(f"round_{round_index}_expected_path_failed")
            screening = round_result.get("graph_kbe_screening")
            if not isinstance(screening, Mapping):
                replicate_failures.append(f"round_{round_index}_graph_screen_missing")
            elif (
                screening.get("outcome_blind") is not True
                or screening.get("all_declared_transforms_valid") is not True
                or list(screening.get("candidate_action_ids", []))
                != list(round_result.get("declared_action_ids", []))
            ):
                replicate_failures.append(f"round_{round_index}_graph_catalog_invalid")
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
    diagnostics = _precision_diagnostics(validated)
    if diagnostics["exact_cp_all_tie_delta_resolution_radius"] > 0.005:
        failures.append("precision_resolution_target_not_met")
    passed = not failures
    return {
        "schema_version": GATE_SCHEMA_VERSION,
        "status": "bidirectional_case_supported_round3_precision" if passed else "bidirectional_case_unresolved_round3",
        "manuscript_claim_gate_passed": passed,
        "supported_claim": (
            "Within the frozen signed resource-graph grammar, outcome-blind candidate generation and direct paired DES support two safe contractions followed by certified no change; the round3 exact paired-discordance resolution diagnostic is below 0.005."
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
        "precision_diagnostics": diagnostics,
        "failure_reasons": failures,
    }


def build_protocol_freeze_round3(
    protocol_path: str | Path, *, repo_root: str | Path = PROJECT_ROOT
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    path = Path(protocol_path).resolve()
    protocol = validate_rightsizing_protocol_round3(
        json.loads(path.read_text(encoding="utf-8"))
    )
    source_files = []
    for relative in (*SOURCE_FILES, *DEVELOPMENT_EVIDENCE_FILES, *REFERENCE_EVIDENCE_FILES):
        source = root / relative
        if not source.is_file():
            raise FileNotFoundError(f"round3 freeze source is absent: {relative}")
        source_files.append(
            {
                "path": relative,
                "bytes": int(source.stat().st_size),
                "sha256": _sha256_path(source),
            }
        )
    n_pairs = int(protocol["sampling"]["pairs_per_action_round"])
    replicate_count = int(protocol["sampling"]["validation_replicates"])
    seed_rows = []
    all_seeds: list[int] = []
    for replicate_index in range(replicate_count):
        for round_spec in protocol["rounds"]:
            round_index = int(round_spec["round_index"])
            seeds = [validation_seed(replicate_index, round_index, pair) for pair in range(1, n_pairs + 1)]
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
        raise ValueError("round3 validation seed namespace contains collisions")
    round_rows = []
    for round_spec in protocol["rounds"]:
        catalog = compile_signed_graph_action_catalog(protocol, round_spec)
        actions = catalog["actions"]
        round_rows.append(
            {
                "round_index": int(round_spec["round_index"]),
                "round_id": str(round_spec["round_id"]),
                "baseline_resources": deepcopy(round_spec["baseline_resources"]),
                "action_catalog": actions,
                "action_catalog_sha256": _canonical_sha256(actions),
                "graph_kbe_screening": catalog["screen"],
                "graph_kbe_screening_sha256": _canonical_sha256(catalog["screen"]),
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
        "context_identity_sha256": _context_identity(protocol),
        "precision_diagnostics": _precision_diagnostics(protocol),
        "rounds": round_rows,
        "validation_seed_rows": seed_rows,
        "validation_seed_count": len(all_seeds),
        "validation_seed_vector_sha256": _canonical_sha256(all_seeds),
        "development_validation_pooling_allowed": False,
        "round2_reference_result_namespace": "artifacts/results/current/bidirectional_rightsizing_round2",
    }
    freeze["freeze_identity_sha256"] = _canonical_sha256(freeze)
    return freeze


def write_protocol_freeze_round3(
    protocol_path: str | Path,
    output_path: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    freeze = build_protocol_freeze_round3(protocol_path, repo_root=repo_root)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"round3 protocol freeze already exists: {output}")
    _write_json(output, freeze)
    return freeze


def _verify_protocol_freeze_round3(
    protocol_path: Path,
    freeze_path: Path,
    *,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = validate_rightsizing_protocol_round3(
        json.loads(protocol_path.read_text(encoding="utf-8"))
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("schema_version") != FREEZE_SCHEMA_VERSION:
        raise ValueError("round3 freeze schema differs")
    identity = str(freeze.get("freeze_identity_sha256", ""))
    without_identity = {
        key: value for key, value in freeze.items() if key != "freeze_identity_sha256"
    }
    if _canonical_sha256(without_identity) != identity:
        raise ValueError("round3 freeze identity differs")
    if (
        freeze.get("protocol_file_sha256") != _sha256_path(protocol_path)
        or freeze.get("protocol_canonical_sha256") != _canonical_sha256(protocol)
        or freeze.get("context_identity_sha256") != _context_identity(protocol)
    ):
        raise ValueError("round3 protocol or context differs from the freeze")
    for row in freeze.get("source_files", []):
        source = repo_root / str(row["path"])
        if not source.is_file() or _sha256_path(source) != str(row["sha256"]):
            raise ValueError(f"round3 source differs from freeze: {row['path']}")
    if freeze.get("source_git_state") != _git_state(repo_root):
        raise ValueError("round3 git state differs from freeze")
    return protocol, freeze


def _render_summary_round3(results: Mapping[str, Any], gate: Mapping[str, Any]) -> str:
    precision = results["precision_diagnostics"]
    lines = [
        "# Bidirectional Right-Sizing Companion round3",
        "",
        f"- Gate: `{gate['status']}`",
        f"- Claim gate passed: `{str(gate['manuscript_claim_gate_passed']).lower()}`",
        f"- Paired paths per action and round: `{precision['n_pairs']}`",
        f"- Exact all-tie paired-discordance resolution radius: `{precision['exact_cp_all_tie_delta_resolution_radius']:.9f}`",
        f"- Exact all-success service LCB diagnostic: `{precision['exact_cp_all_success_service_lcb']:.9f}`",
        f"- Secondary Hoeffding reference radius: `{precision['hoeffding_simultaneous_reference_radius']:.9f}` (not a gate)",
        f"- Runtime profile: `{results['runtime_profile']['worker_slots']}` process workers, `{results['runtime_profile']['reserved_logical_cpus']}` logical CPUs reserved, one native thread per worker.",
        "- Context contract: round2 simulator context unchanged; only run size and execution metadata differ.",
        "- Graph-KBE role: proposal-only state-pressure contrast; paired DES remains the action-effect estimator.",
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
            "The round3 result does not validate buffer removal, arbitrary Graph-KBE deletion transforms, or field decommissioning.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_validation_round3(
    protocol_path: str | Path,
    freeze_path: str | Path,
    output_root: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
    evidence_output: str | Path | None = None,
) -> dict[str, Any]:
    """Run the independent round3 validation wave and emit authenticated evidence."""

    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path).resolve()
    freeze_file = Path(freeze_path).resolve()
    output = Path(output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"round3 validation output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol, freeze = _verify_protocol_freeze_round3(
        protocol_file, freeze_file, repo_root=root
    )
    _write_json(output / "protocol_freeze.json", freeze)
    sampling = protocol["sampling"]
    n_pairs = int(sampling["pairs_per_action_round"])
    replicate_count = int(sampling["validation_replicates"])
    runtime_profile = _validate_runtime_profile(protocol)
    runtime_before = _runtime_snapshot()
    replicate_results = []
    timing_rows = []
    for replicate_index in range(replicate_count):
        round_results = []
        for round_spec in protocol["rounds"]:
            round_index = int(round_spec["round_index"])
            base_seed = validation_seed(replicate_index, round_index, 1)
            expected_seeds = np.arange(base_seed, base_seed + n_pairs, dtype=np.int64)
            actions = compile_signed_graph_action_catalog(protocol, round_spec)["actions"]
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
                        f"BRv3_rep{replicate_index}_round{round_index}_{action['action_id']}"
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
                    raise RuntimeError("round3 paired validation seed vector changed")
                timing = deepcopy(result.get("timing", {}))
                if int(timing.get("n_jobs", -1)) != int(runtime_profile["requested_n_jobs"]):
                    raise RuntimeError("round3 runtime worker budget was not honored")
                timing_rows.append(
                    {
                        "replicate_index": replicate_index,
                        "round_index": round_index,
                        "action_id": str(action["action_id"]),
                        "timing": timing,
                    }
                )
                arrays_by_action[str(action["action_id"])] = arrays
            certificate = build_round_certificate_round3(
                protocol,
                round_spec,
                {key: value["success"] for key, value in arrays_by_action.items()},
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
                "replicate_id": f"validation_round3_{replicate_index}",
                "replicate_index": replicate_index,
                "rounds": round_results,
            }
        )
    runtime_after = _runtime_snapshot()
    protocol_after, freeze_after = _verify_protocol_freeze_round3(
        protocol_file, freeze_file, repo_root=root
    )
    if (
        protocol_after != protocol
        or freeze_after["freeze_identity_sha256"] != freeze["freeze_identity_sha256"]
    ):
        raise RuntimeError("round3 freeze changed during validation")
    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "validation_complete",
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "context_identity_sha256": freeze["context_identity_sha256"],
        "source_git_state_at_freeze": freeze["source_git_state"],
        "source_git_state_after_run": deepcopy(freeze_after["source_git_state"]),
        "source_git_state_after_run_verified_equal_to_freeze": True,
        "replicates": replicate_results,
        "additional_training_fit_count": 0,
        "development_vectors_pooled_count": 0,
        "graph_kbe_negative_transform_execution_count": (
            replicate_count * len(protocol["rounds"]) * 2
        ),
        "graph_kbe_signed_transform_execution_count": (
            replicate_count * len(protocol["rounds"]) * len(ACTION_ORDER)
        ),
        "precision_diagnostics": _precision_diagnostics(protocol),
        "runtime_profile": runtime_profile,
        "runtime_observation": {
            "before": runtime_before,
            "after": runtime_after,
            "timing_rows": timing_rows,
        },
    }
    gate = build_case_gate_round3(protocol, replicate_results)
    _write_json(output / "validation_results.json", results)
    _write_json(output / "case_gate.json", gate)
    (output / "case_summary.md").write_text(
        _render_summary_round3(results, gate), encoding="utf-8"
    )
    manifest = {
        "schema_version": "bidirectional-rightsizing-manifest-round3",
        "verified": True,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "files": _manifest_rows(output),
    }
    _write_json(output / "sha256_manifest.json", manifest)
    if evidence_output is not None:
        evidence = Path(evidence_output).resolve()
        if evidence.exists() and any(evidence.iterdir()):
            raise FileExistsError(f"round3 evidence output directory is not empty: {evidence}")
        evidence.mkdir(parents=True, exist_ok=True)
        for name in (
            "protocol_freeze.json",
            "validation_results.json",
            "case_gate.json",
            "case_summary.md",
        ):
            (evidence / name).write_bytes((output / name).read_bytes())
        evidence_manifest = {
            "schema_version": "bidirectional-rightsizing-evidence-manifest-round3",
            "verified": True,
            "runtime_output": str(output),
            "runtime_manifest_sha256": _sha256_path(output / "sha256_manifest.json"),
            "files": _manifest_rows(evidence),
        }
        _write_json(evidence / "sha256_manifest.json", evidence_manifest)
    return {"results": results, "gate": gate, "manifest": manifest}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run or freeze round3 right-sizing precision replication")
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
        freeze = write_protocol_freeze_round3(
            args.protocol, args.output, repo_root=args.repo_root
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
    completed = run_validation_round3(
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
