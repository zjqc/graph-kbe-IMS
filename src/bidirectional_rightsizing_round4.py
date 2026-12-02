"""Formal round4 tightened-due shrinkage companion: freeze then paired validation."""

from __future__ import annotations

import argparse
import json
import math
import os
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
from . import bidirectional_rightsizing_round3 as round3
from .artifact_storage import PROJECT_ROOT
from .case_3x4_delta5 import build_case_from_config
from .coalesced_des_pool import LabeledJob, plan_cpu_budget, run_labeled_des_jobs
from .signed_graph_kbe import compile_signed_graph_action_catalog, validate_signed_graph_protocol

PROTOCOL_SCHEMA_VERSION = "bidirectional-rightsizing-protocol-round4"
FREEZE_SCHEMA_VERSION = "bidirectional-rightsizing-freeze-round4"
RESULT_SCHEMA_VERSION = "bidirectional-rightsizing-results-round4"
GATE_SCHEMA_VERSION = "bidirectional-rightsizing-gate-round4"
ACTION_ORDER = round2.ACTION_ORDER
VALIDATION_SEED_BASE = 202_892_000_000
SOURCE_FILES = (
    "configs/bidirectional_rightsizing_round4.json",
    "src/bidirectional_rightsizing_round4.py",
    "src/coalesced_des_pool.py",
    "src/bidirectional_rightsizing_round3.py",
    "src/bidirectional_rightsizing.py",
    "src/signed_graph_kbe.py",
    "src/case_3x4_delta5.py",
    "src/parallel_runner.py",
    "src/tail_risk.py",
    "configs/small_case_common.py",
    "tests/test_bidirectional_rightsizing_round4.py",
)

_mapping = round2._mapping
_canonical_sha256 = round2._canonical_sha256
_sha256_path = round2._sha256_path
_write_json = round2._write_json
_git_state = round2._git_state
_save_raw_round = round2._save_raw_round
_action_metric_rows = round2._action_metric_rows
_manifest_rows = round2._manifest_rows
_one_sided_binomial_lcb = round2._one_sided_binomial_lcb
_oriented_interval = round2._oriented_interval
_pairwise_intervals = round2._pairwise_intervals


def validation_seed(replicate_index: int, round_index: int, pair_index: int) -> int:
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
    return VALIDATION_SEED_BASE + 1_000_000 * replicate + 10_000 * round_value + pair


def _build_simulation_config(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    action: Mapping[str, Any],
) -> dict[str, Any]:
    config = round3._build_simulation_config(protocol, round_spec, action)
    config["bidirectional_rightsizing_identity"]["protocol_schema_version"] = (
        PROTOCOL_SCHEMA_VERSION
    )
    return config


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
    return {
        "n_pairs": n_pairs,
        "simultaneous_scope_count": scope_count,
        "action_count": action_count,
        "unordered_action_pair_count": pair_count,
        "paired_component_alpha": component_alpha,
        "service_component_alpha": service_component_alpha,
        "exact_cp_all_tie_delta_resolution_radius": float(
            beta.ppf(1.0 - component_alpha / 2.0, 1, n_pairs)
        ),
        "exact_cp_all_success_service_lcb": float(
            beta.ppf(service_component_alpha, n_pairs, 1)
        ),
        "primary_bound": "exact_paired_discordance_clopper_pearson_bonferroni",
        "joint_coverage_lower_bound": float(1.0 - paired_family_alpha - service_family_alpha),
    }


def validate_rightsizing_protocol_round4(protocol: Mapping[str, Any]) -> dict[str, Any]:
    value = _mapping(protocol, name="protocol")
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("round4 right-sizing protocol schema differs")
    if value.get("status") != "frozen_after_development_before_validation_outcomes":
        raise ValueError("round4 right-sizing protocol status differs")
    validate_signed_graph_protocol(value)
    case = _mapping(value.get("case"), name="case")
    if (
        case.get("base_case_id") != "mini_buffer_propagation"
        or float(case.get("due_shift_min", math.nan)) != -72.0
        or case.get("demand_counts") != {"A": 4, "B": 5, "C": 4, "D": 5, "E": 4}
    ):
        raise ValueError("round4 operating context differs")
    chronology = _mapping(value.get("chronology"), name="chronology")
    if (
        chronology.get("development_vectors_poolable_with_validation") is not False
        or chronology.get("post_validation_retuning_allowed") is not False
    ):
        raise ValueError("round4 chronology forbids pooling or retuning")
    rounds = [_mapping(row, name="round") for row in list(value.get("rounds", []))]
    expected_path = list(value.get("expected_decision_path", []))
    if (
        len(rounds) != 2
        or expected_path != ["agv_minus_1", "no_action"]
        or [row.get("expected_decision") for row in rounds] != expected_path
        or rounds[0]["baseline_resources"] != {"g_machines": 3, "agv_count": 3}
        or rounds[1]["baseline_resources"] != {"g_machines": 3, "agv_count": 2}
    ):
        raise ValueError("round4 iteration path differs")
    sampling = _mapping(value["sampling"], name="sampling")
    if (
        int(sampling.get("validation_replicates", 0)) != 2
        or int(sampling.get("pairs_per_action_round", 0)) != 2048
        or int(sampling.get("simultaneous_scope_count", 0)) != 4
        or float(sampling.get("global_alpha", math.nan)) != 0.05
        or sampling.get("validation_seed_formula")
        != "202892000000 + 1000000*replicate_index + 10000*round_index + pair_index"
    ):
        raise ValueError("round4 sampling contract differs")
    runtime = _mapping(value["runtime"], name="runtime")
    if (
        int(runtime.get("n_jobs", 0)) != 48
        or int(runtime.get("logical_cpu_count_expected", 0)) != 56
        or int(runtime.get("reserved_logical_cpus", 0)) != 8
        or bool(runtime.get("fallback_to_serial"))
        or int(runtime.get("native_threads_per_worker", 0)) != 1
        or runtime.get("action_schedule") != "coalesced_single_pool_per_round"
    ):
        raise ValueError("round4 runtime contract differs")
    plan = plan_cpu_budget(require_audited_host=True)
    if int(plan["worker_budget"]) != int(runtime["n_jobs"]):
        raise ValueError("round4 worker budget does not match the audited host plan")
    diagnostics = _precision_diagnostics(value)
    if diagnostics["exact_cp_all_tie_delta_resolution_radius"] > 0.005:
        raise ValueError("round4 all-tie resolution exceeds the frozen target")
    return value


def _certificate_from_arrays(
    protocol: Mapping[str, Any],
    round_spec: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    arrays_by_action: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    success_by_action = {
        str(action["action_id"]): np.asarray(arrays_by_action[str(action["action_id"])]["success"], dtype=int)
        for action in actions
    }
    action_ids = [str(row["action_id"]) for row in actions]
    n_pairs = int(next(iter(success_by_action.values())).size)
    sampling = protocol["sampling"]
    economics = protocol["economics"]
    scope_count = int(sampling["simultaneous_scope_count"])
    pairwise = _pairwise_intervals(
        success_by_action,
        family_alpha=float(sampling["paired_all_action_pairs_family_alpha"]),
        simultaneous_scope_count=scope_count,
    )
    business_value = float(economics["business_value_per_success_probability"])
    cost_scale = float(economics["cost_scale"])
    reliability_threshold = float(economics["minimum_contraction_success_probability"])
    regret_tolerance = float(economics["probability_equivalent_regret_tolerance"])
    service_component_alpha = float(
        float(sampling["absolute_service_family_alpha"]) / (scope_count * len(action_ids))
    )
    costs = {row["action_id"]: float(row["net_cost_delta"]) for row in actions}
    action_by_id = {row["action_id"]: row for row in actions}
    rows: list[dict[str, Any]] = []
    for action_id in action_ids:
        action = action_by_id[action_id]
        interval = _oriented_interval(
            pairwise, numerator_action_id=action_id, denominator_action_id="no_action"
        )
        successes = int(np.sum(success_by_action[action_id]))
        reliability_lcb = _one_sided_binomial_lcb(
            successes, n_pairs, interval_alpha=service_component_alpha
        )
        rows.append(
            {
                "action_id": action_id,
                "action_type": action["action_type"],
                "target_resources": deepcopy(action["target_resources"]),
                "net_cost_delta": costs[action_id],
                "success_count": successes,
                "success_hat": float(successes / n_pairs),
                "candidate_reliability_lcb": reliability_lcb,
                "paired_interval_vs_no_action": interval,
                "utility_hat": float(
                    business_value * float(interval["delta_p_hat"]) - cost_scale * costs[action_id]
                ),
                "utility_lcb": float(
                    business_value * float(interval["delta_p_lcb"]) - cost_scale * costs[action_id]
                ),
                "utility_ucb": float(
                    business_value * float(interval["delta_p_ucb"]) - cost_scale * costs[action_id]
                ),
            }
        )
    rows_by_id = {row["action_id"]: row for row in rows}
    for action_id, row in rows_by_id.items():
        regret_rows = []
        for competitor_id in action_ids:
            interval = _oriented_interval(
                pairwise, numerator_action_id=competitor_id, denominator_action_id=action_id
            )
            offset = float(-cost_scale * (costs[competitor_id] - costs[action_id]) / business_value)
            regret_rows.append(
                {
                    "competitor_action_id": competitor_id,
                    "probability_equivalent_utility_difference_hat": float(interval["delta_p_hat"] + offset),
                    "probability_equivalent_utility_difference_ucb": float(interval["delta_p_ucb"] + offset),
                }
            )
        row["regret_hat"] = float(max(0.0, max(item["probability_equivalent_utility_difference_hat"] for item in regret_rows)))
        row["regret_ucb"] = float(max(0.0, max(item["probability_equivalent_utility_difference_ucb"] for item in regret_rows)))
        dominators = []
        for competitor_id in action_ids:
            if competitor_id == action_id or costs[competitor_id] > costs[action_id]:
                continue
            interval = _oriented_interval(
                pairwise, numerator_action_id=competitor_id, denominator_action_id=action_id
            )
            if float(interval["delta_p_lcb"]) > 0.0:
                dominators.append(competitor_id)
        row["robust_dominator_action_ids"] = sorted(dominators)
        row["robustly_nondominated"] = not dominators
        reasons: list[str] = []
        if action_id != "no_action":
            if row["action_type"] == "expansion" and float(row["paired_interval_vs_no_action"]["delta_p_lcb"]) <= 0.0:
                reasons.append("service_effect_lcb_nonpositive")
            if row["action_type"] == "contraction" and float(row["candidate_reliability_lcb"]) < reliability_threshold:
                reasons.append("candidate_reliability_lcb_below_threshold")
            if float(row["utility_lcb"]) <= 0.0:
                reasons.append("utility_lcb_nonpositive")
            if not row["robustly_nondominated"]:
                reasons.append("robustly_dominated")
            if float(row["regret_ucb"]) > regret_tolerance:
                reasons.append("regret_ucb_above_tolerance")
        row["rejection_reasons"] = reasons
        row["eligible_for_implementation"] = bool(action_id != "no_action" and not reasons)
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
    expected = str(round_spec["expected_decision"])
    return {
        "schema_version": "bidirectional-rightsizing-round-certificate-round4",
        "round_index": int(round_spec["round_index"]),
        "round_id": str(round_spec["round_id"]),
        "baseline_resources": deepcopy(round_spec["baseline_resources"]),
        "n_pairs": n_pairs,
        "all_declared_actions_evaluated": True,
        "declared_action_ids": action_ids,
        "decision": decision,
        "selected_action_id": selected_action_id,
        "expected_action_id": expected,
        "expected_path_match": selected_action_id == expected,
        "stopping_rule_triggered": decision == "certified_no_change",
        "actions": rows,
    }


def build_case_gate_round4(protocol: Mapping[str, Any], replicate_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected_path = list(protocol["expected_decision_path"])
    n_pairs = int(protocol["sampling"]["pairs_per_action_round"])
    failures: list[str] = []
    path_rows = []
    for replicate in replicate_results:
        rounds = list(replicate.get("rounds", []))
        selected_path = [row.get("selected_action_id") for row in rounds]
        decisions = [row.get("decision") for row in rounds]
        replicate_failures: list[str] = []
        if selected_path != expected_path:
            replicate_failures.append("expected_path_failed")
        if decisions != ["certified_action", "certified_no_change"]:
            replicate_failures.append("decision_status_path_failed")
        if rounds:
            first_selected = next(
                (row for row in rounds[0].get("actions", []) if row.get("action_id") == "agv_minus_1"),
                {},
            )
            if int(first_selected.get("success_count", n_pairs)) >= n_pairs:
                replicate_failures.append("selected_contraction_all_success")
            competitor = next(
                (row for row in rounds[0].get("actions", []) if row.get("action_id") == "g_machine_minus_1"),
                {},
            )
            if "candidate_reliability_lcb_below_threshold" not in list(competitor.get("rejection_reasons", [])):
                replicate_failures.append("competing_machine_removal_not_rejected")
        if len(rounds) == 2:
            final_actions = {str(row.get("action_id", "")): dict(row) for row in rounds[-1].get("actions", [])}
            for action_id in ("g_machine_minus_1", "agv_minus_1"):
                if "candidate_reliability_lcb_below_threshold" not in list(
                    final_actions.get(action_id, {}).get("rejection_reasons", [])
                ):
                    replicate_failures.append(f"{action_id}_unsafe_boundary_not_shown")
            for action_id in ("g_machine_plus_1", "agv_plus_1"):
                if "utility_lcb_nonpositive" not in list(
                    final_actions.get(action_id, {}).get("rejection_reasons", [])
                ):
                    replicate_failures.append(f"{action_id}_economic_rejection_not_shown")
            if rounds[-1].get("stopping_rule_triggered") is not True:
                replicate_failures.append("final_no_change_stop_not_triggered")
        if replicate_failures:
            failures.extend(
                f"{replicate.get('replicate_id', 'unknown')}:{reason}" for reason in replicate_failures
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
        "status": "tightened_shrinkage_case_supported_round4" if passed else "tightened_shrinkage_case_unresolved_round4",
        "manuscript_claim_gate_passed": passed,
        "supported_claim": (
            "Within the frozen signed terminal-G/shared-AGV grammar and a tightened due-date companion, the same paired-DES reliability/utility/Pareto/regret chain certifies one contraction that is not all-success, rejects the competing machine removal, and certifies no-change when further removal fails the service gate."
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


def build_protocol_freeze_round4(protocol_path: str | Path, *, repo_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    path = Path(protocol_path).resolve()
    protocol = validate_rightsizing_protocol_round4(json.loads(path.read_text(encoding="utf-8")))
    source_files = []
    for relative in SOURCE_FILES:
        source = root / relative
        if not source.is_file():
            raise FileNotFoundError(f"round4 freeze source is absent: {relative}")
        source_files.append({"path": relative, "bytes": int(source.stat().st_size), "sha256": _sha256_path(source)})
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
                    "first_seed": seeds[0],
                    "last_seed": seeds[-1],
                    "seed_vector_sha256": _canonical_sha256(seeds),
                }
            )
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("round4 validation seed namespace contains collisions")
    round3_seeds = {
        round3.validation_seed(replicate, round_index, pair)
        for replicate in range(2)
        for round_index in range(3)
        for pair in range(1, 2049)
    }
    if set(all_seeds) & round3_seeds:
        raise ValueError("round4 validation seeds overlap the round3 namespace")
    round_rows = []
    for round_spec in protocol["rounds"]:
        catalog = compile_signed_graph_action_catalog(protocol, round_spec)
        actions = catalog["actions"]
        round_rows.append(
            {
                "round_index": int(round_spec["round_index"]),
                "round_id": str(round_spec["round_id"]),
                "baseline_resources": deepcopy(round_spec["baseline_resources"]),
                "action_catalog_sha256": _canonical_sha256(actions),
                "graph_kbe_screening": catalog["screen"],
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
        "precision_diagnostics": _precision_diagnostics(protocol),
        "cpu_plan": plan_cpu_budget(require_audited_host=True),
        "rounds": round_rows,
        "validation_seed_rows": seed_rows,
        "validation_seed_count": len(all_seeds),
        "validation_seed_vector_sha256": _canonical_sha256(all_seeds),
        "development_validation_pooling_allowed": False,
        "round3_reference_result_namespace": "artifacts/results/current/bidirectional_rightsizing_round3",
    }
    freeze["freeze_identity_sha256"] = _canonical_sha256(freeze)
    return freeze


def write_protocol_freeze_round4(
    protocol_path: str | Path, output_path: str | Path, *, repo_root: str | Path = PROJECT_ROOT
) -> dict[str, Any]:
    freeze = build_protocol_freeze_round4(protocol_path, repo_root=repo_root)
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"round4 protocol freeze already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, freeze)
    return freeze


def _verify_protocol_freeze_round4(
    protocol_path: Path, freeze_path: Path, *, repo_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = validate_rightsizing_protocol_round4(json.loads(protocol_path.read_text(encoding="utf-8")))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    identity = str(freeze.get("freeze_identity_sha256", ""))
    without_identity = {key: value for key, value in freeze.items() if key != "freeze_identity_sha256"}
    if (
        freeze.get("schema_version") != FREEZE_SCHEMA_VERSION
        or _canonical_sha256(without_identity) != identity
        or freeze.get("protocol_file_sha256") != _sha256_path(protocol_path)
        or freeze.get("protocol_canonical_sha256") != _canonical_sha256(protocol)
        or freeze.get("source_git_state") != _git_state(repo_root)
    ):
        raise ValueError("round4 freeze identity, protocol, or git state differs")
    for row in freeze.get("source_files", []):
        source = repo_root / str(row["path"])
        if not source.is_file() or _sha256_path(source) != str(row["sha256"]):
            raise ValueError(f"round4 source differs from freeze: {row['path']}")
    return protocol, freeze


def run_validation_round4(
    protocol_path: str | Path,
    freeze_path: str | Path,
    output_root: str | Path,
    *,
    repo_root: str | Path = PROJECT_ROOT,
    evidence_output: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    protocol_file = Path(protocol_path).resolve()
    freeze_file = Path(freeze_path).resolve()
    output = Path(output_root).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"round4 validation output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    protocol, freeze = _verify_protocol_freeze_round4(protocol_file, freeze_file, repo_root=root)
    _write_json(output / "protocol_freeze.json", freeze)
    plan = plan_cpu_budget(require_audited_host=True)
    n_pairs = int(protocol["sampling"]["pairs_per_action_round"])
    chunk_size = int(protocol["runtime"]["chunk_size"])
    replicate_results = []
    for replicate_index in range(int(protocol["sampling"]["validation_replicates"])):
        round_results = []
        for round_spec in protocol["rounds"]:
            round_index = int(round_spec["round_index"])
            seeds = tuple(
                validation_seed(replicate_index, round_index, pair) for pair in range(1, n_pairs + 1)
            )
            catalog = compile_signed_graph_action_catalog(protocol, round_spec)
            actions = catalog["actions"]
            jobs = []
            for action in actions:
                config = _build_simulation_config(protocol, round_spec, action)
                jobs.append(
                    LabeledJob(
                        job_id=str(action["action_id"]),
                        params=build_case_from_config(config),
                        seeds=seeds,
                    )
                )
            print(
                f"[round4] rep{replicate_index} {round_spec['round_id']} "
                f"actions={len(jobs)} n={n_pairs} workers={plan['worker_budget']}",
                flush=True,
            )
            grouped = run_labeled_des_jobs(
                jobs,
                worker_budget=int(plan["worker_budget"]),
                chunk_size=chunk_size,
                section_name=f"round4_rep{replicate_index}_{round_spec['round_id']}",
                show_progress=True,
                log_every_sec=float(protocol["runtime"]["log_every_sec"]),
            )
            arrays_by_action = {}
            for action in actions:
                action_id = str(action["action_id"])
                arrays = grouped[action_id]
                if not np.array_equal(arrays["seeds"], np.asarray(seeds, dtype=np.int64)):
                    raise RuntimeError("round4 paired seed vector changed")
                arrays_by_action[action_id] = arrays
            certificate = _certificate_from_arrays(protocol, round_spec, actions, arrays_by_action)
            certificate["graph_kbe_screening"] = catalog["screen"]
            certificate["action_metrics"] = _action_metric_rows(actions, arrays_by_action)
            raw = _save_raw_round(
                output / "raw" / f"validation_{replicate_index}" / f"round_{round_index}_paired_vectors.npz",
                arrays_by_action,
            )
            round_results.append(
                {
                    **certificate,
                    "base_seed": int(seeds[0]),
                    "seed_vector_sha256": _canonical_sha256(list(seeds)),
                    "raw_vectors": {**raw, "path": Path(raw["path"]).relative_to(output).as_posix()},
                }
            )
            print(
                f"[round4] rep{replicate_index} {round_spec['round_id']} "
                f"decision={certificate['decision']} selected={certificate['selected_action_id']}",
                flush=True,
            )
        replicate_results.append(
            {
                "replicate_id": f"validation_round4_{replicate_index}",
                "replicate_index": replicate_index,
                "rounds": round_results,
            }
        )
    _, freeze_after = _verify_protocol_freeze_round4(protocol_file, freeze_file, repo_root=root)
    if freeze_after["freeze_identity_sha256"] != freeze["freeze_identity_sha256"]:
        raise RuntimeError("round4 freeze changed during validation")
    results = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "validation_complete",
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "source_git_state_at_freeze": freeze["source_git_state"],
        "source_git_state_after_run": deepcopy(freeze_after["source_git_state"]),
        "cpu_plan": plan,
        "precision_diagnostics": freeze["precision_diagnostics"],
        "replicates": replicate_results,
        "additional_training_fit_count": 0,
        "development_vectors_pooled_count": 0,
    }
    gate = build_case_gate_round4(protocol, replicate_results)
    _write_json(output / "validation_results.json", results)
    _write_json(output / "case_gate.json", gate)
    (output / "case_summary.md").write_text(
        "# Tightened Shrinkage Companion round4\n\n"
        f"- Gate: `{gate['status']}`\n"
        f"- Claim gate passed: `{str(gate['manuscript_claim_gate_passed']).lower()}`\n"
        f"- Path: `{gate['expected_decision_path']}`\n"
        "- Scope: signed terminal-G / shared-AGV atomic +/-1 only; due_shift=-72.\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "bidirectional-rightsizing-manifest-round4",
        "verified": True,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "files": _manifest_rows(output),
    }
    _write_json(output / "sha256_manifest.json", manifest)
    if evidence_output is not None:
        evidence = Path(evidence_output).resolve()
        if evidence.exists() and any(evidence.iterdir()):
            raise FileExistsError(f"round4 evidence output directory is not empty: {evidence}")
        evidence.mkdir(parents=True, exist_ok=True)
        for name in ("protocol_freeze.json", "validation_results.json", "case_gate.json", "case_summary.md"):
            (evidence / name).write_bytes((output / name).read_bytes())
        _write_json(
            evidence / "sha256_manifest.json",
            {
                "schema_version": "bidirectional-rightsizing-evidence-manifest-round4",
                "verified": True,
                "runtime_output": str(output),
                "runtime_manifest_sha256": _sha256_path(output / "sha256_manifest.json"),
                "files": _manifest_rows(evidence),
            },
        )
    return {"results": results, "gate": gate, "manifest": manifest}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Freeze or run round4 tightened shrinkage validation")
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
        freeze = write_protocol_freeze_round4(args.protocol, args.output, repo_root=args.repo_root)
        print(json.dumps({"status": freeze["status"], "freeze_identity_sha256": freeze["freeze_identity_sha256"]}, sort_keys=True))
        return 0
    completed = run_validation_round4(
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
