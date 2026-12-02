"""Artifact builder and resumable truth runner for the replication seed replication."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from .budgeted_action_ranking import (
    build_budgeted_runtime_row,
    build_seeded_random_ranking,
    verify_budgeted_ranking_freeze,
)
from .budgeted_action_ranking_replication import (
    MECHANISM_STRATIFIED_METHOD_ID,
    PRACTICAL_TOP5_METRIC_ID,
    build_mechanism_stratified_budget_rankings,
    build_replication_freeze_payload,
    canonical_sha256,
    evaluate_replication_context_rankings,
    evaluate_replication_gate,
    summarize_replication_metrics,
    verify_replication_freeze,
)
from .budgeted_action_ranking_runner import (
    _file_sha256,
    _load_json,
    _require_head_tracked_exact,
    _write_json_atomic,
    run_paired_action_matrix,
    verify_budgeted_proposal_artifact,
)

REPLICATION_PROPOSAL_SCHEMA_VERSION = (
    "budgeted-action-ranking-replication-proposal-v1"
)
REPLICATION_TRUTH_SCHEMA_VERSION = "budgeted-action-ranking-replication-truth-v1"
REPLICATION_ID = "replication_seed_replication"
SOURCE_ROLE_PATHS = {
    "development_proposal": (
        "artifacts/results/current/budgeted_action_ranking/"
        "iteration0_proposals/proposal_results.json"
    ),
    "confirmation_proposal": (
        "artifacts/results/current/budgeted_action_ranking/"
        "original_proposals/proposal_results.json"
    ),
    "development_truth": (
        "artifacts/results/current/budgeted_action_ranking/"
        "iteration0_truth/truth_results.json"
    ),
    "confirmation_truth": (
        "artifacts/results/current/budgeted_action_ranking/"
        "original_truth/truth_results.json"
    ),
}
protocol_FREEZE_PATH = (
    "artifacts/results/current/budgeted_action_ranking/"
    "protocol_freeze/protocol_freeze.json"
)


def _budget_key(value: float) -> str:
    return format(float(value), ".12g")


def _reseal_freeze(payload: Mapping[str, Any], **extra: Any) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value.pop("replication_freeze_identity_sha256", None)
    value.update(deepcopy(extra))
    value["replication_freeze_identity_sha256"] = canonical_sha256(value)
    return value


def _source_paths(repo_root: Path) -> dict[str, Path]:
    return {role: repo_root / relative for role, relative in SOURCE_ROLE_PATHS.items()}


def _verify_source_truth_roles(sources: Mapping[str, Mapping[str, Any]]) -> None:
    development = sources["development_truth"]
    confirmation = sources["confirmation_truth"]
    if (
        development.get("partition_id") != "development"
        or development.get("status") != "development_52_action_truth_complete"
        or confirmation.get("partition_id") != "confirmation"
        or confirmation.get("status") != "confirmation_52_action_truth_complete"
        or confirmation.get("all_negative_and_unresolved_results_retained") is not True
        or _mapping(confirmation.get("gate"), name="original confirmation gate").get(
            "passed"
        )
        is not False
    ):
        raise ValueError(
            "replication sources must retain the completed negative original evidence"
        )


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _combined_physical_cells(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    cells = []
    seen: set[str] = set()
    for partition in ("development", "confirmation"):
        for raw in protocol["partitions"][partition]["physical_cells"]:
            cell = deepcopy(dict(raw))
            cell_id = str(cell["physical_cell_id"])
            if cell_id in seen:
                raise ValueError("replication physical cells must be unique")
            seen.add(cell_id)
            cells.append(cell)
    return cells


def _combined_contexts(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    contexts = []
    seen: set[str] = set()
    for partition in ("development", "confirmation"):
        for raw in protocol["partitions"][partition]["analysis_contexts"]:
            context = deepcopy(dict(raw))
            context_id = str(context["analysis_context_id"])
            if context_id in seen:
                raise ValueError("replication analysis contexts must be unique")
            seen.add(context_id)
            context["source_budgeted_partition"] = partition
            contexts.append(context)
    return contexts


def _prior_truth_seed_ranges(protocol: Mapping[str, Any]) -> list[tuple[int, int]]:
    ranges = []
    for partition in ("development", "confirmation"):
        for row in protocol["partitions"][partition]["truth_seed_vectors"]:
            seeds = [int(value) for value in row["seeds"]]
            if not seeds or seeds != list(range(seeds[0], seeds[0] + len(seeds))):
                raise ValueError("prior budgeted truth seed vectors must be contiguous")
            ranges.append((seeds[0], seeds[-1]))
    return ranges


def _verify_base_proposal(
    proposal: Mapping[str, Any],
    *,
    partition: str,
    protocol: Mapping[str, Any],
    budget_levels: Sequence[float],
) -> dict[str, Any]:
    context_ids = [
        str(row["analysis_context_id"])
        for row in protocol["partitions"][partition]["analysis_contexts"]
    ]
    if partition == "development":
        return verify_budgeted_proposal_artifact(
            proposal,
            partition_id=partition,
            expected_context_ids=context_ids,
            expected_action_ids=protocol["action_ids"],
            expected_freeze_identity=protocol["freeze_identity_sha256"],
        )
    method_identity = str(proposal.get("method_freeze_identity_sha256", ""))
    return verify_budgeted_proposal_artifact(
        proposal,
        partition_id=partition,
        expected_context_ids=context_ids,
        expected_action_ids=protocol["action_ids"],
        expected_freeze_identity=protocol["freeze_identity_sha256"],
        expected_method_freeze_identity=method_identity,
        expected_budget_levels=budget_levels,
    )


def build_replication_proposal_artifact(
    *,
    freeze: Mapping[str, Any],
    replication_freeze: Mapping[str, Any],
    development_proposal: Mapping[str, Any],
    confirmation_proposal: Mapping[str, Any],
    replication_freeze_artifact_sha256: str,
) -> dict[str, Any]:
    """Build all eight replication rankings without opening truth inside this function."""

    protocol = verify_budgeted_ranking_freeze(freeze)
    freeze = verify_replication_freeze(replication_freeze)
    budgets = [float(value) for value in freeze["budget_levels"]]
    development = _verify_base_proposal(
        development_proposal,
        partition="development",
        protocol=protocol,
        budget_levels=budgets,
    )
    confirmation = _verify_base_proposal(
        confirmation_proposal,
        partition="confirmation",
        protocol=protocol,
        budget_levels=budgets,
    )
    if (
        freeze["protocol_freeze_identity_sha256"] != protocol["freeze_identity_sha256"]
        or freeze["action_ids"] != protocol["action_ids"]
    ):
        raise ValueError("replication freeze differs from protocol catalog identity")
    actions = [deepcopy(dict(row)) for row in protocol["actions"]]
    source_by_partition = {
        "development": development,
        "confirmation": confirmation,
    }
    expected_source_hashes = freeze["source_artifact_sha256"]
    contexts = []
    seen: set[str] = set()
    method_order = [
        MECHANISM_STRATIFIED_METHOD_ID,
        "G2_KBE_1_raw",
        "structural_bottleneck",
        "G2_score_per_cost",
        "projected_ridge",
        "seeded_random",
    ]
    for partition in ("development", "confirmation"):
        source = source_by_partition[partition]
        source_role = f"{partition}_proposal"
        if str(source.get("partition_id")) != partition:
            raise ValueError("replication source proposal partition differs")
        for raw_context in source["contexts"]:
            context = deepcopy(dict(raw_context))
            context_id = str(context["analysis_context_id"])
            if context_id in seen:
                raise ValueError("replication proposal context identity is duplicated")
            seen.add(context_id)
            primary = build_mechanism_stratified_budget_rankings(
                actions=actions,
                proposal_rows=context["proposal"]["actions"],
                budget_levels=budgets,
                epsilon_fraction=float(freeze["epsilon_fraction"]),
            )
            raw_rankings = _mapping(context.get("rankings"), name="source rankings")
            budget_rankings = {}
            for budget in budgets:
                key = _budget_key(budget)
                budget_rankings[key] = {
                    MECHANISM_STRATIFIED_METHOD_ID: list(primary[key]),
                    "G2_KBE_1_raw": list(raw_rankings["G2_KBE_1"]),
                    "structural_bottleneck": list(
                        raw_rankings["structural_bottleneck"]
                    ),
                    "G2_score_per_cost": list(raw_rankings["G2_score_per_cost"]),
                    "projected_ridge": list(raw_rankings["projected_ridge"]),
                    "seeded_random": list(raw_rankings["seeded_random"]),
                }
                if list(budget_rankings[key]) != method_order:
                    raise RuntimeError("replication proposal method order drifted")
            contexts.append(
                {
                    "analysis_context_id": context_id,
                    "physical_cell_id": str(context["physical_cell_id"]),
                    "due_shift_min": float(context["due_shift_min"]),
                    "g_process_time_multiplier": float(
                        context["g_process_time_multiplier"]
                    ),
                    "transport_time_multiplier": float(
                        context["transport_time_multiplier"]
                    ),
                    "source_budgeted_partition": partition,
                    "source_proposal_role": source_role,
                    "source_proposal_sha256": str(expected_source_hashes[source_role]),
                    "budget_rankings": budget_rankings,
                }
            )
    payload: dict[str, Any] = {
        "schema_version": REPLICATION_PROPOSAL_SCHEMA_VERSION,
        "status": "replication_eight_context_proposals_frozen_before_replication_truth",
        "replication_id": REPLICATION_ID,
        "primary_method_id": MECHANISM_STRATIFIED_METHOD_ID,
        "replication_freeze_identity_sha256": freeze[
            "replication_freeze_identity_sha256"
        ],
        "replication_freeze_artifact_sha256": str(replication_freeze_artifact_sha256),
        "protocol_freeze_identity_sha256": protocol["freeze_identity_sha256"],
        "source_proposal_artifact_sha256": {
            role: str(expected_source_hashes[role])
            for role in ("development_proposal", "confirmation_proposal")
        },
        "action_count": len(actions),
        "action_ids": list(protocol["action_ids"]),
        "budget_levels": budgets,
        "analysis_context_count": len(contexts),
        "contexts": contexts,
        "proposal_fit_reexecution_count": 0,
        "proposal_state_scoring_reexecution_count": 0,
        "replication_truth_outcome_read_count": 0,
        "formal_replication_truth_outcomes_opened": False,
        "all_prior_truth_used_for_method_development": True,
    }
    payload["replication_proposal_identity_sha256"] = canonical_sha256(payload)
    return verify_replication_proposal_artifact(
        payload,
        expected_freeze=freeze,
        expected_freeze_artifact_sha256=replication_freeze_artifact_sha256,
    )


def verify_replication_proposal_artifact(
    proposal: Mapping[str, Any],
    *,
    expected_freeze: Mapping[str, Any],
    expected_freeze_artifact_sha256: str,
) -> dict[str, Any]:
    """Fail closed on replication ranking support, chronology, and provenance drift."""

    freeze = verify_replication_freeze(expected_freeze)
    value = deepcopy(dict(proposal))
    identity = str(value.pop("replication_proposal_identity_sha256", ""))
    if canonical_sha256(value) != identity:
        raise ValueError("replication proposal identity differs")
    value["replication_proposal_identity_sha256"] = identity
    budget_keys = [_budget_key(value) for value in freeze["budget_levels"]]
    action_ids = [str(value) for value in freeze["action_ids"]]
    expected_methods = {
        MECHANISM_STRATIFIED_METHOD_ID,
        "G2_KBE_1_raw",
        "structural_bottleneck",
        "G2_score_per_cost",
        "projected_ridge",
        "seeded_random",
    }
    contexts = [dict(row) for row in value.get("contexts", ())]
    if (
        value.get("schema_version") != REPLICATION_PROPOSAL_SCHEMA_VERSION
        or value.get("status")
        != "replication_eight_context_proposals_frozen_before_replication_truth"
        or value.get("primary_method_id") != MECHANISM_STRATIFIED_METHOD_ID
        or value.get("replication_freeze_identity_sha256")
        != freeze["replication_freeze_identity_sha256"]
        or value.get("replication_freeze_artifact_sha256")
        != str(expected_freeze_artifact_sha256)
        or value.get("action_ids") != action_ids
        or int(value.get("action_count", -1)) != len(action_ids)
        or int(value.get("analysis_context_count", -1))
        != int(freeze["analysis_context_count"])
        or int(value.get("proposal_fit_reexecution_count", -1)) != 0
        or int(value.get("proposal_state_scoring_reexecution_count", -1)) != 0
        or int(value.get("replication_truth_outcome_read_count", -1)) != 0
        or value.get("formal_replication_truth_outcomes_opened") is not False
        or value.get("all_prior_truth_used_for_method_development") is not True
    ):
        raise ValueError("replication proposal semantics differ")
    observed_contexts: set[str] = set()
    for context in contexts:
        context_id = str(context.get("analysis_context_id", ""))
        rankings = context.get("budget_rankings")
        if (
            not context_id
            or context_id in observed_contexts
            or not isinstance(rankings, Mapping)
            or set(rankings) != set(budget_keys)
        ):
            raise ValueError("replication proposal context or budget support differs")
        observed_contexts.add(context_id)
        for methods in rankings.values():
            if not isinstance(methods, Mapping) or set(methods) != expected_methods:
                raise ValueError("replication proposal method support differs")
            for order in methods.values():
                ids = [str(value) for value in order]
                if len(ids) != len(action_ids) or set(ids) != set(action_ids):
                    raise ValueError("replication proposal action support differs")
    return value


def build_and_write_replication_freeze_and_proposal(
    *,
    repo_root: str | Path,
    freeze_output_path: str | Path,
    proposal_output_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the replication preregistration artifacts from committed budgeted evidence."""

    from .full_state_graph_bank_runner import resolve_git_identity

    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    path = root / protocol_FREEZE_PATH
    _require_head_tracked_exact(root, path)
    protocol = verify_budgeted_ranking_freeze(_load_json(path))
    source_paths = _source_paths(root)
    for path in source_paths.values():
        _require_head_tracked_exact(root, path)
    source_values = {role: _load_json(path) for role, path in source_paths.items()}
    _verify_source_truth_roles(source_values)
    source_hashes = {role: _file_sha256(path) for role, path in source_paths.items()}
    cells = _combined_physical_cells(protocol)
    budgets = sorted(float(value) for value in protocol["budget_level_action_counts"])
    freeze = build_replication_freeze_payload(
        protocol_freeze_identity_sha256=protocol["freeze_identity_sha256"],
        source_artifact_sha256=source_hashes,
        action_ids=protocol["action_ids"],
        physical_cell_ids=[str(row["physical_cell_id"]) for row in cells],
        budget_levels=budgets,
        prior_truth_seed_ranges=_prior_truth_seed_ranges(protocol),
        replication_truth_seed_root=202635000000,
        seed_stride=10000,
        truth_pairs_per_action_cell=1024,
        worker_plan=protocol["selected_truth_worker_plan"],
    )
    freeze = _reseal_freeze(
        freeze,
        source_identity=identity,
        protocol_freeze_artifact_sha256=_file_sha256(path),
        source_artifact_paths=deepcopy(SOURCE_ROLE_PATHS),
    )
    verify_replication_freeze(freeze)
    freeze_path = Path(freeze_output_path)
    if not freeze_path.is_absolute():
        freeze_path = root / freeze_path
    _write_json_atomic(freeze_path, freeze)
    freeze_file_sha256 = _file_sha256(freeze_path)
    proposal = build_replication_proposal_artifact(
        freeze=protocol,
        replication_freeze=freeze,
        development_proposal=source_values["development_proposal"],
        confirmation_proposal=source_values["confirmation_proposal"],
        replication_freeze_artifact_sha256=freeze_file_sha256,
    )
    proposal_path = Path(proposal_output_path)
    if not proposal_path.is_absolute():
        proposal_path = root / proposal_path
    _write_json_atomic(proposal_path, proposal)
    return freeze, proposal


def _seeded_random_distribution(
    *,
    context_truth_rows: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    replicate_count = int(freeze["random_permutation_replicates"])
    seed_root = int(freeze["random_seed_root"])
    metric_ids = [
        PRACTICAL_TOP5_METRIC_ID,
        "ndcg_at_10",
        "selected_action_uplift_regret",
        "oracle_top5_recall_at_10",
    ]
    values = {metric: [] for metric in metric_ids}
    identity_rows = []
    for replicate in range(replicate_count):
        unit_rows = []
        for context_row in context_truth_rows:
            context_id = str(context_row["analysis_context_id"])
            order = build_seeded_random_ranking(
                actions,
                context_id=context_id,
                seed=seed_root + replicate,
            )
            evaluated = evaluate_replication_context_rankings(
                actions=actions,
                truth_rows=context_row["paired_truth_rows"],
                rankings={"seeded_random": order},
                budget_levels=freeze["budget_levels"],
                oracle_top_k=int(freeze["oracle_top_k"]),
                proposal_top_k=int(freeze["proposal_top_k"]),
                practical_tolerance=float(freeze["practical_tolerance_delta_p"]),
            )
            unit_rows.extend(
                {**row, "analysis_context_id": context_id} for row in evaluated
            )
        summary = summarize_replication_metrics(unit_rows)
        random_summary = summary["methods"]["seeded_random"]
        row = {"replicate": replicate}
        for metric in metric_ids:
            observed = float(random_summary[f"mean_{metric}"])
            values[metric].append(observed)
            row[metric] = observed
        identity_rows.append(row)
    return {
        "schema_version": "budgeted-action-ranking-replication-random-v1",
        "replicate_count": replicate_count,
        "seed_root": seed_root,
        "distribution_sha256": canonical_sha256(identity_rows),
        "metrics": {
            metric: {
                "mean": float(np.mean(observed)),
                "standard_deviation": float(np.std(observed)),
                "p05": float(np.quantile(observed, 0.05)),
                "p50": float(np.quantile(observed, 0.50)),
                "p95": float(np.quantile(observed, 0.95)),
            }
            for metric, observed in values.items()
        },
    }


def run_replication_truth_stage(
    *,
    repo_root: str | Path,
    replication_freeze_path: str | Path,
    proposal_path: str | Path,
    runtime_root: str | Path,
    tracked_output_path: str | Path,
) -> dict[str, Any]:
    """Run or resume the one-look four-cell, eight-context replication truth wave."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity,
        resolve_git_identity,
    )
    from .prospective_design_runner import (
        build_paired_truth_rows,
        recensor_action_success,
    )

    root = Path(repo_root).resolve()
    path = root / protocol_FREEZE_PATH
    freeze_path = Path(replication_freeze_path)
    proposal_file = Path(proposal_path)
    if not freeze_path.is_absolute():
        freeze_path = root / freeze_path
    if not proposal_file.is_absolute():
        proposal_file = root / proposal_file
    for path in (path, freeze_path, proposal_file):
        _require_head_tracked_exact(root, path)
    identity = resolve_git_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("replication truth requires exclusive formal execution")
    protocol = verify_budgeted_ranking_freeze(_load_json(path))
    freeze = verify_replication_freeze(_load_json(freeze_path))
    proposal = verify_replication_proposal_artifact(
        _load_json(proposal_file),
        expected_freeze=freeze,
        expected_freeze_artifact_sha256=_file_sha256(freeze_path),
    )
    if (
        proposal["replication_freeze_identity_sha256"]
        != freeze["replication_freeze_identity_sha256"]
    ):
        raise ValueError("replication proposal and freeze identities differ")
    cells = _combined_physical_cells(protocol)
    contexts = _combined_contexts(protocol)
    if [str(row["physical_cell_id"]) for row in cells] != freeze["physical_cell_ids"]:
        raise ValueError("replication physical cell order differs from the freeze")
    actions = [deepcopy(dict(row)) for row in protocol["actions"]]
    base_seed_by_cell = {
        str(row["physical_cell_id"]): int(row["base_seed"])
        for row in freeze["truth_seed_ranges"]
    }
    pair_count = int(freeze["truth_pairs_per_action_cell"])
    matrix = run_paired_action_matrix(
        physical_cells=cells,
        actions=actions,
        base_seed_by_cell=base_seed_by_cell,
        n_pairs=pair_count,
        worker_plan=freeze["selected_truth_worker_plan"],
        raw_root=Path(runtime_root) / REPLICATION_ID / "raw_action_matrix",
        matrix_identity_sha256=canonical_sha256(
            {
                "source_commit": identity["source_commit"],
                "protocol_freeze_identity_sha256": protocol["freeze_identity_sha256"],
                "replication_freeze_identity_sha256": freeze[
                    "replication_freeze_identity_sha256"
                ],
                "proposal_artifact_sha256": _file_sha256(proposal_file),
                "replication_id": REPLICATION_ID,
            }
        ),
    )
    runtime_rows = [
        build_budgeted_runtime_row(
            stage_id="paired_truth",
            partition_id="independent_seed_replication",
            context_id="all_four_physical_cells",
            budget_level=max(float(value) for value in freeze["budget_levels"]),
            catalog_action_count=len(actions),
            evaluated_action_count=len(actions),
            proposal_path_count=0,
            truth_pair_count=pair_count,
            action_state_count=0,
            worker_contract=freeze["selected_truth_worker_plan"],
            wall_seconds=float(matrix["wall_seconds"]),
        )
    ]
    proposal_by_context = {
        str(row["analysis_context_id"]): dict(row) for row in proposal["contexts"]
    }
    context_truth_rows = []
    context_budget_rows = []
    for context in contexts:
        context_id = str(context["analysis_context_id"])
        cell_id = str(context["physical_cell_id"])
        success = recensor_action_success(
            matrix["arrays_by_cell"][cell_id],
            due_shift_min=float(context["due_shift_min"]),
        )
        seeds = np.arange(
            base_seed_by_cell[cell_id],
            base_seed_by_cell[cell_id] + pair_count,
            dtype="<i8",
        )
        seed_sha256 = hashlib.sha256(seeds.tobytes()).hexdigest()
        paired_rows = build_paired_truth_rows(
            success,
            actions=actions,
            seed_vector_sha256=seed_sha256,
        )
        proposal_context = proposal_by_context[context_id]
        budget_results = []
        for budget in freeze["budget_levels"]:
            started = time.perf_counter()
            rankings = proposal_context["budget_rankings"][_budget_key(float(budget))]
            evaluated = evaluate_replication_context_rankings(
                actions=actions,
                truth_rows=paired_rows,
                rankings=rankings,
                budget_levels=[float(budget)],
                oracle_top_k=int(freeze["oracle_top_k"]),
                proposal_top_k=int(freeze["proposal_top_k"]),
                practical_tolerance=float(freeze["practical_tolerance_delta_p"]),
            )[0]
            analysis_seconds = time.perf_counter() - started
            row = {
                **evaluated,
                "analysis_context_id": context_id,
                "physical_cell_id": cell_id,
                "due_shift_min": float(context["due_shift_min"]),
                "source_budgeted_partition": context["source_budgeted_partition"],
            }
            budget_results.append(row)
            context_budget_rows.append(row)
            runtime_rows.append(
                build_budgeted_runtime_row(
                    stage_id="analysis",
                    partition_id="independent_seed_replication",
                    context_id=context_id,
                    budget_level=float(budget),
                    catalog_action_count=len(actions),
                    evaluated_action_count=int(row["evaluated_action_count"]),
                    proposal_path_count=0,
                    truth_pair_count=pair_count,
                    action_state_count=0,
                    worker_contract={"worker_slots": 1},
                    wall_seconds=analysis_seconds,
                )
            )
        context_truth_rows.append(
            {
                "analysis_context_id": context_id,
                "physical_cell_id": cell_id,
                "due_shift_min": float(context["due_shift_min"]),
                "source_budgeted_partition": context["source_budgeted_partition"],
                "truth_seed_vector_sha256": seed_sha256,
                "paired_truth_rows": paired_rows,
                "budget_results": budget_results,
            }
        )
    summary = summarize_replication_metrics(context_budget_rows)
    random_distribution = _seeded_random_distribution(
        context_truth_rows=context_truth_rows,
        actions=actions,
        freeze=freeze,
    )
    random_p95 = {
        metric: float(random_distribution["metrics"][metric]["p95"])
        for metric in freeze["gate_contract"][
            "must_exceed_seeded_random_95_percentile_for"
        ]
    }
    gate = evaluate_replication_gate(
        summary,
        primary_method_id=MECHANISM_STRATIFIED_METHOD_ID,
        gate_contract=freeze["gate_contract"],
        seeded_random_95_percentiles=random_p95,
    )
    payload = {
        "schema_version": REPLICATION_TRUTH_SCHEMA_VERSION,
        "status": "replication_independent_seed_replication_complete",
        "replication_id": REPLICATION_ID,
        "evidence_role": "independent_seed_replication_on_previously_studied_contexts",
        "source_identity": identity,
        "process_exclusivity_audit": process,
        "protocol_freeze_identity_sha256": protocol["freeze_identity_sha256"],
        "replication_freeze_identity_sha256": freeze[
            "replication_freeze_identity_sha256"
        ],
        "replication_freeze_artifact_sha256": _file_sha256(freeze_path),
        "replication_proposal_identity_sha256": proposal[
            "replication_proposal_identity_sha256"
        ],
        "replication_proposal_artifact_sha256": _file_sha256(proposal_file),
        "source_artifact_sha256": deepcopy(freeze["source_artifact_sha256"]),
        "original_confirmation_retained_as_negative_evidence": True,
        "original_confirmation_reused_as_unseen_evidence": False,
        "primary_method_id": MECHANISM_STRATIFIED_METHOD_ID,
        "action_count": len(actions),
        "physical_cell_count": len(cells),
        "analysis_context_count": len(contexts),
        "truth_pairs_per_action_cell": pair_count,
        "truth_action_path_count": len(cells) * len(actions) * pair_count,
        "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
        "matrix_action_results": matrix["action_results"],
        "contexts": context_truth_rows,
        "replication_summary": summary,
        "seeded_random_distribution": random_distribution,
        "gate": gate,
        "runtime_rows": runtime_rows,
        "truth_parallel_wall_seconds": float(matrix["wall_seconds"]),
        "selected_truth_worker_plan": deepcopy(freeze["selected_truth_worker_plan"]),
        "replication_fixed_look_count": 1,
        "adaptive_sample_size_count": 0,
        "cell_replacement_count": 0,
        "fit_reexecution_count": 0,
        "proposal_state_scoring_reexecution_count": 0,
        "post_replication_truth_retuning_allowed": False,
        "all_negative_and_unresolved_results_retained": True,
        "claim_boundary": deepcopy(freeze["claim_boundary"]),
    }
    output = Path(tracked_output_path)
    if not output.is_absolute():
        output = root / output
    _write_json_atomic(output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze-proposal")
    freeze_parser.add_argument("--repo-root", required=True)
    freeze_parser.add_argument("--freeze-output", required=True)
    freeze_parser.add_argument("--proposal-output", required=True)
    truth_parser = subparsers.add_parser("truth")
    truth_parser.add_argument("--repo-root", required=True)
    truth_parser.add_argument("--replication-freeze", required=True)
    truth_parser.add_argument("--proposal", required=True)
    truth_parser.add_argument("--runtime-root", required=True)
    truth_parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze-proposal":
        freeze, proposal = build_and_write_replication_freeze_and_proposal(
            repo_root=args.repo_root,
            freeze_output_path=args.freeze_output,
            proposal_output_path=args.proposal_output,
        )
        print(
            json.dumps(
                {
                    "replication_freeze_identity_sha256": freeze[
                        "replication_freeze_identity_sha256"
                    ],
                    "replication_proposal_identity_sha256": proposal[
                        "replication_proposal_identity_sha256"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    truth = run_replication_truth_stage(
        repo_root=args.repo_root,
        replication_freeze_path=args.replication_freeze,
        proposal_path=args.proposal,
        runtime_root=args.runtime_root,
        tracked_output_path=args.output,
    )
    print(
        json.dumps(
            {
                "status": truth["status"],
                "gate": truth["gate"],
                "truth_parallel_wall_seconds": truth["truth_parallel_wall_seconds"],
                "matrix_scientific_result_sha256": truth[
                    "matrix_scientific_result_sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
