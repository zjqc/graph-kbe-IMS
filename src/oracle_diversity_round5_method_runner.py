"""Method-development and fixed-look confirmation stages for oracle round5."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from . import oracle_diversity_runner as runner_v1
from . import oracle_diversity_round5_runner as runner_round5
from .engineering_action_catalog import canonical_sha256
from .oracle_diversity_round5 import (
    build_seeded_random_round5_distribution,
    compare_round5_replication,
    evaluate_round5_context_set,
    evaluate_round5_method,
    file_sha256,
)

PRIMARY_METHOD_ID = "G2_KBE_1"
METHOD_IDS = tuple(runner_v1._oracle_METHOD_IDS)
PRIMARY_BUDGET_KEY = "1"


def method_stage_roots(
    protocol: Mapping[str, Any], *, repo_root: str | Path
) -> dict[str, Path]:
    paths = runner_round5.round5_stage_roots(protocol, repo_root=repo_root)
    result = paths["result_base"]
    runtime = paths["runtime_base"]
    paths.update(
        {
            "method_result": result / "method_development",
            "method_proposal_result": result
            / "method_development"
            / "proposal",
            "method_truth_result": result / "method_development" / "truth",
            "method_runtime": runtime / "method_development",
            "method_proposal_runtime": runtime / "method_development" / "proposal",
            "method_truth_runtime": runtime
            / "method_development"
            / "truth"
            / "raw_action_matrix",
            "method_freeze_result": result / "method_freeze",
            "method_freeze": result / "method_freeze" / "method_freeze.json",
            "confirmation_result": result / "confirmation",
            "confirmation_proposal_result": result
            / "confirmation"
            / "proposal",
            "confirmation_truth_result": result / "confirmation" / "truth",
            "confirmation_analysis_result": result
            / "confirmation"
            / "analysis",
            "confirmation_runtime": runtime / "confirmation",
            "confirmation_proposal_runtime": runtime / "confirmation" / "proposal",
            "confirmation_truth_runtime": runtime
            / "confirmation"
            / "truth"
            / "raw_action_matrix",
            "publication_result": result / "publication",
        }
    )
    return paths


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"oracle round5 JSON object required: {path}")
    return deepcopy(dict(value))


def _load_identified(path: Path, *, identity_field: str) -> dict[str, Any]:
    return runner_round5._load_identified_payload(path, identity_field=identity_field)


def _write_identified(
    path: Path, payload: Mapping[str, Any], *, identity_field: str
) -> dict[str, Any]:
    return runner_round5._write_authenticated(path, payload, identity_field=identity_field)


def _seed_manifest(
    *,
    stage_id: str,
    unit_ids: Sequence[str],
    seed_root: int,
    seed_stride: int,
    n_values: int,
) -> dict[str, Any]:
    return runner_v1._seed_vector_manifest(
        stage_id=stage_id,
        unit_ids=unit_ids,
        seed_root=seed_root,
        seed_stride=seed_stride,
        n_values=n_values,
    )


def _compatibility_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(protocol))
    sampling = deepcopy(dict(value["sampling"]))
    counts = dict(sampling["pairs_per_action_cell"])
    sampling["proposal_paths_per_context"] = int(counts["method_proposal"])
    value["sampling"] = sampling
    return value


def _proposal_context_rows(
    *,
    protocol: Mapping[str, Any],
    repo_root: Path,
    context_freeze: Mapping[str, Any],
) -> list[dict[str, Any]]:
    frozen = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in context_freeze.get("selected_contexts", ())
    }
    fixed = runner_round5.build_round5_fixed_contexts(protocol, repo_root=repo_root)
    cells = {
        str(row["physical_cell_id"]): deepcopy(dict(row))
        for row in runner_round5.build_round5_physical_cells(protocol, repo_root=repo_root)
    }
    if len(frozen) != 8 or {str(row["analysis_context_id"]) for row in fixed} != set(
        frozen
    ):
        raise ValueError("oracle round5 proposal context support differs")
    rows = []
    for context in sorted(fixed, key=lambda row: str(row["analysis_context_id"])):
        context_id = str(context["analysis_context_id"])
        frozen_row = frozen[context_id]
        if str(context["physical_cell_id"]) != str(
            frozen_row["physical_cell_id"]
        ) or float(context["due_shift_min"]) != float(frozen_row["due_shift_min"]):
            raise ValueError("oracle round5 proposal context binding differs")
        cell = cells[str(context["physical_cell_id"])]
        parameters = dict(cell.get("parameters", {}))
        buffer_capacity = int(parameters.get("buffer_capacity", 0))
        rows.append(
            {
                "analysis_context_id": context_id,
                "physical_cell_id": str(context["physical_cell_id"]),
                "due_shift_min": float(context["due_shift_min"]),
                "g_process_time_multiplier": float(
                    parameters.get(
                        "g_process_time_multiplier",
                        parameters.get("process_time_multiplier", 1.0),
                    )
                ),
                "transport_time_multiplier": float(
                    parameters.get("transport_time_multiplier", 1.0)
                ),
                "g_input_buffer_capacity": buffer_capacity,
                "d_output_buffer_capacity": buffer_capacity,
                "proposal_config": deepcopy(dict(context["proposal_config"])),
                "proposal_config_sha256": str(context["proposal_config_sha256"]),
            }
        )
    return rows


def _validate_context_freeze(
    *,
    root: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> dict[str, Any]:
    runner_round5.verify_tracked_file_at_head(root, paths["context_freeze"])
    freeze = _load_identified(
        paths["context_freeze"], identity_field="context_freeze_sha256"
    )
    rows = [deepcopy(dict(row)) for row in freeze.get("selected_contexts", ())]
    verdict = evaluate_round5_context_set(rows, gate=protocol["context_gate"])
    if (
        freeze.get("status") != "frozen_round5_mechanism_diverse_contexts"
        or freeze.get("protocol_sha256") != canonical_sha256(protocol)
        or freeze.get("truth_oracle_semantics")
        != "winning_mechanism_family_with_practical_action_set"
        or freeze.get("buffer_monotonicity_claimed") is not False
        or freeze.get("manuscript_replacement_authorized") is not False
        or verdict.get("eligible") is not True
        or verdict.get("family_counts") != {"machine": 4, "transport": 4}
    ):
        raise ValueError("oracle round5 tracked context freeze differs")
    stage_b_path = paths["stage_b_assess_result"] / "stage_b_verdict.json"
    runner_round5.verify_tracked_file_at_head(root, stage_b_path)
    stage_b = _load_identified(stage_b_path, identity_field="stage_b_verdict_sha256")
    if stage_b.get("status") != "qualified_stage_b" or stage_b.get(
        "stage_b_verdict_sha256"
    ) != freeze.get("stage_b_verdict_sha256"):
        raise ValueError("oracle round5 context-freeze Stage B binding differs")
    return freeze


def _load_current_inputs(
    *, repo_root: str | Path, protocol_path: str | Path
) -> tuple[
    Path,
    Path,
    dict[str, Any],
    dict[str, Path],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    root, resolved, protocol, _ = runner_round5._load_protocol(repo_root, protocol_path)
    paths = method_stage_roots(protocol, repo_root=root)
    freeze = _validate_context_freeze(root=root, protocol=protocol, paths=paths)
    contexts = _proposal_context_rows(
        protocol=protocol, repo_root=root, context_freeze=freeze
    )
    source = runner_round5.verify_round5_formal_source_at_head(
        root, protocol_path=resolved, protocol=protocol
    )
    return root, resolved, protocol, paths, freeze, contexts, source


def _resolve_model_dir(
    *, root: Path, protocol: Mapping[str, Any], supplied: str | Path | None
) -> Path:
    if supplied is not None:
        path = Path(supplied)
        if not path.is_absolute():
            path = root / path
    else:
        graph_path = root / str(protocol["sources"]["graph_protocol_path"])
        graph = _load_json(graph_path)
        relative = str(
            dict(graph.get("validation_freeze", {})).get(
                "development_model_directory", ""
            )
        )
        if not relative:
            raise ValueError("oracle round5 graph protocol lacks its frozen model directory")
        path = root / relative
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"oracle round5 frozen model directory is missing: {path}")
    return path


def _validate_proposal_artifact(
    artifact: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    context_freeze: Mapping[str, Any],
    partition_id: str,
    action_ids: Sequence[str],
    primary_action_ids: Sequence[str],
    expected_method_freeze_sha256: str | None,
) -> dict[str, Any]:
    value = deepcopy(dict(artifact))
    expected_status = (
        "development_proposals_frozen_before_method_truth"
        if partition_id == "development"
        else "confirmation_proposals_frozen_before_confirmation_truth"
    )
    if partition_id not in {"development", "confirmation"}:
        raise ValueError("oracle round5 proposal partition differs")
    context_ids = sorted(
        str(row["analysis_context_id"]) for row in context_freeze["selected_contexts"]
    )
    expected_contexts = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in context_freeze["selected_contexts"]
    }
    expected_actions = [str(action_id) for action_id in action_ids]
    expected_primary_actions = [str(action_id) for action_id in primary_action_ids]
    observed_contexts = [deepcopy(dict(row)) for row in value.get("contexts", ())]
    seed_key = (
        "method_proposal" if partition_id == "development" else "confirmation_proposal"
    )
    expected_seeds = _seed_manifest(
        stage_id=f"round5_{partition_id}_proposal",
        unit_ids=context_ids,
        seed_root=int(protocol["sampling"]["seed_roots"][seed_key]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(protocol["sampling"]["pairs_per_action_cell"][seed_key]),
    )
    expected_seed_by_context = {
        str(row["unit_id"]): deepcopy(dict(row)) for row in expected_seeds["rows"]
    }
    observed_method_freeze = value.get("method_freeze_sha256")
    if expected_method_freeze_sha256 is None:
        method_binding_valid = (
            observed_method_freeze is None
            and value.get("method_freeze_file_sha256") is None
        )
    else:
        method_binding_valid = (
            observed_method_freeze
            == runner_v1._require_sha256(
                expected_method_freeze_sha256,
                name="expected oracle round5 method freeze",
            )
            and len(str(value.get("method_freeze_file_sha256", ""))) == 64
        )
    if (
        value.get("schema_version") != "oracle-round5-proposal-artifact-v1"
        or value.get("status") != expected_status
        or value.get("partition_id") != partition_id
        or len(str(value.get("source_commit", ""))) != 40
        or any(
            character not in "0123456789abcdef"
            for character in str(value.get("source_commit", "")).lower()
        )
        or value.get("protocol_sha256") != canonical_sha256(protocol)
        or value.get("context_freeze_sha256")
        != context_freeze.get("context_freeze_sha256")
        or value.get("primary_method_id") != PRIMARY_METHOD_ID
        or len(expected_actions) != 52
        or len(set(expected_actions)) != 52
        or "no_action" not in expected_actions
        or value.get("action_ids") != expected_actions
        or int(value.get("action_count", 0)) != 52
        or len(expected_primary_actions) != 18
        or len(set(expected_primary_actions)) != 18
        or not set(expected_primary_actions).issubset(expected_actions)
        or value.get("primary_action_ids") != expected_primary_actions
        or int(value.get("primary_action_count", 0)) != 18
        or int(value.get("context_count", 0)) != 8
        or [str(row.get("analysis_context_id", "")) for row in observed_contexts]
        != context_ids
        or int(value.get("proposal_path_count", 0))
        != int(protocol["sampling"]["pairs_per_action_cell"][seed_key])
        or int(value.get("exact_closure_worker_slots", 0))
        != int(protocol["runtime"]["truth_worker_plan"]["outer_action_units"])
        or not method_binding_valid
        or value.get("truth_outcome_read_count") != 0
        or value.get("training_fit_count") != 0
        or int(value.get("scoring_reexecution_count", 0)) != 1
        or value.get("method_truth_opened") is not False
        or value.get("confirmation_truth_opened") is not False
        or value.get("manuscript_replacement_authorized") is not False
    ):
        raise ValueError("oracle round5 proposal artifact differs")
    if (
        value.get("seed_manifest") != expected_seeds
        or value.get("seed_manifest_sha256") != expected_seeds["seed_manifest_sha256"]
    ):
        raise ValueError("oracle round5 proposal seed manifest differs")
    for field in (
        "formal_source_audit_sha256",
        "protocol_file_sha256",
        "context_freeze_file_sha256",
        "ranking_protocol_file_sha256",
    ):
        runner_v1._require_sha256(value.get(field), name=f"oracle round5 proposal {field}")
    for row in observed_contexts:
        context_id = str(row["analysis_context_id"])
        expected_context = expected_contexts[context_id]
        if str(row.get("physical_cell_id", "")) != str(
            expected_context.get("physical_cell_id", "")
        ) or float(row.get("due_shift_min", float("nan"))) != float(
            expected_context.get("due_shift_min", float("nan"))
        ):
            raise ValueError("oracle round5 proposal context binding differs")
        for field in (
            "proposal_config_sha256",
            "proposal_seed_vector_sha256",
            "proposal_state_bank_manifest_sha256",
        ):
            runner_v1._require_sha256(row.get(field), name=f"oracle round5 proposal {field}")
        if (
            row.get("proposal_seed_vector_sha256")
            != expected_seed_by_context[context_id]["seed_vector_sha256"]
        ):
            raise ValueError("oracle round5 proposal seed manifest differs")
        proposal_rows = [
            deepcopy(dict(proposal_row))
            for proposal_row in row.get("proposal_rows", ())
        ]
        runner_v1._reject_proposal_outcome_fields(
            proposal_rows,
            path=f"contexts[{context_id}].proposal_rows",
        )
        if [
            str(item.get("action_id", "")) for item in proposal_rows
        ] != expected_actions:
            raise ValueError("oracle round5 proposal row action support differs")
        for proposal_row in proposal_rows:
            scores = proposal_row.get("proposal_scores")
            if not isinstance(scores, Mapping) or set(scores) != {
                "G2_KBE_1",
                "projected_ridge",
                "RA_G2_025",
            }:
                raise ValueError("oracle round5 proposal score support differs")
            if not all(np.isfinite(float(score)) for score in scores.values()):
                raise ValueError("oracle round5 proposal scores must be finite")
        ranking = dict(row.get("ranking_candidates", {}))
        if (
            ranking.get("schema_version") != "oracle-diversity-ranking-candidates-v1"
            or ranking.get("analysis_context_id") != context_id
            or ranking.get("iteration_id") != "i0"
            or ranking.get("primary_method_id") != PRIMARY_METHOD_ID
            or int(ranking.get("truth_outcome_read_count", -1)) != 0
            or int(ranking.get("training_fit_count", -1)) != 0
        ):
            raise ValueError("oracle round5 proposal ranking chronology differs")
        full_rankings = dict(ranking.get("full_support_rankings", {}))
        budget_rankings = dict(ranking.get("budget_rankings", {}))
        if set(full_rankings) != set(METHOD_IDS) or set(budget_rankings) != {
            "0.5",
            "1",
            "1.5",
            "2",
            "2.5",
        }:
            raise ValueError("oracle round5 proposal ranking support differs")
        for methods in [full_rankings, *budget_rankings.values()]:
            if set(methods) != set(METHOD_IDS) or any(
                len(order) != 52 or set(order) != set(expected_actions)
                for order in methods.values()
            ):
                raise ValueError("oracle round5 proposal ranking action support differs")
    model_hashes = dict(value.get("model_and_predictor_sha256", {}))
    if not model_hashes:
        raise ValueError("oracle round5 proposal model hashes are absent")
    for key, digest in model_hashes.items():
        runner_v1._require_sha256(digest, name=f"oracle round5 proposal model {key}")
    return value


def _run_proposals(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    partition_id: str,
    development_model_dir: str | Path | None,
    device: str,
) -> dict[str, Any]:
    (
        root,
        resolved,
        protocol,
        paths,
        context_freeze,
        contexts,
        source,
    ) = _load_current_inputs(repo_root=repo_root, protocol_path=protocol_path)
    support = runner_round5.compile_round5_primary_action_support(protocol, repo_root=root)
    full_actions = [deepcopy(dict(row)) for row in support["full_actions"]]
    primary_actions = [deepcopy(dict(row)) for row in support["primary_actions"]]
    action_ids = [str(row["action_id"]) for row in full_actions]
    if len(full_actions) != 52 or len(primary_actions) != 18:
        raise ValueError("oracle round5 proposal action support differs")
    if partition_id == "development":
        stage_result = paths["method_proposal_result"]
        stage_runtime = paths["method_proposal_runtime"]
        seed_key = "method_proposal"
        status = "development_proposals_frozen_before_method_truth"
        method_freeze = None
    elif partition_id == "confirmation":
        stage_result = paths["confirmation_proposal_result"]
        stage_runtime = paths["confirmation_proposal_runtime"]
        seed_key = "confirmation_proposal"
        status = "confirmation_proposals_frozen_before_confirmation_truth"
        method_chain = _load_and_validate_method_freeze(
            root=root,
            protocol=protocol,
            paths=paths,
            context_freeze=context_freeze,
        )
        method_freeze = method_chain["freeze"]
    else:
        raise ValueError("oracle round5 proposal partition differs")
    output_path = stage_result / "proposal_artifact.json"
    if output_path.is_file():
        artifact = _load_identified(
            output_path, identity_field="proposal_artifact_sha256"
        )
        return _validate_proposal_artifact(
            artifact,
            protocol=protocol,
            context_freeze=context_freeze,
            partition_id=partition_id,
            action_ids=action_ids,
            primary_action_ids=[str(row["action_id"]) for row in primary_actions],
            expected_method_freeze_sha256=(
                None
                if method_freeze is None
                else str(method_freeze["method_freeze_sha256"])
            ),
        )
    counts = dict(protocol["sampling"]["pairs_per_action_cell"])
    roots = dict(protocol["sampling"]["seed_roots"])
    seed_manifest = _seed_manifest(
        stage_id=f"round5_{partition_id}_proposal",
        unit_ids=[str(row["analysis_context_id"]) for row in contexts],
        seed_root=int(roots[seed_key]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(counts[seed_key]),
    )
    model_dir = _resolve_model_dir(
        root=root, protocol=protocol, supplied=development_model_dir
    )
    ranking_protocol, ranking_path = runner_v1._load_ranking_protocol(root)
    command = {
        "stage": f"{partition_id}-proposals-round5",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_sha256": context_freeze["context_freeze_sha256"],
        "seed_manifest_sha256": seed_manifest["seed_manifest_sha256"],
        "development_model_dir": str(model_dir),
        "device": str(device),
    }
    launch = runner_round5._truth_launch_audit(root, protocol=protocol)
    with runner_round5.runner_round2.round2_truth_host_lease(
        repo_root=root, stage_id=f"oracle-round5-{partition_id}-proposals"
    ) as lease:
        runner_round5.initialize_stage_run(stage_result, command=command)
        source_artifact = _write_identified(
            stage_result / "formal_source_audit.json",
            source,
            identity_field="formal_source_audit_sha256",
        )
        _write_identified(
            stage_result / "runtime_environment.json",
            runner_round5.build_runtime_environment_manifest(),
            identity_field="runtime_environment_sha256",
        )
        _write_identified(
            stage_result / "launch_audit.json",
            {**launch, "host_truth_lease": deepcopy(dict(lease))},
            identity_field="launch_audit_sha256",
        )
        runner_round5.append_stage_event(
            stage_result, {"event": f"{partition_id}_proposal_started"}
        )
        scored = runner_v1.score_oracle_proposal_contexts(
            repo_root=root,
            protocol=_compatibility_protocol(protocol),
            ranking_protocol=ranking_protocol,
            contexts=contexts,
            actions=full_actions,
            seed_manifest=seed_manifest,
            runtime_root=stage_runtime,
            development_model_dir=model_dir,
            device=str(device),
            partition_id=partition_id,
            iteration_id="i0",
            source_commit=str(source["source_commit"]),
            require_clean_wt=False,
            exact_closure_worker_slots=int(
                protocol["runtime"]["truth_worker_plan"]["outer_action_units"]
            ),
        )
    if method_freeze is not None and scored[
        "model_and_predictor_sha256"
    ] != method_freeze.get("model_and_predictor_sha256"):
        raise ValueError("oracle round5 confirmation proposal model identity differs")
    payload = {
        "schema_version": "oracle-round5-proposal-artifact-v1",
        "status": status,
        "partition_id": partition_id,
        "source_commit": source["source_commit"],
        "formal_source_audit_sha256": source_artifact["formal_source_audit_sha256"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_file_sha256": file_sha256(resolved),
        "context_freeze_file_sha256": file_sha256(paths["context_freeze"]),
        "context_freeze_sha256": context_freeze["context_freeze_sha256"],
        "method_freeze_file_sha256": (
            None if method_freeze is None else file_sha256(paths["method_freeze"])
        ),
        "method_freeze_sha256": (
            None if method_freeze is None else method_freeze["method_freeze_sha256"]
        ),
        "ranking_protocol_file_sha256": file_sha256(ranking_path),
        "seed_manifest": seed_manifest,
        "seed_manifest_sha256": seed_manifest["seed_manifest_sha256"],
        "proposal_path_count": int(counts[seed_key]),
        "context_count": 8,
        "action_count": len(full_actions),
        "action_ids": action_ids,
        "primary_action_count": len(primary_actions),
        "primary_action_ids": [str(row["action_id"]) for row in primary_actions],
        "primary_method_id": PRIMARY_METHOD_ID,
        "contexts": scored["contexts"],
        "model_preflight": scored["model_preflight"],
        "model_and_predictor_sha256": scored["model_and_predictor_sha256"],
        "runtime_rows": scored["runtime_rows"],
        "state_bank_worker_slots": scored["state_bank_worker_slots"],
        "exact_closure_worker_slots": scored["exact_closure_worker_slots"],
        "gpu_device": scored["gpu_device"],
        "truth_outcome_read_count": 0,
        "training_fit_count": 0,
        "scoring_reexecution_count": 1,
        "method_truth_opened": False,
        "confirmation_truth_opened": False,
        "manuscript_replacement_authorized": False,
    }
    artifact = _write_identified(
        output_path, payload, identity_field="proposal_artifact_sha256"
    )
    _validate_proposal_artifact(
        artifact,
        protocol=protocol,
        context_freeze=context_freeze,
        partition_id=partition_id,
        action_ids=action_ids,
        primary_action_ids=[str(row["action_id"]) for row in primary_actions],
        expected_method_freeze_sha256=(
            None
            if method_freeze is None
            else str(method_freeze["method_freeze_sha256"])
        ),
    )
    runner_round5.append_stage_event(
        stage_result,
        {
            "event": f"{partition_id}_proposal_complete",
            "proposal_artifact_sha256": artifact["proposal_artifact_sha256"],
        },
    )
    return artifact


def run_method_proposals_round5(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    development_model_dir: str | Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    return _run_proposals(
        repo_root=repo_root,
        protocol_path=protocol_path,
        partition_id="development",
        development_model_dir=development_model_dir,
        device=device,
    )


def run_confirmation_proposals_round5(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    development_model_dir: str | Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    return _run_proposals(
        repo_root=repo_root,
        protocol_path=protocol_path,
        partition_id="confirmation",
        development_model_dir=development_model_dir,
        device=device,
    )


def _truth_partition_contract(
    protocol: Mapping[str, Any], partition_id: str
) -> tuple[str, str, int]:
    counts = dict(protocol["sampling"]["pairs_per_action_cell"])
    if partition_id == "development":
        return "method_dev_round5_method_truth", "method_truth", int(counts["method_truth"])
    if partition_id == "confirmation":
        return (
            "confirmation_truth_look1",
            "confirmation_truth",
            int(counts["confirmation_truth"]),
        )
    raise ValueError("oracle round5 truth partition differs")


def validate_round5_truth_matrix_summary(
    summary: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    partition_id: str,
    proposal_file_sha256: str,
    method_freeze_file_sha256: str | None,
) -> dict[str, Any]:
    """Validate a saved method/confirmation matrix without reopening truth."""

    value = deepcopy(dict(summary))
    stage_id, _seed_key, n_pairs = _truth_partition_contract(protocol, partition_id)
    expected_look = 0 if partition_id == "development" else 1
    expected_freeze = (
        None if partition_id == "development" else str(method_freeze_file_sha256)
    )
    if (
        value.get("schema_version") != "budgeted-action-matrix-v1"
        or value.get("status") != "complete"
        or value.get("partition_id") != partition_id
        or value.get("stage_id") != stage_id
        or value.get("protocol_sha256") != canonical_sha256(protocol)
        or int(value.get("action_count", 0)) != 18
        or int(value.get("physical_cell_count", 0)) != 4
        or int(value.get("n_pairs_per_action_cell", 0)) != n_pairs
        or value.get("proposal_file_sha256") != str(proposal_file_sha256)
        or value.get("method_freeze_file_sha256") != expected_freeze
        or int(value.get("fixed_look_count", -1)) != expected_look
        or value.get("adaptive_sample_size_used") is not False
        or value.get("manuscript_replacement_authorized") is not False
        or len(str(value.get("source_commit", ""))) != 40
        or len(str(value.get("matrix_identity_sha256", ""))) != 64
        or len(str(value.get("scientific_result_sha256", ""))) != 64
    ):
        raise ValueError("oracle round5 truth matrix summary differs")
    return value


def validate_round5_method_freeze(
    freeze: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    context_freeze: Mapping[str, Any],
    proposal: Mapping[str, Any],
    truth_artifact: Mapping[str, Any],
    evaluation_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the fixed method before any confirmation-stage work."""

    value = deepcopy(dict(freeze))
    selected_contexts = [
        deepcopy(dict(row)) for row in context_freeze.get("selected_contexts", ())
    ]
    context_ids = sorted(
        str(row.get("analysis_context_id", "")) for row in selected_contexts
    )
    cell_ids = sorted(
        {str(row.get("physical_cell_id", "")) for row in selected_contexts}
    )
    counts = dict(protocol["sampling"]["pairs_per_action_cell"])
    roots = dict(protocol["sampling"]["seed_roots"])
    expected_proposal_seeds = _seed_manifest(
        stage_id="round5_confirmation_proposal",
        unit_ids=context_ids,
        seed_root=int(roots["confirmation_proposal"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(counts["confirmation_proposal"]),
    )
    expected_truth_seeds = _seed_manifest(
        stage_id="round5_confirmation_truth",
        unit_ids=cell_ids,
        seed_root=int(roots["confirmation_truth"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(counts["confirmation_truth"]),
    )
    if (
        value.get("schema_version") != "oracle-round5-method-freeze-v1"
        or value.get("status") != "method_frozen_before_confirmation"
        or len(str(value.get("source_commit", ""))) != 40
        or value.get("protocol_sha256") != canonical_sha256(protocol)
        or value.get("context_freeze_sha256")
        != context_freeze.get("context_freeze_sha256")
        or value.get("method_id") != PRIMARY_METHOD_ID
        or value.get("hyperparameters") != {"ranking_policy": "raw_G2_KBE_1"}
        or value.get("model_and_predictor_sha256")
        != proposal.get("model_and_predictor_sha256")
        or value.get("development_proposal_sha256")
        != proposal.get("proposal_artifact_sha256")
        or value.get("development_truth_sha256")
        != truth_artifact.get("truth_artifact_sha256")
        or value.get("development_evaluation_sha256")
        != evaluation_artifact.get("method_evaluation_sha256")
        or evaluation_artifact.get("passed") is not True
        or value.get("gate_thresholds") != dict(protocol["method_gate"])
        or len(context_ids) != 8
        or len(set(context_ids)) != 8
        or len(cell_ids) != 4
        or value.get("confirmation_proposal_seed_manifest") != expected_proposal_seeds
        or value.get("confirmation_proposal_seed_manifest_sha256")
        != expected_proposal_seeds["seed_manifest_sha256"]
        or value.get("confirmation_truth_seed_manifest") != expected_truth_seeds
        or value.get("confirmation_truth_seed_manifest_sha256")
        != expected_truth_seeds["seed_manifest_sha256"]
        or int(value.get("confirmation_fixed_look_count", 0)) != 1
        or int(value.get("confirmation_pairs_per_action_cell", 0))
        != int(protocol["sampling"]["pairs_per_action_cell"]["confirmation_truth"])
        or value.get("confirmation_truth_opened") is not False
        or value.get("context_reselection_allowed") is not False
        or value.get("method_retuning_allowed") is not False
        or value.get("adaptive_sample_size_allowed") is not False
        or value.get("manuscript_replacement_authorized") is not False
    ):
        raise ValueError("oracle round5 method freeze differs")
    return value


def _load_and_validate_method_freeze(
    *,
    root: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
    context_freeze: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load the committed development chain and authenticate its freeze."""

    artifact_paths = {
        "freeze": paths["method_freeze"],
        "proposal": paths["method_proposal_result"] / "proposal_artifact.json",
        "truth": paths["method_truth_result"] / "truth_artifact.json",
        "evaluation": paths["method_truth_result"] / "method_evaluation.json",
    }
    for path in artifact_paths.values():
        runner_round5.verify_tracked_file_at_head(root, path)
    artifacts = {
        "freeze": _load_identified(
            artifact_paths["freeze"], identity_field="method_freeze_sha256"
        ),
        "proposal": _load_identified(
            artifact_paths["proposal"], identity_field="proposal_artifact_sha256"
        ),
        "truth": _load_identified(
            artifact_paths["truth"], identity_field="truth_artifact_sha256"
        ),
        "evaluation": _load_identified(
            artifact_paths["evaluation"], identity_field="method_evaluation_sha256"
        ),
    }
    support = runner_round5.compile_round5_primary_action_support(protocol, repo_root=root)
    _validate_proposal_artifact(
        artifacts["proposal"],
        protocol=protocol,
        context_freeze=context_freeze,
        partition_id="development",
        action_ids=[str(row["action_id"]) for row in support["full_actions"]],
        primary_action_ids=[
            str(row["action_id"]) for row in support["primary_actions"]
        ],
        expected_method_freeze_sha256=None,
    )
    freeze = validate_round5_method_freeze(
        artifacts["freeze"],
        protocol=protocol,
        context_freeze=context_freeze,
        proposal=artifacts["proposal"],
        truth_artifact=artifacts["truth"],
        evaluation_artifact=artifacts["evaluation"],
    )
    file_bindings = {
        "context_freeze_file_sha256": file_sha256(paths["context_freeze"]),
        "development_proposal_file_sha256": file_sha256(artifact_paths["proposal"]),
        "development_truth_file_sha256": file_sha256(artifact_paths["truth"]),
        "development_evaluation_file_sha256": file_sha256(artifact_paths["evaluation"]),
    }
    if any(freeze.get(key) != value for key, value in file_bindings.items()):
        raise ValueError("oracle round5 method freeze file binding differs")
    freeze_source = str(freeze["source_commit"])
    if (
        artifacts["truth"].get("source_commit") != freeze_source
        or artifacts["evaluation"].get("source_commit") != freeze_source
        or artifacts["truth"].get("protocol_sha256") != canonical_sha256(protocol)
        or artifacts["evaluation"].get("protocol_sha256") != canonical_sha256(protocol)
        or artifacts["truth"].get("context_freeze_sha256")
        != context_freeze.get("context_freeze_sha256")
        or artifacts["evaluation"].get("context_freeze_sha256")
        != context_freeze.get("context_freeze_sha256")
        or artifacts["evaluation"].get("proposal_artifact_sha256")
        != artifacts["proposal"].get("proposal_artifact_sha256")
        or artifacts["evaluation"].get("truth_artifact_sha256")
        != artifacts["truth"].get("truth_artifact_sha256")
    ):
        raise ValueError("oracle round5 method freeze development chain differs")
    return artifacts


def execute_round5_method_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    raw_root: str | Path,
    partition_id: str,
    worker_plan: Mapping[str, Any],
    simulation_fn: Callable[..., dict[str, Any]] = runner_round5._default_simulation,
) -> dict[str, Any]:
    stage_id, seed_key, n_pairs = _truth_partition_contract(protocol, partition_id)
    cells = runner_round5.build_round5_physical_cells(protocol, repo_root=repo_root)
    actions = runner_round5.compile_round5_primary_action_support(
        protocol, repo_root=repo_root
    )["primary_actions"]
    return runner_round5.run_context_truth_matrix(
        protocol=protocol,
        stage_id=stage_id,
        physical_cells=runner_round5._adapt_cells(cells),
        actions=actions,
        seed_root=int(protocol["sampling"]["seed_roots"][seed_key]),
        n_pairs=n_pairs,
        worker_plan=deepcopy(dict(worker_plan)),
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )


def _matrix_identity_inputs(
    *,
    protocol: Mapping[str, Any],
    repo_root: Path,
    partition_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], int, str]:
    stage_id, seed_key, n_pairs = _truth_partition_contract(protocol, partition_id)
    cells = runner_round5.build_round5_physical_cells(protocol, repo_root=repo_root)
    adapted = runner_round5._adapt_cells(cells)
    actions = runner_round5.compile_round5_primary_action_support(
        protocol, repo_root=repo_root
    )["primary_actions"]
    stride = int(protocol["sampling"]["seed_stride"])
    root_seed = int(protocol["sampling"]["seed_roots"][seed_key])
    base_seed_by_cell = {
        str(row["physical_cell_id"]): root_seed + index * stride
        for index, row in enumerate(adapted)
    }
    identity = canonical_sha256(
        {
            "schema_version": "oracle-context-truth-matrix-identity-v1",
            "stage_id": stage_id,
            "protocol_sha256": canonical_sha256(protocol),
            "physical_cells": [
                {
                    "physical_cell_id": str(row["physical_cell_id"]),
                    "config_sha256": str(row["config_sha256"]),
                    "base_seed": base_seed_by_cell[str(row["physical_cell_id"])],
                }
                for row in adapted
            ],
            "actions": [
                {
                    "action_id": str(row["action_id"]),
                    "cost": float(row.get("cost", 0.0)),
                    "apply": deepcopy(dict(row.get("apply", {}))),
                }
                for row in actions
            ],
            "n_pairs": n_pairs,
        }
    )
    return cells, actions, base_seed_by_cell, n_pairs, identity


def load_round5_method_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: Path,
    raw_root: Path,
    summary_path: Path,
    partition_id: str,
    proposal_file_sha256: str,
    method_freeze_file_sha256: str | None,
) -> dict[str, Any]:
    if not summary_path.is_file():
        raise FileNotFoundError(f"oracle round5 truth summary is missing: {summary_path}")
    cells, actions, seeds, n_pairs, identity = _matrix_identity_inputs(
        protocol=protocol, repo_root=repo_root, partition_id=partition_id
    )
    matrix = runner_round5.load_action_matrix(
        raw_root=raw_root,
        physical_cells=runner_round5._adapt_cells(cells),
        actions=actions,
        base_seed_by_cell=seeds,
        n_pairs=n_pairs,
        matrix_identity_sha256=identity,
    )
    summary = _load_identified(summary_path, identity_field="matrix_summary_sha256")
    validate_round5_truth_matrix_summary(
        summary,
        protocol=protocol,
        partition_id=partition_id,
        proposal_file_sha256=proposal_file_sha256,
        method_freeze_file_sha256=method_freeze_file_sha256,
    )
    if matrix.get("matrix_identity_sha256") != summary.get(
        "matrix_identity_sha256"
    ) or matrix.get("scientific_result_sha256") != summary.get(
        "scientific_result_sha256"
    ):
        raise ValueError("oracle round5 method truth matrix binding differs")
    return matrix


def _truth_assessments(
    *,
    protocol: Mapping[str, Any],
    repo_root: Path,
    context_freeze: Mapping[str, Any],
    matrix: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cells = runner_round5.build_round5_physical_cells(protocol, repo_root=repo_root)
    contexts = runner_round5.build_round5_fixed_contexts(protocol, repo_root=repo_root)
    actions = runner_round5.compile_round5_primary_action_support(
        protocol, repo_root=repo_root
    )["primary_actions"]
    assessments = runner_round5.assess_round5_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=actions,
        matrix=matrix,
        physical_cells=cells,
    )
    expected = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in context_freeze["selected_contexts"]
    }
    audits = [
        compare_round5_replication(expected[str(row["analysis_context_id"])], row)
        for row in assessments
    ]
    set_verdict = evaluate_round5_context_set(assessments, gate=protocol["context_gate"])
    return assessments, {
        "schema_version": "oracle-round5-truth-replication-verdict-v1",
        "replicated": bool(
            set_verdict["eligible"] and all(row["replicated"] for row in audits)
        ),
        "replication_audits": audits,
        "context_set_verdict": set_verdict,
        "raw_exact_id_drift_count": sum(
            int(row["raw_exact_id_drift"]) for row in audits
        ),
        "gate_lowered": False,
        "seed_extension_used": False,
    }


def _evaluation_contexts(
    *, proposal: Mapping[str, Any], assessments: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    proposals = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in proposal["contexts"]
    }
    contexts = []
    for assessment in sorted(
        (deepcopy(dict(row)) for row in assessments),
        key=lambda row: str(row["analysis_context_id"]),
    ):
        context_id = str(assessment["analysis_context_id"])
        proposal_row = proposals.get(context_id)
        if proposal_row is None:
            raise ValueError("oracle round5 proposal and truth contexts differ")
        budget = dict(dict(proposal_row["ranking_candidates"])["budget_rankings"]).get(
            PRIMARY_BUDGET_KEY
        )
        if not isinstance(budget, Mapping) or set(budget) != set(METHOD_IDS):
            raise ValueError("oracle round5 primary-budget ranking support differs")
        contexts.append({**assessment, "rankings": deepcopy(dict(budget))})
    if len(contexts) != 8 or len(proposals) != 8:
        raise ValueError("oracle round5 proposal and truth context count differs")
    return contexts


def _evaluate_truth(
    *,
    protocol: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    proposal: Mapping[str, Any],
    assessments: Sequence[Mapping[str, Any]],
    replication: Mapping[str, Any],
) -> dict[str, Any]:
    contexts = _evaluation_contexts(proposal=proposal, assessments=assessments)
    comparators = [
        method_id for method_id in METHOD_IDS if method_id != PRIMARY_METHOD_ID
    ]
    evaluation = evaluate_round5_method(
        contexts=contexts,
        actions=actions,
        primary_method_id=PRIMARY_METHOD_ID,
        comparator_method_ids=comparators,
        gate=protocol["method_gate"],
        family_map=protocol["primary_estimand"]["frozen_signature_family_map"],
    )
    random_distribution = build_seeded_random_round5_distribution(
        contexts=contexts,
        actions=actions,
        seed_root=int(protocol["sampling"]["seed_roots"]["seeded_random"]),
        replicate_count=int(
            protocol["sampling"]["pairs_per_action_cell"]["seeded_random"]
        ),
        family_map=protocol["primary_estimand"]["frozen_signature_family_map"],
    )
    checks = {
        "context_truth_replication": replication.get("replicated") is True,
        "frozen_method_gate": evaluation["gate"]["passed"] is True,
    }
    return {
        "schema_version": "oracle-round5-method-result-v1",
        "status": "pass" if all(checks.values()) else "fail",
        "passed": bool(all(checks.values())),
        "method_id": PRIMARY_METHOD_ID,
        "checks": checks,
        "replication": deepcopy(dict(replication)),
        "evaluation": evaluation,
        "seeded_random_distribution": random_distribution,
        "gate_thresholds": deepcopy(dict(protocol["method_gate"])),
        "gate_lowered": False,
        "method_retuned": False,
    }


def _write_truth_matrix_summary(
    *,
    path: Path,
    protocol: Mapping[str, Any],
    matrix: Mapping[str, Any],
    partition_id: str,
    source_commit: str,
    proposal_file_sha256: str,
    method_freeze_file_sha256: str | None,
) -> dict[str, Any]:
    summary = runner_round5.matrix_json_summary(matrix)
    artifact = _write_identified(
        path,
        {
            "schema_version": "oracle-round5-method-truth-matrix-summary-v1",
            **summary,
            "partition_id": partition_id,
            "source_commit": source_commit,
            "proposal_file_sha256": proposal_file_sha256,
            "method_freeze_file_sha256": method_freeze_file_sha256,
            "fixed_look_count": 0 if partition_id == "development" else 1,
            "adaptive_sample_size_used": False,
            "manuscript_replacement_authorized": False,
        },
        identity_field="matrix_summary_sha256",
    )
    validate_round5_truth_matrix_summary(
        artifact,
        protocol=protocol,
        partition_id=partition_id,
        proposal_file_sha256=proposal_file_sha256,
        method_freeze_file_sha256=method_freeze_file_sha256,
    )
    return artifact


def _method_freeze_payload(
    *,
    protocol: Mapping[str, Any],
    source_commit: str,
    paths: Mapping[str, Path],
    context_freeze: Mapping[str, Any],
    proposal: Mapping[str, Any],
    truth_artifact: Mapping[str, Any],
    evaluation_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    contexts = sorted(
        str(row["analysis_context_id"]) for row in context_freeze["selected_contexts"]
    )
    cells = sorted(
        {str(row["physical_cell_id"]) for row in context_freeze["selected_contexts"]}
    )
    counts = dict(protocol["sampling"]["pairs_per_action_cell"])
    roots = dict(protocol["sampling"]["seed_roots"])
    proposal_seeds = _seed_manifest(
        stage_id="round5_confirmation_proposal",
        unit_ids=contexts,
        seed_root=int(roots["confirmation_proposal"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(counts["confirmation_proposal"]),
    )
    truth_seeds = _seed_manifest(
        stage_id="round5_confirmation_truth",
        unit_ids=cells,
        seed_root=int(roots["confirmation_truth"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(counts["confirmation_truth"]),
    )
    return {
        "schema_version": "oracle-round5-method-freeze-v1",
        "status": "method_frozen_before_confirmation",
        "source_commit": source_commit,
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_file_sha256": file_sha256(paths["context_freeze"]),
        "context_freeze_sha256": context_freeze["context_freeze_sha256"],
        "method_id": PRIMARY_METHOD_ID,
        "hyperparameters": {"ranking_policy": "raw_G2_KBE_1"},
        "model_and_predictor_sha256": proposal["model_and_predictor_sha256"],
        "development_proposal_file_sha256": file_sha256(
            paths["method_proposal_result"] / "proposal_artifact.json"
        ),
        "development_proposal_sha256": proposal["proposal_artifact_sha256"],
        "development_truth_file_sha256": file_sha256(
            paths["method_truth_result"] / "truth_artifact.json"
        ),
        "development_truth_sha256": truth_artifact["truth_artifact_sha256"],
        "development_evaluation_file_sha256": file_sha256(
            paths["method_truth_result"] / "method_evaluation.json"
        ),
        "development_evaluation_sha256": evaluation_artifact[
            "method_evaluation_sha256"
        ],
        "gate_thresholds": deepcopy(dict(protocol["method_gate"])),
        "confirmation_proposal_seed_manifest": proposal_seeds,
        "confirmation_proposal_seed_manifest_sha256": proposal_seeds[
            "seed_manifest_sha256"
        ],
        "confirmation_truth_seed_manifest": truth_seeds,
        "confirmation_truth_seed_manifest_sha256": truth_seeds["seed_manifest_sha256"],
        "confirmation_fixed_look_count": 1,
        "confirmation_pairs_per_action_cell": int(counts["confirmation_truth"]),
        "confirmation_truth_opened": False,
        "context_reselection_allowed": False,
        "method_retuning_allowed": False,
        "adaptive_sample_size_allowed": False,
        "manuscript_replacement_authorized": False,
    }


def run_method_truth_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    (
        root,
        _resolved,
        protocol,
        paths,
        context_freeze,
        _contexts,
        source,
    ) = _load_current_inputs(repo_root=repo_root, protocol_path=protocol_path)
    proposal_path = paths["method_proposal_result"] / "proposal_artifact.json"
    runner_round5.verify_tracked_file_at_head(root, proposal_path)
    proposal = _load_identified(
        proposal_path, identity_field="proposal_artifact_sha256"
    )
    support = runner_round5.compile_round5_primary_action_support(protocol, repo_root=root)
    full_action_ids = [str(row["action_id"]) for row in support["full_actions"]]
    _validate_proposal_artifact(
        proposal,
        protocol=protocol,
        context_freeze=context_freeze,
        partition_id="development",
        action_ids=full_action_ids,
        primary_action_ids=[
            str(row["action_id"]) for row in support["primary_actions"]
        ],
        expected_method_freeze_sha256=None,
    )
    evaluation_path = paths["method_truth_result"] / "method_evaluation.json"
    if evaluation_path.is_file():
        return _load_identified(
            evaluation_path, identity_field="method_evaluation_sha256"
        )
    stage_root = paths["method_truth_result"]
    summary_path = stage_root / "matrix_summary.json"
    if summary_path.is_file():
        matrix = load_round5_method_truth_matrix(
            protocol=protocol,
            repo_root=root,
            raw_root=paths["method_truth_runtime"],
            summary_path=summary_path,
            partition_id="development",
            proposal_file_sha256=file_sha256(proposal_path),
            method_freeze_file_sha256=None,
        )
        summary = _load_identified(summary_path, identity_field="matrix_summary_sha256")
    else:
        launch = runner_round5._truth_launch_audit(root, protocol=protocol)
        with runner_round5.runner_round2.round2_truth_host_lease(
            repo_root=root, stage_id="oracle-round5-method-truth"
        ) as lease:
            runner_round5.initialize_stage_run(
                stage_root,
                command={
                    "stage": "method-truth-round5",
                    "source_commit": source["source_commit"],
                    "protocol_sha256": canonical_sha256(protocol),
                    "context_freeze_sha256": context_freeze["context_freeze_sha256"],
                    "proposal_file_sha256": file_sha256(proposal_path),
                },
            )
            _write_identified(
                stage_root / "formal_source_audit.json",
                source,
                identity_field="formal_source_audit_sha256",
            )
            _write_identified(
                stage_root / "runtime_environment.json",
                runner_round5.build_runtime_environment_manifest(),
                identity_field="runtime_environment_sha256",
            )
            _write_identified(
                stage_root / "truth_launch_audit.json",
                {**launch, "host_truth_lease": deepcopy(dict(lease))},
                identity_field="truth_launch_audit_sha256",
            )
            runner_round5.append_stage_event(stage_root, {"event": "method_truth_started"})
            matrix = execute_round5_method_truth_matrix(
                protocol=protocol,
                repo_root=root,
                raw_root=paths["method_truth_runtime"],
                partition_id="development",
                worker_plan=protocol["runtime"]["truth_worker_plan"],
            )
            summary = _write_truth_matrix_summary(
                path=summary_path,
                protocol=protocol,
                matrix=matrix,
                partition_id="development",
                source_commit=source["source_commit"],
                proposal_file_sha256=file_sha256(proposal_path),
                method_freeze_file_sha256=None,
            )
    assessments, replication = _truth_assessments(
        protocol=protocol,
        repo_root=root,
        context_freeze=context_freeze,
        matrix=matrix,
    )
    truth_artifact = _write_identified(
        stage_root / "truth_artifact.json",
        {
            "schema_version": "oracle-round5-truth-artifact-v1",
            "status": "development_truth_complete",
            "partition_id": "development",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "context_freeze_sha256": context_freeze["context_freeze_sha256"],
            "proposal_file_sha256": file_sha256(proposal_path),
            "proposal_artifact_sha256": proposal["proposal_artifact_sha256"],
            "matrix_summary_sha256": summary["matrix_summary_sha256"],
            "matrix_scientific_result_sha256": summary["scientific_result_sha256"],
            "n_pairs_per_action_cell": int(
                protocol["sampling"]["pairs_per_action_cell"]["method_truth"]
            ),
            "physical_cell_count": 4,
            "analysis_context_count": 8,
            "action_count": 18,
            "assessments": assessments,
            "replication": replication,
            "fit_reexecution_count": 0,
            "adaptive_sample_size_count": 0,
            "cell_replacement_count": 0,
            "manuscript_replacement_authorized": False,
        },
        identity_field="truth_artifact_sha256",
    )
    method_result = _evaluate_truth(
        protocol=protocol,
        actions=support["primary_actions"],
        proposal=proposal,
        assessments=assessments,
        replication=replication,
    )
    evaluation_artifact = _write_identified(
        evaluation_path,
        {
            **method_result,
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "context_freeze_sha256": context_freeze["context_freeze_sha256"],
            "proposal_artifact_sha256": proposal["proposal_artifact_sha256"],
            "truth_artifact_sha256": truth_artifact["truth_artifact_sha256"],
            "confirmation_truth_used": False,
            "manuscript_replacement_authorized": False,
        },
        identity_field="method_evaluation_sha256",
    )
    if evaluation_artifact["passed"] is True:
        _write_identified(
            paths["method_freeze"],
            _method_freeze_payload(
                protocol=protocol,
                source_commit=source["source_commit"],
                paths=paths,
                context_freeze=context_freeze,
                proposal=proposal,
                truth_artifact=truth_artifact,
                evaluation_artifact=evaluation_artifact,
            ),
            identity_field="method_freeze_sha256",
        )
    runner_round5.append_stage_event(
        stage_root,
        {
            "event": "method_truth_complete",
            "passed": evaluation_artifact["passed"],
            "method_evaluation_sha256": evaluation_artifact["method_evaluation_sha256"],
        },
    )
    return evaluation_artifact


def run_confirmation_truth_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    (
        root,
        _resolved,
        protocol,
        paths,
        context_freeze,
        _contexts,
        source,
    ) = _load_current_inputs(repo_root=repo_root, protocol_path=protocol_path)
    method_chain = _load_and_validate_method_freeze(
        root=root,
        protocol=protocol,
        paths=paths,
        context_freeze=context_freeze,
    )
    method_freeze = method_chain["freeze"]
    proposal_path = paths["confirmation_proposal_result"] / "proposal_artifact.json"
    runner_round5.verify_tracked_file_at_head(root, proposal_path)
    proposal = _load_identified(
        proposal_path, identity_field="proposal_artifact_sha256"
    )
    support = runner_round5.compile_round5_primary_action_support(protocol, repo_root=root)
    _validate_proposal_artifact(
        proposal,
        protocol=protocol,
        context_freeze=context_freeze,
        partition_id="confirmation",
        action_ids=[str(row["action_id"]) for row in support["full_actions"]],
        primary_action_ids=[
            str(row["action_id"]) for row in support["primary_actions"]
        ],
        expected_method_freeze_sha256=str(method_freeze["method_freeze_sha256"]),
    )
    if method_freeze.get("method_id") != PRIMARY_METHOD_ID or proposal.get(
        "method_freeze_sha256"
    ) != method_freeze.get("method_freeze_sha256"):
        raise ValueError("oracle round5 confirmation method binding differs")
    summary_path = paths["confirmation_truth_result"] / "matrix_summary.json"
    if summary_path.is_file():
        summary = _load_identified(summary_path, identity_field="matrix_summary_sha256")
        return validate_round5_truth_matrix_summary(
            summary,
            protocol=protocol,
            partition_id="confirmation",
            proposal_file_sha256=file_sha256(proposal_path),
            method_freeze_file_sha256=file_sha256(paths["method_freeze"]),
        )
    if (paths["confirmation_analysis_result"] / "confirmation_analysis.json").exists():
        raise RuntimeError("oracle round5 confirmation already has a terminal analysis")
    launch = runner_round5._truth_launch_audit(root, protocol=protocol)
    stage_root = paths["confirmation_truth_result"]
    with runner_round5.runner_round2.round2_truth_host_lease(
        repo_root=root, stage_id="oracle-round5-confirmation-truth-look1"
    ) as lease:
        runner_round5.initialize_stage_run(
            stage_root,
            command={
                "stage": "confirmation-truth-round5",
                "fixed_look_count": 1,
                "source_commit": source["source_commit"],
                "protocol_sha256": canonical_sha256(protocol),
                "method_freeze_file_sha256": file_sha256(paths["method_freeze"]),
                "proposal_file_sha256": file_sha256(proposal_path),
            },
        )
        _write_identified(
            stage_root / "formal_source_audit.json",
            source,
            identity_field="formal_source_audit_sha256",
        )
        _write_identified(
            stage_root / "runtime_environment.json",
            runner_round5.build_runtime_environment_manifest(),
            identity_field="runtime_environment_sha256",
        )
        _write_identified(
            stage_root / "truth_launch_audit.json",
            {**launch, "host_truth_lease": deepcopy(dict(lease))},
            identity_field="truth_launch_audit_sha256",
        )
        runner_round5.append_stage_event(
            stage_root,
            {"event": "confirmation_truth_started", "fixed_look_count": 1},
        )
        matrix = execute_round5_method_truth_matrix(
            protocol=protocol,
            repo_root=root,
            raw_root=paths["confirmation_truth_runtime"],
            partition_id="confirmation",
            worker_plan=protocol["runtime"]["truth_worker_plan"],
        )
        summary = _write_truth_matrix_summary(
            path=summary_path,
            protocol=protocol,
            matrix=matrix,
            partition_id="confirmation",
            source_commit=source["source_commit"],
            proposal_file_sha256=file_sha256(proposal_path),
            method_freeze_file_sha256=file_sha256(paths["method_freeze"]),
        )
    runner_round5.append_stage_event(
        stage_root,
        {
            "event": "confirmation_truth_terminal_written",
            "fixed_look_count": 1,
        },
    )
    return summary


def _descriptive_confirmation_intervals(
    *,
    protocol: Mapping[str, Any],
    assessments: Sequence[Mapping[str, Any]],
    evaluation: Mapping[str, Any],
    matrix: Mapping[str, Any],
) -> dict[str, Any]:
    from .prospective_design_runner import recensor_action_success

    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle round5 confirmation matrix lacks arrays")
    selected_by_id = {
        str(row["analysis_context_id"]): str(row["selected_action_id"])
        for row in evaluation["context_rows"]
    }
    contrast_rows = []
    vectors_by_cell: dict[str, list[tuple[int, np.ndarray]]] = {}
    for assessment in sorted(
        (deepcopy(dict(row)) for row in assessments),
        key=lambda row: str(row["analysis_context_id"]),
    ):
        context_id = str(assessment["analysis_context_id"])
        cell_id = str(assessment["physical_cell_id"])
        success = recensor_action_success(
            arrays_by_cell[cell_id], due_shift_min=float(assessment["due_shift_min"])
        )
        baseline = np.asarray(success["no_action"], dtype=float)
        for contrast_id, action_id in (
            ("oracle_vs_baseline", str(assessment["raw_exact_oracle_action_id"])),
            ("selected_vs_baseline", selected_by_id[context_id]),
        ):
            values = np.asarray(success[action_id], dtype=float) - baseline
            column = len(contrast_rows)
            vectors_by_cell.setdefault(cell_id, []).append((column, values))
            contrast_rows.append(
                {
                    "analysis_context_id": context_id,
                    "physical_cell_id": cell_id,
                    "contrast_id": contrast_id,
                    "action_id": action_id,
                    "reference_action_id": "no_action",
                    "point_estimate": float(np.mean(values)),
                }
            )
    resamples = int(protocol["sampling"]["pairs_per_action_cell"]["bootstrap"])
    if len(contrast_rows) != 16 or resamples != 20_000:
        raise ValueError("oracle round5 descriptive interval scope differs")
    bootstrap = np.empty((resamples, len(contrast_rows)), dtype=float)
    rng = np.random.default_rng(int(protocol["sampling"]["seed_roots"]["bootstrap"]))
    for start in range(0, resamples, 256):
        stop = min(resamples, start + 256)
        for cell_id in sorted(vectors_by_cell):
            vectors = vectors_by_cell[cell_id]
            sample_size = int(vectors[0][1].size)
            indices = rng.integers(0, sample_size, size=(stop - start, sample_size))
            for column, values in vectors:
                bootstrap[start:stop, column] = values[indices].mean(axis=1)
    for column, row in enumerate(contrast_rows):
        row["percentile_95_lower"] = float(np.quantile(bootstrap[:, column], 0.025))
        row["percentile_95_upper"] = float(np.quantile(bootstrap[:, column], 0.975))
    return {
        "schema_version": "oracle-round5-descriptive-intervals-v1",
        "resamples": resamples,
        "bootstrap_seed": int(protocol["sampling"]["seed_roots"]["bootstrap"]),
        "paired_index_resampling": True,
        "shared_indices_within_physical_cell": True,
        "descriptive_only_not_a_publication_gate": True,
        "contrasts": contrast_rows,
    }


def run_confirmation_analysis_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    (
        root,
        _resolved,
        protocol,
        paths,
        context_freeze,
        _contexts,
        source,
    ) = _load_current_inputs(repo_root=repo_root, protocol_path=protocol_path)
    output_path = paths["confirmation_analysis_result"] / "confirmation_analysis.json"
    if output_path.is_file():
        return _load_identified(
            output_path, identity_field="confirmation_analysis_sha256"
        )
    method_chain = _load_and_validate_method_freeze(
        root=root,
        protocol=protocol,
        paths=paths,
        context_freeze=context_freeze,
    )
    method_freeze = method_chain["freeze"]
    proposal_path = paths["confirmation_proposal_result"] / "proposal_artifact.json"
    runner_round5.verify_tracked_file_at_head(root, proposal_path)
    proposal = _load_identified(
        proposal_path, identity_field="proposal_artifact_sha256"
    )
    support = runner_round5.compile_round5_primary_action_support(protocol, repo_root=root)
    _validate_proposal_artifact(
        proposal,
        protocol=protocol,
        context_freeze=context_freeze,
        partition_id="confirmation",
        action_ids=[str(row["action_id"]) for row in support["full_actions"]],
        primary_action_ids=[
            str(row["action_id"]) for row in support["primary_actions"]
        ],
        expected_method_freeze_sha256=str(method_freeze["method_freeze_sha256"]),
    )
    if proposal.get("method_freeze_sha256") != method_freeze.get(
        "method_freeze_sha256"
    ):
        raise ValueError("oracle round5 confirmation method binding differs")
    matrix = load_round5_method_truth_matrix(
        protocol=protocol,
        repo_root=root,
        raw_root=paths["confirmation_truth_runtime"],
        summary_path=paths["confirmation_truth_result"] / "matrix_summary.json",
        partition_id="confirmation",
        proposal_file_sha256=file_sha256(proposal_path),
        method_freeze_file_sha256=file_sha256(paths["method_freeze"]),
    )
    assessments, replication = _truth_assessments(
        protocol=protocol,
        repo_root=root,
        context_freeze=context_freeze,
        matrix=matrix,
    )
    method_result = _evaluate_truth(
        protocol=protocol,
        actions=support["primary_actions"],
        proposal=proposal,
        assessments=assessments,
        replication=replication,
    )
    intervals = _descriptive_confirmation_intervals(
        protocol=protocol,
        assessments=assessments,
        evaluation=method_result["evaluation"],
        matrix=matrix,
    )
    summary = _load_identified(
        paths["confirmation_truth_result"] / "matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    checks = {
        "complete_fixed_look_matrix": (
            summary.get("status") == "complete"
            and int(summary.get("fixed_look_count", 0)) == 1
            and int(summary.get("action_count", 0)) == 18
            and int(summary.get("physical_cell_count", 0)) == 4
            and int(summary.get("n_pairs_per_action_cell", 0)) == 1024
        ),
        "same_frozen_contexts_and_oracle_families": replication.get("replicated")
        is True,
        "confirmation_method_gate": method_result.get("passed") is True,
        "same_frozen_method": (
            method_freeze.get("method_id") == PRIMARY_METHOD_ID
            and proposal.get("method_freeze_sha256")
            == method_freeze.get("method_freeze_sha256")
        ),
        "no_context_reselection": True,
        "no_method_retuning": True,
        "no_adaptive_sample_extension": True,
    }
    passed = bool(all(checks.values()))
    result_root = paths["confirmation_analysis_result"]
    assessments_artifact = _write_identified(
        result_root / "assessments.json",
        {
            "schema_version": "oracle-round5-confirmation-assessments-v1",
            "assessments": assessments,
            "replication": replication,
            "additional_truth_simulation_count": 0,
            "proposal_fields_read": [],
        },
        identity_field="confirmation_assessments_sha256",
    )
    evaluation_artifact = _write_identified(
        result_root / "method_evaluation.json",
        {
            **method_result,
            "method_freeze_sha256": method_freeze["method_freeze_sha256"],
            "proposal_artifact_sha256": proposal["proposal_artifact_sha256"],
            "additional_truth_simulation_count": 0,
        },
        identity_field="confirmation_method_evaluation_sha256",
    )
    interval_artifact = _write_identified(
        result_root / "descriptive_intervals.json",
        intervals,
        identity_field="descriptive_intervals_sha256",
    )
    gate_artifact = _write_identified(
        result_root / "publication_gate.json",
        {
            "schema_version": "oracle-round5-publication-gate-v1",
            "status": "pass" if passed else "fail",
            "passed": passed,
            "checks": checks,
            "publication_replacement_authorized": passed,
            "old_all_ma_values_may_enter_revised_main_body": False,
            "failed_round3_may_enter_main_body": False,
            "failed_round4_may_enter_main_body": False,
            "fixed_look_count": 1,
            "adaptive_sample_size_used": False,
            "context_reselection_used": False,
            "method_retuning_used": False,
        },
        identity_field="publication_gate_sha256",
    )
    return _write_identified(
        output_path,
        {
            "schema_version": "oracle-round5-confirmation-analysis-v1",
            "status": "confirmation_pass" if passed else "confirmation_fail",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "context_freeze_sha256": context_freeze["context_freeze_sha256"],
            "method_freeze_sha256": method_freeze["method_freeze_sha256"],
            "proposal_artifact_sha256": proposal["proposal_artifact_sha256"],
            "matrix_summary_sha256": summary["matrix_summary_sha256"],
            "confirmation_assessments_sha256": assessments_artifact[
                "confirmation_assessments_sha256"
            ],
            "confirmation_method_evaluation_sha256": evaluation_artifact[
                "confirmation_method_evaluation_sha256"
            ],
            "descriptive_intervals_sha256": interval_artifact[
                "descriptive_intervals_sha256"
            ],
            "publication_gate_sha256": gate_artifact["publication_gate_sha256"],
            "publication_replacement_authorized": passed,
            "additional_truth_simulation_count": 0,
        },
        identity_field="confirmation_analysis_sha256",
    )


def run_publish_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    from .oracle_diversity_round5_reporting import build_round5_report_package

    root, _resolved, protocol, _paths = runner_round5._load_protocol(
        repo_root, protocol_path
    )
    paths = method_stage_roots(protocol, repo_root=root)
    analysis = _load_identified(
        paths["confirmation_analysis_result"] / "confirmation_analysis.json",
        identity_field="confirmation_analysis_sha256",
    )
    gate = _load_identified(
        paths["confirmation_analysis_result"] / "publication_gate.json",
        identity_field="publication_gate_sha256",
    )
    if (
        analysis.get("publication_replacement_authorized") is not True
        or gate.get("passed") is not True
    ):
        raise RuntimeError("oracle round5 publication requires a passing confirmation gate")
    return build_round5_report_package(
        repo_root=root,
        protocol=protocol,
        paths=paths,
    )
