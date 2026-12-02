"""Two-stage runner for the prospective engineering-design study.

Stage frozen_proposals freezes model proposals for all eight predeclared contexts.  Stage
paired_truth refuses to open paired-CRN truth unless that proposal artifact is tracked
and byte-identical to the current Git HEAD.  Formal truth then evaluates all
four physical cells once and obtains the two deadline contexts by exact
same-trace recensoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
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

from .engineering_action_catalog import canonical_sha256
from .production_design_bridge import (
    compare_proposal_to_paired_crn,
)
from .production_design_sensitivity import (
    build_scoped_decision_certificate,
    recensor_deadline_success,
)
from .prospective_design import (
    ANALYSIS_CONTEXT_COUNT,
    FREEZE_SCHEMA_VERSION,
    PHYSICAL_CELL_COUNT,
    build_protocol_freeze,
    proposal_seed,
    truth_seed,
    validate_prospective_protocol,
)

PROPOSAL_SCHEMA_VERSION = "prospective-frozen-proposals-v1"
TRUTH_SCHEMA_VERSION = "prospective-paired-truth-v1"
ANALYSIS_SCHEMA_VERSION = "prospective-engineering-analysis-v1"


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


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _read_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"JSON artifact must be a mapping: {path}")
    return dict(value)


def verify_protocol_freeze_identity(freeze: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(freeze, Mapping):
        raise TypeError("protocol freeze must be a mapping")
    value = deepcopy(dict(freeze))
    identity = str(value.pop("freeze_identity_sha256", ""))
    if not identity or canonical_sha256(value) != identity:
        raise ValueError("protocol freeze identity differs")
    value["freeze_identity_sha256"] = identity
    if (
        value.get("schema_version") != FREEZE_SCHEMA_VERSION
        or value.get("formal_outcomes_opened") is not False
        or int(value.get("action_count", 0)) != 8
        or int(value.get("physical_cell_count", 0)) != PHYSICAL_CELL_COUNT
        or int(value.get("analysis_context_count", 0)) != ANALYSIS_CONTEXT_COUNT
    ):
        raise ValueError("protocol freeze identity contract differs")
    actions_from_freeze(value)
    return value


def actions_from_freeze(freeze: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [deepcopy(dict(row)) for row in freeze.get("actions", ())]
    expected = [
        "no_action",
        "g_machine_plus_1",
        "agv_plus_1",
        "g_input_buffer_plus_2",
        "g_input_buffer_plus_4",
        "d_output_buffer_plus_2",
        "g_machine_plus_1_and_agv_plus_1",
        "g_machine_plus_1_and_g_input_buffer_plus_2",
    ]
    if [str(row.get("action_id", "")) for row in rows] != expected:
        raise ValueError("frozen action support differs")
    for row in rows:
        cost = float(row.get("cost", math.nan))
        apply = row.get("apply")
        if not math.isfinite(cost) or cost < 0.0 or not isinstance(apply, Mapping):
            raise ValueError("frozen action cost or transform is invalid")
        row["cost"] = cost
        row["apply"] = deepcopy(dict(apply))
    if rows[0]["cost"] != 0.0:
        raise ValueError("frozen no_action must have zero cost")
    return rows


def factor_aware_engineering_heuristic(
    *,
    g_process_time_multiplier: float,
    transport_time_multiplier: float,
) -> str:
    """Return the fixed factor-aware engineering comparator."""

    process_high = float(g_process_time_multiplier) > 1.0 + 1e-12
    transport_high = float(transport_time_multiplier) > 1.0 + 1e-12
    if process_high and transport_high:
        return "g_machine_plus_1_and_agv_plus_1"
    if process_high:
        return "g_machine_plus_1"
    if transport_high:
        return "agv_plus_1"
    return "no_action"


def recensor_action_success(
    truth_arrays: Mapping[str, Mapping[str, Any]],
    *,
    due_shift_min: float,
) -> dict[str, np.ndarray]:
    if not truth_arrays or "no_action" not in truth_arrays:
        raise ValueError("truth arrays require no_action")
    output: dict[str, np.ndarray] = {}
    for action_id, values in truth_arrays.items():
        lateness = np.asarray(values.get("lateness"), dtype=float).reshape(-1)
        success = np.asarray(values.get("success"), dtype=np.uint8).reshape(-1)
        recensored = recensor_deadline_success(
            lateness,
            due_shift_min=float(due_shift_min),
        )
        if float(due_shift_min) == 0.0 and not np.array_equal(recensored, success):
            raise ValueError("zero-shift recensoring differs from simulator success")
        output[str(action_id)] = recensored
    if len({values.size for values in output.values()}) != 1:
        raise ValueError("recensored action vectors are not aligned")
    return output


def build_paired_truth_rows(
    action_success: Mapping[str, np.ndarray],
    *,
    actions: Sequence[Mapping[str, Any]],
    seed_vector_sha256: str,
) -> list[dict[str, Any]]:
    action_rows = [deepcopy(dict(row)) for row in actions]
    action_ids = [str(row["action_id"]) for row in action_rows]
    if set(action_success) != set(action_ids) or "no_action" not in action_success:
        raise ValueError("paired truth and action support differ")
    seed_hash = str(seed_vector_sha256).strip()
    if len(seed_hash) != 64:
        raise ValueError("paired truth requires a SHA-256 seed identity")
    baseline = np.asarray(action_success["no_action"], dtype=np.uint8).reshape(-1)
    rows = []
    for action in action_rows:
        action_id = str(action["action_id"])
        values = np.asarray(action_success[action_id], dtype=np.uint8).reshape(-1)
        if values.size != baseline.size:
            raise ValueError("paired truth vectors have different lengths")
        rows.append(
            {
                "action_id": action_id,
                "cost": float(action["cost"]),
                "n_pairs": int(values.size),
                "success_hat": float(np.mean(values)),
                "delta_p_hat": float(
                    np.mean(values.astype(float) - baseline.astype(float))
                ),
                "uplift_source": "paired_crn",
                "seed_vector_hash": seed_hash,
                "seed_vector_sha256": seed_hash,
            }
        )
    return rows


def _selected_action_metrics(
    paired_rows: Sequence[Mapping[str, Any]],
    selected_action_id: str,
) -> dict[str, Any]:
    by_action = {str(row["action_id"]): dict(row) for row in paired_rows}
    selected = str(selected_action_id)
    if selected not in by_action:
        raise ValueError("selected heuristic action is absent from paired truth")
    oracle = min(
        by_action,
        key=lambda action_id: (
            -float(by_action[action_id]["delta_p_hat"]),
            0 if action_id == "no_action" else 1,
            action_id,
        ),
    )
    selected_delta = float(by_action[selected]["delta_p_hat"])
    oracle_delta = float(by_action[oracle]["delta_p_hat"])
    return {
        "selected_action_id": selected,
        "selected_paired_delta_p": selected_delta,
        "oracle_action_id_by_delta_p": oracle,
        "oracle_paired_delta_p": oracle_delta,
        "uplift_regret": max(0.0, oracle_delta - selected_delta),
        "selected_matches_delta_p_oracle": selected == oracle,
    }


def _proposal_top_actions(
    proposal_rows: Sequence[Mapping[str, Any]],
    *,
    predictor_id: str,
    count: int = 3,
) -> list[str]:
    positive = [
        dict(row) for row in proposal_rows if str(row["action_id"]) != "no_action"
    ]
    return [
        str(row["action_id"])
        for row in sorted(
            positive,
            key=lambda row: (
                -float(dict(row["proposal_scores"])[predictor_id]),
                str(row["action_id"]),
            ),
        )[: int(count)]
    ]


def _mechanism_diagnostic(
    context: Mapping[str, Any],
    proposal_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    top3 = _proposal_top_actions(
        proposal_rows,
        predictor_id="G2_KBE_1",
        count=3,
    )
    process_high = float(context["g_process_time_multiplier"]) > 1.0 + 1e-12
    transport_high = float(context["transport_time_multiplier"]) > 1.0 + 1e-12
    process_aligned = any(
        "g_machine" in action_id or "g_input_buffer" in action_id for action_id in top3
    )
    transport_aligned = any("agv" in action_id for action_id in top3)
    required = []
    if process_high:
        required.append(process_aligned)
    if transport_high:
        required.append(transport_aligned)
    return {
        "analysis_role": "secondary_known_factor_action_alignment",
        "g2_top3_action_ids": top3,
        "process_factor_high": process_high,
        "transport_factor_high": transport_high,
        "process_local_intervention_in_top3": process_aligned,
        "transport_intervention_in_top3": transport_aligned,
        "alignment_supported": bool(all(required)) if required else None,
        "causal_mechanism_identification_claimed": False,
    }


def build_context_analysis(
    *,
    context: Mapping[str, Any],
    frozen_proposal: Mapping[str, Any],
    truth_arrays: Mapping[str, Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    seed_vector_sha256: str,
    simultaneous_scope_count: int,
    family_alpha: float,
    regret_tolerance: float,
    benefit_grid: Sequence[float],
    cost_scale_grid: Sequence[float],
) -> dict[str, Any]:
    context_id = str(context.get("analysis_context_id", ""))
    if context_id != str(frozen_proposal.get("analysis_context_id", "")):
        raise ValueError("proposal and truth context identities differ")
    proposal = deepcopy(dict(frozen_proposal.get("proposal", {})))
    if proposal.get("exact_successor_gate_passed") is not True:
        raise ValueError("formal truth requires a valid frozen proposal")
    success = recensor_action_success(
        truth_arrays,
        due_shift_min=float(context["due_shift_min"]),
    )
    paired_rows = build_paired_truth_rows(
        success,
        actions=actions,
        seed_vector_sha256=seed_vector_sha256,
    )
    comparison = compare_proposal_to_paired_crn(
        proposal["actions"],
        paired_rows,
    )
    selected = str(proposal["selected_proposals"]["G2_KBE_1"])
    action_costs = {str(row["action_id"]): float(row["cost"]) for row in actions}
    certificate = build_scoped_decision_certificate(
        baseline_success=success["no_action"],
        action_success=success,
        action_costs=action_costs,
        selected_action_id=selected,
        benefit_grid=benefit_grid,
        cost_scale_grid=cost_scale_grid,
        family_alpha=float(family_alpha),
        simultaneous_scope_count=int(simultaneous_scope_count),
        regret_tolerance=float(regret_tolerance),
    )
    heuristic_action = str(
        frozen_proposal["factor_aware_engineering_heuristic_action_id"]
    )
    expected_heuristic = factor_aware_engineering_heuristic(
        g_process_time_multiplier=float(context["g_process_time_multiplier"]),
        transport_time_multiplier=float(context["transport_time_multiplier"]),
    )
    if heuristic_action != expected_heuristic:
        raise ValueError("frozen factor-aware heuristic changed after truth")
    return {
        "schema_version": "prospective-context-analysis-v1",
        "analysis_context_id": context_id,
        "physical_cell_id": str(context["physical_cell_id"]),
        "due_shift_min": float(context["due_shift_min"]),
        "truth_source": "paired_crn_only",
        "proposal_truth_order": "proposal_frozen_before_truth",
        "paired_truth_rows": paired_rows,
        "comparison": comparison,
        "decision_certificate": certificate,
        "factor_aware_heuristic": _selected_action_metrics(
            paired_rows,
            heuristic_action,
        ),
        "mechanism_diagnostic": _mechanism_diagnostic(
            context,
            proposal["actions"],
        ),
        "negative_or_unresolved_retained": bool(
            certificate["selected_action_certified"] is not True
        ),
    }


def verify_frozen_proposals(
    proposals: Mapping[str, Any],
    *,
    expected_context_ids: Sequence[str],
) -> dict[str, Any]:
    value = deepcopy(dict(proposals))
    contexts = [dict(row) for row in value.get("contexts", ())]
    observed_ids = [str(row.get("analysis_context_id", "")) for row in contexts]
    expected_ids = [str(value) for value in expected_context_ids]
    if (
        value.get("schema_version") != PROPOSAL_SCHEMA_VERSION
        or value.get("formal_truth_outcomes_opened") is not False
        or int(value.get("analysis_context_count", 0)) != ANALYSIS_CONTEXT_COUNT
        or observed_ids != expected_ids
        or len(contexts) != ANALYSIS_CONTEXT_COUNT
        or any(
            dict(row.get("proposal", {})).get("exact_successor_gate_passed") is not True
            for row in contexts
        )
    ):
        raise ValueError("frozen proposals must cover all frozen contexts")
    return value


def _finite_mean(values: Sequence[Any]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return None if not finite else float(np.mean(finite))


def summarize_prospective_analysis(
    context_results: Sequence[Mapping[str, Any]],
    *,
    proposal_total_wall_seconds: float,
    truth_parallel_wall_seconds: float,
    proposal_path_count: int,
    truth_action_path_count: int,
) -> dict[str, Any]:
    rows = [deepcopy(dict(row)) for row in context_results]
    if len(rows) != ANALYSIS_CONTEXT_COUNT:
        raise ValueError("prospective analysis must retain all eight contexts")
    predictors = ("projected_ridge", "G2_KBE_1", "RA_G2_025")
    predictor_summary = {}
    for predictor in predictors:
        metrics = [
            dict(dict(row["comparison"])["predictor_metrics"])[predictor]
            for row in rows
        ]
        predictor_summary[predictor] = {
            "mean_cellwise_action_kendall": _finite_mean(
                [metric.get("action_kendall") for metric in metrics]
            ),
            "mean_top3_recall": _finite_mean(
                [metric.get("top3_recall") for metric in metrics]
            ),
            "mean_selected_action_uplift_regret": _finite_mean(
                [metric.get("uplift_regret") for metric in metrics]
            ),
            "delta_p_oracle_match_count": sum(
                bool(metric.get("selected_matches_delta_p_oracle"))
                for metric in metrics
            ),
        }
    proposal_seconds = float(proposal_total_wall_seconds)
    truth_seconds = float(truth_parallel_wall_seconds)
    if proposal_seconds <= 0.0 or truth_seconds <= 0.0:
        raise ValueError("runtime measurements must be positive")
    proposal_paths = int(proposal_path_count)
    truth_paths = int(truth_action_path_count)
    if proposal_paths <= 0 or truth_paths <= 0:
        raise ValueError("path budgets must be positive")
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "analysis_context_count": len(rows),
        "all_contexts_retained": True,
        "predictor_summary": predictor_summary,
        "factor_aware_engineering_heuristic": {
            "mean_selected_action_uplift_regret": _finite_mean(
                [row["factor_aware_heuristic"]["uplift_regret"] for row in rows]
            ),
            "delta_p_oracle_match_count": sum(
                bool(row["factor_aware_heuristic"]["selected_matches_delta_p_oracle"])
                for row in rows
            ),
        },
        "certified_context_count": sum(
            bool(row["decision_certificate"]["selected_action_certified"])
            for row in rows
        ),
        "failed_or_unresolved_context_count": sum(
            not bool(row["decision_certificate"]["selected_action_certified"])
            for row in rows
        ),
        "mechanism_alignment_supported_count": sum(
            row["mechanism_diagnostic"].get("alignment_supported") is True
            for row in rows
        ),
        "runtime": {
            "proposal_total_wall_seconds": proposal_seconds,
            "truth_parallel_wall_seconds": truth_seconds,
            "observed_wall_time_speedup": truth_seconds / proposal_seconds,
            "proposal_path_count": proposal_paths,
            "truth_action_path_count": truth_paths,
            "path_evaluation_ratio": truth_paths / proposal_paths,
            "training_time_excluded_as_amortized": True,
        },
        "claim_boundary": (
            "frozen_model_and_declared_synthetic_factorial_only; full simulation "
            "remains the independent certificate source"
        ),
    }


def _require_head_tracked_exact(repo_root: Path, path: Path) -> None:
    root = repo_root.resolve()
    target = path.resolve()
    try:
        relative = target.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("tracked freeze/proposal must stay inside repository") from exc
    tracked = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--error-unmatch", relative],
        capture_output=True,
        check=False,
    )
    if tracked.returncode != 0:
        raise ValueError(f"artifact is not committed at HEAD: {relative}")
    committed_oid = (
        subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", f"HEAD:{relative}"],
            text=True,
        )
        .strip()
        .lower()
    )
    working_oid = (
        subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "hash-object",
                "--path",
                relative,
                str(target),
            ],
            text=True,
        )
        .strip()
        .lower()
    )
    if committed_oid != working_oid:
        raise ValueError(f"working artifact differs from HEAD: {relative}")


def _load_and_verify_freeze(
    *,
    repo_root: Path,
    protocol_path: Path,
    freeze_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = validate_prospective_protocol(
        _read_json(protocol_path),
        repo_root=repo_root,
    )
    freeze = verify_protocol_freeze_identity(_read_json(freeze_path))
    expected = build_protocol_freeze(protocol, repo_root=repo_root)
    if freeze != expected:
        raise ValueError("committed protocol freeze differs from current model inputs")
    _require_head_tracked_exact(repo_root, protocol_path)
    _require_head_tracked_exact(repo_root, freeze_path)
    return protocol, freeze


def _validate_predictor_audit(
    audit: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    frozen = dict(contract)
    required = {
        "model_identity_sha256": frozen["model_identity_sha256"],
        "manifest_sha256": frozen["development_manifest_sha256"],
        "training_data_provenance_sha256": frozen["training_data_provenance_sha256"],
        "predictor_identities": frozen["predictor_identities"],
        "selected_candidate": frozen["selected_candidate"],
        "fit_reexecution_count": 0,
        "validation_outcomes_parsed": False,
    }
    for key, expected in required.items():
        if audit.get(key) != expected:
            raise ValueError(f"frozen predictor preflight differs at {key}")


def run_proposal_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    runtime_root: str | Path,
    tracked_output_path: str | Path,
    development_model_dir: str | Path,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Generate all eight proposals without opening formal paired truth."""

    from .full_state_graph_bank_runner import (
        generate_graph_kbe_bank,
        inspect_formal_process_exclusivity,
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_bridge import (
        build_exact_action_graph_state_bank,
        score_actions_with_frozen_predictors,
    )
    from .production_design_runner import (
        _build_params_from_frozen_config,
        _load_graph_bank_path_tapes,
        _load_risk_action_bridge_frozen_predictors,
        resolve_risk_action_bridge_small_wave_runtime,
    )

    root = Path(repo_root).resolve()
    protocol, freeze = _load_and_verify_freeze(
        repo_root=root,
        protocol_path=Path(protocol_path),
        freeze_path=Path(freeze_path),
    )
    identity = resolve_git_identity(root, require_clean=True)
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("prospective proposals require exclusive execution")
    runtime = resolve_risk_action_bridge_small_wave_runtime(
        logical_cpu_count=int(os.cpu_count() or 0),
        outer_units=1,
        inner_workers_per_unit=int(protocol["runtime"]["inner_workers_per_cell"]),
        native_threads=1,
    )
    graph_protocol_path = root / protocol["frozen_predictor"]["graph_protocol_path"]
    predictors, model_audit = _load_risk_action_bridge_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=graph_protocol_path,
        device=str(device),
    )
    _validate_predictor_audit(model_audit, protocol["frozen_predictor"])
    actions = actions_from_freeze(freeze)
    contexts = [dict(row) for row in freeze["analysis_contexts"]]
    output_root = Path(runtime_root)
    results = []
    stage_started = time.perf_counter()
    for context in contexts:
        context_id = str(context["analysis_context_id"])
        context_index = int(context["analysis_context_index"])
        bank_dir = output_root / "frozen_proposals" / "state_banks" / context_id
        bank_started = time.perf_counter()
        if (bank_dir / "sha256_manifest.json").is_file():
            bank_verification = verify_graph_kbe_bank_artifacts(bank_dir)
            metadata = _read_json(bank_dir / "run_metadata.json")
        else:
            generated = generate_graph_kbe_bank(
                repo_root=root,
                output_dir=bank_dir,
                case_id=context_id,
                replicate=-1,
                n_rep=int(protocol["sampling"]["proposal_paths_per_context"]),
                base_seed=proposal_seed(context_index, 1),
                worker_slots=int(protocol["runtime"]["inner_workers_per_cell"]),
                target_fractions=(0.2, 0.5, 0.8),
                block_length=4,
                require_clean_wt=True,
                phase="prospective_engineering_proposal",
                evidence_partition="frozen_proposals_frozen_before_truth",
                tau_min=0.0,
                doob_successor_mode="exact_event_csr",
                config_override=context["proposal_config"],
            )
            bank_verification = dict(generated["verification"])
            metadata = dict(generated["metadata"])
        bank_seconds = time.perf_counter() - bank_started
        if (
            int(metadata["path_count"])
            != int(protocol["sampling"]["proposal_paths_per_context"])
            or str(metadata["source_commit"]) != str(identity["source_commit"])
            or str(dict(metadata["workload_contract"])["source_config_sha256"])
            != str(context["proposal_config_sha256"])
        ):
            raise ValueError("prospective proposal bank identity differs")
        scoring_started = time.perf_counter()
        params = _build_params_from_frozen_config(
            context["proposal_config"],
            source_commit=str(identity["source_commit"]),
        )
        state_bank = build_exact_action_graph_state_bank(
            _load_graph_bank_path_tapes(bank_dir),
            params=params,
            actions=actions,
            max_paths=int(protocol["sampling"]["proposal_paths_per_context"]),
            max_states_per_path=12,
        )
        proposal = score_actions_with_frozen_predictors(
            state_bank,
            actions,
            predictors,
        )
        scoring_seconds = time.perf_counter() - scoring_started
        if proposal["exact_successor_gate_passed"] is not True:
            raise RuntimeError("prospective exact successor proposal gate failed")
        result = {
            "analysis_context_id": context_id,
            "analysis_context_index": context_index,
            "physical_cell_id": context["physical_cell_id"],
            "g_process_time_multiplier": context["g_process_time_multiplier"],
            "transport_time_multiplier": context["transport_time_multiplier"],
            "due_shift_min": context["due_shift_min"],
            "proposal_config_sha256": context["proposal_config_sha256"],
            "proposal_state_bank_manifest_sha256": bank_verification["manifest_sha256"],
            "proposal": proposal,
            "factor_aware_engineering_heuristic_action_id": (
                factor_aware_engineering_heuristic(
                    g_process_time_multiplier=float(
                        context["g_process_time_multiplier"]
                    ),
                    transport_time_multiplier=float(
                        context["transport_time_multiplier"]
                    ),
                )
            ),
            "timing": {
                "state_bank_generation_seconds": bank_seconds,
                "action_state_scoring_seconds": scoring_seconds,
                "total_screening_seconds": bank_seconds + scoring_seconds,
            },
            "formal_truth_outcomes_opened": False,
        }
        _write_json(
            output_root / "frozen_proposals" / "contexts" / f"{context_id}.json",
            result,
        )
        results.append(result)
    total_seconds = time.perf_counter() - stage_started
    payload = {
        "schema_version": PROPOSAL_SCHEMA_VERSION,
        "status": "all_proposals_frozen_before_truth",
        "formal_truth_outcomes_opened": False,
        "source_identity": identity,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "analysis_context_count": len(results),
        "contexts": results,
        "model_preflight": model_audit,
        "runtime_contract": runtime,
        "timing": {
            "total_wall_seconds": total_seconds,
            "context_screening_seconds_sum": float(
                sum(row["timing"]["total_screening_seconds"] for row in results)
            ),
            "training_time_included": False,
        },
        "fit_reexecution_count": 0,
        "weight_retune_count": 0,
        "cell_replacement_count": 0,
    }
    verify_frozen_proposals(
        payload,
        expected_context_ids=[str(row["analysis_context_id"]) for row in contexts],
    )
    _write_json(Path(tracked_output_path), payload)
    return payload


def _proposal_file_is_committed(repo_root: Path, proposal_path: Path) -> None:
    _require_head_tracked_exact(repo_root, proposal_path)


def run_truth_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    freeze_path: str | Path,
    proposal_path: str | Path,
    runtime_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Run the single fixed 1024-pair truth wave and analyze every context."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity,
        resolve_git_identity,
    )
    from .production_design_runner import (
        _run_scoped_applicability_paired_cell,
        resolve_risk_action_bridge_small_wave_runtime,
    )

    root = Path(repo_root).resolve()
    protocol, freeze = _load_and_verify_freeze(
        repo_root=root,
        protocol_path=Path(protocol_path),
        freeze_path=Path(freeze_path),
    )
    proposal_file = Path(proposal_path)
    _proposal_file_is_committed(root, proposal_file)
    proposals = verify_frozen_proposals(
        _read_json(proposal_file),
        expected_context_ids=[
            str(row["analysis_context_id"]) for row in freeze["analysis_contexts"]
        ],
    )
    identity = resolve_git_identity(root, require_clean=True)
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("prospective truth requires exclusive execution")
    runtime = resolve_risk_action_bridge_small_wave_runtime(
        logical_cpu_count=int(os.cpu_count() or 0),
        outer_units=int(protocol["runtime"]["outer_physical_cells"]),
        inner_workers_per_unit=int(protocol["runtime"]["inner_workers_per_cell"]),
        native_threads=int(protocol["runtime"]["native_threads_per_worker"]),
    )
    actions = actions_from_freeze(freeze)
    physical_cells = [dict(row) for row in freeze["physical_cells"]]
    runtime_path = Path(runtime_root)

    def run_cell(cell: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cell_id = str(cell["physical_cell_id"])
        cell_index = int(cell["physical_cell_index"])
        raw_path = (
            runtime_path / "paired_truth" / "raw" / cell_id / "paired_1024.npz"
        )
        started = time.perf_counter()
        arrays, paired = _run_scoped_applicability_paired_cell(
            cell["config"],
            actions,
            base_seed=truth_seed(cell_index, 1),
            n_pairs=int(protocol["sampling"]["truth_pairs_per_action_cell"]),
            worker_slots=int(protocol["runtime"]["inner_workers_per_cell"]),
            raw_path=raw_path,
            cell_id=cell_id,
        )
        seconds = time.perf_counter() - started
        result = {
            "physical_cell_id": cell_id,
            "physical_cell_index": cell_index,
            "config_sha256": cell["config_sha256"],
            "seed_vector_sha256": paired["seed_vector_sha256"],
            "raw_npz_sha256": paired["raw_npz_sha256"],
            "n_pairs": paired["n_pairs"],
            "paired_summary": paired,
            "wall_seconds": seconds,
        }
        _write_json(
            runtime_path / "paired_truth" / "cells" / f"{cell_id}.json",
            result,
        )
        return arrays, result

    truth_started = time.perf_counter()
    arrays_by_cell: dict[str, dict[str, Any]] = {}
    cell_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(
        max_workers=int(protocol["runtime"]["outer_physical_cells"]),
        thread_name_prefix="prospective-cell",
    ) as pool:
        futures = {pool.submit(run_cell, cell): cell for cell in physical_cells}
        for future in as_completed(futures):
            cell = futures[future]
            arrays, result = future.result()
            cell_id = str(cell["physical_cell_id"])
            arrays_by_cell[cell_id] = arrays
            cell_results[cell_id] = result
    truth_wall_seconds = time.perf_counter() - truth_started
    ordered_cells = [
        cell_results[str(cell["physical_cell_id"])] for cell in physical_cells
    ]
    proposals_by_context = {
        str(row["analysis_context_id"]): dict(row) for row in proposals["contexts"]
    }
    context_results = []
    for context in freeze["analysis_contexts"]:
        physical_cell_id = str(context["physical_cell_id"])
        cell_result = cell_results[physical_cell_id]
        context_results.append(
            build_context_analysis(
                context=context,
                frozen_proposal=proposals_by_context[
                    str(context["analysis_context_id"])
                ],
                truth_arrays=arrays_by_cell[physical_cell_id],
                actions=actions,
                seed_vector_sha256=str(cell_result["seed_vector_sha256"]),
                simultaneous_scope_count=int(
                    protocol["sampling"]["simultaneous_analysis_context_count"]
                ),
                family_alpha=float(protocol["sampling"]["family_alpha"]),
                regret_tolerance=float(protocol["sampling"]["regret_tolerance"]),
                benefit_grid=protocol["estimands"]["benefit_per_success_grid"],
                cost_scale_grid=protocol["estimands"]["cost_scale_grid"],
            )
        )
    truth_payload = {
        "schema_version": TRUTH_SCHEMA_VERSION,
        "status": "fixed_prospective_truth_complete",
        "source_identity": identity,
        "proposal_artifact_sha256": hashlib.sha256(
            proposal_file.read_bytes()
        ).hexdigest(),
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "runtime_contract": runtime,
        "process_exclusivity_audit": process_audit,
        "physical_cell_count": len(ordered_cells),
        "physical_cells": ordered_cells,
        "analysis_context_count": len(context_results),
        "contexts": context_results,
        "truth_parallel_wall_seconds": truth_wall_seconds,
        "fit_reexecution_count": 0,
        "weight_retune_count": 0,
        "cell_replacement_count": 0,
        "adaptive_sample_size_count": 0,
        "all_negative_and_unresolved_results_retained": True,
    }
    tracked = Path(tracked_root)
    _write_json(
        tracked / "paired_truth" / "truth_results.json",
        truth_payload,
    )
    proposal_path_count = ANALYSIS_CONTEXT_COUNT * int(
        protocol["sampling"]["proposal_paths_per_context"]
    )
    truth_action_path_count = (
        PHYSICAL_CELL_COUNT
        * len(actions)
        * int(protocol["sampling"]["truth_pairs_per_action_cell"])
    )
    summary = summarize_prospective_analysis(
        context_results,
        proposal_total_wall_seconds=float(proposals["timing"]["total_wall_seconds"]),
        truth_parallel_wall_seconds=truth_wall_seconds,
        proposal_path_count=proposal_path_count,
        truth_action_path_count=truth_action_path_count,
    )
    analysis_payload = {
        **summary,
        "status": "prospective_analysis_complete",
        "source_identity": identity,
        "protocol_freeze_identity_sha256": freeze["freeze_identity_sha256"],
        "proposal_artifact_sha256": truth_payload["proposal_artifact_sha256"],
        "truth_artifact_sha256": hashlib.sha256(_json_bytes(truth_payload)).hexdigest(),
        "contexts": context_results,
    }
    _write_json(
        tracked / "prospective_analysis" / "prospective_analysis.json",
        analysis_payload,
    )
    return analysis_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the prospective engineering-design study"
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)
    proposal_parser = subparsers.add_parser("proposal")
    truth_parser = subparsers.add_parser("truth")
    for subparser in (proposal_parser, truth_parser):
        subparser.add_argument("--repo-root", required=True)
        subparser.add_argument("--protocol", required=True)
        subparser.add_argument("--freeze", required=True)
        subparser.add_argument("--runtime-root", required=True)
    proposal_parser.add_argument("--tracked-output", required=True)
    proposal_parser.add_argument("--development-model-dir", required=True)
    proposal_parser.add_argument("--device", default="cuda:0")
    truth_parser.add_argument("--proposal-results", required=True)
    truth_parser.add_argument("--tracked-root", required=True)
    args = parser.parse_args(argv)
    if args.stage == "proposal":
        result = run_proposal_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            runtime_root=args.runtime_root,
            tracked_output_path=args.tracked_output,
            development_model_dir=args.development_model_dir,
            device=args.device,
        )
    else:
        result = run_truth_stage(
            repo_root=args.repo_root,
            protocol_path=args.protocol,
            freeze_path=args.freeze,
            proposal_path=args.proposal_results,
            runtime_root=args.runtime_root,
            tracked_root=args.tracked_root,
        )
    print(
        json.dumps(
            {
                "stage": args.stage,
                "status": result["status"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
