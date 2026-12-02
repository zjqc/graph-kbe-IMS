"""Authenticated runner for oracle-diversity round5.

It binds context qualification, method development, fixed-look confirmation,
and artifact-only publication to one frozen round5 protocol.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from . import oracle_diversity_round3_runner as runner_round3
from . import oracle_diversity_round4_runner as runner_round4
from .budgeted_action_ranking_runner import load_action_matrix
from .engineering_action_catalog import canonical_sha256
from .oracle_diversity_round5 import (
    RESULT_NAMESPACE,
    assess_round5_context,
    build_round5_seed_registry,
    compare_round5_replication,
    evaluate_round5_context_set,
    file_sha256,
    load_oracle_round5_protocol,
)

ROUND5_STAGE_IDS = (
    "preflight-round5",
    "stage-a-truth",
    "stage-a-assess",
    "stage-b-truth",
    "stage-b-assess",
    "freeze-contexts-round5",
    "method-proposals-round5",
    "method-truth-round5",
    "confirmation-proposals-round5",
    "confirmation-truth-round5",
    "confirmation-analysis-round5",
    "publish-round5",
)

run_context_truth_matrix = runner_round3.run_context_truth_matrix
matrix_json_summary = runner_round3.matrix_json_summary
verify_tracked_file_at_head = runner_round3.verify_tracked_file_at_head
initialize_stage_run = runner_round3.initialize_stage_run
append_stage_event = runner_round3.append_stage_event
build_runtime_environment_manifest = runner_round3.build_runtime_environment_manifest
_default_simulation = runner_round3._default_simulation
_write_json_atomic = runner_round3._write_json_atomic
_load_identified_payload = runner_round3._load_identified_payload
NATIVE_THREAD_ENVIRONMENT_KEYS = runner_round3.NATIVE_THREAD_ENVIRONMENT_KEYS
runner_round2 = runner_round3.runner_round2
runner_v1 = runner_round3.runner_round2.runner_v1
oracle_round2 = runner_round3.oracle_round2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=ROUND5_STAGE_IDS)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument(
        "--protocol", default="configs/oracle_diversity_round5.json"
    )
    parser.add_argument("--development-model-dir")
    parser.add_argument("--device", default="cuda:0")
    return parser


def _repo_path(repo_root: Path, value: str | Path, *, name: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = repo_root / path
    path = path.resolve()
    try:
        path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(f"oracle round5 {name} must stay inside the repository") from exc
    return path


def round5_stage_roots(
    protocol: Mapping[str, Any], *, repo_root: str | Path
) -> dict[str, Path]:
    root = Path(repo_root).resolve()
    if protocol.get("result_namespace") != RESULT_NAMESPACE:
        raise ValueError("oracle round5 result namespace differs")
    expected_run = f"artifacts/runs/{RESULT_NAMESPACE}"
    expected_result = f"artifacts/results/current/{RESULT_NAMESPACE}"
    if dict(protocol.get("result_roots", {})) != {
        "run_root": expected_run,
        "current_root": expected_result,
    }:
        raise ValueError("oracle round5 result roots differ")
    runtime_base = _repo_path(root, expected_run, name="run root")
    result_base = _repo_path(root, expected_result, name="result root")
    context = result_base / "context_freeze"
    runtime = runtime_base / "context_qualification"
    return {
        "runtime_base": runtime_base,
        "result_base": result_base,
        "development_freeze": result_base
        / "development"
        / "development_context_freeze.json",
        "preflight_result": result_base / "preflight",
        "stage_a_truth_result": context / "stage_a_truth",
        "stage_a_assess_result": context / "stage_a_assess",
        "stage_a_runtime": runtime / "stage_a" / "raw_action_matrix",
        "stage_b_truth_result": context / "stage_b_truth",
        "stage_b_assess_result": context / "stage_b_assess",
        "stage_b_runtime": runtime / "stage_b" / "raw_action_matrix",
        "freeze_result": context / "freeze",
        "context_freeze": context / "freeze" / "context_freeze.json",
    }


def _worker_plan(protocol: Mapping[str, Any]) -> dict[str, int]:
    raw = dict(dict(protocol.get("runtime", {})).get("truth_worker_plan", {}))
    plan = {
        key: int(raw.get(key, 0))
        for key in (
            "worker_slots",
            "outer_action_units",
            "inner_workers_per_unit",
            "native_threads_per_worker",
        )
    }
    if (
        min(plan.values()) <= 0
        or plan["outer_action_units"] * plan["inner_workers_per_unit"]
        != plan["worker_slots"]
        or plan["native_threads_per_worker"] != 1
    ):
        raise ValueError("oracle round5 truth worker plan differs")
    return plan


def _configured_physical_cells(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [
        deepcopy(dict(row))
        for row in dict(protocol.get("context_development", {})).get(
            "physical_cells", []
        )
    ]
    if len(rows) != 4:
        raise ValueError("oracle round5 requires exactly four frozen physical cells")
    return rows


def _apply_machine_pressure_parameters(
    config: dict[str, Any], parameters: Mapping[str, Any]
) -> None:
    resources = config["resources"]
    non_g_count = int(parameters["non_g_machine_count"])
    resources["machines_per_stage"] = {
        "T": non_g_count,
        "M": non_g_count,
        "D": non_g_count,
        "G": int(parameters["g_machine_count"]),
    }
    resources["agv_count"] = int(parameters["agv_count"])
    buffer_capacity = int(parameters["buffer_capacity"])
    resources["buffer_in_capacity"].update(
        {stage: buffer_capacity for stage in ("T", "M", "D", "G")}
    )
    resources["buffer_out_capacity"].update(
        {stage: buffer_capacity for stage in ("T", "M", "D")}
    )
    demand_multiplier = float(parameters["demand_multiplier"])
    config["demand"]["counts"] = {
        product: math.ceil(float(count) * demand_multiplier)
        for product, count in config["demand"]["counts"].items()
    }
    config["time"]["horizon_min"] = float(parameters["horizon_min"])
    non_g_multiplier = float(parameters["non_g_process_time_multiplier"])
    g_multiplier = float(parameters["g_process_time_multiplier"])
    for by_stage in config["products"]["proc_time_normal_min"].values():
        for stage in ("T", "M", "D"):
            if stage in by_stage:
                mean, sd = (float(value) for value in by_stage[stage])
                by_stage[stage] = [
                    mean * non_g_multiplier,
                    sd * non_g_multiplier,
                ]
        if "G" in by_stage:
            mean, sd = (float(value) for value in by_stage["G"])
            by_stage["G"] = [mean * g_multiplier, sd * g_multiplier]


def _apply_transport_pressure_parameters(
    config: dict[str, Any], parameters: Mapping[str, Any]
) -> None:
    resources = config["resources"]
    resources["machines_per_stage"] = {
        str(stage): int(count)
        for stage, count in dict(parameters["machines_per_stage"]).items()
    }
    resources["agv_count"] = int(parameters["agv_count"])
    buffer_capacity = int(parameters["buffer_capacity"])
    resources["buffer_in_capacity"].update(
        {stage: buffer_capacity for stage in ("T", "M", "D", "G")}
    )
    resources["buffer_out_capacity"].update(
        {stage: buffer_capacity for stage in ("T", "M", "D")}
    )
    demand_multiplier = float(parameters["demand_multiplier"])
    config["demand"]["counts"] = {
        product: math.ceil(float(count) * demand_multiplier)
        for product, count in config["demand"]["counts"].items()
    }
    config["time"]["horizon_min"] = float(parameters["horizon_min"])
    process_multiplier = float(parameters["process_time_multiplier"])
    for by_stage in config["products"]["proc_time_normal_min"].values():
        for stage in ("T", "M", "D", "G"):
            if stage in by_stage:
                mean, sd = (float(value) for value in by_stage[stage])
                by_stage[stage] = [
                    mean * process_multiplier,
                    sd * process_multiplier,
                ]
    transport_multiplier = float(parameters["transport_time_multiplier"])
    layout = config["layout"]
    layout["speed_m_per_min"] = float(layout["speed_m_per_min"]) / transport_multiplier
    layout["load_min"] = float(layout["load_min"]) * transport_multiplier
    layout["unload_min"] = float(layout["unload_min"]) * transport_multiplier


def _build_small_case_config(row: Mapping[str, Any]) -> dict[str, Any]:
    from configs.small_case_common import build_small_case

    base_case = str(row["base_case"])
    config = build_small_case(
        base_case,
        profile="validation",
        replicate=-1,
        due_shift_min=0.0,
    )
    builder = str(row.get("configuration_builder", ""))
    parameters = dict(row.get("parameters", {}))
    if builder == "explicit_machine_pressure_r001":
        _apply_machine_pressure_parameters(config, parameters)
        diagnostic = {
            "pilot_id": "machine_pressure_pilot_r001",
            "formal_grid_evidence": False,
            "physical_cell_id": str(row["physical_cell_id"]),
            "non_g_machine_count": int(parameters["non_g_machine_count"]),
            "g_machine_count": int(parameters["g_machine_count"]),
            "agv_count": int(parameters["agv_count"]),
            "non_g_process_time_multiplier": float(
                parameters["non_g_process_time_multiplier"]
            ),
            "g_process_time_multiplier": float(parameters["g_process_time_multiplier"]),
            "buffer_capacity": int(parameters["buffer_capacity"]),
            "demand_multiplier": float(parameters["demand_multiplier"]),
        }
    elif builder == "explicit_transport_pressure_r001":
        _apply_transport_pressure_parameters(config, parameters)
        diagnostic = {
            "pilot_id": "transport_pressure_pilot_r001",
            "formal_grid_evidence": False,
            "physical_cell_id": str(row["physical_cell_id"]),
            "machines_per_stage": deepcopy(parameters["machines_per_stage"]),
            "agv_count": int(parameters["agv_count"]),
            "process_time_multiplier": float(parameters["process_time_multiplier"]),
            "buffer_capacity": int(parameters["buffer_capacity"]),
            "demand_multiplier": float(parameters["demand_multiplier"]),
            "transport_time_multiplier": float(parameters["transport_time_multiplier"]),
        }
    else:
        raise ValueError("oracle round5 configuration builder differs")
    config["case_id"] = str(row["physical_cell_id"])
    config.setdefault("runtime_report", {})["oracle_diversity_diagnostic"] = (
        diagnostic
    )
    return config


def _build_round2_protocol_cell_config(
    row: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path | None,
) -> dict[str, Any]:
    if repo_root is None:
        raise ValueError("oracle round5 round2-backed physical cell requires repo_root")
    root = Path(repo_root).resolve()
    round2_path = _repo_path(
        root, str(protocol["lineage"]["round2_protocol_path"]), name="round2 protocol"
    )
    round2_protocol = oracle_round2.load_oracle_round2_protocol(round2_path, repo_root=root)
    for cell in oracle_round2.build_round2_physical_cells(round2_protocol):
        if str(cell["physical_cell_id"]) == str(row["physical_cell_id"]):
            return deepcopy(dict(cell["proposal_config"]))
    raise ValueError("oracle round5 round2-backed physical cell ID is absent from round2 protocol")


def _cell_config(
    row: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    if isinstance(row.get("proposal_config"), Mapping):
        return deepcopy(dict(row["proposal_config"]))
    builder = str(row.get("configuration_builder", ""))
    if builder == "round2_protocol_physical_cell":
        return _build_round2_protocol_cell_config(
            row, protocol=protocol, repo_root=repo_root
        )
    if builder in {
        "explicit_machine_pressure_r001",
        "explicit_transport_pressure_r001",
    }:
        return _build_small_case_config(row)
    raise ValueError("oracle round5 physical cell lacks an authenticated config builder")


def _cell_config_hash(row: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    expected = str(
        row.get("proposal_config_sha256", row.get("config_sha256", ""))
    ).lower()
    observed = canonical_sha256(config)
    if expected and observed != expected:
        raise ValueError("oracle round5 physical cell config hash differs")
    return observed


def _deadline_rows(cell: Mapping[str, Any]) -> list[dict[str, Any]]:
    if isinstance(cell.get("frozen_contexts"), Sequence):
        return [deepcopy(dict(row)) for row in cell["frozen_contexts"]]
    deadlines = cell.get("deadline_contexts_min", ())
    return [{"due_shift_min": float(value)} for value in deadlines]


def build_round5_physical_cells(
    protocol: Mapping[str, Any], *, repo_root: str | Path | None = None
) -> list[dict[str, Any]]:
    """Build the round5 protocol-declared buffer/machine/transport cells."""

    cells = []
    for index, raw in enumerate(_configured_physical_cells(protocol)):
        config = _cell_config(raw, protocol=protocol, repo_root=repo_root)
        config_hash = _cell_config_hash(raw, config)
        deadlines = [float(row["due_shift_min"]) for row in _deadline_rows(raw)]
        if len(deadlines) != 2:
            raise ValueError("oracle round5 physical cell requires two frozen deadlines")
        cell_id = str(raw["physical_cell_id"])
        payload = {
            key: deepcopy(value)
            for key, value in raw.items()
            if key not in {"proposal_config", "config"}
        }
        cells.append(
            {
                **payload,
                "schema_version": raw.get(
                    "schema_version", "oracle-round5-physical-cell-v1"
                ),
                "physical_cell_id": cell_id,
                "physical_cell_index": int(raw.get("physical_cell_index", index)),
                "cell_role": str(raw.get("cell_role", "")),
                "deadline_rule": "explicit_round5_integer_deadlines",
                "deadline_contexts_min": deadlines,
                "proposal_config": config,
                "proposal_config_sha256": config_hash,
            }
        )
    return cells


def build_round5_fixed_contexts(
    protocol: Mapping[str, Any], *, repo_root: str | Path | None = None
) -> list[dict[str, Any]]:
    contexts = []
    for cell in build_round5_physical_cells(protocol, repo_root=repo_root):
        context_rows = _deadline_rows(cell)
        for context_index, row in enumerate(context_rows):
            due_shift = float(row["due_shift_min"])
            context_id = str(
                row.get(
                    "analysis_context_id",
                    f"{cell['physical_cell_id']}__due_{due_shift:+.0f}",
                )
            )
            config = deepcopy(dict(cell["proposal_config"]))
            config["case_id"] = context_id
            if isinstance(config.get("demand"), Mapping) and isinstance(
                config["demand"].get("due_base_min"), Mapping
            ):
                config["demand"]["due_base_min"] = {
                    str(key): float(value) + due_shift
                    for key, value in config["demand"]["due_base_min"].items()
                }
            contexts.append(
                {
                    "schema_version": "oracle-round5-fixed-context-v1",
                    "analysis_context_id": context_id,
                    "analysis_context_index": len(contexts),
                    "physical_cell_id": str(cell["physical_cell_id"]),
                    "physical_cell_index": int(cell["physical_cell_index"]),
                    "cell_role": str(cell.get("cell_role", "")),
                    "due_shift_min": due_shift,
                    "expected_oracle_mechanism_family": str(
                        row.get(
                            "expected_oracle_mechanism_family",
                            row.get(
                                "oracle_mechanism_family",
                                cell.get("expected_oracle_mechanism_family", ""),
                            ),
                        )
                    ),
                    "truth_source": "same_physical_trace_deadline_recensoring",
                    "additional_truth_simulation_count": 0,
                    "proposal_config": config,
                    "proposal_config_sha256": canonical_sha256(config),
                }
            )
    if len(contexts) != 8:
        raise ValueError("oracle round5 requires exactly eight frozen contexts")
    return contexts


def compile_round5_primary_action_support(
    protocol: Mapping[str, Any], *, repo_root: str | Path
) -> dict[str, Any]:
    lineage = dict(protocol.get("lineage", {}))
    if lineage.get("round3_protocol_path"):
        round3_path = _repo_path(
            Path(repo_root).resolve(),
            str(lineage["round3_protocol_path"]),
            name="round3 protocol",
        )
        return runner_round3.compile_round3_primary_action_support(
            runner_round3.load_oracle_round3_protocol(round3_path, repo_root=repo_root),
            repo_root=repo_root,
        )
    return runner_round3.compile_round3_primary_action_support(protocol, repo_root=repo_root)


def _adapt_cells(cells: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "physical_cell_id": str(row["physical_cell_id"]),
            "config": deepcopy(dict(row["proposal_config"])),
            "config_sha256": str(row["proposal_config_sha256"]),
        }
        for row in cells
    ]


def execute_round5_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    raw_root: str | Path,
    stage: str,
    worker_plan: Mapping[str, Any],
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    if stage not in {"stage-a", "stage-b"}:
        raise ValueError("oracle round5 truth stage differs")
    cells = build_round5_physical_cells(protocol, repo_root=repo_root)
    actions = compile_round5_primary_action_support(protocol, repo_root=repo_root)[
        "primary_actions"
    ]
    roots = dict(protocol["sampling"]["seed_roots"])
    qualification = dict(protocol["qualification"])
    seed_key = "context_qualification" if stage == "stage-a" else "context_replication"
    pair_key = (
        "stage_a_pairs_per_action_cell"
        if stage == "stage-a"
        else "stage_b_pairs_per_action_cell"
    )
    stage_id = (
        "contextA_round5_context_qualification"
        if stage == "stage-a"
        else "contextB_round5_context_replication"
    )
    return run_context_truth_matrix(
        protocol=protocol,
        stage_id=stage_id,
        physical_cells=_adapt_cells(cells),
        actions=actions,
        seed_root=int(roots[seed_key]),
        n_pairs=int(qualification[pair_key]),
        worker_plan=deepcopy(dict(worker_plan)),
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )


def _matrix_identity_inputs(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], int, str]:
    cells = build_round5_physical_cells(protocol, repo_root=repo_root)
    adapted = _adapt_cells(cells)
    actions = compile_round5_primary_action_support(protocol, repo_root=repo_root)[
        "primary_actions"
    ]
    seed_key = "context_qualification" if stage == "stage-a" else "context_replication"
    pair_key = (
        "stage_a_pairs_per_action_cell"
        if stage == "stage-a"
        else "stage_b_pairs_per_action_cell"
    )
    stage_id = (
        "contextA_round5_context_qualification"
        if stage == "stage-a"
        else "contextB_round5_context_replication"
    )
    n_pairs = int(protocol["qualification"][pair_key])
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


def load_round5_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    raw_root: str | Path,
    summary_path: str | Path,
    stage: str,
) -> dict[str, Any]:
    if not Path(summary_path).is_file():
        raise FileNotFoundError(f"oracle round5 matrix summary is missing: {summary_path}")
    cells, actions, base_seed_by_cell, n_pairs, identity = _matrix_identity_inputs(
        protocol=protocol, repo_root=repo_root, stage=stage
    )
    matrix = load_action_matrix(
        raw_root=raw_root,
        physical_cells=_adapt_cells(cells),
        actions=actions,
        base_seed_by_cell=base_seed_by_cell,
        n_pairs=n_pairs,
        matrix_identity_sha256=identity,
    )
    expected = _load_identified_payload(
        Path(summary_path), identity_field="matrix_summary_sha256"
    )
    if matrix.get("scientific_result_sha256") != expected.get(
        "scientific_result_sha256"
    ) or matrix.get("matrix_identity_sha256") != expected.get("matrix_identity_sha256"):
        raise ValueError("oracle round5 truth matrix binding differs")
    return matrix


def assess_round5_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
    physical_cells: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle round5 matrix lacks arrays_by_cell")
    role_by_cell = {
        str(row["physical_cell_id"]): str(row.get("cell_role", ""))
        for row in physical_cells
    }
    rows = []
    for context in sorted(contexts, key=lambda row: str(row["analysis_context_id"])):
        cell_id = str(context["physical_cell_id"])
        arrays = arrays_by_cell.get(cell_id)
        if not isinstance(arrays, Mapping):
            raise TypeError("oracle round5 context lacks physical truth arrays")
        row = assess_round5_context(
            context=context,
            arrays_by_action=arrays,
            actions=actions,
            gate=protocol["context_gate"],
        )
        row["cell_role"] = role_by_cell[cell_id]
        row["expected_oracle_mechanism_family"] = str(
            context.get("expected_oracle_mechanism_family", "")
        )
        row["truth_source"] = "same_physical_trace_deadline_recensoring"
        row["additional_truth_simulation_count"] = 0
        rows.append(row)
    return rows


def _module_staging_root() -> Path:
    return Path(__file__).resolve().parent


def _evidence_path(repo_root: Path, value: str, *, name: str) -> Path:
    path = _repo_path(repo_root, value, name=name)
    if path.is_file():
        return path
    marker = "development/"
    normalized = str(value).replace("\\", "/")
    if marker in normalized:
        tail = normalized.split(marker, 1)[1]
        for candidate in (
            _module_staging_root() / "generated" / "development" / tail,
            _module_staging_root() / tail,
        ):
            if candidate.is_file():
                return candidate.resolve()
    return path


def _load_identified_json(path: Path, *, identity_field: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = str(value.get(identity_field, ""))
    body = deepcopy(dict(value))
    body.pop(identity_field, None)
    if not claimed or canonical_sha256(body) != claimed:
        raise ValueError(f"oracle round5 identified JSON differs: {path}")
    return value


def _gzip_identified_record(
    path: Path, *, identity_field: str, expected: Mapping[str, Any]
) -> dict[str, Any]:
    digest = hashlib.sha256()
    blocks: list[bytes] = []
    with gzip.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            blocks.append(block)
    raw = b"".join(blocks)
    value = json.loads(raw.decode("utf-8"))
    claimed = str(value.get(identity_field, ""))
    body = deepcopy(dict(value))
    body.pop(identity_field, None)
    if not claimed or canonical_sha256(body) != claimed:
        raise ValueError(f"oracle round5 compressed assessment identity differs: {path}")
    count = int(value.get("assessment_count", -1))
    if count != len(value.get("assessments", [])):
        raise ValueError(f"oracle round5 compressed assessment count differs: {path}")
    observed = {
        "archive_file_sha256": file_sha256(path),
        "uncompressed_file_sha256": digest.hexdigest(),
        "uncompressed_bytes": len(raw),
        "assessment_identity_sha256": claimed,
        "assessment_count": count,
    }
    if observed != dict(expected):
        raise ValueError(f"oracle round5 compressed assessment archive differs: {path}")
    return value


def _evidence_lineage_file_paths(
    evidence: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Path]:
    paths = {}
    for key, value in evidence.items():
        if key.endswith("_path") and isinstance(value, str):
            hash_key = f"{key[:-5]}_file_sha256"
            if hash_key not in evidence:
                raise ValueError(f"oracle round5 development evidence lacks {hash_key}")
            path = _evidence_path(repo_root, value, name=key)
            if file_sha256(path) != str(evidence[hash_key]).lower():
                raise ValueError(f"oracle round5 development evidence {key} hash differs")
            paths[key] = path
    return paths


def _validate_round5_development_json_evidence(
    paths: Mapping[str, Path], evidence: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    identified_specs = {
        "machine_pressure_design_path": "diagnostic_design_sha256",
        "machine_pressure_summary_path": "diagnostic_summary_sha256",
        "selected_raw_vector_manifest_path": "selected_raw_vector_manifest_sha256",
        "round4_stage_a_matrix_summary_path": "matrix_summary_sha256",
        "round4_stage_a_verdict_path": "stage_a_verdict_sha256",
        "round4_development_context_freeze_path": "development_context_freeze_sha256",
    }
    loaded = {
        key: _load_identified_json(paths[key], identity_field=field)
        for key, field in identified_specs.items()
        if key in paths
    }
    for key, field in (
        ("machine_pressure_design_path", "machine_pressure_design_sha256"),
        ("machine_pressure_summary_path", "machine_pressure_summary_sha256"),
        ("selected_raw_vector_manifest_path", "selected_raw_vector_manifest_sha256"),
        ("round4_stage_a_verdict_path", "round4_stage_a_verdict_sha256"),
        (
            "round4_development_context_freeze_path",
            "round4_development_context_freeze_sha256",
        ),
    ):
        if key in loaded and field in evidence:
            identity_field = identified_specs[key]
            if str(loaded[key][identity_field]) != str(evidence[field]):
                raise ValueError(f"oracle round5 development evidence {field} differs")
    return loaded


def _validate_round5_development_gzip_evidence(
    paths: Mapping[str, Path], evidence: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    specs = {
        "round4_stage_a_assessments_path": (
            "stage_a_assessments_sha256",
            "round4_stage_a_assessment_archive",
        ),
    }
    loaded = {}
    for path_key, (identity_field, archive_key) in specs.items():
        if path_key not in paths:
            continue
        archive = dict(evidence.get(archive_key, {}))
        loaded[path_key] = _gzip_identified_record(
            paths[path_key], identity_field=identity_field, expected=archive
        )
    if "round4_stage_a_assessments_path" in loaded and str(
        evidence.get("round4_stage_a_assessments_sha256", "")
    ) != str(
        dict(evidence["round4_stage_a_assessment_archive"])["assessment_identity_sha256"]
    ):
        raise ValueError("oracle round5 round4 assessment archive identity differs")
    return loaded


def _validate_round5_rounded_probe(
    paths: Mapping[str, Path],
    *,
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    probe = json.loads(
        paths["second_machine_rounded_probe_path"].read_text(encoding="utf-8")
    )
    claims = dict(freeze.get("development_evidence_claims", {}))
    by_due = {float(row["due_shift_min"]): row for row in probe.get("assessments", [])}
    if (
        probe.get("schema_version") != "oracle-round5-second-machine-rounded-probe-v1"
        or probe.get("additional_truth_simulation_count") != 0
        or probe.get("formal_truth_used") is not False
        or probe.get("raw_tree_sha256_before") != probe.get("raw_tree_sha256_after")
        or probe.get("development_seed_count") != 64
        or set(by_due) != {7.5, 8.0, 8.5, 15.5, 16.0, 16.5}
        or any(
            by_due[due].get("eligible") is not True
            or by_due[due].get("oracle_mechanism_family") != "machine"
            for due in (8.0, 16.0)
        )
        or claims.get("rounded_selection_additional_truth_simulation_count") != 0
        or claims.get("round5_formal_truth_simulation_count") != 0
        or claims.get("round4_formal_truth_used_as_development") is not True
        or claims.get("raw_tree_unchanged") is not True
        or claims.get("raw_tree_sha256_before") != probe.get("raw_tree_sha256_before")
        or claims.get("raw_tree_sha256_after") != probe.get("raw_tree_sha256_after")
    ):
        raise ValueError("oracle round5 rounded probe zero-simulation audit differs")
    return probe


def _validate_round5_round4_nogo_chain(
    loaded_json: Mapping[str, Mapping[str, Any]],
    loaded_gzip: Mapping[str, Mapping[str, Any]],
    evidence: Mapping[str, Any],
) -> None:
    matrix = loaded_json["round4_stage_a_matrix_summary_path"]
    verdict = loaded_json["round4_stage_a_verdict_path"]
    archive = loaded_gzip["round4_stage_a_assessments_path"]
    if (
        verdict.get("status") != "no_go_stage_a"
        or matrix.get("scientific_result_sha256")
        != archive.get("matrix_scientific_result_sha256")
        or matrix.get("matrix_summary_sha256") != archive.get("matrix_summary_sha256")
        or matrix.get("scientific_result_sha256")
        != evidence.get("round4_stage_a_matrix_scientific_result_sha256")
        or archive.get("stage_a_assessments_sha256")
        != evidence.get("round4_stage_a_assessments_sha256")
        or verdict.get("stage_a_verdict_sha256")
        != evidence.get("round4_stage_a_verdict_sha256")
        or verdict.get("stage_a_assessments_sha256")
        != archive.get("stage_a_assessments_sha256")
    ):
        raise ValueError("oracle round5 authenticated round4 NO-GO chain differs")


def _validate_selected_raw_vector_manifest(
    *,
    manifest: Mapping[str, Any],
    repo_root: Path,
) -> dict[str, dict[str, dict[str, Any]]]:
    if (
        manifest.get("schema_version") != "oracle-round5-selected-raw-vector-manifest-v1"
        or int(manifest.get("package_count", -1)) != 4
        or int(manifest.get("total_file_count", -1)) != 144
        or manifest.get("simulator_called") is not False
    ):
        raise ValueError("oracle round5 selected raw vector manifest shape differs")
    arrays_by_cell: dict[str, dict[str, dict[str, Any]]] = {}
    for package in manifest.get("packages", []):
        package_entries = list(package.get("entries", []))
        if int(package.get("file_count", -1)) != 36 or len(package_entries) != 36:
            raise ValueError("oracle round5 selected raw vector package shape differs")
        cell_id = str(package["physical_cell_id"])
        arrays_by_cell[cell_id] = {}
        entry_hash = canonical_sha256(package_entries)
        if entry_hash != str(package.get("tree_sha256", "")):
            raise ValueError("oracle round5 selected raw vector package tree differs")
        metadata_by_action = {}
        npz_by_action = {}
        for entry in package_entries:
            relative = str(entry["path"])
            path = _evidence_path(repo_root, relative, name="selected raw vector")
            if path.stat().st_size != int(entry["bytes"]) or file_sha256(path) != str(
                entry["file_sha256"]
            ):
                raise ValueError("oracle round5 selected raw vector file hash differs")
            if path.suffix == ".json":
                metadata = json.loads(path.read_text(encoding="utf-8"))
                metadata_by_action[str(metadata["action_id"])] = metadata
            elif path.suffix == ".npz":
                npz_by_action[path.stem] = path
        if set(metadata_by_action) != set(npz_by_action):
            raise ValueError("oracle round5 selected raw vector action set differs")
        for action_id, metadata in metadata_by_action.items():
            npz_path = npz_by_action[action_id]
            if (
                metadata.get("physical_cell_id") != cell_id
                or metadata.get("config_sha256") != package.get("config_sha256")
                or int(metadata.get("n_pairs", -1))
                != int(package.get("development_pair_count", -1))
                or metadata.get("raw_npz_sha256") != file_sha256(npz_path)
            ):
                raise ValueError("oracle round5 selected raw vector metadata differs")
            with np.load(npz_path, allow_pickle=False) as data:
                arrays_by_cell[cell_id][action_id] = {
                    key: data[key].copy() for key in data.files if key != "stage_names"
                }
    return arrays_by_cell


def _assert_scientific_fields_close(
    observed: Mapping[str, Any], expected: Mapping[str, Any], *, context_id: str
) -> None:
    fields = (
        "baseline_success",
        "split_baseline_success",
        "oracle_mechanism_family",
        "pooled_family_best_action_id",
        "pooled_family_scores",
        "pooled_family_uplift",
        "pooled_family_margin",
        "split_oracle_mechanism_families",
        "split_family_uplifts",
        "split_family_margins",
        "raw_exact_oracle_action_id",
        "practical_oracle_action_ids",
        "practical_reporting_action_id",
        "gate_slack_min",
        "seed_vector_sha256",
    )

    def compare(left: Any, right: Any, path: str) -> None:
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            if set(left) != set(right):
                raise ValueError(f"oracle round5 selected context {path} keys differ")
            for key in left:
                compare(left[key], right[key], f"{path}.{key}")
            return
        if isinstance(left, Sequence) and not isinstance(left, (str, bytes)):
            if not isinstance(right, Sequence) or isinstance(right, (str, bytes)):
                raise TypeError(f"oracle round5 selected context {path} type differs")
            if len(left) != len(right):
                raise ValueError(f"oracle round5 selected context {path} length differs")
            for index, (left_value, right_value) in enumerate(
                zip(left, right, strict=True)
            ):
                compare(left_value, right_value, f"{path}[{index}]")
            return
        if isinstance(left, (int, float)) or isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > 1e-12:
                raise ValueError(f"oracle round5 selected context {path} value differs")
            return
        if left != right:
            raise ValueError(f"oracle round5 selected context {path} value differs")

    for field in fields:
        compare(observed.get(field), expected.get(field), f"{context_id}.{field}")


def _validate_selected_context_recomputations(
    *,
    protocol: Mapping[str, Any],
    freeze: Mapping[str, Any],
    repo_root: Path,
    arrays_by_cell: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> None:
    actions = compile_round5_primary_action_support(protocol, repo_root=repo_root)[
        "primary_actions"
    ]
    expected_by_id = {
        str(row["analysis_context_id"]): dict(row)
        for row in freeze.get("selected_contexts", [])
    }
    if len(expected_by_id) != 8:
        raise ValueError("oracle round5 selected context count differs")
    for expected in expected_by_id.values():
        observed = assess_round5_context(
            context=expected,
            arrays_by_action=arrays_by_cell[str(expected["physical_cell_id"])],
            actions=actions,
            gate=protocol["context_gate"],
        )
        _assert_scientific_fields_close(
            observed,
            expected,
            context_id=str(expected["analysis_context_id"]),
        )


def validate_round5_development_evidence(
    protocol: Mapping[str, Any], *, freeze: Mapping[str, Any], repo_root: str | Path
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    evidence = dict(freeze.get("development_evidence_lineage", {}))
    paths = _evidence_lineage_file_paths(evidence, repo_root=root)
    loaded_json = _validate_round5_development_json_evidence(paths, evidence)
    loaded_gzip = _validate_round5_development_gzip_evidence(paths, evidence)
    _validate_round5_rounded_probe(paths, freeze=freeze)
    _validate_round5_round4_nogo_chain(loaded_json, loaded_gzip, evidence)
    round4_protocol_path = _repo_path(
        root,
        str(protocol["lineage"]["round4_protocol_path"]),
        name="round4 protocol",
    )
    round4_protocol = runner_round4.load_oracle_round4_protocol(round4_protocol_path, repo_root=root)
    round4_freeze = runner_round4.load_round4_development_freeze(round4_protocol, repo_root=root)
    if round4_freeze.get("development_context_freeze_sha256") != evidence.get(
        "round4_development_context_freeze_sha256"
    ):
        raise ValueError("oracle round5 authenticated round4 development freeze differs")
    manifest = loaded_json["selected_raw_vector_manifest_path"]
    arrays_by_cell = _validate_selected_raw_vector_manifest(
        manifest=manifest, repo_root=root
    )
    _validate_selected_context_recomputations(
        protocol=protocol,
        freeze=freeze,
        repo_root=root,
        arrays_by_cell=arrays_by_cell,
    )
    return {
        "schema_version": "oracle-round5-development-evidence-audit-v1",
        "valid": True,
        "additional_truth_simulation_count": 0,
        "raw_tree_unchanged": True,
        "development_evidence_path_count": len(paths),
        "selected_raw_vector_file_count": int(manifest["total_file_count"]),
        "selected_context_recomputed_count": 8,
    }


def load_round5_development_freeze(
    protocol: Mapping[str, Any], *, repo_root: str | Path
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    lineage = dict(protocol.get("lineage", {}))
    path = _repo_path(
        root,
        str(lineage.get("development_context_freeze_path", "")),
        name="development freeze",
    )
    if lineage.get("development_context_freeze_file_sha256") and file_sha256(
        path
    ) != str(lineage["development_context_freeze_file_sha256"]):
        raise ValueError("oracle round5 development freeze file hash differs")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema_version") != "oracle-round5-development-context-freeze-v1"
        or value.get("status") != "frozen_round5_context_design_before_round5_truth"
        or value.get("round5_formal_truth_used") is not False
        or value.get("manuscript_replacement_authorized") is not False
    ):
        raise ValueError("oracle round5 development freeze boundary differs")
    claimed = str(value.get("development_context_freeze_sha256", ""))
    if claimed:
        body = deepcopy(dict(value))
        body.pop("development_context_freeze_sha256", None)
        if canonical_sha256(body) != claimed:
            raise ValueError("oracle round5 development freeze identity differs")
    value["development_evidence_audit"] = validate_round5_development_evidence(
        protocol, freeze=value, repo_root=root
    )
    return value


def round5_formal_source_paths(
    repo_root: str | Path,
    *,
    protocol_path: str | Path,
    protocol: Mapping[str, Any],
) -> list[Path]:
    root = Path(repo_root).resolve()
    critical = [
        _repo_path(root, protocol_path, name="protocol"),
        root / "src/oracle_diversity_round5.py",
        root / "src/oracle_diversity_round5_runner.py",
        root / "src/oracle_diversity_round4.py",
        root / "src/oracle_diversity_round4_runner.py",
        root / "src/oracle_diversity_round3.py",
        root / "src/oracle_diversity_round3_runner.py",
        root / "src/oracle_diversity_round2_runner.py",
        root / "src/oracle_diversity_runner.py",
        root / "src/oracle_diversity_round5_method_runner.py",
        root / "src/oracle_diversity_round5_reporting.py",
    ]
    for section in (protocol.get("sources", {}), protocol.get("lineage", {})):
        for key, value in dict(section).items():
            if key.endswith("_path") and isinstance(value, str):
                critical.append(_repo_path(root, value, name=key))
    freeze_path = _repo_path(
        root,
        str(protocol["lineage"]["development_context_freeze_path"]),
        name="development freeze",
    )
    if freeze_path.is_file():
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        for section in (
            freeze.get("development_evidence_lineage", {}),
            freeze.get("development_lineage", {}),
        ):
            for key, value in dict(section).items():
                if key.endswith("_path") and isinstance(value, str):
                    critical.append(_repo_path(root, value, name=key))
        evidence = dict(freeze.get("development_evidence_lineage", {}))
        manifest_value = evidence.get("selected_raw_vector_manifest_path")
        if isinstance(manifest_value, str):
            manifest_path = _evidence_path(
                root, manifest_value, name="selected raw vector manifest"
            )
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for package in manifest.get("packages", []):
                    for entry in package.get("entries", []):
                        relative = entry.get("path")
                        if isinstance(relative, str):
                            critical.append(
                                _repo_path(root, relative, name="selected raw vector")
                            )
    round4_protocol_value = dict(protocol.get("lineage", {})).get("round4_protocol_path")
    if isinstance(round4_protocol_value, str):
        round4_protocol_path = _repo_path(root, round4_protocol_value, name="round4 protocol")
        round4_protocol = runner_round4.load_oracle_round4_protocol(round4_protocol_path, repo_root=root)
        critical.extend(
            runner_round4.round4_formal_source_paths(
                root,
                protocol_path=round4_protocol_path,
                protocol=round4_protocol,
            )
        )
    seen = set()
    deduped = []
    for path in critical:
        key = str(Path(path).resolve()).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(Path(path).resolve())
    return deduped


def verify_round5_formal_source_at_head(
    repo_root: str | Path,
    *,
    protocol_path: str | Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    paths = round5_formal_source_paths(root, protocol_path=protocol_path, protocol=protocol)
    audits = [verify_tracked_file_at_head(root, path) for path in paths]
    critical_file_sha256_by_path = {}
    for path, audit in zip(paths, audits, strict=True):
        relative = path.relative_to(root).as_posix()
        if isinstance(audit, Mapping) and audit.get("sha256"):
            critical_file_sha256_by_path[relative] = str(audit["sha256"])
        elif isinstance(audit, Mapping) and audit.get("file_sha256"):
            critical_file_sha256_by_path[relative] = str(audit["file_sha256"])
        else:
            critical_file_sha256_by_path[relative] = file_sha256(path)
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    allowed = (
        "artifacts/runs/oracle_diversity/",
        "artifacts/results/current/oracle_diversity/",
        "artifacts/runs/oracle_diversity_round2/",
        "artifacts/results/current/oracle_diversity_round2/",
        "artifacts/runs/oracle_diversity_round3/",
        "artifacts/results/current/oracle_diversity_round3/",
        "artifacts/runs/oracle_diversity_round4/",
        "artifacts/results/current/oracle_diversity_round4/",
        f"artifacts/runs/{RESULT_NAMESPACE}/",
        f"artifacts/results/current/{RESULT_NAMESPACE}/",
    )
    dirty = []
    legacy_dirty = []
    round5_dirty = []
    for line in status.splitlines():
        if not line.strip():
            continue
        relative = line[3:].strip().replace("\\", "/").strip('"')
        if " -> " in relative:
            relative = relative.split(" -> ", 1)[1]
        if any(relative.startswith(prefix) for prefix in allowed):
            if relative.startswith(
                (
                    f"artifacts/runs/{RESULT_NAMESPACE}/",
                    f"artifacts/results/current/{RESULT_NAMESPACE}/",
                )
            ):
                round5_dirty.append(line)
            else:
                legacy_dirty.append(line)
        else:
            dirty.append(relative)
    if dirty:
        raise ValueError(
            "oracle round5 formal source is dirty outside allowlisted roots: "
            + ", ".join(sorted(dirty))
        )
    source_commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .lower()
    )
    return {
        "schema_version": "oracle-round5-formal-source-audit-v1",
        "tracked_at_head": True,
        "byte_identical_to_head": True,
        "source_commit": source_commit,
        "critical_files": audits,
        "critical_file_sha256_by_path": critical_file_sha256_by_path,
        "allowed_dirty_roots": list(allowed),
        "legacy_dirty_paths": sorted(legacy_dirty),
        "legacy_dirty_state_sha256": canonical_sha256(sorted(legacy_dirty)),
        "round5_dirty_paths_at_check": sorted(round5_dirty),
        "disallowed_dirty_paths": [],
    }


def _identified(payload: Mapping[str, Any], *, identity_field: str) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value[identity_field] = canonical_sha256(value)
    return value


def _write_authenticated(
    path: Path, payload: Mapping[str, Any], *, identity_field: str
) -> dict[str, Any]:
    value = _identified(payload, identity_field=identity_field)
    if path.is_file():
        observed = _load_identified_payload(path, identity_field=identity_field)
        if observed != value:
            raise ValueError(f"oracle round5 resumed artifact differs: {path}")
        return observed
    _write_json_atomic(path, value)
    return value


def _write_matrix_summary(
    path: Path,
    matrix: Mapping[str, Any],
    *,
    schema_version: str,
    source_commit: str,
    protocol_freeze_sha256: str,
) -> dict[str, Any]:
    summary = matrix_json_summary(matrix)
    if "arrays_by_cell" in summary:
        raise RuntimeError("oracle round5 matrix summary retained raw arrays")
    return _write_authenticated(
        path,
        {
            "schema_version": schema_version,
            **summary,
            "source_commit": str(source_commit),
            "protocol_freeze_sha256": str(protocol_freeze_sha256),
        },
        identity_field="matrix_summary_sha256",
    )


def evaluate_round5_stage(
    assessments: Sequence[Mapping[str, Any]],
    *,
    reference_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    stage: str,
) -> dict[str, Any]:
    if stage not in {"stage-a", "stage-b"}:
        raise ValueError("oracle round5 verdict stage differs")
    observed = [deepcopy(dict(row)) for row in assessments]
    reference = [deepcopy(dict(row)) for row in reference_rows]
    observed_by_id = {str(row["analysis_context_id"]): row for row in observed}
    reference_by_id = {str(row["analysis_context_id"]): row for row in reference}
    reasons = []
    audits = []
    if set(observed_by_id) != set(reference_by_id) or len(observed_by_id) != 8:
        reasons.append("context_identity_drift")
    for context_id in sorted(reference_by_id):
        if context_id not in observed_by_id:
            continue
        audit = compare_round5_replication(
            reference_by_id[context_id], observed_by_id[context_id]
        )
        audits.append(audit)
        reasons.extend(audit["reasons"])
    set_verdict = evaluate_round5_context_set(observed, gate=protocol["context_gate"])
    reasons.extend(set_verdict["reasons"])
    qualified = not reasons
    stage_key = stage.replace("-", "_")
    return {
        "schema_version": "oracle-round5-stage-verdict-v1",
        "stage": stage,
        "status": f"qualified_{stage_key}" if qualified else f"no_go_{stage_key}",
        "reasons": sorted(set(reasons)),
        "replication_audits": audits,
        "raw_exact_id_drift_count": sum(
            int(row["raw_exact_id_drift"]) for row in audits
        ),
        "context_set_verdict": set_verdict,
        "gate_lowered": False,
        "seed_extension_used": False,
        "buffer_monotonicity_required": False,
        "same_exact_buffer_id_required": False,
        "manuscript_replacement_authorized": False,
    }


def _validate_round5_matrix_summary_binding(
    matrix_summary: Mapping[str, Any],
    *,
    stage: str,
    source_commit: str,
    protocol_sha256: str,
    protocol_freeze_sha256: str,
) -> dict[str, Any]:
    if stage not in {"stage-a", "stage-b"}:
        raise ValueError("oracle round5 matrix-summary stage differs")
    expected_stage_id = (
        "contextA_round5_context_qualification"
        if stage == "stage-a"
        else "contextB_round5_context_replication"
    )
    if (
        str(matrix_summary.get("source_commit", "")) != str(source_commit)
        or str(matrix_summary.get("protocol_sha256", "")) != str(protocol_sha256)
        or str(matrix_summary.get("protocol_freeze_sha256", ""))
        != str(protocol_freeze_sha256)
        or str(matrix_summary.get("stage_id", "")) != expected_stage_id
        or not str(matrix_summary.get("matrix_summary_sha256", ""))
        or not str(matrix_summary.get("scientific_result_sha256", ""))
    ):
        raise ValueError("oracle round5 matrix-summary binding differs")
    return deepcopy(dict(matrix_summary))


def validate_round5_stage_chain(
    *,
    stage: str,
    matrix_summary: Mapping[str, Any],
    assessment_artifact: Mapping[str, Any],
    verdict: Mapping[str, Any],
    source_commit: str,
    protocol_sha256: str,
    protocol_freeze_sha256: str,
    protocol: Mapping[str, Any],
    reference_rows: Sequence[Mapping[str, Any]],
    reference_stage_a_assessments_sha256: str | None = None,
    require_go: bool,
) -> dict[str, Any]:
    """Authenticate one round5 truth -> assessment -> verdict chain without simulation."""

    if stage not in {"stage-a", "stage-b"}:
        raise ValueError("oracle round5 stage-chain stage differs")
    stage_key = stage.replace("-", "_")
    expected = (
        str(source_commit),
        str(protocol_sha256),
        str(protocol_freeze_sha256),
    )
    for artifact in (matrix_summary, assessment_artifact, verdict):
        observed = (
            str(artifact.get("source_commit", "")),
            str(artifact.get("protocol_sha256", "")),
            str(artifact.get("protocol_freeze_sha256", "")),
        )
        if observed != expected:
            raise ValueError("oracle round5 stage-chain source/protocol binding differs")
    _validate_round5_matrix_summary_binding(
        matrix_summary,
        stage=stage,
        source_commit=source_commit,
        protocol_sha256=protocol_sha256,
        protocol_freeze_sha256=protocol_freeze_sha256,
    )
    matrix_hash = str(matrix_summary.get("scientific_result_sha256", ""))
    matrix_summary_hash = str(matrix_summary.get("matrix_summary_sha256", ""))
    assessment_hash = str(
        assessment_artifact.get(f"{stage_key}_assessments_sha256", "")
    )
    if (
        str(assessment_artifact.get("matrix_scientific_result_sha256", ""))
        != matrix_hash
        or str(assessment_artifact.get("matrix_summary_sha256", ""))
        != matrix_summary_hash
        or not assessment_hash
        or str(verdict.get(f"{stage_key}_assessments_sha256", "")) != assessment_hash
    ):
        raise ValueError("oracle round5 stage-chain artifact hash binding differs")
    rows = list(assessment_artifact.get("assessments", []))
    if (
        int(assessment_artifact.get("assessment_count", -1)) != len(rows)
        or len(rows) != 8
        or assessment_artifact.get("additional_truth_simulation_count") != 0
        or assessment_artifact.get("proposal_fields_read") != []
    ):
        raise ValueError("oracle round5 stage-chain assessment content differs")
    if any(
        artifact.get("manuscript_replacement_authorized") is not False
        for artifact in (assessment_artifact, verdict)
    ):
        raise ValueError("oracle round5 stage-chain publication boundary differs")
    if stage == "stage-b":
        expected_reference = str(reference_stage_a_assessments_sha256 or "")
        if not expected_reference or any(
            str(artifact.get("reference_stage_a_assessments_sha256", ""))
            != expected_reference
            for artifact in (assessment_artifact, verdict)
        ):
            raise ValueError("oracle round5 Stage A reference binding differs")
    expected_status = f"qualified_{stage_key}"
    if require_go and verdict.get("status") != expected_status:
        label = "Stage A GO" if stage == "stage-a" else "Stage B GO"
        raise RuntimeError(f"oracle round5 {label} is required")
    recomputed = evaluate_round5_stage(
        rows,
        reference_rows=reference_rows,
        protocol=protocol,
        stage=stage,
    )
    for key, expected_value in recomputed.items():
        if verdict.get(key) != expected_value:
            raise ValueError("oracle round5 stage-chain semantic verdict differs")
    return {
        "schema_version": "oracle-round5-stage-chain-audit-v1",
        "valid": True,
        "stage": stage,
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "protocol_freeze_sha256": str(protocol_freeze_sha256),
        "matrix_scientific_result_sha256": matrix_hash,
        "matrix_summary_sha256": matrix_summary_hash,
        f"{stage_key}_assessments_sha256": assessment_hash,
        f"{stage_key}_verdict_sha256": verdict.get(f"{stage_key}_verdict_sha256"),
        "reference_stage_a_assessments_sha256": (
            reference_stage_a_assessments_sha256 if stage == "stage-b" else None
        ),
        "assessment_count": len(rows),
    }


def _load_round5_stage_chain(
    paths: Mapping[str, Path], *, stage: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if stage not in {"stage-a", "stage-b"}:
        raise ValueError("oracle round5 stage-chain stage differs")
    stage_key = stage.replace("-", "_")
    matrix = _load_identified_payload(
        paths[f"{stage_key}_truth_result"] / "matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    assessments = _load_identified_payload(
        paths[f"{stage_key}_assess_result"] / "assessments.json",
        identity_field=f"{stage_key}_assessments_sha256",
    )
    verdict = _load_identified_payload(
        paths[f"{stage_key}_assess_result"] / f"{stage_key}_verdict.json",
        identity_field=f"{stage_key}_verdict_sha256",
    )
    return matrix, assessments, verdict


def _load_protocol(
    repo_root: str | Path, protocol_path: str | Path
) -> tuple[Path, Path, dict[str, Any], dict[str, Path]]:
    root = Path(repo_root).resolve()
    path = _repo_path(root, protocol_path, name="protocol")
    protocol = load_oracle_round5_protocol(path, repo_root=root)
    return root, path, protocol, round5_stage_roots(protocol, repo_root=root)


def _preflight_binding(
    *,
    root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = verify_round5_formal_source_at_head(
        root, protocol_path=protocol_path, protocol=protocol
    )
    freeze = _load_identified_payload(
        paths["preflight_result"] / "protocol_freeze.json",
        identity_field="protocol_freeze_sha256",
    )
    frozen_source = _load_identified_payload(
        paths["preflight_result"] / "formal_source_audit.json",
        identity_field="formal_source_audit_sha256",
    )
    development = load_round5_development_freeze(protocol, repo_root=root)
    if (
        freeze.get("status") != "frozen_before_round5_truth"
        or freeze.get("source_commit") != source["source_commit"]
        or freeze.get("protocol_sha256") != canonical_sha256(protocol)
        or freeze.get("protocol_file_sha256") != file_sha256(protocol_path)
        or freeze.get("worker_plan") != _worker_plan(protocol)
        or freeze.get("formal_source_audit_sha256")
        != frozen_source.get("formal_source_audit_sha256")
        or source.get("critical_file_sha256_by_path")
        != frozen_source.get("critical_file_sha256_by_path")
        or source.get("legacy_dirty_state_sha256")
        != frozen_source.get("legacy_dirty_state_sha256")
        or freeze.get("development_context_freeze_sha256")
        != development.get("development_context_freeze_sha256")
        or freeze.get("development_evidence_audit")
        != development.get("development_evidence_audit")
        or freeze.get("preflight_runtime_audit_sha256")
        != _load_identified_payload(
            paths["preflight_result"] / "preflight_runtime_audit.json",
            identity_field="preflight_runtime_audit_sha256",
        ).get("preflight_runtime_audit_sha256")
    ):
        raise ValueError("oracle round5 preflight binding differs")
    return source, freeze


def _truth_launch_audit(root: Path, *, protocol: Mapping[str, Any]) -> dict[str, Any]:
    plan = _worker_plan(protocol)
    native = {key: os.environ.get(key) for key in NATIVE_THREAD_ENVIRONMENT_KEYS}
    if any(value != "1" for value in native.values()):
        raise RuntimeError("oracle round5 truth requires native thread environment set to 1")
    process = runner_round2.audit_host_formal_python_processes(root)
    if "oracle_diversity_round5_runner" not in tuple(
        getattr(runner_round2, "_FORMAL_PROCESS_MARKERS", ())
    ):
        raise RuntimeError("oracle round5 runner marker is absent from persisted host audit")
    if process.get("exclusive") is not True:
        raise RuntimeError("oracle round5 truth requires host-wide formal process exclusivity")
    if int(os.cpu_count() or 0) < plan["worker_slots"]:
        raise RuntimeError("oracle round5 host CPU capacity is below frozen worker slots")
    return {
        "schema_version": "oracle-round5-truth-launch-audit-v1",
        "native_thread_environment": native,
        "host_formal_process_audit": process,
        "worker_plan": plan,
    }


def run_preflight_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source = verify_round5_formal_source_at_head(
        root, protocol_path=resolved, protocol=protocol
    )
    development = load_round5_development_freeze(protocol, repo_root=root)
    seeds = build_round5_seed_registry(protocol)
    process = runner_round2.build_round2_preflight_runtime_audit(root, protocol=protocol)
    stage_root = paths["preflight_result"]
    initialize_stage_run(
        stage_root,
        command={
            "stage": "preflight-round5",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
        },
    )
    source_artifact = _write_authenticated(
        stage_root / "formal_source_audit.json",
        source,
        identity_field="formal_source_audit_sha256",
    )
    seed_artifact = _write_authenticated(
        stage_root / "seed_registry.json",
        seeds,
        identity_field="seed_registry_artifact_sha256",
    )
    runtime_artifact = _write_authenticated(
        stage_root / "preflight_runtime_audit.json",
        process,
        identity_field="preflight_runtime_audit_sha256",
    )
    return _write_authenticated(
        stage_root / "protocol_freeze.json",
        {
            "schema_version": "oracle-round5-protocol-freeze-v1",
            "status": "frozen_before_round5_truth",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "protocol_file_sha256": file_sha256(resolved),
            "worker_plan": _worker_plan(protocol),
            "formal_source_audit_sha256": source_artifact["formal_source_audit_sha256"],
            "seed_registry_artifact_sha256": seed_artifact[
                "seed_registry_artifact_sha256"
            ],
            "preflight_runtime_audit_sha256": runtime_artifact[
                "preflight_runtime_audit_sha256"
            ],
            "development_context_freeze_sha256": development.get(
                "development_context_freeze_sha256"
            ),
            "development_evidence_audit": development["development_evidence_audit"],
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        identity_field="protocol_freeze_sha256",
    )


def _run_truth_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    stage: str,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root, protocol_path=resolved, protocol=protocol, paths=paths
    )
    if stage == "stage-b":
        matrix_a, assessments_a, verdict_a = _load_round5_stage_chain(
            paths, stage="stage-a"
        )
        development_rows = load_round5_development_freeze(protocol, repo_root=root)[
            "selected_contexts"
        ]
        pretruth_binding = validate_round5_stage_chain(
            stage="stage-a",
            matrix_summary=matrix_a,
            assessment_artifact=assessments_a,
            verdict=verdict_a,
            source_commit=source["source_commit"],
            protocol_sha256=canonical_sha256(protocol),
            protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
            protocol=protocol,
            reference_rows=development_rows,
            require_go=True,
        )
    else:
        pretruth_binding = None
    stage_key = stage.replace("-", "_")
    stage_root = paths[f"{stage_key}_truth_result"]
    raw_root = paths[f"{stage_key}_runtime"]
    command = {
        "stage": f"{stage}-truth",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_sha256": freeze.get("protocol_freeze_sha256"),
        "raw_root": str(raw_root.resolve()),
    }
    if pretruth_binding is not None:
        command["stage_a_pretruth_binding_audit"] = pretruth_binding
    launch = _truth_launch_audit(root, protocol=protocol)
    with runner_round2.round2_truth_host_lease(
        repo_root=root, stage_id=f"oracle-round5-{stage}-truth"
    ) as lease:
        initialize_stage_run(stage_root, command=command)
        _write_authenticated(
            stage_root / "runtime_environment.json",
            build_runtime_environment_manifest(),
            identity_field="runtime_environment_sha256",
        )
        _write_authenticated(
            stage_root / "truth_launch_audit.json",
            {**launch, "host_truth_lease": deepcopy(dict(lease))},
            identity_field="truth_launch_audit_sha256",
        )
        append_stage_event(stage_root, {"event": f"{stage}_truth_started"})
        matrix = execute_round5_truth_matrix(
            protocol=protocol,
            repo_root=root,
            raw_root=raw_root,
            stage=stage,
            worker_plan=freeze["worker_plan"],
            simulation_fn=simulation_fn,
        )
        summary = _write_matrix_summary(
            stage_root / "matrix_summary.json",
            matrix,
            schema_version=f"oracle-round5-{stage}-matrix-summary-v1",
            source_commit=source["source_commit"],
            protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
        )
        append_stage_event(stage_root, {"event": f"{stage}_truth_complete"})
        return summary


def run_stage_a_truth(**kwargs: Any) -> dict[str, Any]:
    return _run_truth_stage(stage="stage-a", **kwargs)


def run_stage_b_truth(**kwargs: Any) -> dict[str, Any]:
    return _run_truth_stage(stage="stage-b", **kwargs)


def _run_assess_stage(
    *, repo_root: str | Path, protocol_path: str | Path, stage: str
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root, protocol_path=resolved, protocol=protocol, paths=paths
    )
    if stage == "stage-a":
        reference = load_round5_development_freeze(protocol, repo_root=root)[
            "selected_contexts"
        ]
        reference_hash = None
    else:
        matrix_a, stage_a, stage_a_verdict = _load_round5_stage_chain(
            paths, stage="stage-a"
        )
        development = load_round5_development_freeze(protocol, repo_root=root)[
            "selected_contexts"
        ]
        validate_round5_stage_chain(
            stage="stage-a",
            matrix_summary=matrix_a,
            assessment_artifact=stage_a,
            verdict=stage_a_verdict,
            source_commit=source["source_commit"],
            protocol_sha256=canonical_sha256(protocol),
            protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
            protocol=protocol,
            reference_rows=development,
            require_go=True,
        )
        reference = stage_a["assessments"]
        reference_hash = str(stage_a["stage_a_assessments_sha256"])
    stage_key = stage.replace("-", "_")
    truth_result = paths[f"{stage_key}_truth_result"]
    raw_root = paths[f"{stage_key}_runtime"]
    matrix = load_round5_truth_matrix(
        protocol=protocol,
        repo_root=root,
        raw_root=raw_root,
        summary_path=truth_result / "matrix_summary.json",
        stage=stage,
    )
    matrix_artifact = _load_identified_payload(
        truth_result / "matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    _validate_round5_matrix_summary_binding(
        matrix_artifact,
        stage=stage,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
        protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
    )
    cells = build_round5_physical_cells(protocol, repo_root=root)
    contexts = build_round5_fixed_contexts(protocol, repo_root=root)
    actions = compile_round5_primary_action_support(protocol, repo_root=root)[
        "primary_actions"
    ]
    assessments = assess_round5_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=actions,
        matrix=matrix,
        physical_cells=cells,
    )
    stage_root = paths[f"{stage_key}_assess_result"]
    initialize_stage_run(
        stage_root,
        command={
            "stage": f"{stage}-assess",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "additional_truth_simulation_count": 0,
        },
    )
    artifact = _write_authenticated(
        stage_root / "assessments.json",
        {
            "schema_version": f"oracle-round5-{stage}-assessments-v1",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
            "matrix_summary_sha256": matrix_artifact["matrix_summary_sha256"],
            "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
            "assessment_count": len(assessments),
            "assessments": assessments,
            "proposal_fields_read": [],
            "additional_truth_simulation_count": 0,
            "manuscript_replacement_authorized": False,
            **(
                {"reference_stage_a_assessments_sha256": reference_hash}
                if reference_hash is not None
                else {}
            ),
        },
        identity_field=f"{stage_key}_assessments_sha256",
    )
    verdict = evaluate_round5_stage(
        assessments,
        reference_rows=reference,
        protocol=protocol,
        stage=stage,
    )
    return _write_authenticated(
        stage_root / f"{stage_key}_verdict.json",
        {
            **verdict,
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
            **(
                {"reference_stage_a_assessments_sha256": reference_hash}
                if reference_hash is not None
                else {}
            ),
            f"{stage_key}_assessments_sha256": artifact[
                f"{stage_key}_assessments_sha256"
            ],
        },
        identity_field=f"{stage_key}_verdict_sha256",
    )


def run_stage_a_assess(**kwargs: Any) -> dict[str, Any]:
    return _run_assess_stage(stage="stage-a", **kwargs)


def run_stage_b_assess(**kwargs: Any) -> dict[str, Any]:
    return _run_assess_stage(stage="stage-b", **kwargs)


def run_freeze_contexts_round5(
    *, repo_root: str | Path, protocol_path: str | Path
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root, protocol_path=resolved, protocol=protocol, paths=paths
    )
    matrix_a, stage_a, verdict_a = _load_round5_stage_chain(paths, stage="stage-a")
    development = load_round5_development_freeze(protocol, repo_root=root)[
        "selected_contexts"
    ]
    validate_round5_stage_chain(
        stage="stage-a",
        matrix_summary=matrix_a,
        assessment_artifact=stage_a,
        verdict=verdict_a,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
        protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
        protocol=protocol,
        reference_rows=development,
        require_go=True,
    )
    matrix_b, stage_b, verdict = _load_round5_stage_chain(paths, stage="stage-b")
    binding = validate_round5_stage_chain(
        stage="stage-b",
        matrix_summary=matrix_b,
        assessment_artifact=stage_b,
        verdict=verdict,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
        protocol_freeze_sha256=freeze["protocol_freeze_sha256"],
        protocol=protocol,
        reference_rows=stage_a["assessments"],
        reference_stage_a_assessments_sha256=stage_a["stage_a_assessments_sha256"],
        require_go=False,
    )
    if verdict.get("status") != "qualified_stage_b":
        return _write_authenticated(
            paths["freeze_result"] / "context_selection_verdict.json",
            {
                "schema_version": "oracle-round5-context-freeze-v1",
                "status": "blocked_no_round5_context_freeze",
                "source_commit": source["source_commit"],
                "protocol_sha256": canonical_sha256(protocol),
                "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
                "freeze_input_binding_audit": binding,
                "manuscript_replacement_authorized": False,
            },
            identity_field="context_selection_verdict_sha256",
        )
    return _write_authenticated(
        paths["context_freeze"],
        {
            "schema_version": "oracle-round5-context-freeze-v1",
            "status": "frozen_round5_mechanism_diverse_contexts",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
            "selected_contexts": stage_b["assessments"],
            "stage_b_verdict_sha256": verdict["stage_b_verdict_sha256"],
            "freeze_input_binding_audit": binding,
            "truth_oracle_semantics": "winning_mechanism_family_with_practical_action_set",
            "buffer_monotonicity_claimed": False,
            "same_exact_buffer_id_required": False,
            "manuscript_replacement_authorized": False,
            "tracked_at_head_required_before_method_stages": True,
        },
        identity_field="context_freeze_sha256",
    )


def run_method_proposals_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_method_proposals_round5 as run,
    )

    return run(**kwargs)


def run_method_truth_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_method_truth_round5 as run,
    )

    return run(**kwargs)


def run_confirmation_proposals_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_confirmation_proposals_round5 as run,
    )

    return run(**kwargs)


def run_confirmation_truth_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_confirmation_truth_round5 as run,
    )

    return run(**kwargs)


def run_confirmation_analysis_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_confirmation_analysis_round5 as run,
    )

    return run(**kwargs)


def run_publish_round5(**kwargs: Any) -> dict[str, Any]:
    from .oracle_diversity_round5_method_runner import (
        run_publish_round5 as run,
    )

    return run(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common = {"repo_root": args.repo_root, "protocol_path": args.protocol}
    if args.stage == "preflight-round5":
        result = run_preflight_round5(**common)
    elif args.stage == "stage-a-truth":
        result = run_stage_a_truth(**common)
    elif args.stage == "stage-a-assess":
        result = run_stage_a_assess(**common)
    elif args.stage == "stage-b-truth":
        result = run_stage_b_truth(**common)
    elif args.stage == "stage-b-assess":
        result = run_stage_b_assess(**common)
    elif args.stage == "freeze-contexts-round5":
        result = run_freeze_contexts_round5(**common)
    elif args.stage == "method-proposals-round5":
        result = run_method_proposals_round5(
            **common,
            development_model_dir=args.development_model_dir,
            device=args.device,
        )
    elif args.stage == "method-truth-round5":
        result = run_method_truth_round5(**common)
    elif args.stage == "confirmation-proposals-round5":
        result = run_confirmation_proposals_round5(
            **common,
            development_model_dir=args.development_model_dir,
            device=args.device,
        )
    elif args.stage == "confirmation-truth-round5":
        result = run_confirmation_truth_round5(**common)
    elif args.stage == "confirmation-analysis-round5":
        result = run_confirmation_analysis_round5(**common)
    elif args.stage == "publish-round5":
        result = run_publish_round5(**common)
    else:
        raise AssertionError(f"unrouted oracle round5 stage: {args.stage}")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
