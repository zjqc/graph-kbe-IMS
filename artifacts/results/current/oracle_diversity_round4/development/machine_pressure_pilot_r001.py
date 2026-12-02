"""Development-only oracle pilot for a physically explicit G-machine bottleneck."""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from configs.small_case_common import build_small_case
from src.engineering_action_catalog import canonical_sha256
from src.oracle_diversity import (
    compile_primary_action_support,
    load_oracle_protocol,
)
from src.oracle_diversity_runner import (
    matrix_json_summary,
    run_context_truth_matrix,
)
from src.oracle_diversity_round3 import (
    assess_round3_context,
    file_sha256,
    load_oracle_round3_protocol,
)


REPO_ROOT = Path(r"<WORKTREES>\oracle_diversity")
V1_PROTOCOL_PATH = REPO_ROOT / "configs" / "oracle_diversity.json"
ROUND3_PROTOCOL_PATH = REPO_ROOT / "configs" / "oracle_diversity_round3.json"
PILOT_ID = "machine_pressure_pilot_r001"
RUNTIME_ROOT = (
    REPO_ROOT
    / "artifacts"
    / "runs"
    / "oracle_diversity_round3"
    / "diagnostics"
    / PILOT_ID
)
RESULT_ROOT = (
    REPO_ROOT
    / "artifacts"
    / "results"
    / "current"
    / "oracle_diversity_round3"
    / "diagnostics"
    / PILOT_ID
)
N_PAIRS = 64
SEED_ROOT = 202911000000
SEED_STRIDE = 10_000
WORKER_PLAN = {
    "worker_slots": 48,
    "outer_action_units": 12,
    "inner_workers_per_unit": 4,
}
NON_G_MACHINE_COUNT = 3
G_MACHINE_COUNT = 2
AGV_COUNT = 4
NON_G_PROCESS_TIME_MULTIPLIER = 0.85
BUFFER_CAPACITY = 6
DEMAND_MULTIPLIERS = (1.0, 1.15)
G_PROCESS_TIME_MULTIPLIERS = (1.0, 1.15)
MINIMUM_DEADLINE_SEPARATION_MIN = 8.0


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def identified(value: dict[str, Any], identity_field: str) -> dict[str, Any]:
    payload = deepcopy(value)
    payload[identity_field] = canonical_sha256(payload)
    return payload


def build_cells() -> list[dict[str, Any]]:
    cells = []
    for demand_multiplier in DEMAND_MULTIPLIERS:
        for g_multiplier in G_PROCESS_TIME_MULTIPLIERS:
            config = build_small_case(
                "mini_terminal_g",
                profile="validation",
                replicate=-1,
                due_shift_min=0.0,
            )
            resources = config["resources"]
            resources["machines_per_stage"] = {
                "T": NON_G_MACHINE_COUNT,
                "M": NON_G_MACHINE_COUNT,
                "D": NON_G_MACHINE_COUNT,
                "G": G_MACHINE_COUNT,
            }
            resources["agv_count"] = AGV_COUNT
            resources["buffer_in_capacity"].update(
                {stage: BUFFER_CAPACITY for stage in ("T", "M", "D", "G")}
            )
            resources["buffer_out_capacity"].update(
                {stage: BUFFER_CAPACITY for stage in ("T", "M", "D")}
            )
            config["demand"]["counts"] = {
                product: math.ceil(float(count) * demand_multiplier)
                for product, count in config["demand"]["counts"].items()
            }
            config["time"]["horizon_min"] = 700.0
            for by_stage in config["products"]["proc_time_normal_min"].values():
                for stage in ("T", "M", "D"):
                    if stage in by_stage:
                        mean, sd = (float(value) for value in by_stage[stage])
                        by_stage[stage] = [
                            mean * NON_G_PROCESS_TIME_MULTIPLIER,
                            sd * NON_G_PROCESS_TIME_MULTIPLIER,
                        ]
                if "G" in by_stage:
                    mean, sd = (float(value) for value in by_stage["G"])
                    by_stage["G"] = [mean * g_multiplier, sd * g_multiplier]
            cell_id = "__".join(
                (
                    "machine_pressure",
                    f"demand_{round(demand_multiplier * 100):03d}",
                    f"gproc_{round(g_multiplier * 100):03d}",
                    "nong_machines_3",
                    "g_machines_2",
                    "agv_4",
                    "nong_proc_085",
                    "buffers_6",
                )
            )
            config["case_id"] = cell_id
            config.setdefault("runtime_report", {})[
                "oracle_diversity_diagnostic"
            ] = {
                "pilot_id": PILOT_ID,
                "formal_grid_evidence": False,
                "physical_cell_id": cell_id,
                "non_g_machine_count": NON_G_MACHINE_COUNT,
                "g_machine_count": G_MACHINE_COUNT,
                "agv_count": AGV_COUNT,
                "non_g_process_time_multiplier": NON_G_PROCESS_TIME_MULTIPLIER,
                "g_process_time_multiplier": g_multiplier,
                "buffer_capacity": BUFFER_CAPACITY,
                "demand_multiplier": demand_multiplier,
            }
            cells.append(
                {
                    "physical_cell_id": cell_id,
                    "physical_cell_index": len(cells),
                    "cell_role": "machine_discriminating",
                    "base_case": "mini_terminal_g",
                    "non_g_machine_count": NON_G_MACHINE_COUNT,
                    "g_machine_count": G_MACHINE_COUNT,
                    "agv_count": AGV_COUNT,
                    "non_g_process_time_multiplier": NON_G_PROCESS_TIME_MULTIPLIER,
                    "g_process_time_multiplier": g_multiplier,
                    "buffer_capacity": BUFFER_CAPACITY,
                    "demand_multiplier": demand_multiplier,
                    "config": config,
                    "config_sha256": canonical_sha256(config),
                }
            )
    return cells


def compact_assessment(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "analysis_context_id",
            "physical_cell_id",
            "due_shift_min",
            "eligible",
            "rejection_reasons",
            "baseline_success",
            "split_baseline_success",
            "oracle_mechanism_family",
            "pooled_family_best_action_id",
            "pooled_family_scores",
            "pooled_family_uplift",
            "pooled_family_margin",
            "split_oracle_mechanism_families",
            "split_family_best_action_ids",
            "split_family_uplifts",
            "split_family_margins",
            "raw_exact_oracle_action_id",
            "practical_oracle_action_ids",
            "practical_reporting_action_id",
            "gate_slack_min",
            "seed_vector_sha256",
        )
    }


def assess_all_breakpoints(
    *,
    cells: list[dict[str, Any]],
    arrays_by_cell: dict[str, dict[str, dict[str, Any]]],
    actions: list[dict[str, Any]],
    gate: dict[str, Any],
    family_map: dict[str, str],
) -> list[dict[str, Any]]:
    rows = []
    for cell in cells:
        cell_id = str(cell["physical_cell_id"])
        arrays = arrays_by_cell[cell_id]
        unique_lateness = np.unique(
            np.concatenate(
                [
                    np.asarray(value["lateness"], dtype=float).reshape(-1)
                    for value in arrays.values()
                ]
            )
        )
        thresholds = (unique_lateness[:-1] + unique_lateness[1:]) / 2.0
        for index, deadline in enumerate(thresholds):
            row = assess_round3_context(
                context={
                    "analysis_context_id": f"{cell_id}__breakpoint_{index:05d}",
                    "physical_cell_id": cell_id,
                    "due_shift_min": float(deadline),
                },
                arrays_by_action=arrays,
                actions=actions,
                gate=gate,
                family_map=family_map,
            )
            rows.append(compact_assessment(row))
    return rows


def best_machine_pair(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = sorted(
        [
            row
            for row in rows
            if row["eligible"] is True
            and row["oracle_mechanism_family"] == "machine"
        ],
        key=lambda row: float(row["due_shift_min"]),
    )
    best = None
    for left_index, left in enumerate(eligible):
        for right in eligible[left_index + 1 :]:
            separation = float(right["due_shift_min"]) - float(left["due_shift_min"])
            if separation < MINIMUM_DEADLINE_SEPARATION_MIN:
                continue
            score = (
                min(float(left["gate_slack_min"]), float(right["gate_slack_min"])),
                min(
                    float(left["pooled_family_margin"]),
                    float(right["pooled_family_margin"]),
                ),
                min(
                    float(left["pooled_family_uplift"]),
                    float(right["pooled_family_uplift"]),
                ),
                separation,
                -float(left["due_shift_min"]),
            )
            if best is None or score > best[0]:
                best = (score, left, right)
    if best is None:
        return None
    score, left, right = best
    return {
        "selection_score": list(score),
        "deadline_separation_min": (
            float(right["due_shift_min"]) - float(left["due_shift_min"])
        ),
        "contexts": [left, right],
    }


def main() -> None:
    protocol_v1 = load_oracle_protocol(V1_PROTOCOL_PATH, repo_root=REPO_ROOT)
    protocol_round3 = load_oracle_round3_protocol(ROUND3_PROTOCOL_PATH, repo_root=REPO_ROOT)
    actions = compile_primary_action_support(
        protocol_v1,
        repo_root=REPO_ROOT,
    )["primary_actions"]
    cells = build_cells()
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().lower()
    source_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    script_path = Path(__file__).resolve()
    script_sha256 = file_sha256(script_path)
    if script_sha256 != os.environ.get("oracle_DIAGNOSTIC_SCRIPT_SHA256", ""):
        raise RuntimeError("machine-pressure diagnostic script hash differs")
    design = identified(
        {
            "schema_version": "oracle-round3-machine-pressure-design-v1",
            "pilot_id": PILOT_ID,
            "status": "frozen_before_diagnostic_truth",
            "formal_grid_evidence": False,
            "confirmation_truth_used": False,
            "source_commit": source_commit,
            "source_status_before_truth": source_status,
            "diagnostic_script_path": script_path.relative_to(REPO_ROOT).as_posix(),
            "diagnostic_script_sha256": script_sha256,
            "round1_execution_protocol_sha256": canonical_sha256(protocol_v1),
            "round3_gate_protocol_sha256": canonical_sha256(protocol_round3),
            "scientific_question": (
                "Does an explicit terminal-G capacity bottleneck yield broad, "
                "split-stable machine-family uplift under the unchanged full-18 "
                "action catalog and unchanged round3 gates?"
            ),
            "development_basis": (
                "oracle round3 Stage A retained one machine context but the transition "
                "cells had narrow margins. This pilot raises T/M/D, AGV, and buffer "
                "capacity while keeping G at two machines and varying only demand "
                "and G process time."
            ),
            "base_case": "mini_terminal_g",
            "fixed_context_changes": {
                "non_g_machine_count": NON_G_MACHINE_COUNT,
                "g_machine_count": G_MACHINE_COUNT,
                "agv_count": AGV_COUNT,
                "non_g_process_time_multiplier": NON_G_PROCESS_TIME_MULTIPLIER,
                "buffer_capacity": BUFFER_CAPACITY,
                "horizon_min": 700.0,
            },
            "factor_levels": {
                "demand_multiplier": list(DEMAND_MULTIPLIERS),
                "g_process_time_multiplier": list(G_PROCESS_TIME_MULTIPLIERS),
            },
            "analysis_context_rule": {
                "proposal_blind": True,
                "outcome_derived": True,
                "formal_grid_evidence": False,
                "description": (
                    "Evaluate every midpoint between adjacent distinct lateness "
                    "values pooled over the frozen full-18 action catalog."
                ),
            },
            "required_family": "machine",
            "minimum_deadline_separation_min": MINIMUM_DEADLINE_SEPARATION_MIN,
            "physical_cell_count": len(cells),
            "n_pairs_per_action_cell": N_PAIRS,
            "seed_root": SEED_ROOT,
            "seed_stride": SEED_STRIDE,
            "worker_plan": WORKER_PLAN,
            "cells": [
                {key: value for key, value in cell.items() if key != "config"}
                for cell in cells
            ],
        },
        "diagnostic_design_sha256",
    )
    design_path = RESULT_ROOT / "diagnostic_design.json"
    if design_path.is_file():
        if json.loads(design_path.read_text(encoding="utf-8")) != design:
            raise RuntimeError("machine-pressure diagnostic design differs")
    else:
        write_json_atomic(design_path, design)
    print(
        json.dumps(
            {
                "event": "diagnostic_design_frozen",
                "diagnostic_design_sha256": design["diagnostic_design_sha256"],
                "physical_cell_count": len(cells),
                "worker_plan": WORKER_PLAN,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    matrix = run_context_truth_matrix(
        protocol=protocol_v1,
        stage_id="oracle_round3_diag_machine_pressure_r001",
        physical_cells=cells,
        actions=actions,
        seed_root=SEED_ROOT,
        n_pairs=N_PAIRS,
        worker_plan=WORKER_PLAN,
        raw_root=RUNTIME_ROOT / "raw_action_matrix",
    )
    matrix_summary = identified(
        {
            **matrix_json_summary(matrix),
            "formal_grid_evidence": False,
            "diagnostic_design_sha256": design["diagnostic_design_sha256"],
        },
        "diagnostic_matrix_summary_sha256",
    )
    write_json_atomic(RESULT_ROOT / "diagnostic_matrix_summary.json", matrix_summary)
    assessments = assess_all_breakpoints(
        cells=cells,
        arrays_by_cell=matrix["arrays_by_cell"],
        actions=actions,
        gate=dict(protocol_round3["context_gate"]),
        family_map=dict(
            protocol_round3["primary_estimand"]["frozen_signature_family_map"]
        ),
    )
    assessment_artifact = identified(
        {
            "schema_version": "oracle-round3-machine-pressure-assessments-v1",
            "formal_grid_evidence": False,
            "confirmation_truth_used": False,
            "diagnostic_design_sha256": design["diagnostic_design_sha256"],
            "diagnostic_matrix_summary_sha256": matrix_summary[
                "diagnostic_matrix_summary_sha256"
            ],
            "assessment_count": len(assessments),
            "additional_truth_simulation_count": 0,
            "assessments": assessments,
        },
        "diagnostic_assessments_sha256",
    )
    write_json_atomic(RESULT_ROOT / "diagnostic_assessments.json", assessment_artifact)
    per_cell = []
    qualifying_cells = []
    for cell in cells:
        cell_id = str(cell["physical_cell_id"])
        rows = [row for row in assessments if row["physical_cell_id"] == cell_id]
        eligible = [row for row in rows if row["eligible"] is True]
        pair = best_machine_pair(rows)
        if pair is not None:
            qualifying_cells.append(cell_id)
        per_cell.append(
            {
                "physical_cell_id": cell_id,
                "demand_multiplier": cell["demand_multiplier"],
                "g_process_time_multiplier": cell["g_process_time_multiplier"],
                "assessment_count": len(rows),
                "eligible_count": len(eligible),
                "eligible_family_counts": dict(
                    sorted(
                        Counter(
                            str(row["oracle_mechanism_family"]) for row in eligible
                        ).items()
                    )
                ),
                "best_machine_pair": pair,
            }
        )
    summary = identified(
        {
            "schema_version": "oracle-round3-machine-pressure-summary-v1",
            "status": "complete",
            "formal_grid_evidence": False,
            "confirmation_truth_used": False,
            "diagnostic_design_sha256": design["diagnostic_design_sha256"],
            "diagnostic_matrix_summary_sha256": matrix_summary[
                "diagnostic_matrix_summary_sha256"
            ],
            "diagnostic_assessments_sha256": assessment_artifact[
                "diagnostic_assessments_sha256"
            ],
            "scientific_result_sha256": matrix["scientific_result_sha256"],
            "qualifying_machine_cell_count": len(qualifying_cells),
            "qualifying_machine_cell_ids": qualifying_cells,
            "per_cell": per_cell,
            "next_step_rule": (
                "Freeze one machine cell and two deadlines only if at least two "
                "adjacent factor cells qualify; otherwise redesign the physical "
                "machine axis before any confirmation truth."
            ),
            "manuscript_replacement_authorized": False,
        },
        "diagnostic_summary_sha256",
    )
    write_json_atomic(RESULT_ROOT / "diagnostic_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
