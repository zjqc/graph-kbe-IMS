"""Read-only rounded-deadline probe for the frozen oracle round4 development panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.oracle_diversity import (
    compile_primary_action_support,
    load_oracle_protocol,
)
from src.oracle_diversity_round3 import (
    assess_round3_context,
    load_oracle_round3_protocol,
)


ROOT = Path(r"<WORKTREES>\oracle_diversity")
V1_PROTOCOL = ROOT / "configs" / "oracle_diversity.json"
ROUND3_PROTOCOL = ROOT / "configs" / "oracle_diversity_round3.json"
ROUND3_STAGE_A_RAW = (
    ROOT
    / "artifacts"
    / "runs"
    / "oracle_diversity_round3"
    / "context_qualification"
    / "stage_a"
    / "raw_action_matrix"
)
MACHINE_RAW = (
    ROOT
    / "artifacts"
    / "runs"
    / "oracle_diversity_round3"
    / "diagnostics"
    / "machine_pressure_pilot_r001"
    / "raw_action_matrix"
)
TRANSPORT_RAW = (
    ROOT
    / "artifacts"
    / "runs"
    / "oracle_diversity_round3"
    / "diagnostics"
    / "transport_pressure_pilot_r001"
    / "raw_action_matrix"
)
RESULT_PATH = (
    ROOT
    / "artifacts"
    / "results"
    / "current"
    / "oracle_diversity_round3"
    / "diagnostics"
    / "round4_rounded_candidate_probe_r001.json"
)


CANDIDATES = (
    {
        "physical_cell_id": "variant2_buffer_dmean065_fixedsd1875",
        "expected_family": "buffer",
        "raw_root": ROUND3_STAGE_A_RAW,
        "deadlines": (-120.5, -120.0, -119.5, -111.0, -110.5, -110.0, -109.5),
    },
    {
        "physical_cell_id": (
            "machine_pressure__demand_100__gproc_100__nong_machines_3__"
            "g_machines_2__agv_4__nong_proc_085__buffers_6"
        ),
        "expected_family": "machine",
        "raw_root": MACHINE_RAW,
        "deadlines": (-24.5, -24.0, -23.5, -16.5, -16.0, -15.5),
    },
    {
        "physical_cell_id": (
            "transport_pressure__demand_100__ttime_100__machines_3__agv_2__"
            "proc_085__buffers_6"
        ),
        "expected_family": "transport",
        "raw_root": TRANSPORT_RAW,
        "deadlines": (-33.5, -33.0, -32.5, -25.0, -24.5, -24.0),
    },
    {
        "physical_cell_id": (
            "transport_pressure__demand_100__ttime_115__machines_3__agv_2__"
            "proc_085__buffers_6"
        ),
        "expected_family": "transport",
        "raw_root": TRANSPORT_RAW,
        "deadlines": (-6.5, -6.0, -5.5, 1.5, 2.0, 2.5),
    },
)


def _raw_tree_sha256() -> str:
    digest = hashlib.sha256()
    paths = sorted(
        path
        for root in (ROUND3_STAGE_A_RAW, MACHINE_RAW, TRANSPORT_RAW)
        for path in root.rglob("*.npz")
    )
    for path in paths:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _load_arrays(root: Path, cell_id: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for path in sorted((root / cell_id).glob("*.npz")):
        with np.load(path, allow_pickle=False) as loaded:
            output[path.stem] = {
                "lateness": np.asarray(loaded["lateness"], dtype=float),
                "seeds": np.asarray(loaded["seeds"], dtype=np.int64),
            }
    if len(output) != 18:
        raise RuntimeError(f"expected full18 arrays for {cell_id}, found {len(output)}")
    return output


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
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
        "split_family_uplifts",
        "split_family_margins",
        "raw_exact_oracle_action_id",
        "practical_oracle_action_ids",
        "practical_reporting_action_id",
        "gate_slack_min",
        "seed_vector_sha256",
    )
    return {key: row[key] for key in keys}


def main() -> None:
    before = _raw_tree_sha256()
    v1 = load_oracle_protocol(V1_PROTOCOL, repo_root=ROOT)
    round3 = load_oracle_round3_protocol(ROUND3_PROTOCOL, repo_root=ROOT)
    actions = compile_primary_action_support(v1, repo_root=ROOT)["primary_actions"]
    rows = []
    for candidate in CANDIDATES:
        cell_id = str(candidate["physical_cell_id"])
        arrays = _load_arrays(Path(candidate["raw_root"]), cell_id)
        assessments = []
        for deadline in candidate["deadlines"]:
            assessment = assess_round3_context(
                context={
                    "analysis_context_id": f"{cell_id}__due_{deadline:+08.3f}",
                    "physical_cell_id": cell_id,
                    "due_shift_min": float(deadline),
                },
                arrays_by_action=arrays,
                actions=actions,
                gate=round3["context_gate"],
                family_map=round3["primary_estimand"]["frozen_signature_family_map"],
            )
            assessments.append(_compact(assessment))
        rows.append(
            {
                "physical_cell_id": cell_id,
                "expected_family": candidate["expected_family"],
                "development_seed_count": len(next(iter(arrays.values()))["seeds"]),
                "assessments": assessments,
            }
        )
    after = _raw_tree_sha256()
    if after != before:
        raise RuntimeError("raw development tree changed during read-only probe")
    payload = {
        "schema_version": "oracle-round4-rounded-candidate-probe-v1",
        "formal_truth_used": False,
        "additional_truth_simulation_count": 0,
        "raw_tree_sha256_before": before,
        "raw_tree_sha256_after": after,
        "cells": rows,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
