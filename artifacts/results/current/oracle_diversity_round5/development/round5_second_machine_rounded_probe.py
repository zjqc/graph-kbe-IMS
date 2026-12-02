"""Read-only rounded-deadline probe for the second oracle round5 machine cell."""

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


ROOT = Path(r"<SOURCE_ROOT>\oracle_diversity")
V1_PROTOCOL = ROOT / "configs" / "oracle_diversity.json"
ROUND3_PROTOCOL = ROOT / "configs" / "oracle_diversity_round3.json"
RAW_CELL_ROOT = (
    ROOT
    / "artifacts/results/current/oracle_diversity_round5"
    / "development/selected_raw_vectors/machine_115"
)
CELL_ID = (
    "machine_pressure__demand_115__gproc_100__nong_machines_3__"
    "g_machines_2__agv_4__nong_proc_085__buffers_6"
)
DEADLINES = (7.5, 8.0, 8.5, 15.5, 16.0, 16.5)
RESULT_PATH = (
    ROOT
    / "artifacts"
    / "results"
    / "current"
    / "oracle_diversity_round5"
    / "development"
    / "second_machine_rounded_probe.json"
)


def _raw_tree_sha256() -> str:
    digest = hashlib.sha256()
    paths = sorted(RAW_CELL_ROOT.glob("*"))
    for path in paths:
        if not path.is_file() or path.suffix not in {".json", ".npz"}:
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _load_arrays() -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for path in sorted(RAW_CELL_ROOT.glob("*.npz")):
        with np.load(path, allow_pickle=False) as loaded:
            output[path.stem] = {
                "lateness": np.asarray(loaded["lateness"], dtype=float),
                "seeds": np.asarray(loaded["seeds"], dtype=np.int64),
            }
    if len(output) != 18:
        raise RuntimeError(f"expected full18 arrays, found {len(output)}")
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
    arrays = _load_arrays()
    assessments = []
    for deadline in DEADLINES:
        assessment = assess_round3_context(
            context={
                "analysis_context_id": f"{CELL_ID}__due_{deadline:+08.3f}",
                "physical_cell_id": CELL_ID,
                "due_shift_min": deadline,
            },
            arrays_by_action=arrays,
            actions=actions,
            gate=round3["context_gate"],
            family_map=round3["primary_estimand"]["frozen_signature_family_map"],
        )
        assessments.append(_compact(assessment))
    after = _raw_tree_sha256()
    if after != before:
        raise RuntimeError("raw development tree changed during read-only probe")
    payload = {
        "schema_version": "oracle-round5-second-machine-rounded-probe-v1",
        "formal_truth_used": False,
        "additional_truth_simulation_count": 0,
        "physical_cell_id": CELL_ID,
        "expected_family": "machine",
        "development_seed_count": len(next(iter(arrays.values()))["seeds"]),
        "raw_tree_sha256_before": before,
        "raw_tree_sha256_after": after,
        "assessments": assessments,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
