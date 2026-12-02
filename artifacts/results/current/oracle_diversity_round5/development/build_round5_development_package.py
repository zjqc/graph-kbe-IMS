"""Build the tracked oracle round5 development freeze without calling the simulator."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from src.engineering_action_catalog import canonical_sha256
from src.oracle_diversity_round4 import assess_round4_context
from src.oracle_diversity_round4_runner import (
    compile_round4_primary_action_support,
    load_oracle_round4_protocol,
)


PACKAGE_REL = Path(
    "artifacts/results/current/oracle_diversity_round5/"
    "development"
)
ROUND4_RESULT_REL = Path(
    "artifacts/results/current/oracle_diversity_round4/"
    "context_round4_context_freeze"
)
ROUND4_DEVELOPMENT_REL = Path(
    "artifacts/results/current/oracle_diversity_round4/"
    "development"
)
ROUND4_RAW_REL = Path(
    "artifacts/runs/oracle_diversity_round4/"
    "context_qualification/stage_a/raw_action_matrix"
)
MACHINE_RAW_REL = Path(
    "artifacts/runs/oracle_diversity_round3/diagnostics/"
    "machine_pressure_pilot_r001/raw_action_matrix"
)
MACHINE_1 = (
    "machine_pressure__demand_100__gproc_100__nong_machines_3__"
    "g_machines_2__agv_4__nong_proc_085__buffers_6"
)
MACHINE_2 = (
    "machine_pressure__demand_115__gproc_100__nong_machines_3__"
    "g_machines_2__agv_4__nong_proc_085__buffers_6"
)
TRANSPORT_1 = (
    "transport_pressure__demand_100__ttime_100__machines_3__agv_2__"
    "proc_085__buffers_6"
)
TRANSPORT_2 = (
    "transport_pressure__demand_100__ttime_115__machines_3__agv_2__"
    "proc_085__buffers_6"
)
CELLS = (
    ("machine_100", MACHINE_1, ROUND4_RAW_REL, 256, "4a256b34ad3fcc6ecbbb38477eb6cb7fd55cac1d5c1c7fc3ca3e88af2c3f59a6"),
    ("machine_115", MACHINE_2, MACHINE_RAW_REL, 64, "bd5ba109b316c753eeec5fede6bdb66aaa1b12696f846e551d9623fc71300c23"),
    ("transport_100", TRANSPORT_1, ROUND4_RAW_REL, 256, "98924839d51062f113ee481443efaa5b88a9e6375e19ced11c468ad9d8dda906"),
    ("transport_115", TRANSPORT_2, ROUND4_RAW_REL, 256, "22c1b68041f4f1d8379479400158136668a8f44317e642444915d4695357ac5f"),
)
DEADLINES = {
    MACHINE_1: ((-24.0, "due_m024"), (-16.0, "due_m016")),
    MACHINE_2: ((8.0, "due_p008"), (16.0, "due_p016")),
    TRANSPORT_1: ((-33.0, "due_m033"), (-25.0, "due_m025")),
    TRANSPORT_2: ((-6.0, "due_m006"), (2.0, "due_p002")),
}
EXPECTED_FAMILY = {
    MACHINE_1: "machine",
    MACHINE_2: "machine",
    TRANSPORT_1: "transport",
    TRANSPORT_2: "transport",
}
CONTRACT_KEYS = (
    "primary_estimand",
    "context_development",
    "context_gate",
    "qualification",
    "runtime",
    "sampling",
    "method_gate",
    "confirmation",
    "publication",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identified(value: dict[str, Any], field: str) -> dict[str, Any]:
    payload = deepcopy(value)
    payload[field] = canonical_sha256(payload)
    return payload


def load_identified(path: Path, field: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = str(value.pop(field, ""))
    if canonical_sha256(value) != claimed:
        raise ValueError(f"identified JSON differs: {path}")
    value[field] = claimed
    return value


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def gzip_json(source: Path, destination: Path) -> dict[str, Any]:
    raw = source.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as zipped:
            zipped.write(raw)
    value = json.loads(raw.decode("utf-8"))
    return {
        "archive_file_sha256": file_sha256(destination),
        "uncompressed_file_sha256": hashlib.sha256(raw).hexdigest(),
        "uncompressed_bytes": len(raw),
        "assessment_identity_sha256": value["stage_a_assessments_sha256"],
        "assessment_count": value["assessment_count"],
    }


def load_arrays(root: Path, cell_id: str) -> dict[str, dict[str, Any]]:
    arrays: dict[str, dict[str, Any]] = {}
    for path in sorted((root / cell_id).glob("*.npz")):
        with np.load(path, allow_pickle=False) as loaded:
            arrays[path.stem] = {
                key: loaded[key].copy()
                for key in loaded.files
                if key != "stage_names"
            }
    if len(arrays) != 18:
        raise ValueError(f"expected full18 raw arrays for {cell_id}")
    return arrays


def scientific_subset(row: dict[str, Any]) -> dict[str, Any]:
    keep = (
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
    return {key: deepcopy(row[key]) for key in keep}


def build_manifest(root: Path, output: Path) -> dict[str, Any]:
    package_root = PACKAGE_REL.as_posix()
    packages = []
    for directory, cell_id, source_rel, n_pairs, config_hash in CELLS:
        source = root / source_rel / cell_id
        destination = output / "selected_raw_vectors" / directory
        destination.mkdir(parents=True, exist_ok=True)
        for path in sorted(source.iterdir(), key=lambda item: item.name):
            if path.is_file() and path.suffix in {".json", ".npz"}:
                shutil.copyfile(path, destination / path.name)
        entries = [
            {
                "path": f"{package_root}/selected_raw_vectors/{directory}/{path.name}",
                "file_sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(destination.iterdir(), key=lambda item: item.name)
            if path.is_file()
        ]
        if len(entries) != 36:
            raise ValueError(f"selected raw file count differs for {directory}")
        for metadata_path in sorted(destination.glob("*.json")):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            npz_path = metadata_path.with_suffix(".npz")
            if (
                metadata.get("physical_cell_id") != cell_id
                or metadata.get("config_sha256") != config_hash
                or int(metadata.get("n_pairs", -1)) != n_pairs
                or metadata.get("raw_npz_sha256") != file_sha256(npz_path)
            ):
                raise ValueError(f"selected raw metadata differs: {metadata_path}")
        packages.append(
            {
                "physical_cell_id": cell_id,
                "directory": directory,
                "package_path": f"{package_root}/selected_raw_vectors/{directory}",
                "config_sha256": config_hash,
                "development_pair_count": n_pairs,
                "file_count": len(entries),
                "entries": entries,
                "tree_sha256": canonical_sha256(entries),
            }
        )
    return identified(
        {
            "schema_version": "oracle-round5-selected-raw-vector-manifest-v1",
            "package_count": len(packages),
            "total_file_count": sum(row["file_count"] for row in packages),
            "packages": packages,
            "simulator_called": False,
        },
        "selected_raw_vector_manifest_sha256",
    )


def build_rows(
    root: Path,
    output: Path,
    *,
    actions: list[dict[str, Any]],
    gate: dict[str, Any],
    round4_assessments: dict[str, Any],
    probe: dict[str, Any],
) -> list[dict[str, Any]]:
    round4_by_id = {
        str(row["analysis_context_id"]): row for row in round4_assessments["assessments"]
    }
    probe_by_due = {
        float(row["due_shift_min"]): row for row in probe["assessments"]
    }
    rows = []
    for directory, cell_id, _, n_pairs, _ in CELLS:
        arrays = load_arrays(output / "selected_raw_vectors", directory)
        family = EXPECTED_FAMILY[cell_id]
        for due, suffix in DEADLINES[cell_id]:
            context_id = f"{cell_id}__{suffix}"
            observed = assess_round4_context(
                context={
                    "analysis_context_id": context_id,
                    "physical_cell_id": cell_id,
                    "due_shift_min": due,
                },
                arrays_by_action=arrays,
                actions=actions,
                gate=gate,
            )
            if observed.get("eligible") is not True:
                raise ValueError(f"selected development row is ineligible: {context_id}")
            if observed.get("oracle_mechanism_family") != family:
                raise ValueError(f"selected development family differs: {context_id}")
            if cell_id == MACHINE_2:
                reference = probe_by_due[due]
            else:
                reference = round4_by_id[context_id]
            if scientific_subset(observed) != scientific_subset(reference):
                raise ValueError(f"selected development recomputation differs: {context_id}")
            rows.append(
                {
                    "analysis_context_id": context_id,
                    "physical_cell_id": cell_id,
                    "due_shift_min": due,
                    "eligible": True,
                    "rejection_reasons": [],
                    "development_pair_count": n_pairs,
                    "development_reference_role": (
                        "round4_formal_truth_reused_as_round5_development"
                        if cell_id != MACHINE_2
                        else "pre_round4_machine_scouting_reused_as_round5_development"
                    ),
                    **scientific_subset(observed),
                    "proposal_fields_read": [],
                }
            )
    return rows


def context_development(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row["physical_cell_id"]), []).append(row)
    machine_parameters = {
        "non_g_machine_count": 3,
        "g_machine_count": 2,
        "agv_count": 4,
        "non_g_process_time_multiplier": 0.85,
        "g_process_time_multiplier": 1.0,
        "buffer_capacity": 6,
        "horizon_min": 700.0,
    }
    transport_parameters = {
        "machines_per_stage": {"T": 3, "M": 3, "D": 3, "G": 3},
        "agv_count": 2,
        "process_time_multiplier": 0.85,
        "buffer_capacity": 6,
        "demand_multiplier": 1.0,
        "horizon_min": 700.0,
    }
    return {
        "source": "authenticated_round4_nogo_plus_pre_round4_machine_scouting",
        "selection_rule": (
            "replace_out_of_scope_buffer_cell_with_best_remaining_pre_round4_machine_"
            "cell_by_min_gate_slack_then_margin_uplift_id_and_freeze_integer_deadlines"
        ),
        "physical_cells": [
            {
                "physical_cell_id": MACHINE_1,
                "physical_cell_index": 0,
                "cell_role": "machine_discriminating",
                "base_case": "mini_terminal_g",
                "configuration_builder": "explicit_machine_pressure_r001",
                "proposal_config_sha256": CELLS[0][4],
                "parameters": {**machine_parameters, "demand_multiplier": 1.0},
                "frozen_contexts": by_cell[MACHINE_1],
            },
            {
                "physical_cell_id": MACHINE_2,
                "physical_cell_index": 1,
                "cell_role": "machine_discriminating",
                "base_case": "mini_terminal_g",
                "configuration_builder": "explicit_machine_pressure_r001",
                "proposal_config_sha256": CELLS[1][4],
                "parameters": {**machine_parameters, "demand_multiplier": 1.15},
                "frozen_contexts": by_cell[MACHINE_2],
            },
            {
                "physical_cell_id": TRANSPORT_1,
                "physical_cell_index": 2,
                "cell_role": "transport_discriminating",
                "base_case": "mini_transport_agv",
                "configuration_builder": "explicit_transport_pressure_r001",
                "proposal_config_sha256": CELLS[2][4],
                "parameters": {**transport_parameters, "transport_time_multiplier": 1.0},
                "frozen_contexts": by_cell[TRANSPORT_1],
            },
            {
                "physical_cell_id": TRANSPORT_2,
                "physical_cell_index": 3,
                "cell_role": "transport_discriminating",
                "base_case": "mini_transport_agv",
                "configuration_builder": "explicit_transport_pressure_r001",
                "proposal_config_sha256": CELLS[3][4],
                "parameters": {**transport_parameters, "transport_time_multiplier": 1.15},
                "frozen_contexts": by_cell[TRANSPORT_2],
            },
        ],
    }


def build_protocol(
    root: Path,
    *,
    development: dict[str, Any],
    freeze: dict[str, Any],
    freeze_path: Path,
) -> dict[str, Any]:
    protocol = {
        "schema_version": "oracle-diversity-protocol-round5",
        "status": "preflight_round5_design_approved_before_new_truth",
        "result_namespace": "oracle_diversity_round5",
        "result_roots": {
            "run_root": "artifacts/runs/oracle_diversity_round5",
            "current_root": "artifacts/results/current/oracle_diversity_round5",
        },
        "lineage": {
            "supersedes_schema_version": "oracle-diversity-protocol-round4",
            "round4_protocol_path": "configs/oracle_diversity_round4.json",
            "round4_protocol_file_sha256": file_sha256(root / "configs/oracle_diversity_round4.json"),
            "round3_protocol_path": "configs/oracle_diversity_round3.json",
            "round3_protocol_file_sha256": file_sha256(root / "configs/oracle_diversity_round3.json"),
            "round2_protocol_path": "configs/oracle_diversity_round2.json",
            "round2_protocol_file_sha256": file_sha256(root / "configs/oracle_diversity_round2.json"),
            "development_context_freeze_path": f"{PACKAGE_REL.as_posix()}/development_context_freeze.json",
            "development_context_freeze_file_sha256": file_sha256(freeze_path),
            "development_context_freeze_sha256": freeze["development_context_freeze_sha256"],
        },
        "sources": {
            "catalog_spec_path": "configs/budgeted_engineering_action_catalog.json",
            "catalog_spec_file_sha256": file_sha256(root / "configs/budgeted_engineering_action_catalog.json"),
            "catalog_variant_id": "budgeted_integer_under_100",
            "graph_protocol_path": "configs/full_state_graph_kbe_preregistration.json",
            "graph_protocol_file_sha256": file_sha256(root / "configs/full_state_graph_kbe_preregistration.json"),
            "design_spec_path": "docs/design/2026-08-13-oracle-diversity-round5-design.md",
            "design_spec_file_sha256": file_sha256(root / "docs/design/2026-08-13-oracle-diversity-round5-design.md"),
        },
        "primary_estimand": {
            "budget_level": 1.0,
            "expected_action_count": 18,
            "primary_oracle_semantics": "winning_mechanism_family",
            "raw_exact_oracle_role": "retained_secondary_truth",
            "practical_oracle_tolerance": 0.02,
            "practical_reporting_tie_break": ["lower_normalized_cost", "action_id"],
            "frozen_signature_family_map": {
                "G_machine": "machine",
                "AGV": "transport",
                "AGV+G_input_buffer": "transport",
                "G_input_buffer": "buffer",
                "D_output_buffer": "buffer",
                "G_input_buffer+D_output_buffer": "buffer",
            },
        },
        "context_development": development,
        "context_gate": {
            "required_family_ids": ["machine", "transport"],
            "expected_family_counts": {"machine": 4, "transport": 4},
            "context_count": 8,
            "physical_cell_count": 4,
            "contexts_per_physical_cell": 2,
            "minimum_deadline_separation_min": 8.0,
            "minimum_distinct_practical_reporting_action_count": 2,
            "maximum_practical_reporting_action_frequency": 4,
            "pooled_baseline_success_min": 0.1,
            "pooled_baseline_success_max": 0.9,
            "split_baseline_success_min": 0.05,
            "split_baseline_success_max": 0.95,
            "pooled_oracle_uplift_min": 0.05,
            "pooled_oracle_margin_min": 0.04,
            "split_oracle_margin_min": 0.02,
            "practical_equivalence_tolerance": 0.02,
            "buffer_monotonicity_required": False,
        },
        "qualification": {
            "stage_a_pairs_per_action_cell": 256,
            "stage_b_pairs_per_action_cell": 512,
            "stage_a_scope": "four_frozen_cells_full18_eight_frozen_deadlines",
            "stage_b_scope": "same_four_cells_full18_same_eight_deadlines",
            "stage_b_requires_stage_a_go": True,
            "replication_requires_family_identity": True,
            "replication_requires_practical_set_overlap": True,
            "replication_requires_raw_exact_identity": False,
            "no_go_policy": "no_gate_change_no_context_change_no_seed_extension_no_manuscript_replacement",
        },
        "runtime": {
            "truth_worker_plan": {
                "worker_slots": 48,
                "outer_action_units": 12,
                "inner_workers_per_unit": 4,
                "native_threads_per_worker": 1,
            }
        },
        "sampling": {
            "seed_stride": 10000,
            "seed_roots": {
                "context_qualification": 202930000000,
                "context_replication": 202931000000,
                "method_proposal": 202932000000,
                "method_truth": 202933000000,
                "confirmation_proposal": 202934000000,
                "confirmation_truth": 202935000000,
                "bootstrap": 202936000000,
                "seeded_random": 202937000000,
            },
            "pairs_per_action_cell": {
                "context_qualification": 256,
                "context_replication": 512,
                "method_proposal": 64,
                "method_truth": 512,
                "confirmation_proposal": 64,
                "confirmation_truth": 1024,
                "bootstrap": 20000,
                "seeded_random": 1000,
            },
        },
        "method_gate": {
            "proposal_unit_count": 8,
            "truth_unit_count": 4,
            "primary_match_semantics": "mechanism_family_and_practical_set",
            "raw_exact_match_role": "secondary",
            "minimum_mechanism_family_matches": 7,
            "minimum_practical_top1_matches": 6,
            "minimum_macro_family_recall": 1.0,
            "minimum_top3_practical_coverage": 7,
            "minimum_mean_ndcg_at_5": 0.85,
            "maximum_mean_uplift_regret": 0.03,
        },
        "confirmation": {
            "fixed_look_count": 1,
            "adaptive_sample_size_allowed": False,
            "context_reselection_allowed": False,
            "method_retuning_allowed": False,
            "proposal_unit_count": 8,
            "truth_unit_count": 4,
        },
        "publication": {
            "manuscript_replacement_before_confirmation": False,
            "replacement_requires_all_confirmation_gates": True,
            "old_all_ma_values_may_enter_revised_main_body": False,
            "failed_round3_may_enter_main_body": False,
            "failed_round4_may_enter_main_body": False,
        },
    }
    protocol["approved_science_contract_sha256"] = canonical_sha256(
        {key: protocol[key] for key in CONTRACT_KEYS}
    )
    return protocol


def build(root: Path) -> None:
    output = root / PACKAGE_REL
    output.mkdir(parents=True, exist_ok=True)
    round4_protocol = load_oracle_round4_protocol(
        root / "configs/oracle_diversity_round4.json", repo_root=root
    )
    actions = compile_round4_primary_action_support(round4_protocol, repo_root=root)[
        "primary_actions"
    ]
    matrix_source = root / ROUND4_RESULT_REL / "stage_a_truth/matrix_summary.json"
    assessments_source = root / ROUND4_RESULT_REL / "stage_a_assess/assessments.json"
    verdict_source = root / ROUND4_RESULT_REL / "stage_a_assess/stage_a_verdict.json"
    matrix = load_identified(matrix_source, "matrix_summary_sha256")
    assessments = load_identified(assessments_source, "stage_a_assessments_sha256")
    verdict = load_identified(verdict_source, "stage_a_verdict_sha256")
    if (
        verdict.get("status") != "no_go_stage_a"
        or assessments.get("matrix_scientific_result_sha256")
        != matrix.get("scientific_result_sha256")
        or verdict.get("stage_a_assessments_sha256")
        != assessments.get("stage_a_assessments_sha256")
    ):
        raise ValueError("round4 Stage A NO-GO chain differs")
    round4_nogo = output / "round4_no_go"
    round4_nogo.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(matrix_source, round4_nogo / "matrix_summary.json")
    shutil.copyfile(verdict_source, round4_nogo / "stage_a_verdict.json")
    archive = gzip_json(assessments_source, round4_nogo / "stage_a_assessments.json.gz")
    probe_source = output / "second_machine_rounded_probe.json"
    probe = json.loads(probe_source.read_text(encoding="utf-8"))
    if (
        probe.get("additional_truth_simulation_count") != 0
        or probe.get("formal_truth_used") is not False
        or probe.get("raw_tree_sha256_before") != probe.get("raw_tree_sha256_after")
    ):
        raise ValueError("second-machine rounded probe differs")
    manifest = build_manifest(root, output)
    write_json(output / "selected_raw_vector_manifest.json", manifest)
    rows = build_rows(
        root,
        output,
        actions=actions,
        gate=round4_protocol["context_gate"],
        round4_assessments=assessments,
        probe=probe,
    )
    development = context_development(rows)
    builder_destination = output / "build_round5_development_package.py"
    if Path(__file__).resolve() != builder_destination.resolve():
        shutil.copyfile(Path(__file__), builder_destination)
    probe_script_source = root / "src/round5_second_machine_rounded_probe.py"
    probe_script_destination = output / "round5_second_machine_rounded_probe.py"
    shutil.copyfile(probe_script_source, probe_script_destination)
    round4_freeze_path = root / ROUND4_DEVELOPMENT_REL / "development_context_freeze.json"
    round4_freeze = load_identified(round4_freeze_path, "development_context_freeze_sha256")
    machine_design_path = root / ROUND4_DEVELOPMENT_REL / "machine_pressure_design.json"
    machine_summary_path = root / ROUND4_DEVELOPMENT_REL / "machine_pressure_summary.json"
    machine_design = load_identified(machine_design_path, "diagnostic_design_sha256")
    machine_summary = load_identified(machine_summary_path, "diagnostic_summary_sha256")
    package_root = PACKAGE_REL.as_posix()
    evidence_paths = {
        "machine_pressure_design_path": f"{ROUND4_DEVELOPMENT_REL.as_posix()}/machine_pressure_design.json",
        "machine_pressure_summary_path": f"{ROUND4_DEVELOPMENT_REL.as_posix()}/machine_pressure_summary.json",
        "round4_development_context_freeze_path": f"{ROUND4_DEVELOPMENT_REL.as_posix()}/development_context_freeze.json",
        "round4_stage_a_matrix_summary_path": f"{package_root}/round4_no_go/matrix_summary.json",
        "round4_stage_a_assessments_path": f"{package_root}/round4_no_go/stage_a_assessments.json.gz",
        "round4_stage_a_verdict_path": f"{package_root}/round4_no_go/stage_a_verdict.json",
        "second_machine_rounded_probe_path": f"{package_root}/second_machine_rounded_probe.json",
        "second_machine_rounded_probe_script_path": f"{package_root}/round5_second_machine_rounded_probe.py",
        "development_package_builder_path": f"{package_root}/build_round5_development_package.py",
        "selected_raw_vector_manifest_path": f"{package_root}/selected_raw_vector_manifest.json",
    }
    evidence_files = {
        key: root / value for key, value in evidence_paths.items()
    }
    evidence_hashes = {
        f"{key[:-5]}_file_sha256": file_sha256(path)
        for key, path in evidence_files.items()
    }
    freeze = identified(
        {
            "schema_version": "oracle-round5-development-context-freeze-v1",
            "status": "frozen_round5_context_design_before_round5_truth",
            "round5_formal_truth_used": False,
            "development_evidence_claims": {
                "rounded_selection_additional_truth_simulation_count": 0,
                "round5_formal_truth_simulation_count": 0,
                "round4_formal_truth_used_as_development": True,
                "raw_tree_unchanged": True,
                "raw_tree_sha256_before": probe["raw_tree_sha256_before"],
                "raw_tree_sha256_after": probe["raw_tree_sha256_after"],
            },
            "context_set_summary": {
                "context_count": 8,
                "physical_cell_count": 4,
                "family_counts": {"machine": 4, "transport": 4},
                "distinct_practical_reporting_action_count": 2,
                "buffer_monotonicity_required": False,
                "same_trace_practical_action_switch_quota_required": False,
            },
            "selected_contexts": rows,
            "context_development_sha256": canonical_sha256(development),
            "development_evidence_lineage": {
                **evidence_paths,
                **evidence_hashes,
                "machine_pressure_design_sha256": machine_design["diagnostic_design_sha256"],
                "machine_pressure_summary_sha256": machine_summary["diagnostic_summary_sha256"],
                "round4_development_context_freeze_sha256": round4_freeze["development_context_freeze_sha256"],
                "round4_stage_a_matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
                "round4_stage_a_assessment_archive": archive,
                "round4_stage_a_assessments_sha256": assessments["stage_a_assessments_sha256"],
                "round4_stage_a_verdict_sha256": verdict["stage_a_verdict_sha256"],
                "selected_raw_vector_manifest_sha256": manifest["selected_raw_vector_manifest_sha256"],
            },
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        "development_context_freeze_sha256",
    )
    freeze_path = output / "development_context_freeze.json"
    write_json(freeze_path, freeze)
    protocol = build_protocol(
        root, development=development, freeze=freeze, freeze_path=freeze_path
    )
    print(
        json.dumps(
            {
                "development_context_freeze_sha256": freeze[
                    "development_context_freeze_sha256"
                ],
                "development_context_freeze_file_sha256": file_sha256(freeze_path),
                "selected_raw_vector_manifest_sha256": manifest[
                    "selected_raw_vector_manifest_sha256"
                ],
                "approved_science_contract_sha256": protocol[
                    "approved_science_contract_sha256"
                ],
                "protocol_candidate_sha256": canonical_sha256(protocol),
                "round4_stage_a_scientific_result_sha256": matrix[
                    "scientific_result_sha256"
                ],
                "selected_context_count": len(rows),
                "additional_truth_simulation_count": 0,
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()
    build(Path(args.repo_root).resolve())


if __name__ == "__main__":
    main()
