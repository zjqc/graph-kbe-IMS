"""Build the tracked oracle round4 development freeze and approved protocol.

This is a deterministic packaging utility.  It reads already-saved development
evidence and raw vectors; it never imports or calls the simulator.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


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


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def identified(value: dict[str, Any], field: str) -> dict[str, Any]:
    payload = deepcopy(value)
    payload[field] = canonical_sha256(payload)
    return payload


def identified_json(path: Path, field: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = str(value.pop(field, ""))
    if canonical_sha256(value) != claimed:
        raise ValueError(f"identified JSON differs: {path}")
    value[field] = claimed
    return value


def gzip_record(path: Path, identity_field: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    blocks: list[bytes] = []
    with gzip.open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            blocks.append(block)
    raw = b"".join(blocks)
    value = json.loads(raw.decode("utf-8"))
    claimed = str(value.pop(identity_field, ""))
    if canonical_sha256(value) != claimed:
        raise ValueError(f"compressed assessment identity differs: {path}")
    count = int(value.get("assessment_count", -1))
    if count != len(value.get("assessments", [])):
        raise ValueError(f"compressed assessment count differs: {path}")
    return {
        "archive_file_sha256": file_sha256(path),
        "uncompressed_file_sha256": digest.hexdigest(),
        "uncompressed_bytes": len(raw),
        "assessment_identity_sha256": claimed,
        "assessment_count": count,
    }


def raw_manifest(staging: Path, package_root: str) -> dict[str, Any]:
    root = staging / "selected_raw_vectors"
    cells = {
        "buffer": (
            "variant2_buffer_dmean065_fixedsd1875",
            "f2b00cff33b1fe46805c25ee97c7cc3504ad361fc534a5b97f15cc33fdf5d8d9",
            256,
        ),
        "machine": (
            "machine_pressure__demand_100__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6",
            "4a256b34ad3fcc6ecbbb38477eb6cb7fd55cac1d5c1c7fc3ca3e88af2c3f59a6",
            64,
        ),
        "transport_100": (
            "transport_pressure__demand_100__ttime_100__machines_3__agv_2__proc_085__buffers_6",
            "98924839d51062f113ee481443efaa5b88a9e6375e19ced11c468ad9d8dda906",
            64,
        ),
        "transport_115": (
            "transport_pressure__demand_100__ttime_115__machines_3__agv_2__proc_085__buffers_6",
            "22c1b68041f4f1d8379479400158136668a8f44317e642444915d4695357ac5f",
            64,
        ),
    }
    packages = []
    for directory, (cell_id, config_hash, n_pairs) in cells.items():
        entries = []
        for path in sorted((root / directory).iterdir(), key=lambda item: item.name):
            if not path.is_file():
                continue
            entries.append(
                {
                    "path": f"{package_root}/selected_raw_vectors/{directory}/{path.name}",
                    "file_sha256": file_sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
        if len(entries) != 36:
            raise ValueError(f"raw vector file count differs for {directory}")
        for metadata_path in sorted((root / directory).glob("*.json")):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            npz_path = metadata_path.with_suffix(".npz")
            if (
                metadata.get("physical_cell_id") != cell_id
                or metadata.get("config_sha256") != config_hash
                or int(metadata.get("n_pairs", -1)) != n_pairs
                or metadata.get("raw_npz_sha256") != file_sha256(npz_path)
            ):
                raise ValueError(f"raw vector metadata differs: {metadata_path}")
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
            "schema_version": "oracle-round4-selected-raw-vector-manifest-v1",
            "package_count": len(packages),
            "total_file_count": sum(row["file_count"] for row in packages),
            "packages": packages,
            "simulator_called": False,
        },
        "selected_raw_vector_manifest_sha256",
    )


def selected_rows(probe: dict[str, Any]) -> list[dict[str, Any]]:
    definitions = [
        (
            "variant2_buffer_dmean065_fixedsd1875",
            "buffer",
            (-120.0, -110.0),
            ("due_m120", "due_m110"),
        ),
        (
            "machine_pressure__demand_100__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6",
            "machine",
            (-24.0, -16.0),
            ("due_m024", "due_m016"),
        ),
        (
            "transport_pressure__demand_100__ttime_100__machines_3__agv_2__proc_085__buffers_6",
            "transport",
            (-33.0, -25.0),
            ("due_m033", "due_m025"),
        ),
        (
            "transport_pressure__demand_100__ttime_115__machines_3__agv_2__proc_085__buffers_6",
            "transport",
            (-6.0, 2.0),
            ("due_m006", "due_p002"),
        ),
    ]
    by_id = {str(row["physical_cell_id"]): row for row in probe["cells"]}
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
    result = []
    for cell_id, family, deadlines, suffixes in definitions:
        cell = by_id[cell_id]
        if str(cell["expected_family"]) != family:
            raise ValueError("rounded probe expected family differs")
        by_due = {float(row["due_shift_min"]): row for row in cell["assessments"]}
        for due, suffix in zip(deadlines, suffixes, strict=True):
            row = by_due[due]
            if row.get("eligible") is not True or row.get("oracle_mechanism_family") != family:
                raise ValueError("rounded probe selected row is not eligible")
            result.append(
                {
                    "analysis_context_id": f"{cell_id}__{suffix}",
                    "physical_cell_id": cell_id,
                    "due_shift_min": due,
                    "eligible": True,
                    "rejection_reasons": [],
                    "development_pair_count": int(cell["development_seed_count"]),
                    "development_reference_role": "scouting_only_not_round4_formal_truth",
                    **{key: deepcopy(row[key]) for key in keep},
                    "proposal_fields_read": [],
                }
            )
    return result


def build(staging: Path, output: Path) -> None:
    package_root = (
        "artifacts/results/current/oracle_diversity_round4/"
        "development"
    )
    v4dev = staging / "evidence_build" / "v4dev"
    v3nogo = staging / "evidence_build" / "v3nogo"
    probe_path = v4dev / "rounded_candidate_probe.json"
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    if (
        probe.get("additional_truth_simulation_count") != 0
        or probe.get("formal_truth_used") is not False
        or probe.get("raw_tree_sha256_before") != probe.get("raw_tree_sha256_after")
    ):
        raise ValueError("rounded probe zero-simulation audit differs")
    machine_design = identified_json(
        v4dev / "machine_pressure_design.json", "diagnostic_design_sha256"
    )
    machine_matrix = identified_json(
        v4dev / "machine_pressure_matrix_summary.json",
        "diagnostic_matrix_summary_sha256",
    )
    machine_summary = identified_json(
        v4dev / "machine_pressure_summary.json", "diagnostic_summary_sha256"
    )
    transport_design = identified_json(
        v4dev / "transport_pressure_design.json", "diagnostic_design_sha256"
    )
    transport_matrix = identified_json(
        v4dev / "transport_pressure_matrix_summary.json",
        "diagnostic_matrix_summary_sha256",
    )
    transport_summary = identified_json(
        v4dev / "transport_pressure_summary.json", "diagnostic_summary_sha256"
    )
    machine_archive = gzip_record(
        v4dev / "machine_pressure_assessments.json.gz",
        "diagnostic_assessments_sha256",
    )
    transport_archive = gzip_record(
        v4dev / "transport_pressure_assessments.json.gz",
        "diagnostic_assessments_sha256",
    )
    round3_matrix = identified_json(v3nogo / "matrix_summary.json", "matrix_summary_sha256")
    round3_assessments = gzip_record(
        v3nogo / "stage_a_assessments.json.gz", "stage_a_assessments_sha256"
    )
    round3_verdict = identified_json(
        v3nogo / "stage_a_verdict.json", "stage_a_verdict_sha256"
    )
    round3_recovery = identified_json(
        v3nogo / "assessment_recovery_audit.json",
        "assessment_recovery_audit_sha256",
    )
    if (
        machine_matrix["scientific_result_sha256"]
        != machine_summary["scientific_result_sha256"]
        or transport_matrix["scientific_result_sha256"]
        != transport_summary["scientific_result_sha256"]
        or round3_verdict["status"] != "no_go_stage_a"
        or round3_recovery["stage_a_status"] != "no_go_stage_a"
        or round3_recovery["additional_truth_simulation_count"] != 0
        or round3_matrix["scientific_result_sha256"]
        != round3_recovery["truth_matrix_scientific_result_sha256"]
    ):
        raise ValueError("development lineage cross-binding differs")

    manifest = raw_manifest(staging, package_root)
    write_json(output / "selected_raw_vector_manifest.json", manifest)
    rows = selected_rows(probe)
    context_development = {
        "source": "authenticated_round3_nogo_plus_machine_transport_scouting",
        "selection_rule": "predeclared_rounded_integer_deadlines_from_saved_vectors",
        "physical_cells": [
            {
                "physical_cell_id": "variant2_buffer_dmean065_fixedsd1875",
                "physical_cell_index": 0,
                "cell_role": "buffer_natural_difference",
                "base_case": "mini_buffer_propagation",
                "configuration_builder": "round2_protocol_physical_cell",
                "proposal_config_sha256": "f2b00cff33b1fe46805c25ee97c7cc3504ad361fc534a5b97f15cc33fdf5d8d9",
                "frozen_contexts": [rows[0], rows[1]],
            },
            {
                "physical_cell_id": "machine_pressure__demand_100__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6",
                "physical_cell_index": 1,
                "cell_role": "machine_discriminating",
                "base_case": "mini_terminal_g",
                "configuration_builder": "explicit_machine_pressure_r001",
                "proposal_config_sha256": "4a256b34ad3fcc6ecbbb38477eb6cb7fd55cac1d5c1c7fc3ca3e88af2c3f59a6",
                "parameters": {
                    "non_g_machine_count": 3,
                    "g_machine_count": 2,
                    "agv_count": 4,
                    "non_g_process_time_multiplier": 0.85,
                    "g_process_time_multiplier": 1.0,
                    "buffer_capacity": 6,
                    "demand_multiplier": 1.0,
                    "horizon_min": 700.0,
                },
                "frozen_contexts": [rows[2], rows[3]],
            },
            {
                "physical_cell_id": "transport_pressure__demand_100__ttime_100__machines_3__agv_2__proc_085__buffers_6",
                "physical_cell_index": 2,
                "cell_role": "transport_discriminating",
                "base_case": "mini_transport_agv",
                "configuration_builder": "explicit_transport_pressure_r001",
                "proposal_config_sha256": "98924839d51062f113ee481443efaa5b88a9e6375e19ced11c468ad9d8dda906",
                "parameters": {
                    "machines_per_stage": {"T": 3, "M": 3, "D": 3, "G": 3},
                    "agv_count": 2,
                    "process_time_multiplier": 0.85,
                    "buffer_capacity": 6,
                    "demand_multiplier": 1.0,
                    "transport_time_multiplier": 1.0,
                    "horizon_min": 700.0,
                },
                "frozen_contexts": [rows[4], rows[5]],
            },
            {
                "physical_cell_id": "transport_pressure__demand_100__ttime_115__machines_3__agv_2__proc_085__buffers_6",
                "physical_cell_index": 3,
                "cell_role": "transport_discriminating",
                "base_case": "mini_transport_agv",
                "configuration_builder": "explicit_transport_pressure_r001",
                "proposal_config_sha256": "22c1b68041f4f1d8379479400158136668a8f44317e642444915d4695357ac5f",
                "parameters": {
                    "machines_per_stage": {"T": 3, "M": 3, "D": 3, "G": 3},
                    "agv_count": 2,
                    "process_time_multiplier": 0.85,
                    "buffer_capacity": 6,
                    "demand_multiplier": 1.0,
                    "transport_time_multiplier": 1.15,
                    "horizon_min": 700.0,
                },
                "frozen_contexts": [rows[6], rows[7]],
            },
        ],
    }
    evidence_paths = {
        "machine_pressure_design_path": f"{package_root}/machine_pressure_design.json",
        "machine_pressure_assessments_path": f"{package_root}/machine_pressure_assessments.json.gz",
        "machine_pressure_matrix_summary_path": f"{package_root}/machine_pressure_matrix_summary.json",
        "machine_pressure_summary_path": f"{package_root}/machine_pressure_summary.json",
        "machine_pressure_script_path": f"{package_root}/machine_pressure_pilot_r001.py",
        "transport_pressure_design_path": f"{package_root}/transport_pressure_design.json",
        "transport_pressure_assessments_path": f"{package_root}/transport_pressure_assessments.json.gz",
        "transport_pressure_matrix_summary_path": f"{package_root}/transport_pressure_matrix_summary.json",
        "transport_pressure_summary_path": f"{package_root}/transport_pressure_summary.json",
        "transport_pressure_script_path": f"{package_root}/transport_pressure_pilot_r001.py",
        "rounded_candidate_probe_path": f"{package_root}/rounded_candidate_probe.json",
        "rounded_candidate_probe_script_path": f"{package_root}/round4_rounded_candidate_probe.py",
        "development_package_builder_path": f"{package_root}/build_round4_development_package.py",
        "selected_raw_vector_manifest_path": f"{package_root}/selected_raw_vector_manifest.json",
        "round3_stage_a_matrix_summary_path": f"{package_root}/round3_no_go/matrix_summary.json",
        "round3_stage_a_assessments_path": f"{package_root}/round3_no_go/stage_a_assessments.json.gz",
        "round3_stage_a_verdict_path": f"{package_root}/round3_no_go/stage_a_verdict.json",
        "round3_assessment_recovery_audit_path": f"{package_root}/round3_no_go/assessment_recovery_audit.json",
    }
    evidence_hashes = {
        "machine_pressure_design_file_sha256": file_sha256(v4dev / "machine_pressure_design.json"),
        "machine_pressure_assessments_file_sha256": machine_archive["archive_file_sha256"],
        "machine_pressure_matrix_summary_file_sha256": file_sha256(v4dev / "machine_pressure_matrix_summary.json"),
        "machine_pressure_summary_file_sha256": file_sha256(v4dev / "machine_pressure_summary.json"),
        "machine_pressure_script_file_sha256": file_sha256(staging / "machine_pressure_pilot_r001.py"),
        "transport_pressure_design_file_sha256": file_sha256(v4dev / "transport_pressure_design.json"),
        "transport_pressure_assessments_file_sha256": transport_archive["archive_file_sha256"],
        "transport_pressure_matrix_summary_file_sha256": file_sha256(v4dev / "transport_pressure_matrix_summary.json"),
        "transport_pressure_summary_file_sha256": file_sha256(v4dev / "transport_pressure_summary.json"),
        "transport_pressure_script_file_sha256": file_sha256(staging / "transport_pressure_pilot_r001.py"),
        "rounded_candidate_probe_file_sha256": file_sha256(probe_path),
        "rounded_candidate_probe_script_file_sha256": file_sha256(
            staging.parent / "round4_rounded_candidate_probe.py"
        ),
        "development_package_builder_file_sha256": file_sha256(Path(__file__)),
        "selected_raw_vector_manifest_file_sha256": file_sha256(output / "selected_raw_vector_manifest.json"),
        "round3_stage_a_matrix_summary_file_sha256": file_sha256(v3nogo / "matrix_summary.json"),
        "round3_stage_a_assessments_file_sha256": round3_assessments["archive_file_sha256"],
        "round3_stage_a_verdict_file_sha256": file_sha256(v3nogo / "stage_a_verdict.json"),
        "round3_assessment_recovery_audit_file_sha256": file_sha256(v3nogo / "assessment_recovery_audit.json"),
    }
    for source, destination in (
        (v4dev / "machine_pressure_design.json", output / "machine_pressure_design.json"),
        (v4dev / "machine_pressure_assessments.json.gz", output / "machine_pressure_assessments.json.gz"),
        (v4dev / "machine_pressure_matrix_summary.json", output / "machine_pressure_matrix_summary.json"),
        (v4dev / "machine_pressure_summary.json", output / "machine_pressure_summary.json"),
        (staging / "machine_pressure_pilot_r001.py", output / "machine_pressure_pilot_r001.py"),
        (v4dev / "transport_pressure_design.json", output / "transport_pressure_design.json"),
        (v4dev / "transport_pressure_assessments.json.gz", output / "transport_pressure_assessments.json.gz"),
        (v4dev / "transport_pressure_matrix_summary.json", output / "transport_pressure_matrix_summary.json"),
        (v4dev / "transport_pressure_summary.json", output / "transport_pressure_summary.json"),
        (staging / "transport_pressure_pilot_r001.py", output / "transport_pressure_pilot_r001.py"),
        (probe_path, output / "rounded_candidate_probe.json"),
        (
            staging.parent / "round4_rounded_candidate_probe.py",
            output / "round4_rounded_candidate_probe.py",
        ),
        (Path(__file__), output / "build_round4_development_package.py"),
        (v3nogo / "matrix_summary.json", output / "round3_no_go" / "matrix_summary.json"),
        (v3nogo / "stage_a_assessments.json.gz", output / "round3_no_go" / "stage_a_assessments.json.gz"),
        (v3nogo / "stage_a_verdict.json", output / "round3_no_go" / "stage_a_verdict.json"),
        (v3nogo / "assessment_recovery_audit.json", output / "round3_no_go" / "assessment_recovery_audit.json"),
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    for package in manifest["packages"]:
        directory = str(package["directory"])
        destination_root = output / "selected_raw_vectors" / directory
        destination_root.mkdir(parents=True, exist_ok=True)
        for source in sorted((staging / "selected_raw_vectors" / directory).iterdir()):
            if source.is_file():
                (destination_root / source.name).write_bytes(source.read_bytes())
    freeze = identified(
        {
            "schema_version": "oracle-round4-development-context-freeze-v1",
            "status": "frozen_round4_context_design_before_round4_truth",
            "round4_formal_truth_used": False,
            "development_evidence_claims": {
                "rounded_selection_additional_truth_simulation_count": 0,
                "round4_formal_truth_simulation_count": 0,
                "raw_tree_unchanged": True,
                "raw_tree_sha256_before": probe["raw_tree_sha256_before"],
                "raw_tree_sha256_after": probe["raw_tree_sha256_after"],
            },
            "context_set_summary": {
                "context_count": 8,
                "physical_cell_count": 4,
                "family_counts": {"buffer": 2, "machine": 2, "transport": 4},
                "buffer_monotonicity_required": False,
                "same_exact_buffer_id_required": False,
                "same_trace_practical_action_switch_quota_required": False,
            },
            "selected_contexts": rows,
            "context_development_sha256": canonical_sha256(context_development),
            "development_evidence_lineage": {
                **evidence_paths,
                **evidence_hashes,
                "machine_pressure_assessment_archive": machine_archive,
                "transport_pressure_assessment_archive": transport_archive,
                "round3_stage_a_assessment_archive": round3_assessments,
                "machine_pressure_design_sha256": machine_design["diagnostic_design_sha256"],
                "machine_pressure_scientific_result_sha256": machine_matrix["scientific_result_sha256"],
                "machine_pressure_summary_sha256": machine_summary["diagnostic_summary_sha256"],
                "transport_pressure_design_sha256": transport_design["diagnostic_design_sha256"],
                "transport_pressure_scientific_result_sha256": transport_matrix["scientific_result_sha256"],
                "transport_pressure_summary_sha256": transport_summary["diagnostic_summary_sha256"],
                "selected_raw_vector_manifest_sha256": manifest["selected_raw_vector_manifest_sha256"],
                "round3_stage_a_matrix_scientific_result_sha256": round3_matrix["scientific_result_sha256"],
                "round3_stage_a_assessments_sha256": round3_assessments["assessment_identity_sha256"],
                "round3_stage_a_verdict_sha256": round3_verdict["stage_a_verdict_sha256"],
                "round3_assessment_recovery_audit_sha256": round3_recovery["assessment_recovery_audit_sha256"],
            },
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        "development_context_freeze_sha256",
    )
    write_json(output / "development_context_freeze.json", freeze)

    protocol = {
        "schema_version": "oracle-diversity-protocol-round4",
        "status": "development_round4_design_approved_before_new_truth",
        "result_namespace": "oracle_diversity_round4",
        "result_roots": {
            "run_root": "artifacts/runs/oracle_diversity_round4",
            "current_root": "artifacts/results/current/oracle_diversity_round4",
        },
        "lineage": {
            "supersedes_schema_version": "oracle-diversity-protocol-round3",
            "round3_protocol_path": "configs/oracle_diversity_round3.json",
            "round3_protocol_file_sha256": "8623cdc5a6fcbd9274c1b7cb77dcf91af3e1bb49c2f5e4c8d721bc6959dc9756",
            "round2_protocol_path": "configs/oracle_diversity_round2.json",
            "round2_protocol_file_sha256": "e9b71f164191968050a2ab9ea65fd68f1f0eba807ec4a8d7715ca4738087b0b0",
            "development_context_freeze_path": f"{package_root}/development_context_freeze.json",
            "development_context_freeze_file_sha256": file_sha256(output / "development_context_freeze.json"),
            "development_context_freeze_sha256": freeze["development_context_freeze_sha256"],
        },
        "sources": {
            "catalog_spec_path": "configs/budgeted_engineering_action_catalog.json",
            "catalog_spec_file_sha256": "34739f544d278b7a449d5da681b0dad94301734e0d3e42cede25ddc06508861a",
            "catalog_variant_id": "budgeted_integer_under_100",
            "graph_protocol_path": "configs/full_state_graph_kbe_preregistration.json",
            "graph_protocol_file_sha256": "23fb815704540c3accb85b5e3b28254d8d3da6371ff6f0a3c20cae5600448369",
            "design_spec_path": "docs/design/2026-08-12-oracle-diversity-round4-design.md",
            "design_spec_file_sha256": file_sha256(staging / "2026-08-12-oracle-diversity-round4-design.md"),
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
        "context_development": context_development,
        "context_gate": {
            "required_family_ids": ["buffer", "machine", "transport"],
            "expected_family_counts": {"buffer": 2, "machine": 2, "transport": 4},
            "context_count": 8,
            "physical_cell_count": 4,
            "contexts_per_physical_cell": 2,
            "minimum_deadline_separation_min": 8.0,
            "minimum_distinct_practical_reporting_action_count": 3,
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
                "context_qualification": 202920000000,
                "context_replication": 202921000000,
                "method_proposal": 202922000000,
                "method_truth": 202923000000,
                "confirmation_proposal": 202924000000,
                "confirmation_truth": 202925000000,
                "bootstrap": 202926000000,
                "seeded_random": 202927000000,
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
        },
    }
    protocol["approved_science_contract_sha256"] = canonical_sha256(
        {key: protocol[key] for key in CONTRACT_KEYS}
    )
    write_json(staging / "oracle_diversity_round4.json", protocol)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "generated" / "development",
    )
    args = parser.parse_args()
    build(args.staging.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
