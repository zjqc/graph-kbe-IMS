"""Major-round2 oracle-diversity protocol helpers for ."""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from . import oracle_diversity as oracle_round1
from .engineering_action_catalog import canonical_sha256

PROTOCOL_SCHEMA_VERSION = "oracle-diversity-protocol-round2"
PROTOCOL_STATUS = "preflight_round2_design_approved_before_new_truth"
RESULT_NAMESPACE = "oracle_diversity_round2"
SEED_RANGE_IDS = {
    "context_scout",
    "context_qualification",
    "method_proposal",
    "method_truth",
    "confirmation_proposal",
    "confirmation_truth",
    "bootstrap",
    "seeded_random",
}
_SIMULATION_RANGE_IDS = {
    "context_scout",
    "context_qualification",
    "method_proposal",
    "method_truth",
    "confirmation_proposal",
    "confirmation_truth",
}
_IGNORED_V1_REJECTION_REASONS = {"oracle_is_structurally_dominated"}


def _repo_file(root: Path, relative_path: Any, *, name: str) -> Path:
    path = (root / str(relative_path)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} must stay inside the repository") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _require_protocol_identity(value: Mapping[str, Any]) -> None:
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("oracle round2 protocol schema differs")
    if value.get("status") != PROTOCOL_STATUS:
        raise ValueError("oracle round2 protocol status differs")
    if value.get("result_namespace") != RESULT_NAMESPACE:
        raise ValueError("oracle round2 result namespace differs")
    roots = dict(value.get("result_roots", {}))
    if roots.get("run_root") != f"artifacts/runs/{RESULT_NAMESPACE}":
        raise ValueError("oracle round2 run root differs")
    if roots.get("current_root") != f"artifacts/results/current/{RESULT_NAMESPACE}":
        raise ValueError("oracle round2 current result root differs")


def _validate_sources(value: Mapping[str, Any], *, repo_root: Path) -> None:
    sources = dict(value.get("sources", {}))
    for path_field, hash_field, label in (
        ("catalog_spec_path", "catalog_spec_file_sha256", "catalog spec"),
        ("graph_protocol_path", "graph_protocol_file_sha256", "graph protocol"),
        ("design_spec_path", "design_spec_file_sha256", "design spec"),
    ):
        path = _repo_file(repo_root, sources.get(path_field), name=label)
        expected = str(sources.get(hash_field, "")).lower()
        if oracle_round1.file_sha256(path) != expected:
            raise ValueError(f"oracle round2 {label} source hash differs")
    lineage = dict(value.get("lineage", {}))
    if lineage.get("supersedes_schema_version") != oracle_round1.PROTOCOL_SCHEMA_VERSION:
        raise ValueError("oracle round2 lineage schema differs")
    round1_protocol = _repo_file(repo_root, lineage.get("round1_protocol_path"), name="v1 protocol")
    expected = str(lineage.get("round1_protocol_file_sha256", "")).lower()
    if oracle_round1.file_sha256(round1_protocol) != expected:
        raise ValueError("oracle round2 v1 protocol hash differs")
    _validate_lineage_json_files(lineage, repo_root=repo_root)
    round1_value = json.loads(round1_protocol.read_text(encoding="utf-8"))
    support = oracle_round1.compile_primary_action_support(round1_value, repo_root=repo_root)
    expected_count = int(value.get("primary_estimand", {}).get("expected_action_count", 0))
    if expected_count != len(support["primary_actions"]) or expected_count != 18:
        raise ValueError("oracle round2 expected action count differs")


def _validate_lineage_json_files(lineage: Mapping[str, Any], *, repo_root: Path) -> None:
    checks = (
        (
            "round1_grid_r002_qualification_matrix_summary_path",
            "round1_grid_r002_qualification_matrix_summary_file_sha256",
            {
                "scientific_result_sha256": "round1_grid_r002_scientific_sha256",
                "matrix_summary_sha256": "round1_grid_r002_matrix_summary_sha256",
                "matrix_identity_sha256": "round1_grid_r002_matrix_identity_sha256",
            },
        ),
        (
            "round1_buffer_r008_diagnostic_matrix_summary_path",
            "round1_buffer_r008_diagnostic_matrix_summary_file_sha256",
            {
                "scientific_result_sha256": "round1_buffer_r008_scientific_sha256",
                "diagnostic_design_sha256": "round1_buffer_r008_design_sha256",
                "diagnostic_matrix_summary_sha256": "round1_buffer_r008_matrix_summary_sha256",
                "matrix_identity_sha256": "round1_buffer_r008_matrix_identity_sha256",
            },
        ),
        (
            "round1_buffer_r008_diagnostic_summary_path",
            "round1_buffer_r008_diagnostic_summary_file_sha256",
            {
                "scientific_result_sha256": "round1_buffer_r008_scientific_sha256",
                "diagnostic_design_sha256": "round1_buffer_r008_design_sha256",
                "diagnostic_matrix_summary_sha256": "round1_buffer_r008_matrix_summary_sha256",
                "diagnostic_summary_sha256": "round1_buffer_r008_summary_sha256",
            },
        ),
        (
            "round1_deadline_switch_pilot_r002_diagnostic_design_path",
            "round1_deadline_switch_pilot_r002_diagnostic_design_file_sha256",
            {
                "diagnostic_design_sha256": "round1_deadline_switch_pilot_r002_design_sha256",
            },
        ),
        (
            "round1_deadline_switch_pilot_r002_diagnostic_matrix_summary_path",
            "round1_deadline_switch_pilot_r002_diagnostic_matrix_summary_file_sha256",
            {
                "scientific_result_sha256": "round1_deadline_switch_pilot_r002_scientific_sha256",
                "diagnostic_design_sha256": "round1_deadline_switch_pilot_r002_design_sha256",
                "diagnostic_matrix_summary_sha256": (
                    "round1_deadline_switch_pilot_r002_matrix_summary_sha256"
                ),
                "matrix_identity_sha256": "round1_deadline_switch_pilot_r002_matrix_identity_sha256",
            },
        ),
        (
            "round1_deadline_switch_pilot_r002_diagnostic_summary_path",
            "round1_deadline_switch_pilot_r002_diagnostic_summary_file_sha256",
            {
                "scientific_result_sha256": "round1_deadline_switch_pilot_r002_scientific_sha256",
                "diagnostic_design_sha256": "round1_deadline_switch_pilot_r002_design_sha256",
                "diagnostic_matrix_summary_sha256": (
                    "round1_deadline_switch_pilot_r002_matrix_summary_sha256"
                ),
                "diagnostic_summary_sha256": "round1_deadline_switch_pilot_r002_summary_sha256",
            },
        ),
    )
    for path_field, file_hash_field, embedded_checks in checks:
        artifact = _repo_file(repo_root, lineage.get(path_field), name=path_field)
        expected_file_hash = str(lineage.get(file_hash_field, "")).lower()
        if oracle_round1.file_sha256(artifact) != expected_file_hash:
            raise ValueError(f"oracle round2 lineage file hash differs at {file_hash_field}")
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        for payload_field, lineage_field in embedded_checks.items():
            if str(payload.get(payload_field, "")).lower() != str(
                lineage.get(lineage_field, "")
            ).lower():
                raise ValueError(f"oracle round2 lineage artifact hash differs at {lineage_field}")


def validate_approved_round2_protocol_invariants(protocol: Mapping[str, Any]) -> None:
    """Fail closed if the approved major-round2 protocol shape has drifted."""

    cells = [dict(row) for row in protocol.get("context_development", {}).get("physical_cells", [])]
    if len(cells) != 15:
        raise ValueError("oracle round2 requires the approved 15-cell physical pool")
    transition_pairs = {
        (0.74, 1.28),
        (0.74, 1.32),
        (0.74, 1.36),
        (0.74, 1.40),
        (0.75, 1.28),
        (0.75, 1.32),
        (0.75, 1.36),
        (0.75, 1.40),
        (0.76, 1.28),
        (0.76, 1.32),
        (0.76, 1.36),
        (0.76, 1.40),
    }
    expected_transition_ids = {
        f"variant2_transition_tr{int(transport * 100):03d}_tcv{int(round(tcv * 100)):03d}"
        for transport, tcv in transition_pairs
    }
    expected_buffer = {
        "variant2_buffer_dmean055_fixedsd1875": 0.55,
        "variant2_buffer_dmean065_fixedsd1875": 0.65,
        "variant2_buffer_dmean075_fixedsd1875": 0.75,
    }
    by_id = {str(row.get("physical_cell_id")): row for row in cells}
    if set(by_id) != expected_transition_ids | set(expected_buffer):
        raise ValueError("oracle round2 approved physical cell IDs differ")
    for transport, tcv in transition_pairs:
        cell_id = f"variant2_transition_tr{int(transport * 100):03d}_tcv{int(round(tcv * 100)):03d}"
        cell = by_id[cell_id]
        overrides = dict(cell.get("overrides", {}))
        if (
            cell.get("cell_role") != "transition_grid"
            or cell.get("base_case") != "mini_terminal_g"
            or cell.get("deadline_rule") != "all_midpoints_between_adjacent_unique_lateness_values"
            or cell.get("deadline_contexts_min") != []
            or float(overrides.get("g_process_time_multiplier")) != 0.8
            or float(overrides.get("transport_time_multiplier")) != transport
            or float(overrides.get("transport_cv_multiplier")) != tcv
            or dict(overrides.get("buffer_in_capacity", {})) != {"G": 1}
            or dict(overrides.get("buffer_out_capacity", {})) != {"D": 2}
        ):
            raise ValueError("oracle round2 approved transition physical cell differs")
    for cell_id, d_mean in expected_buffer.items():
        cell = by_id[cell_id]
        overrides = dict(cell.get("overrides", {}))
        process = dict(overrides.get("process_time_stages", {}))
        d_process = dict(process.get("D", {}))
        g_process = dict(process.get("G", {}))
        if (
            cell.get("cell_role") != "buffer_discriminating"
            or cell.get("base_case") != "mini_buffer_propagation"
            or cell.get("deadline_rule") != "all_midpoints_between_adjacent_unique_lateness_values"
            or cell.get("deadline_contexts_min") != []
            or dict(overrides.get("machines_per_stage", {})) != {"T": 5, "M": 5, "D": 6, "G": 6}
            or int(overrides.get("agv_count")) != 6
            or dict(overrides.get("buffer_in_capacity", {})) != {"G": 2}
            or dict(overrides.get("buffer_out_capacity", {})) != {"D": 1}
            or float(overrides.get("release_window_min")) != 50.0
            or float(g_process.get("mean_multiplier")) != 1.0
            or float(g_process.get("sd_multiplier")) != 0.5
            or float(d_process.get("mean_multiplier")) != d_mean
            or float(d_process.get("absolute_sd_multiplier_from_base")) != 1.875
        ):
            raise ValueError("oracle round2 approved buffer physical cell differs")
    gate = dict(protocol.get("context_gate", {}))
    expected_gate = {
        "required_family_ids": ["machine", "transport", "buffer"],
        "context_count": 8,
        "physical_cell_count": 4,
        "contexts_per_physical_cell": 2,
        "minimum_deadline_separation_min": 8.0,
        "minimum_same_trace_oracle_switch_count": 2,
        "minimum_family_frequency": 2,
        "maximum_family_frequency": 4,
        "pooled_baseline_success_min": 0.1,
        "pooled_baseline_success_max": 0.9,
        "split_baseline_success_min": 0.05,
        "split_baseline_success_max": 0.95,
        "pooled_oracle_uplift_min": 0.05,
        "pooled_oracle_margin_min": 0.04,
        "split_oracle_margin_min": 0.02,
    }
    if gate != expected_gate:
        raise ValueError("oracle round2 approved context gate differs")
    branch = dict(protocol.get("buffer_discriminating_branch", {}))
    if int(branch.get("stage_a_pairs_per_action_cell", 0)) != 128:
        raise ValueError("oracle round2 Stage A pair count differs")
    if int(branch.get("stage_b_pairs_per_action_cell", 0)) != 256:
        raise ValueError("oracle round2 Stage B pair count differs")
    if branch.get("go_condition") != (
        "adjacent_D_mean_levels_same_exact_buffer_oracle_and_original_pooled_split_gates_pass"
    ):
        raise ValueError("oracle round2 adjacent buffer go condition differs")
    if branch.get("no_go_policy") != (
        "no_lowered_gates_no_same_partition_seed_extension_no_manuscript_replacement"
    ):
        raise ValueError("oracle round2 no-go policy differs")
    if dict(protocol.get("runtime", {}).get("truth_worker_plan", {})) != {
        "worker_slots": 48,
        "outer_action_units": 12,
        "inner_workers_per_unit": 4,
        "native_threads_per_worker": 1,
    }:
        raise ValueError("oracle round2 truth worker plan differs")
    sampling = dict(protocol.get("sampling", {}))
    if int(sampling.get("seed_stride", 0)) != 10000:
        raise ValueError("oracle round2 seed stride differs")
    if dict(sampling.get("seed_roots", {})) != {
        "context_scout": 202800000000,
        "context_qualification": 202801000000,
        "method_proposal": 202802000000,
        "method_truth": 202803000000,
        "confirmation_proposal": 202804000000,
        "confirmation_truth": 202805000000,
        "bootstrap": 202806000000,
        "seeded_random": 202807000000,
    }:
        raise ValueError("oracle round2 seed roots differ")
    confirmation = dict(protocol.get("confirmation", {}))
    if confirmation != {
        "fixed_look_count": 1,
        "adaptive_sample_size_allowed": False,
        "context_reselection_allowed": False,
        "method_retuning_allowed": False,
        "proposal_unit_count": 8,
        "truth_unit_count": 4,
        "truth_unit_semantics": "physical_cell_level_truth_for_eight_frozen_context_proposals",
    }:
        raise ValueError("oracle round2 confirmation no-retune fixed-look contract differs")
    method_gate = dict(protocol.get("method_gate", {}))
    if (
        method_gate.get("proposal_unit_count") != 8
        or method_gate.get("truth_unit_count") != 4
        or method_gate.get("truth_unit_semantics")
        != "physical_cell_level_truth_for_eight_frozen_context_proposals"
    ):
        raise ValueError("oracle round2 method truth physical-cell mapping differs")
    publication = dict(protocol.get("publication", {}))
    if publication != {
        "replacement_requires_all_confirmation_gates": True,
        "old_results_may_not_enter_current_main_body_after_better_round2_result": True,
    }:
        raise ValueError("oracle round2 publication replacement contract differs")


def load_oracle_round2_protocol(path: str | Path, *, repo_root: str | Path) -> dict[str, Any]:
    """Load and authenticate the round2 protocol without reading outcomes."""

    root = Path(repo_root).resolve()
    protocol_path = Path(path)
    if not protocol_path.is_absolute():
        protocol_path = root / protocol_path
    protocol_path = protocol_path.resolve()
    try:
        protocol_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("oracle round2 protocol must stay inside the repository") from exc
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    _require_protocol_identity(value)
    _validate_sources(value, repo_root=root)
    if value["primary_estimand"].get("truth_oracle_id_semantics") != "exact_action_id":
        raise ValueError("oracle round2 truth oracle semantics differ")
    if value["primary_estimand"].get("structural_maximality_role") != "dominance_audit_not_eligibility_gate":
        raise ValueError("oracle round2 dominance role differs")
    if value["primary_estimand"].get("exact_id_drift_required_for_family_diversity") is not True:
        raise ValueError("oracle round2 exact-ID drift requirement differs")
    required_map = {
        "G_machine": "machine",
        "AGV": "transport",
        "AGV+G_input_buffer": "transport",
        "G_input_buffer": "buffer",
        "D_output_buffer": "buffer",
        "G_input_buffer+D_output_buffer": "buffer",
    }
    if dict(value["primary_estimand"].get("frozen_signature_family_map", {})) != required_map:
        raise ValueError("oracle round2 frozen signature-family map differs")
    validate_approved_round2_protocol_invariants(value)
    physical_cells = value.get("context_development", {}).get("physical_cells", [])
    if len(physical_cells) != 15:
        raise ValueError("oracle round2 requires the explicit 15-cell physical pool")
    truth_worker_plan = dict(value.get("runtime", {}).get("truth_worker_plan", {}))
    if truth_worker_plan != {
        "worker_slots": 48,
        "outer_action_units": 12,
        "inner_workers_per_unit": 4,
        "native_threads_per_worker": 1,
    }:
        raise ValueError("oracle round2 truth worker plan differs")
    return deepcopy(value)


def _scale_stage_process_times(
    config: dict[str, Any],
    stage: str,
    *,
    mean_multiplier: float,
    sd_multiplier: float,
) -> None:
    if mean_multiplier <= 0.0 or sd_multiplier <= 0.0:
        raise ValueError("oracle round2 process-time multipliers must be positive")
    for by_stage in config["products"]["proc_time_normal_min"].values():
        if stage in by_stage:
            base_mean, base_sd = by_stage[stage]
            by_stage[stage] = [
                float(base_mean) * mean_multiplier,
                float(base_sd) * sd_multiplier,
            ]


def _scale_stage_process_times_with_absolute_sd(
    config: dict[str, Any],
    stage: str,
    *,
    mean_multiplier: float,
    absolute_sd_multiplier_from_base: float,
) -> None:
    if mean_multiplier <= 0.0 or absolute_sd_multiplier_from_base <= 0.0:
        raise ValueError("oracle round2 process-time multipliers must be positive")
    for by_stage in config["products"]["proc_time_normal_min"].values():
        if stage in by_stage:
            base_mean, base_sd = by_stage[stage]
            by_stage[stage] = [
                float(base_mean) * mean_multiplier,
                float(base_sd) * absolute_sd_multiplier_from_base,
            ]


def _apply_transport_multiplier(config: dict[str, Any], multiplier: float) -> None:
    if multiplier <= 0.0:
        raise ValueError("oracle round2 transport multiplier must be positive")
    layout = config["layout"]
    layout["speed_m_per_min"] = float(layout["speed_m_per_min"]) / multiplier
    layout["load_min"] = float(layout["load_min"]) * multiplier
    layout["unload_min"] = float(layout["unload_min"]) * multiplier


def _apply_demand_multiplier(config: dict[str, Any], multiplier: float) -> None:
    if multiplier <= 0.0:
        raise ValueError("oracle round2 demand multiplier must be positive")
    counts = config["demand"]["counts"]
    for key, value in list(counts.items()):
        counts[key] = max(1, int(round(float(value) * multiplier)))


def _build_cell_config(spec: Mapping[str, Any]) -> dict[str, Any]:
    from configs.small_case_common import build_small_case

    base_case = str(spec.get("base_case", ""))
    if base_case not in {"mini_buffer_propagation", "mini_terminal_g"}:
        raise ValueError("oracle round2 physical cells must use frozen small cases")
    config = build_small_case(
        base_case,
        profile="validation",
        replicate=-1,
        due_shift_min=0.0,
    )
    overrides = dict(spec.get("overrides", {}))
    resources = config["resources"]
    if "machines_per_stage" in overrides:
        resources["machines_per_stage"] = {
            str(stage): int(count)
            for stage, count in dict(overrides["machines_per_stage"]).items()
        }
    if "agv_count" in overrides:
        resources["agv_count"] = int(overrides["agv_count"])
    for resource_key in ("buffer_in_capacity", "buffer_out_capacity"):
        if resource_key in overrides:
            resources[resource_key].update(
                {
                    str(stage): int(count)
                    for stage, count in dict(overrides[resource_key]).items()
                }
            )
    if "demand_multiplier" in overrides:
        _apply_demand_multiplier(config, float(overrides["demand_multiplier"]))
    if "release_window_min" in overrides:
        config["demand"]["release_window_min"] = float(overrides["release_window_min"])
    if "transport_time_multiplier" in overrides:
        _apply_transport_multiplier(config, float(overrides["transport_time_multiplier"]))
    if "transport_cv_multiplier" in overrides:
        multiplier = float(overrides["transport_cv_multiplier"])
        if multiplier <= 0.0:
            raise ValueError("oracle round2 transport CV multiplier must be positive")
        config["layout"]["transport_cv"] = float(config["layout"]["transport_cv"]) * multiplier
    if "g_process_time_multiplier" in overrides:
        _scale_stage_process_times(
            config,
            "G",
            mean_multiplier=float(overrides["g_process_time_multiplier"]),
            sd_multiplier=1.0,
        )
    for stage, stage_override in dict(overrides.get("process_time_stages", {})).items():
        row = dict(stage_override)
        if "absolute_sd_multiplier_from_base" in row:
            _scale_stage_process_times_with_absolute_sd(
                config,
                str(stage),
                mean_multiplier=float(row.get("mean_multiplier", 1.0)),
                absolute_sd_multiplier_from_base=float(
                    row["absolute_sd_multiplier_from_base"]
                ),
            )
        else:
            _scale_stage_process_times(
                config,
                str(stage),
                mean_multiplier=float(row.get("mean_multiplier", 1.0)),
                sd_multiplier=float(row.get("sd_multiplier", 1.0)),
            )
    return config


def _deadline_levels(values: Any, *, allow_empty: bool = False) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError("oracle round2 deadlines must be a sequence")
    levels = [float(value) for value in values]
    if (
        (not levels and not allow_empty)
        or len(levels) != len(set(levels))
        or any(not math.isfinite(value) for value in levels)
    ):
        raise ValueError("oracle round2 deadlines must be finite unique levels")
    return levels


def _deadline_token(value: float) -> str:
    deadline = float(value)
    if not math.isfinite(deadline):
        raise ValueError("oracle round2 deadline must be finite")
    sign = "m" if deadline < 0.0 else "p"
    scaled = int(round(abs(deadline) * 1_000_000))
    if abs(deadline) < 1e-12:
        return "due_0"
    return f"due_{sign}{scaled:012d}"


def derive_round2_deadline_contexts_from_lateness(
    lateness_values: Sequence[float],
    *,
    due_shift_window: tuple[float, float] | None = None,
) -> list[float]:
    """Derive all midpoint deadline shifts from adjacent unique lateness values."""

    values = sorted({float(value) for value in lateness_values})
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("oracle round2 lateness values must contain finite variation")
    if due_shift_window is None:
        low, high = -math.inf, math.inf
    else:
        low, high = (float(due_shift_window[0]), float(due_shift_window[1]))
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("oracle round2 deadline shift window is invalid")
    shifts = []
    for left, right in zip(values, values[1:]):
        midpoint_shift = (left + right) / 2.0
        rounded = round(midpoint_shift, 6)
        if low <= rounded <= high:
            shifts.append(rounded)
    return sorted(shifts)


def build_round2_physical_cells(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build explicit heterogeneous round2 physical cells."""

    cells = []
    seen: set[str] = set()
    for index, raw in enumerate(protocol["context_development"]["physical_cells"]):
        spec = deepcopy(dict(raw))
        cell_id = str(spec.get("physical_cell_id", "")).strip()
        cell_role = str(spec.get("cell_role", "")).strip()
        if not cell_id or cell_id in seen:
            raise ValueError("oracle round2 physical cell IDs must be unique and nonempty")
        seen.add(cell_id)
        if cell_role not in {"transition_grid", "buffer_discriminating"}:
            raise ValueError("oracle round2 physical cell role differs")
        deadline_rule = str(spec.get("deadline_rule", "explicit_pre_round2_truth_candidates"))
        deadlines = _deadline_levels(
            spec.get("deadline_contexts_min"),
            allow_empty=deadline_rule == "all_midpoints_between_adjacent_unique_lateness_values",
        )
        config = _build_cell_config(spec)
        config["case_id"] = cell_id
        report = config.setdefault("runtime_report", {}).setdefault(
            "oracle_diversity_round2",
            {},
        )
        report.update(
            {
                "schema_version": "oracle-round2-runtime-context-v1",
                "physical_cell_id": cell_id,
                "physical_cell_index": index,
                "cell_role": cell_role,
                "deadline_rule": deadline_rule,
                "result_namespace": RESULT_NAMESPACE,
                "method_blind_context_development": True,
            }
        )
        cells.append(
            {
                "schema_version": "oracle-round2-physical-cell-v1",
                "physical_cell_id": cell_id,
                "physical_cell_index": index,
                "cell_role": cell_role,
                "base_case": str(spec["base_case"]),
                "deadline_rule": deadline_rule,
                "deadline_contexts_min": deadlines,
                "overrides": deepcopy(dict(spec.get("overrides", {}))),
                "proposal_config": config,
                "proposal_config_sha256": canonical_sha256(config),
            }
        )
    return cells


def build_round2_candidate_contexts(
    protocol: Mapping[str, Any],
    *,
    physical_cells: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    cells = (
        build_round2_physical_cells(protocol)
        if physical_cells is None
        else [deepcopy(dict(row)) for row in physical_cells]
    )
    contexts = []
    for cell in cells:
        for due_shift in cell["deadline_contexts_min"]:
            context_id = f"{cell['physical_cell_id']}__{_deadline_token(due_shift)}"
            config = deepcopy(dict(cell["proposal_config"]))
            config["case_id"] = context_id
            config["demand"]["due_base_min"] = {
                str(key): float(value) + float(due_shift)
                for key, value in config["demand"]["due_base_min"].items()
            }
            report = config["runtime_report"]["oracle_diversity_round2"]
            report["analysis_context_id"] = context_id
            report["due_shift_min"] = float(due_shift)
            contexts.append(
                {
                    "schema_version": "oracle-round2-candidate-context-v1",
                    "analysis_context_id": context_id,
                    "analysis_context_index": len(contexts),
                    "physical_cell_id": str(cell["physical_cell_id"]),
                    "physical_cell_index": int(cell["physical_cell_index"]),
                    "cell_role": str(cell["cell_role"]),
                    "due_shift_min": float(due_shift),
                    "truth_source": "same_physical_trace_deadline_recensoring",
                    "additional_truth_simulation_count": 0,
                    "proposal_config": config,
                    "proposal_config_sha256": canonical_sha256(config),
                }
            )
    return contexts


def action_mechanism_family(
    action: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
) -> str:
    """Map an exact action to one round2 mechanism family, failing closed."""

    signature = oracle_round1.action_resource_signature(action)
    family_map = dict(protocol["primary_estimand"]["frozen_signature_family_map"])
    if signature in family_map:
        return str(family_map[signature])
    labels = set(signature.split("+"))
    if labels == {"no_action"} or labels.isdisjoint(
        {"G_machine", "AGV", "G_input_buffer", "D_output_buffer"}
    ):
        raise ValueError("unmapped mechanism family")
    raise ValueError("ambiguous mechanism family")


def apply_round2_candidate_gate(
    assessment: Mapping[str, Any],
    *,
    actions: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Convert a v1 exact assessment into round2 semantics."""

    value = deepcopy(dict(assessment))
    action_by_id = {str(row["action_id"]): deepcopy(dict(row)) for row in actions}
    oracle_id = str(value.get("oracle_action_id", ""))
    if oracle_id not in action_by_id:
        raise ValueError("oracle round2 oracle action is outside action support")
    reasons = [str(reason) for reason in value.get("rejection_reasons", [])]
    retained_reasons = [
        reason for reason in reasons if reason not in _IGNORED_V1_REJECTION_REASONS
    ]
    dominance = {
        "structurally_dominated": "oracle_is_structurally_dominated" in reasons,
        "round1_reason_retained_for_audit": "oracle_is_structurally_dominated" in reasons,
        "eligibility_role": "audit_only",
    }
    try:
        family = action_mechanism_family(action_by_id[oracle_id], protocol=protocol)
    except ValueError as exc:
        if str(exc) == "unmapped mechanism family":
            family = "unsupported"
            if "unmapped_mechanism_family" not in retained_reasons:
                retained_reasons.append("unmapped_mechanism_family")
        else:
            raise
    value.update(
        {
            "schema_version": "oracle-diversity-round2-candidate-assessment-v1",
            "eligible": not retained_reasons,
            "rejection_reasons": retained_reasons,
            "oracle_mechanism_family": family,
            "truth_oracle_id_semantics": "exact_action_id",
            "dominance_audit": dominance,
        }
    )
    return value


def _selection_strength_score(rows: Sequence[Mapping[str, Any]]) -> tuple[Any, ...]:
    selected = sorted(rows, key=lambda row: str(row["analysis_context_id"]))
    return (
        tuple(
            sorted(
                min(float(value) for value in row.get("split_oracle_margins", [0.0]))
                for row in selected
            )
        ),
        tuple(sorted(float(row.get("pooled_oracle_margin", 0.0)) for row in selected)),
        tuple(sorted(float(row.get("pooled_oracle_uplift", 0.0)) for row in selected)),
        tuple(sorted(float(row["due_shift_min"]) for row in selected)),
        tuple(str(row["analysis_context_id"]) for row in selected),
        tuple(str(row["oracle_action_id"]) for row in selected),
    )


_FORBIDDEN_SELECTION_KEY_FRAGMENTS = (
    "proposal_score",
    "proposal_model",
    "method",
    "model",
    "comparator",
    "predicted",
    "selected_action",
)


def _reject_method_dependent_fields(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if key == "proposal_fields_read":
                if nested != []:
                    raise ValueError("oracle round2 selection contains method-dependent field")
                continue
            if any(fragment in lowered for fragment in _FORBIDDEN_SELECTION_KEY_FRAGMENTS):
                raise ValueError(f"oracle round2 selection contains method-dependent field {path}.{key}")
            _reject_method_dependent_fields(nested, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_method_dependent_fields(nested, path=f"{path}[{index}]")


def _eligible_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for raw in rows:
        row = deepcopy(dict(raw))
        _reject_method_dependent_fields(row, path="candidate_assessments")
        if row.get("eligible") is True:
            oracle_id = str(row.get("oracle_action_id", ""))
            if list(row.get("split_oracle_action_ids", [])) != [oracle_id, oracle_id]:
                continue
            out.append(row)
    return out


def _cell_pair_options(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_deadline_separation_min: float,
) -> tuple[list[list[dict[str, Any]]], bool]:
    raise AssertionError("obsolete oracle round2 quadratic pair materializer was used")


def _pair_has_exact_switch(pair: Sequence[Mapping[str, Any]]) -> bool:
    return len({str(row["oracle_action_id"]) for row in pair}) > 1


def _pair_state(
    pair: Sequence[Mapping[str, Any]],
    *,
    required_families: Sequence[str],
) -> tuple[tuple[int, ...], int]:
    counts = Counter(str(row["oracle_mechanism_family"]) for row in pair)
    return tuple(counts[family] for family in required_families), int(_pair_has_exact_switch(pair))


def _row_pair_score_fields(row: Mapping[str, Any]) -> tuple[float, float, float, float, str, str]:
    return (
        min(float(value) for value in row.get("split_oracle_margins", [0.0])),
        float(row.get("pooled_oracle_margin", 0.0)),
        float(row.get("pooled_oracle_uplift", 0.0)),
        float(row["due_shift_min"]),
        str(row["analysis_context_id"]),
        str(row["oracle_action_id"]),
    )


def _fast_pair_strength_score(
    left: tuple[float, float, float, float, str, str],
    right: tuple[float, float, float, float, str, str],
) -> tuple[Any, ...]:
    if left[4] <= right[4]:
        first, second = left, right
    else:
        first, second = right, left
    return (
        tuple(sorted((left[0], right[0]))),
        tuple(sorted((left[1], right[1]))),
        tuple(sorted((left[2], right[2]))),
        tuple(sorted((left[3], right[3]))),
        (first[4], second[4]),
        (first[5], second[5]),
    )


def _best_cell_pair_states(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_deadline_separation_min: float,
    required_families: Sequence[str],
    required_action_id: str | None = None,
) -> tuple[list[list[dict[str, Any]]], bool]:
    best_by_state: dict[tuple[tuple[int, ...], int], tuple[int, int]] = {}
    best_score_by_state: dict[tuple[tuple[int, ...], int], tuple[Any, ...]] = {}
    saw_close_pair = False
    ordered_rows = [deepcopy(dict(row)) for row in rows]
    score_fields = [_row_pair_score_fields(row) for row in ordered_rows]
    deadlines = [fields[3] for fields in score_fields]
    action_ids = [fields[5] for fields in score_fields]
    family_vectors = []
    family_ids = []
    for row in ordered_rows:
        family = str(row["oracle_mechanism_family"])
        family_ids.append(family)
        family_vectors.append(tuple(1 if family == required else 0 for required in required_families))
    sorted_indices = sorted(range(len(ordered_rows)), key=lambda index: (deadlines[index], index))

    def better_index(candidate: int | None, incumbent: int | None) -> int | None:
        if candidate is None:
            return incumbent
        if incumbent is None or score_fields[candidate] > score_fields[incumbent]:
            return candidate
        return incumbent

    def clone_snapshot(snapshot: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
        return {
            family: {
                "any": entry["any"],
                "by_action": dict(entry["by_action"]),
            }
            for family, entry in snapshot.items()
        }

    def add_to_snapshot(snapshot: dict[str, dict[str, Any]], index: int) -> None:
        family = family_ids[index]
        entry = snapshot.setdefault(family, {"any": None, "by_action": {}})
        entry["any"] = better_index(index, entry["any"])
        by_action = entry["by_action"]
        action_id = action_ids[index]
        by_action[action_id] = better_index(index, by_action.get(action_id))

    prefix_snapshots: list[dict[str, dict[str, Any]]] = []
    prefix_state: dict[str, dict[str, Any]] = {}
    for index in sorted_indices:
        add_to_snapshot(prefix_state, index)
        prefix_snapshots.append(clone_snapshot(prefix_state))
    suffix_snapshots: list[dict[str, dict[str, Any]]] = [
        {} for _ in sorted_indices
    ]
    suffix_state: dict[str, dict[str, Any]] = {}
    for position in range(len(sorted_indices) - 1, -1, -1):
        add_to_snapshot(suffix_state, sorted_indices[position])
        suffix_snapshots[position] = clone_snapshot(suffix_state)

    sorted_position_by_index = {
        index: position for position, index in enumerate(sorted_indices)
    }
    sorted_deadlines = [deadlines[index] for index in sorted_indices]

    def candidates_for_left_fast(left_index: int) -> list[int]:
        left_deadline = deadlines[left_index]
        left_action_id = action_ids[left_index]
        left_sorted_position = sorted_position_by_index[left_index]
        low_position = bisect_right(
            sorted_deadlines,
            left_deadline - minimum_deadline_separation_min,
        ) - 1
        high_position = bisect_left(
            sorted_deadlines,
            left_deadline + minimum_deadline_separation_min,
        )
        nonlocal saw_close_pair
        if low_position != left_sorted_position - 1 or high_position != left_sorted_position + 1:
            saw_close_pair = True
        candidate_indexes: set[int] = set()
        sources = []
        if low_position >= 0:
            sources.append(prefix_snapshots[low_position])
        if high_position < len(sorted_indices):
            sources.append(suffix_snapshots[high_position])
        for source in sources:
            for family in required_families:
                entry = source.get(family)
                if not entry:
                    continue
                if required_action_id is not None and left_action_id != required_action_id:
                    required_index = entry["by_action"].get(required_action_id)
                    if required_index is not None:
                        candidate_indexes.add(required_index)
                    continue
                any_index = entry["any"]
                if any_index is not None:
                    candidate_indexes.add(any_index)
                same_action_index = entry["by_action"].get(left_action_id)
                if same_action_index is not None:
                    candidate_indexes.add(same_action_index)
                for action_id, action_index in entry["by_action"].items():
                    if action_id != left_action_id and action_index is not None:
                        candidate_indexes.add(action_index)
        candidate_indexes.discard(left_index)
        return list(candidate_indexes)

    for left_index in range(len(ordered_rows)):
        left_action_id = action_ids[left_index]
        for right_index in candidates_for_left_fast(left_index):
            if required_action_id is not None and required_action_id not in {
                left_action_id,
                action_ids[right_index],
            }:
                continue
            state = (
                tuple(
                    left_count + right_count
                    for left_count, right_count in zip(
                        family_vectors[left_index],
                        family_vectors[right_index],
                    )
                ),
                int(left_action_id != action_ids[right_index]),
            )
            score = _fast_pair_strength_score(score_fields[left_index], score_fields[right_index])
            if state not in best_score_by_state or score > best_score_by_state[state]:
                best_by_state[state] = (left_index, right_index)
                best_score_by_state[state] = score
    return [
        [deepcopy(ordered_rows[left_index]), deepcopy(ordered_rows[right_index])]
        for left_index, right_index in best_by_state.values()
    ], saw_close_pair


def select_round2_oracle_diverse_contexts(
    candidate_assessments: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
    required_pair_action_id_by_cell: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Select exactly eight method-blind contexts with balanced families."""

    gate = dict(protocol.get("context_gate", {}))
    required_families = [str(value) for value in gate.get("required_family_ids", [])]
    context_count = int(gate.get("context_count", 8))
    physical_cell_count = int(gate.get("physical_cell_count", 4))
    minimum_separation = float(gate.get("minimum_deadline_separation_min", 8.0))
    minimum_switches = int(gate.get("minimum_same_trace_oracle_switch_count", 2))
    min_frequency = int(gate.get("minimum_family_frequency", 2))
    max_frequency = int(gate.get("maximum_family_frequency", 4))
    required_pair_action_id_by_cell = {
        str(cell_id): str(action_id)
        for cell_id, action_id in (required_pair_action_id_by_cell or {}).items()
    }
    rows = _eligible_rows(candidate_assessments)
    rows_by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_cell.setdefault(str(row.get("physical_cell_id", "")), []).append(row)
    cell_options: dict[str, list[list[dict[str, Any]]]] = {}
    block_reasons: list[str] = []
    for cell_id, cell_rows in sorted(rows_by_cell.items()):
        options, saw_close_pair = _best_cell_pair_states(
            cell_rows,
            minimum_deadline_separation_min=minimum_separation,
            required_families=required_families,
            required_action_id=required_pair_action_id_by_cell.get(cell_id),
        )
        if options:
            cell_options[cell_id] = options
        elif saw_close_pair:
            block_reasons.append("deadline_separation_below_gate")
    if len(cell_options) < physical_cell_count:
        block_reasons.append("requires_exactly_4_cells_with_2_contexts_each")
    missing_required_cells = sorted(
        cell_id for cell_id in required_pair_action_id_by_cell if cell_id not in cell_options
    )
    if missing_required_cells:
        block_reasons.append("required_pair_action_id_by_cell_not_satisfied")
    if block_reasons:
        return {
            "schema_version": "oracle-round2-context-selection-v1",
            "status": "blocked_no_round2_family_balanced_selection",
            "block_reasons": sorted(set(block_reasons)),
            "eligible_physical_cell_count": len(cell_options),
        }
    required_cell_bits = {
        cell_id: 1 << index for index, cell_id in enumerate(sorted(required_pair_action_id_by_cell))
    }
    required_mask = (1 << len(required_cell_bits)) - 1
    zero_counts = tuple(0 for _ in required_families)
    states: dict[
        tuple[int, tuple[int, ...], int, int],
        tuple[list[dict[str, Any]], tuple[Any, ...]],
    ] = {
        (0, zero_counts, 0, 0): ([], _selection_strength_score([]))
    }
    for cell_id in sorted(cell_options):
        next_states = dict(states)
        for state, (selected_so_far, _selected_score) in states.items():
            selected_cell_count, family_counts, switch_count, selected_required_mask = state
            if selected_cell_count >= physical_cell_count:
                continue
            for pair in cell_options[cell_id]:
                pair_counts, pair_switch = _pair_state(pair, required_families=required_families)
                new_counts = tuple(left + right for left, right in zip(family_counts, pair_counts))
                if any(count > max_frequency for count in new_counts):
                    continue
                new_state = (
                    selected_cell_count + 1,
                    new_counts,
                    min(minimum_switches, switch_count + pair_switch),
                    selected_required_mask | required_cell_bits.get(cell_id, 0),
                )
                candidate = selected_so_far + [deepcopy(dict(row)) for row in pair]
                candidate_score = _selection_strength_score(candidate)
                existing = next_states.get(new_state)
                if existing is None or candidate_score > existing[1]:
                    next_states[new_state] = (candidate, candidate_score)
        states = next_states
    best_selected: list[dict[str, Any]] | None = None
    best_score: tuple[Any, ...] | None = None
    for (
        selected_cell_count,
        family_counts,
        switch_count,
        selected_required_mask,
    ), (selected, score) in states.items():
        if (
            selected_cell_count != physical_cell_count
            or len(selected) != context_count
            or switch_count < minimum_switches
            or selected_required_mask != required_mask
            or any(count < min_frequency or count > max_frequency for count in family_counts)
        ):
            continue
        if best_score is None or score > best_score:
            best_score = score
            best_selected = selected
    if best_selected is None:
        family_counts = Counter(str(row["oracle_mechanism_family"]) for row in rows)
        reasons = ["family_count_outside_2_4"]
        if not any(
            selected_cell_count == physical_cell_count and switch_count >= minimum_switches
            for selected_cell_count, _family_counts, switch_count, _required_mask in states
        ):
            reasons.append("same_trace_oracle_switch_count_below_gate")
        return {
            "schema_version": "oracle-round2-context-selection-v1",
            "status": "blocked_no_round2_family_balanced_selection",
            "block_reasons": sorted(set(reasons)),
            "available_family_counts": dict(sorted(family_counts.items())),
        }
    selected_sorted = sorted(best_selected, key=lambda row: str(row["analysis_context_id"]))
    counts = Counter(str(row["oracle_mechanism_family"]) for row in selected_sorted)
    contexts_per_physical_cell = Counter(str(row["physical_cell_id"]) for row in selected_sorted)
    separations = []
    switch_count = 0
    for cell_id in contexts_per_physical_cell:
        cell_rows = [row for row in selected_sorted if str(row["physical_cell_id"]) == cell_id]
        separations.append(abs(float(cell_rows[0]["due_shift_min"]) - float(cell_rows[1]["due_shift_min"])))
        if len({str(row["oracle_action_id"]) for row in cell_rows}) > 1:
            switch_count += 1
    return {
        "schema_version": "oracle-round2-context-selection-v1",
        "status": "selected_round2_oracle_diverse_contexts",
        "context_count": len(selected_sorted),
        "physical_cell_count": len(contexts_per_physical_cell),
        "contexts_per_physical_cell": dict(sorted(contexts_per_physical_cell.items())),
        "minimum_deadline_separation_min": min(separations),
        "same_trace_oracle_switch_count": switch_count,
        "family_counts": dict(sorted(counts.items())),
        "truth_oracle_id_semantics": "exact_action_id",
        "selected_context_ids": [
            str(row["analysis_context_id"]) for row in selected_sorted
        ],
        "selected_rows_sha256": canonical_sha256(selected_sorted),
    }


def build_round2_seed_registry(protocol: Mapping[str, Any]) -> dict[str, Any]:
    sampling = dict(protocol.get("sampling", {}))
    roots = {
        str(key): int(value) for key, value in sampling.get("seed_roots", {}).items()
    }
    if set(roots) != SEED_RANGE_IDS or len(set(roots.values())) != len(roots):
        raise ValueError("oracle round2 seed roots must be eight unique ranges")
    stride = int(sampling.get("seed_stride", 0))
    if stride <= 0:
        raise ValueError("oracle round2 seed stride must be positive")
    pairs = {
        str(key): int(value)
        for key, value in sampling.get("pairs_per_action_cell", {}).items()
    }
    physical_count = len(protocol["context_development"]["physical_cells"])
    frozen_context_count = int(protocol["context_gate"]["context_count"])
    frozen_physical_cell_count = int(protocol["context_gate"]["physical_cell_count"])
    unit_counts = {
        "context_scout": physical_count,
        "context_qualification": physical_count,
        "method_proposal": frozen_context_count,
        "method_truth": frozen_physical_cell_count,
        "confirmation_proposal": frozen_context_count,
        "confirmation_truth": frozen_physical_cell_count,
        "bootstrap": 1,
        "seeded_random": int(pairs.get("seeded_random", 1)),
    }
    ranges = {}
    for range_id in sorted(SEED_RANGE_IDS):
        ranges[range_id] = oracle_round1._range_row(
            start=roots[range_id],
            unit_count=int(unit_counts[range_id]),
            stride=stride,
            n_pairs_max=int(pairs[range_id]),
            uses_consecutive_simulation_seeds=range_id in _SIMULATION_RANGE_IDS,
        )
    registry = {
        "schema_version": "oracle-round2-seed-registry-v1",
        "result_namespace": RESULT_NAMESPACE,
        "seed_stride": stride,
        "ranges": ranges,
        "historical_ranges": [
            deepcopy(dict(row)) for row in sampling.get("historical_seed_ranges", [])
        ],
    }
    validate_round2_seed_registry(registry)
    registry["seed_registry_sha256"] = canonical_sha256(registry)
    return registry


def validate_round2_seed_registry(registry: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(registry))
    if value.get("schema_version") != "oracle-round2-seed-registry-v1":
        raise ValueError("oracle round2 seed registry schema differs")
    if value.get("result_namespace") != RESULT_NAMESPACE:
        raise ValueError("oracle round2 seed registry namespace differs")
    expected_identity = value.pop("seed_registry_sha256", None)
    if expected_identity is not None and canonical_sha256(value) != expected_identity:
        raise ValueError("oracle round2 seed registry identity differs")
    legacy = deepcopy(value)
    legacy["schema_version"] = "oracle-seed-registry-v1"
    legacy.pop("result_namespace", None)
    audit = oracle_round1.validate_seed_registry(legacy)
    return {
        "schema_version": "oracle-round2-seed-audit-v1",
        "all_ranges_disjoint": bool(audit["all_ranges_disjoint"]),
        "range_count": int(audit["range_count"]),
        "ordered_ranges": audit["ordered_ranges"],
    }
