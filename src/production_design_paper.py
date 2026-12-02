"""Deterministic PDS7 evidence synthesis for the V15 paper."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Any

from .production_design_contract import (
    canonical_contract_sha256,
    validate_production_design_contract,
)

PDS7_STAGE = "PDS7_claim_synthesis"

SOURCE_STAGES = (
    "PDS3B_scoped_applicability_verification",
    "PDS4_sensitivity_boundary_map",
    "PDS4B_operating_sensitivity_boundary_map",
    "PDS5_economic_frontier",
    "PDS6_root_cause_iteration",
)

FIGURE_FILENAMES = (
    "figure_baseline_success_transition.json",
    "figure_action_family_phase.json",
    "figure_cost_success_pareto.json",
    "figure_sensitivity_tornado.json",
    "figure_benefit_cost_no_action_boundary.json",
    "figure_bad_result_root_cause.json",
)

CLAIM_REQUIRED_FIELDS = frozenset(
    {
        "claim_id",
        "category",
        "modality",
        "stage",
        "raw_artifact_path",
        "manifest_sha256",
        "source_commit",
        "evidence_tier",
        "allowed_wording",
        "forbidden_extrapolation",
        "dependency_claim_ids",
        "manuscript_location",
    }
)

_OUTPUT_FILENAMES = (
    *FIGURE_FILENAMES,
    "artifact_to_figure_map.json",
    "claim_ledger.json",
    "design_law_ledger.json",
    "gate_result.json",
    "stage_result.json",
    "stage_summary.md",
)

_TRACKED_PREFIX = (
    "artifacts/results/current/production_design_law_mapping"
)

_FIGURE_SOURCE_FILES = {
    "figure_baseline_success_transition.json": (
        "PDS4B_operating_sensitivity_boundary_map",
        "baseline_success_transition_map.json",
    ),
    "figure_action_family_phase.json": (
        "PDS5_economic_frontier",
        "economic_frontier_reuse_audit.json",
    ),
    "figure_cost_success_pareto.json": (
        "PDS4_sensitivity_boundary_map",
        "pareto_break_even_rows.json",
    ),
    "figure_sensitivity_tornado.json": (
        "PDS4B_operating_sensitivity_boundary_map",
        "tornado_sensitivity_rows.json",
    ),
    "figure_benefit_cost_no_action_boundary.json": (
        "PDS5_economic_frontier",
        "economic_frontier_reuse_audit.json",
    ),
    "figure_bad_result_root_cause.json": (
        "PDS6_root_cause_iteration",
        "hypothesis_ledger.json",
    ),
}


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_json_bytes(value))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object at {path.name}")
    return value


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _verify_manifest_files(stage_dir: Path) -> dict[str, Any]:
    manifest_path = stage_dir / "sha256_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("verified") is not True:
        raise ValueError("source SHA-256 manifest is not verified")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise ValueError("source SHA-256 manifest contains no files")

    observed: list[str] = []
    for raw_row in rows:
        if not isinstance(raw_row, Mapping):
            raise TypeError("source SHA-256 manifest row is invalid")
        relative = PurePosixPath(str(raw_row.get("path", "")))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
        ):
            raise ValueError("source SHA-256 manifest path is unsafe")
        path = stage_dir.joinpath(*relative.parts)
        data = path.read_bytes()
        if (
            len(data) != int(raw_row.get("bytes", -1))
            or _sha256_bytes(data) != str(raw_row.get("sha256", ""))
        ):
            raise ValueError("source SHA-256 manifest file differs")
        observed.append(str(relative))

    return {
        "manifest_sha256": _sha256_bytes(manifest_path.read_bytes()),
        "manifest_file_count": len(rows),
        "verified_file_count": len(observed),
        "verified_paths": sorted(observed),
    }


def _write_manifest(stage_dir: Path) -> dict[str, Any]:
    rows = []
    for filename in sorted(_OUTPUT_FILENAMES):
        data = (stage_dir / filename).read_bytes()
        rows.append(
            {
                "path": filename,
                "bytes": len(data),
                "sha256": _sha256_bytes(data),
            }
        )
    manifest = {
        "schema_version": "v15-production-design-pds7-manifest-v1",
        "verified": True,
        "files": rows,
    }
    _write_json(stage_dir / "sha256_manifest.json", manifest)
    return manifest


def _stage_file(stage: str, filename: str) -> str:
    return f"{_TRACKED_PREFIX}/{stage}/{filename}"


def _source_tree_hashes(evidence_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for stage in SOURCE_STAGES:
        stage_dir = evidence_root / stage
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                key = f"{stage}/{path.relative_to(stage_dir).as_posix()}"
                hashes[key] = _sha256_bytes(path.read_bytes())
    return hashes


def _validate_commit(value: str, *, field: str) -> str:
    normalized = str(value)
    if re.fullmatch(r"[0-9a-f]{40}", normalized) is None:
        raise ValueError(f"{field} must be a full lowercase Git commit")
    return normalized


def _load_sources(
    evidence_root: Path,
    contract: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    audits = {
        stage: _verify_manifest_files(evidence_root / stage)
        for stage in SOURCE_STAGES
    }
    stop = dict(contract["evidence_stop_decision"])
    frozen_hashes = dict(stop["evidence_manifest_file_sha256"])
    for stage, expected in frozen_hashes.items():
        observed = audits[stage]["manifest_sha256"]
        if observed != expected:
            raise ValueError(
                f"{stage} manifest differs from the E1-stop evidence lock"
            )

    sources = {
        "pds3b_freeze": _read_json(
            evidence_root
            / "PDS3B_scoped_applicability_verification"
            / "scoped_freeze.json"
        ),
        "pds3b_verification": _read_json(
            evidence_root
            / "PDS3B_scoped_applicability_verification"
            / "verification_results.json"
        ),
        "pds3b_stage": _read_json(
            evidence_root
            / "PDS3B_scoped_applicability_verification"
            / "stage_result.json"
        ),
        "pds3b_family_ledger": _read_json(
            evidence_root
            / "PDS3B_scoped_applicability_verification"
            / "family_hypothesis_ledger.json"
        ),
        "pds4_pareto": _read_json(
            evidence_root
            / "PDS4_sensitivity_boundary_map"
            / "pareto_break_even_rows.json"
        ),
        "pds4_source": _read_json(
            evidence_root
            / "PDS4_sensitivity_boundary_map"
            / "source_lock.json"
        ),
        "pds4b_transition": _read_json(
            evidence_root
            / "PDS4B_operating_sensitivity_boundary_map"
            / "baseline_success_transition_map.json"
        ),
        "pds4b_tornado": _read_json(
            evidence_root
            / "PDS4B_operating_sensitivity_boundary_map"
            / "tornado_sensitivity_rows.json"
        ),
        "pds4b_source": _read_json(
            evidence_root
            / "PDS4B_operating_sensitivity_boundary_map"
            / "source_lock.json"
        ),
        "pds5_frontier": _read_json(
            evidence_root
            / "PDS5_economic_frontier"
            / "economic_frontier_reuse_audit.json"
        ),
        "pds5_methods": _read_json(
            evidence_root
            / "PDS5_economic_frontier"
            / "method_summary.json"
        ),
        "pds5_source": _read_json(
            evidence_root
            / "PDS5_economic_frontier"
            / "source_lock.json"
        ),
        "pds6_ledger": _read_json(
            evidence_root
            / "PDS6_root_cause_iteration"
            / "hypothesis_ledger.json"
        ),
        "pds6_reproduction": _read_json(
            evidence_root
            / "PDS6_root_cause_iteration"
            / "reproduction_certificate.json"
        ),
    }
    return sources, audits


def _frozen_context(
    pds3b_freeze: Mapping[str, Any],
) -> dict[str, Any]:
    snapshots = pds3b_freeze.get("selected_config_snapshots")
    if snapshots is None:
        raise ValueError("PDS3B selected config snapshots are absent")
    if not isinstance(snapshots, list):
        raise TypeError("PDS3B selected config snapshots are invalid")
    target = next(
        (
            row
            for row in snapshots
            if isinstance(row, Mapping)
            and row.get("cell_id") == "terminal_machine__base"
        ),
        None,
    )
    if target is None:
        raise ValueError("terminal-machine frozen config is absent")
    if not isinstance(target, Mapping):
        raise TypeError("terminal-machine frozen config row is invalid")
    config = target.get("config")
    if not isinstance(config, Mapping):
        raise TypeError("terminal-machine frozen config is invalid")
    rationale = config.get("case_design_rationale")
    policy = config.get("simulation_policy")
    resources = config.get("resources")
    if not all(isinstance(value, Mapping) for value in (rationale, policy, resources)):
        raise ValueError("frozen context lacks rationale, policy, or resources")

    route_topology = str(rationale["route_topology"])
    expected_fragments = (
        "acyclic",
        "no D->M edge",
        "T->M",
        "T->D",
        "M->D",
        "M->G",
        "D->G",
    )
    if not all(fragment in route_topology for fragment in expected_fragments):
        raise ValueError("frozen topology differs from the scoped paper domain")
    if dict(policy) != {
        "dispatch_rule": "fcfs",
        "transport_dispatch_rule": "oldest_ready_first",
    }:
        raise ValueError("frozen dispatch policy differs from the paper domain")

    frozen_resources = {
        "agv_count": int(resources["agv_count"]),
        "machines_per_stage": dict(resources["machines_per_stage"]),
        "buffer_in_capacity": dict(resources["buffer_in_capacity"]),
        "buffer_out_capacity": dict(resources["buffer_out_capacity"]),
    }
    if frozen_resources["agv_count"] != 2 or frozen_resources[
        "machines_per_stage"
    ] != {"D": 2, "G": 2, "M": 2, "T": 2}:
        raise ValueError("frozen resource baseline differs from the paper domain")

    return {
        "topology": {
            "class": "acyclic_terminal_G_manufacturing_island",
            "active_edges": ["T->M", "T->D", "M->D", "M->G", "D->G"],
            "forbidden_edges": ["D->M"],
            "source_text": route_topology,
        },
        "policy": dict(policy),
        "resources": frozen_resources,
    }


def _figure_metadata(
    *,
    title: str,
    context: Mapping[str, Any],
    parameter_range: Mapping[str, Any],
    evidence_tier: str,
    source_stages: Sequence[str],
    scope: str,
) -> dict[str, Any]:
    return {
        "title": title,
        "topology": context["topology"],
        "policy": context["policy"],
        "resources": context["resources"],
        "parameter_range": dict(parameter_range),
        "evidence_tier": evidence_tier,
        "source_stages": list(source_stages),
        "scope": scope,
    }


def _baseline_transition_figure(
    source: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = []
    for raw_row in source["rows"]:
        row = dict(raw_row)
        rates = dict(row["success_rate_by_action"])
        baseline = float(rates["no_action"])
        row["paired_success_increment_by_action"] = {
            action_id: float(value) - baseline
            for action_id, value in rates.items()
        }
        rows.append(row)
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F1_baseline_success_transition",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic terminal-G | FCFS/oldest-ready-first | "
                "due shift {-16,-8,0} min | frozen scoped verification: "
                "discrete success transition"
            ),
            context=context,
            parameter_range={"due_shift_min": [-16.0, -8.0, 0.0]},
            evidence_tier="E1_frozen_scoped_verification",
            source_stages=["PDS4B_operating_sensitivity_boundary_map"],
            scope=(
                "Same physical terminal-machine trace recensored at three "
                "deadline values; this is a discrete map, not a continuous "
                "response surface."
            ),
        ),
        "axis": source["axis"],
        "visualization_form": "discrete_transition_grid",
        "continuous_contour_claimed": False,
        "rows": rows,
        "source_manifest_sha256": manifests[
            "PDS4B_operating_sensitivity_boundary_map"
        ]["manifest_sha256"],
    }


def _action_phase_figure(
    frontier: Mapping[str, Any],
    source_lock: Mapping[str, Any],
    contract: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if source_lock.get("pds4_legacy_phase_labels_consumed") is not False:
        raise ValueError("PDS5 did not exclude legacy PDS4 phase labels")
    order = {"paper_main": 0, "boundary": 1}
    rows = [
        {
            "benefit_per_success": row["benefit_per_success"],
            "cell_id": row["cell_id"],
            "cost_scale": row["cost_scale"],
            "family": row["family"],
            "full_action_certificate_passed": row[
                "full_action_certificate_passed"
            ],
            "full_admissible_action_ids": row[
                "full_admissible_action_ids"
            ],
            "full_admissible_intervention_ids": row[
                "full_admissible_intervention_ids"
            ],
            "full_final_action_id": row["full_final_action_id"],
            "full_final_decision_label": row[
                "full_final_decision_label"
            ],
            "full_final_decision_status": row[
                "full_final_decision_status"
            ],
            "stratum": row["stratum"],
        }
        for row in frontier["full_decision_rows"]
    ]
    rows.sort(
        key=lambda row: (
            order[str(row["stratum"])],
            str(row["cell_id"]),
            float(row["benefit_per_success"]),
            float(row["cost_scale"]),
        )
    )
    domains = dict(contract["parameter_domains"])
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F2_action_family_phase",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic terminal-G | FCFS/oldest-ready-first | normalized "
                "benefit-cost grid | C main plus N boundary: certified "
                "action-family phase"
            ),
            context=context,
            parameter_range={
                "benefit_per_success": domains["benefit_per_success"],
                "cost_scale": domains["cost_scale"],
            },
            evidence_tier="C_paper_main_and_N_boundary",
            source_stages=["PDS5_economic_frontier"],
            scope=(
                "Terminal-machine is the paper-main stratum; transport-AGV "
                "is retained as an applicability-boundary overlay."
            ),
        ),
        "decision_source": (
            "PDS5_economic_frontier.full_final_decision"
        ),
        "legacy_pds4_phase_labels_consumed": False,
        "selection_rule": frontier["selection_rule"],
        "stratum_summary": frontier["stratum_summary"],
        "rows": rows,
        "source_manifest_sha256": manifests["PDS5_economic_frontier"][
            "manifest_sha256"
        ],
    }


def _pareto_figure(
    source: Mapping[str, Any],
    frontier: Mapping[str, Any],
    contract: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    stratum_by_cell = {
        str(row["cell_id"]): str(row["stratum"])
        for row in frontier["full_decision_rows"]
    }
    cells = []
    for raw_cell in source["cells"]:
        cell = dict(raw_cell)
        cell["stratum"] = stratum_by_cell[str(cell["cell_id"])]
        cells.append(cell)
    cells.sort(
        key=lambda row: (
            0 if row["stratum"] == "paper_main" else 1,
            str(row["cell_id"]),
        )
    )
    domains = dict(contract["parameter_domains"])
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F3_cost_success_pareto",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic terminal-G | FCFS/oldest-ready-first | normalized "
                "cost and paired success increment | E1+C finite-grid "
                "Pareto frontier"
            ),
            context=context,
            parameter_range={
                "benefit_per_success": domains["benefit_per_success"],
                "cost_scale": domains["cost_scale"],
            },
            evidence_tier="E1_paired_truth_plus_C_economic_certificate",
            source_stages=["PDS4_sensitivity_boundary_map"],
            scope=(
                "Normalized costs support method comparison and sensitivity "
                "only; they are not traceable real-currency costs."
            ),
        ),
        "pareto_semantics": (
            "paired_CRN_simultaneous_intervals_then_cost_utility_pareto_regret"
        ),
        "cells": cells,
        "source_manifest_sha256": manifests[
            "PDS4_sensitivity_boundary_map"
        ]["manifest_sha256"],
    }


def _tornado_figure(
    source: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F4_sensitivity_tornado",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic terminal-G | FCFS/oldest-ready-first | deadline "
                "-16:-8:0 min and load 30:35 jobs | E1 deadline plus N load "
                "sensitivity tornado"
            ),
            context=context,
            parameter_range={
                "due_shift_min": [-16.0, -8.0, 0.0],
                "realized_job_count": [30, 35],
            },
            evidence_tier="E1_deadline_recensoring_and_N_load_boundary",
            source_stages=["PDS4B_operating_sensitivity_boundary_map"],
            scope=(
                "Deadline rows are pathwise recensoring of one trace; load "
                "rows are independent cells and do not identify a pathwise "
                "load slope."
            ),
        ),
        "deadline_pairing_role": "same_trace_pathwise_recensoring",
        "load_pairing_role": "independent_cell_non_pathwise",
        "deadline_rows": source["deadline_rows"],
        "load_rows": source["load_rows"],
        "source_manifest_sha256": manifests[
            "PDS4B_operating_sensitivity_boundary_map"
        ]["manifest_sha256"],
    }


def _benefit_cost_boundary_figure(
    frontier: Mapping[str, Any],
    contract: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [dict(row) for row in frontier["full_decision_rows"]]
    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["cell_id"]), float(row["cost_scale"]))].append(row)

    brackets = []
    for (cell_id, cost_scale), group in sorted(groups.items()):
        ordered = sorted(
            group, key=lambda row: float(row["benefit_per_success"])
        )
        for lower, upper in pairwise(ordered):
            lower_label = str(lower["full_final_decision_label"])
            upper_label = str(upper["full_final_decision_label"])
            if lower_label == upper_label:
                continue
            brackets.append(
                {
                    "axis": "benefit_per_success",
                    "cell_id": cell_id,
                    "cost_scale": cost_scale,
                    "exact_threshold_claimed": False,
                    "lower": lower["benefit_per_success"],
                    "lower_decision_label": lower_label,
                    "upper": upper["benefit_per_success"],
                    "upper_decision_label": upper_label,
                }
            )

    counts = Counter(
        str(row["full_final_decision_label"]) for row in rows
    )
    domains = dict(contract["parameter_domains"])
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F5_benefit_cost_no_action_boundary",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic terminal-G | FCFS/oldest-ready-first | normalized "
                "benefit 0.5:80 and cost scale 0.5:1.5 | C bracketed "
                "no-action boundary"
            ),
            context=context,
            parameter_range={
                "benefit_per_success": domains["benefit_per_success"],
                "cost_scale": domains["cost_scale"],
            },
            evidence_tier="C_finite_grid_economic_certificate",
            source_stages=["PDS5_economic_frontier"],
            scope=(
                "Adjacent finite-grid label changes are brackets only. "
                "Unresolved regret regions remain unresolved and are not "
                "converted into no-action decisions."
            ),
        ),
        "decision_source": (
            "PDS5_economic_frontier.full_final_decision"
        ),
        "exact_threshold_claimed": False,
        "unresolved_regions_preserved": True,
        "unresolved_region_count": counts["unresolved_regret"],
        "no_action_region_count": counts["no_action"],
        "transition_brackets": brackets,
        "grid_rows": rows,
        "source_manifest_sha256": manifests["PDS5_economic_frontier"][
            "manifest_sha256"
        ],
    }


def _negative_closure_figure(
    ledger: Mapping[str, Any],
    context: Mapping[str, Any],
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    diagnostics = []
    for raw_row in ledger["cell_diagnostics"]:
        diagnostics.append(
            {
                "cell_id": raw_row["cell_id"],
                "before_status": raw_row["observed_status"],
                "classification": raw_row["classification"],
                "minimal_contradiction": raw_row[
                    "minimal_contradiction"
                ],
                "discriminating_test": "frozen_mixture_weight_sweep",
                "workflow": raw_row["workflow"],
                "after_status": raw_row["terminal_state"],
            }
        )
    return {
        "schema_version": "v15-production-design-pds7-figure-v1",
        "figure_id": "F6_bad_result_root_cause",
        "figure_metadata": _figure_metadata(
            title=(
                "Acyclic scoped cases | frozen proposal policies | one "
                "minimal discriminator per failed family | N diagnostic "
                "before/after claim closure"
            ),
            context=context,
            parameter_range={
                "graph_weight": [0.0, 0.25, 0.5, 0.75, 1.0],
                "failed_family_repairs": "at_most_one_discriminator",
            },
            evidence_tier="N_negative_result_and_scope_contraction",
            source_stages=["PDS6_root_cause_iteration"],
            scope=(
                "After means a reproduced, minimized, classified result "
                "closed by claim-scope revision; it does not mean a "
                "quantitative performance repair."
            ),
        ),
        "closure_mode": "claim_scope_revision",
        "performance_repair_claimed": False,
        "new_paired_simulation_count": ledger[
            "new_paired_simulation_count"
        ],
        "new_training_fit_count": ledger["new_training_fit_count"],
        "final_action_authorized": ledger["final_action_authorized"],
        "claim_scope_revision": ledger["claim_scope_revision"],
        "cell_diagnostics": diagnostics,
        "source_manifest_sha256": manifests[
            "PDS6_root_cause_iteration"
        ]["manifest_sha256"],
    }


def _raw_vectors_by_family(
    source_lock: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw_row in source_lock["raw_paired_vectors"]:
        row = dict(raw_row)
        grouped[str(row["family"])].append(row)
    return dict(grouped)


def _claim(
    *,
    claim_id: str,
    category: str,
    modality: str,
    stage: str,
    raw_artifact_path: str,
    manifest_sha256: str,
    source_commit: str,
    evidence_tier: str,
    allowed_wording: str,
    forbidden_extrapolation: str,
    dependency_claim_ids: Sequence[str],
    manuscript_location: str,
    raw_vector_refs: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "category": category,
        "modality": modality,
        "stage": stage,
        "raw_artifact_path": raw_artifact_path,
        "manifest_sha256": manifest_sha256,
        "source_commit": source_commit,
        "evidence_tier": evidence_tier,
        "allowed_wording": allowed_wording,
        "forbidden_extrapolation": forbidden_extrapolation,
        "dependency_claim_ids": list(dependency_claim_ids),
        "manuscript_location": manuscript_location,
        "raw_vector_refs": [dict(row) for row in raw_vector_refs],
    }


def _claim_ledger(
    *,
    contract: Mapping[str, Any],
    contract_sha256: str,
    sources: Mapping[str, Mapping[str, Any]],
    manifests: Mapping[str, Mapping[str, Any]],
    stop_decision_commit: str,
) -> dict[str, Any]:
    pds4_source = sources["pds4_source"]
    vectors = _raw_vectors_by_family(pds4_source)
    pds3b_commit = str(
        sources["pds3b_stage"]["source_identity"]["source_commit"]
    )
    pds4_commit = str(pds4_source["source_identity"]["source_commit"])
    pds4b_commit = str(
        sources["pds4b_source"]["source_identity"]["source_commit"]
    )
    pds5_commit = str(
        sources["pds5_source"]["source_identity"]["source_commit"]
    )
    pds6_commit = str(
        sources["pds6_ledger"]["source_identity"][
            "diagnostic_source_commit"
        ]
    )
    manifest = {
        stage: str(row["manifest_sha256"])
        for stage, row in manifests.items()
    }

    claims = [
        _claim(
            claim_id="A-E1-STOP",
            category="assumption",
            modality="frozen_evidence_stop_contract",
            stage="Task8_E1_stop",
            raw_artifact_path=(
                "configs/production_design_law_mapping.json"
            ),
            manifest_sha256=contract_sha256,
            source_commit=stop_decision_commit,
            evidence_tier="A",
            allowed_wording=(
                "The current paper stops at E1 because the scoped "
                "terminal-machine claim set is sufficient."
            ),
            forbidden_extrapolation=(
                "The stop decision does not establish population "
                "generalization or authorize a same-version E2 reopen."
            ),
            dependency_claim_ids=[],
            manuscript_location="Evidence passport and stop rule",
        ),
        _claim(
            claim_id="E-CHAIN",
            category="empirical",
            modality="proposal_to_paired_economic_decision_chain",
            stage="PDS3B_to_PDS5",
            raw_artifact_path=_stage_file(
                "PDS5_economic_frontier", "source_lock.json"
            ),
            manifest_sha256=manifest["PDS5_economic_frontier"],
            source_commit=pds5_commit,
            evidence_tier="C",
            allowed_wording=(
                "Within the frozen scoped cells, proposal scores screen "
                "actions while paired CRN, simultaneous bounds, utility, "
                "Pareto, and regret determine the final label."
            ),
            forbidden_extrapolation=(
                "No risk score is itself an uplift estimate or final-action "
                "certificate."
            ),
            dependency_claim_ids=["A-E1-STOP"],
            manuscript_location="Method: audited proposal-to-decision chain",
            raw_vector_refs=(
                *vectors["terminal_machine"],
                *vectors["transport_agv"],
            ),
        ),
        _claim(
            claim_id="E-TERMINAL-MACHINE",
            category="economic-certificate",
            modality="scoped_design_law",
            stage="PDS3B_PDS4_PDS5",
            raw_artifact_path=_stage_file(
                "PDS5_economic_frontier",
                "economic_frontier_reuse_audit.json",
            ),
            manifest_sha256=manifest["PDS5_economic_frontier"],
            source_commit=pds5_commit,
            evidence_tier="C",
            allowed_wording=(
                "Both frozen terminal-machine cells pass scoped "
                "verification, and machine expansion is the dominant "
                "certified intervention family on the normalized finite "
                "economic grid."
            ),
            forbidden_extrapolation=(
                "This is not a population law, a cross-topology theorem, or "
                "a real-currency optimum."
            ),
            dependency_claim_ids=["E-CHAIN"],
            manuscript_location="Results: terminal-machine design law",
            raw_vector_refs=vectors["terminal_machine"],
        ),
        _claim(
            claim_id="E-MACHINE-AGV-LOGIC",
            category="action-truth",
            modality="paired_CRN_mechanism_contrast",
            stage="PDS4_sensitivity_boundary_map",
            raw_artifact_path=_stage_file(
                "PDS4_sensitivity_boundary_map",
                "pareto_break_even_rows.json",
            ),
            manifest_sha256=manifest[
                "PDS4_sensitivity_boundary_map"
            ],
            source_commit=pds4_commit,
            evidence_tier="E1",
            allowed_wording=(
                "In the terminal-machine domain, machine capacity carries "
                "the main success increment; AGV is secondary and the "
                "bundle is selected in only one finite-grid region."
            ),
            forbidden_extrapolation=(
                "Universal machine-AGV synergy is not supported."
            ),
            dependency_claim_ids=["E-TERMINAL-MACHINE"],
            manuscript_location="Results: machine versus AGV mechanism",
            raw_vector_refs=vectors["terminal_machine"],
        ),
        _claim(
            claim_id="E-DEADLINE-BOUNDARY",
            category="economic-certificate",
            modality="same_trace_deadline_recensoring",
            stage="PDS4B_operating_sensitivity_boundary_map",
            raw_artifact_path=_stage_file(
                "PDS4B_operating_sensitivity_boundary_map",
                "boundary_intervals.json",
            ),
            manifest_sha256=manifest[
                "PDS4B_operating_sensitivity_boundary_map"
            ],
            source_commit=pds4b_commit,
            evidence_tier="C",
            allowed_wording=(
                "Deadline-dependent decision changes are bracketed on the "
                "frozen {-16,-8,0} minute grid."
            ),
            forbidden_extrapolation=(
                "No continuous or exact deadline threshold is identified."
            ),
            dependency_claim_ids=["E-TERMINAL-MACHINE"],
            manuscript_location="Results: operating sensitivity",
            raw_vector_refs=vectors["terminal_machine"],
        ),
        _claim(
            claim_id="B-TRANSPORT-AGV",
            category="boundary",
            modality="scoped_applicability_boundary",
            stage="PDS3B_PDS5",
            raw_artifact_path=_stage_file(
                "PDS3B_scoped_applicability_verification",
                "verification_results.json",
            ),
            manifest_sha256=manifest[
                "PDS3B_scoped_applicability_verification"
            ],
            source_commit=pds3b_commit,
            evidence_tier="N",
            allowed_wording=(
                "AGV expansion is economically certified in parts of the "
                "transport grid, while the family remains a one-of-two-cell "
                "applicability boundary."
            ),
            forbidden_extrapolation=(
                "Broad transport-AGV validation is not supported."
            ),
            dependency_claim_ids=["E-CHAIN"],
            manuscript_location="Results: retained boundary cell",
            raw_vector_refs=vectors["transport_agv"],
        ),
        _claim(
            claim_id="B-BUFFER",
            category="boundary",
            modality="development_stop_boundary",
            stage="PDS3B_scoped_applicability_verification",
            raw_artifact_path=_stage_file(
                "PDS3B_scoped_applicability_verification",
                "scoped_freeze.json",
            ),
            manifest_sha256=manifest[
                "PDS3B_scoped_applicability_verification"
            ],
            source_commit=pds3b_commit,
            evidence_tier="N",
            allowed_wording=(
                "Buffer design remains outside the Task4B scoped "
                "verification domain."
            ),
            forbidden_extrapolation=(
                "The evidence does not establish that buffer expansion "
                "fails or lacks value."
            ),
            dependency_claim_ids=["A-E1-STOP"],
            manuscript_location="Limitations and applicability boundary",
        ),
        _claim(
            claim_id="D-STRUCTURAL-G2",
            category="proposal",
            modality="same_budget_finite_grid_description",
            stage="PDS5_economic_frontier",
            raw_artifact_path=_stage_file(
                "PDS5_economic_frontier", "method_summary.json"
            ),
            manifest_sha256=manifest["PDS5_economic_frontier"],
            source_commit=pds5_commit,
            evidence_tier="D",
            allowed_wording=(
                "The structural bottleneck proposal descriptively "
                "dominates G2 on the frozen terminal finite grid."
            ),
            forbidden_extrapolation=(
                "No inferential or population superiority claim is "
                "authorized, and neither proposal replaces paired truth."
            ),
            dependency_claim_ids=["E-CHAIN"],
            manuscript_location="Results: proposal discovery diagnostics",
        ),
        _claim(
            claim_id="N-G2-RA",
            category="negative",
            modality="reproduced_minimized_discriminated_failure",
            stage="PDS6_root_cause_iteration",
            raw_artifact_path=_stage_file(
                "PDS6_root_cause_iteration", "hypothesis_ledger.json"
            ),
            manifest_sha256=manifest["PDS6_root_cause_iteration"],
            source_commit=pds6_commit,
            evidence_tier="N",
            allowed_wording=(
                "RA_G2_025 is not supported as a general finite-action "
                "ranker on the preregistered small-case suite; the result "
                "closes by claim contraction."
            ),
            forbidden_extrapolation=(
                "The diagnostic weight sweep is not a repaired policy or a "
                "new final-action result."
            ),
            dependency_claim_ids=["E-CHAIN"],
            manuscript_location="Negative results and claim contraction",
        ),
        _claim(
            claim_id="A-COST",
            category="assumption",
            modality="normalized_cost_contract",
            stage="PDS1_contract",
            raw_artifact_path=(
                "configs/production_design_law_mapping.json"
            ),
            manifest_sha256=contract_sha256,
            source_commit=stop_decision_commit,
            evidence_tier="A",
            allowed_wording=(
                "Costs are dimensionless normalized sensitivity inputs."
            ),
            forbidden_extrapolation=(
                "No real monetary optimality is claimed without traceable "
                "purchase, installation, space, maintenance, energy, and "
                "horizon inputs."
            ),
            dependency_claim_ids=[],
            manuscript_location="Economic estimand and limitations",
        ),
        _claim(
            claim_id="N-UNRESOLVED",
            category="boundary",
            modality="empty_admissible_set",
            stage="PDS5_economic_frontier",
            raw_artifact_path=_stage_file(
                "PDS5_economic_frontier",
                "economic_frontier_reuse_audit.json",
            ),
            manifest_sha256=manifest["PDS5_economic_frontier"],
            source_commit=pds5_commit,
            evidence_tier="C",
            allowed_wording=(
                "When the admissible set is empty, the decision remains "
                "unresolved_regret."
            ),
            forbidden_extrapolation=(
                "Unresolved regions cannot be relabeled as no-action."
            ),
            dependency_claim_ids=["E-CHAIN", "A-COST"],
            manuscript_location="Decision rule and phase diagrams",
        ),
    ]
    for claim in claims:
        missing = CLAIM_REQUIRED_FIELDS - set(claim)
        if missing:
            raise ValueError(
                f"claim {claim['claim_id']} lacks fields {sorted(missing)}"
            )
        if claim["category"] == "theorem" and claim["evidence_tier"] in {
            "E1",
            "C",
            "D",
            "N",
        }:
            raise ValueError("empirical evidence cannot be labeled theorem")

    return {
        "schema_version": "v15-production-design-claim-ledger-v1",
        "contract_sha256": contract_sha256,
        "evidence_stop_decision": contract["evidence_stop_decision"][
            "decision"
        ],
        "tier_definitions": {
            "T": "mathematical theorem or replay invariant",
            "A": "assumption or frozen contract",
            "E1": "paired scoped empirical evidence",
            "C": "full economic certificate",
            "D": "descriptive proposal finite-grid evidence",
            "N": "negative result or applicability boundary",
            "X": "forbidden claim",
        },
        "claim_count": len(claims),
        "claims": claims,
    }


def _design_law_ledger(
    *,
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    verification = list(sources["pds3b_verification"]["cells"])
    terminal = [
        row for row in verification if row["family"] == "terminal_machine"
    ]
    transport = [
        row for row in verification if row["family"] == "transport_agv"
    ]
    summaries = {
        row["stratum"]: row
        for row in sources["pds5_frontier"]["stratum_summary"]
    }
    main_counts = summaries["paper_main"]["full_final_decision_counts"]
    boundary_counts = summaries["boundary"]["full_final_decision_counts"]
    method = sources["pds5_methods"]["increment_classification"]
    negative = sources["pds6_ledger"]
    transport_family = next(
        row
        for row in sources["pds3b_family_ledger"]["families"]
        if row["family"] == "transport_agv"
    )
    transport_failure = transport_family["failure_cells"][0]
    transport_regret_ucb = float(
        transport_failure["minimal_contradiction"]["regret_ucb"]
    )

    laws = [
        {
            "law_id": "L1_terminal_machine_scoped",
            "claim_ids": [
                "E-TERMINAL-MACHINE",
                "E-MACHINE-AGV-LOGIC",
            ],
            "condition": (
                "Frozen acyclic terminal-G topology, FCFS machine dispatch, "
                "oldest-ready-first transport, two AGVs, two machines per "
                "stage, and the two preregistered terminal cells."
            ),
            "observation_or_boundary": {
                "verified_cells": sum(
                    bool(row["cell_passed"]) for row in terminal
                ),
                "total_cells": len(terminal),
                "paper_main_decision_counts": main_counts,
            },
            "mechanism": (
                "Terminal G processing capacity is the dominant removable "
                "constraint; AGV capacity is secondary, so bundling adds "
                "little over machine expansion on most economic regions."
            ),
            "statistical_support": (
                "Paired CRN with 512 paths per frozen cell, simultaneous "
                "confidence bounds, utility, robust Pareto, and regret "
                "certificates."
            ),
            "applicability_domain": (
                "Only terminal_machine__base and "
                "terminal_machine__due_m8 on the normalized finite grid."
            ),
            "counterexample": (
                "Transport is one-of-two verified and buffer was not opened; "
                "these prevent a universal resource-expansion law."
            ),
            "allowed_wording": (
                "Machine expansion is the scoped main design law in the two "
                "frozen terminal-machine cells."
            ),
        },
        {
            "law_id": "L2_transport_agv_boundary",
            "claim_ids": ["B-TRANSPORT-AGV"],
            "condition": (
                "The two frozen transport-AGV cells under the same dispatch "
                "and normalized economic grid."
            ),
            "observation_or_boundary": {
                "verified_cells": sum(
                    bool(row["cell_passed"]) for row in transport
                ),
                "total_cells": len(transport),
                "boundary_decision_counts": boundary_counts,
                "failed_cell_certificate": transport_failure,
            },
            "mechanism": (
                "AGV expansion relieves transport pressure in both cells. "
                "The family remains a boundary because the frozen proposal "
                "selected a bundle in the base cell whose regret UCB "
                "slightly exceeded the preregistered tolerance; the failure "
                "is in proposal-to-certificate transfer, not in the physical "
                "AGV relief mechanism."
            ),
            "statistical_support": (
                "Each cell uses 512 paired paths and the same full economic "
                "certificate. In transport_agv__base the selected bundle has "
                f"regret UCB {transport_regret_ucb:.8f} "
                "against tolerance 0.03."
            ),
            "applicability_domain": (
                "Transport cells are a retained boundary overlay, not the "
                "paper-main family."
            ),
            "counterexample": (
                "transport_agv__base has positive paired uplift and a "
                "direction-consistent AGV mechanism, yet fails the frozen "
                "proposal regret certificate."
            ),
            "allowed_wording": (
                "AGV action truth is physically and economically coherent, "
                "while the learned proposal rule has a scoped applicability "
                "boundary."
            ),
        },
        {
            "law_id": "L3_deadline_transition",
            "claim_ids": ["E-DEADLINE-BOUNDARY", "N-UNRESOLVED"],
            "condition": (
                "The terminal-machine base trace recensored at due shifts "
                "-16, -8, and 0 minutes."
            ),
            "observation_or_boundary": (
                "Success and certified decision labels change across the "
                "three-point deadline grid, with unresolved regions retained."
            ),
            "mechanism": (
                "A tighter deadline changes how much terminal capacity can "
                "convert work into on-time completion without changing the "
                "physical trace."
            ),
            "statistical_support": (
                "Pathwise same-trace recensoring; brackets are finite-grid "
                "changes rather than fitted continuous thresholds."
            ),
            "applicability_domain": "due_shift_min in {-16,-8,0}",
            "counterexample": (
                "Independent load cells do not identify the same pathwise "
                "slope and cannot be merged into this law."
            ),
            "allowed_wording": (
                "Deadline sensitivity is a bracketed scoped transition."
            ),
        },
        {
            "law_id": "L4_proposal_is_not_action_truth",
            "claim_ids": ["D-STRUCTURAL-G2", "N-G2-RA", "E-CHAIN"],
            "condition": (
                "Frozen same-budget proposal rankings evaluated against the "
                "already-frozen full economic decisions."
            ),
            "observation_or_boundary": {
                "status": method["status"],
                "metrics": method["method_metrics"],
                "inferential_superiority_authorized": method[
                    "inferential_superiority_claim_authorized"
                ],
            },
            "mechanism": (
                "A committor/risk score describes state risk, while action "
                "uplift also depends on how a finite intervention changes "
                "resource dynamics; the targets need not rank actions alike."
            ),
            "statistical_support": (
                "Finite-grid discovery metrics are descriptive because "
                "economic rows share cell-level evidence."
            ),
            "applicability_domain": (
                "Proposal screening only; final labels always use paired CRN "
                "and the full certificate."
            ),
            "counterexample": {
                "failed_cells": negative["failed_cell_ids"],
                "classifications": sorted(
                    {
                        row["classification"]
                        for row in negative["cell_diagnostics"]
                    }
                ),
            },
            "allowed_wording": (
                "Proposal diagnostics can prioritize evaluation but cannot "
                "serve as action truth."
            ),
        },
        {
            "law_id": "L5_buffer_domain_boundary",
            "claim_ids": ["B-BUFFER"],
            "condition": (
                "Task4B stop rule after one bounded development disposition "
                "per family."
            ),
            "observation_or_boundary": (
                "Buffer spillback remained an applicability boundary and was "
                "not advanced to scoped verification."
            ),
            "mechanism": (
                "Buffer changes alter blocking propagation and action-target "
                "support, so machine/AGV evidence cannot be transferred."
            ),
            "statistical_support": (
                "No confirmatory buffer cell was authorized; absence of "
                "verification is reported as a domain boundary."
            ),
            "applicability_domain": "No positive buffer design-law domain.",
            "counterexample": (
                "PDS6 identifies action-response target-support mismatch in "
                "the historical buffer diagnostic cases."
            ),
            "allowed_wording": (
                "Buffer design requires a new preregistered "
                "action-conditioned target before a positive claim."
            ),
        },
    ]
    return {
        "schema_version": "v15-production-design-law-ledger-v1",
        "law_count": len(laws),
        "laws": laws,
    }


def _artifact_map(
    manifests: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    claim_ids = {
        "figure_baseline_success_transition.json": [
            "E-DEADLINE-BOUNDARY"
        ],
        "figure_action_family_phase.json": [
            "E-TERMINAL-MACHINE",
            "B-TRANSPORT-AGV",
            "N-UNRESOLVED",
        ],
        "figure_cost_success_pareto.json": [
            "E-TERMINAL-MACHINE",
            "E-MACHINE-AGV-LOGIC",
            "A-COST",
        ],
        "figure_sensitivity_tornado.json": [
            "E-DEADLINE-BOUNDARY"
        ],
        "figure_benefit_cost_no_action_boundary.json": [
            "E-TERMINAL-MACHINE",
            "B-TRANSPORT-AGV",
            "N-UNRESOLVED",
            "A-COST",
        ],
        "figure_bad_result_root_cause.json": [
            "N-G2-RA",
            "B-BUFFER",
        ],
    }
    rows = []
    for filename in FIGURE_FILENAMES:
        stage, source_file = _FIGURE_SOURCE_FILES[filename]
        rows.append(
            {
                "figure_file": filename,
                "source_stage": stage,
                "source_artifact_path": _stage_file(stage, source_file),
                "source_manifest_sha256": manifests[stage][
                    "manifest_sha256"
                ],
                "claim_ids": claim_ids[filename],
                "development_scouting_role": (
                    "appendix_selection_flow_only"
                ),
                "paper_main_uses_frozen_verification_only": True,
            }
        )
    return {
        "schema_version": "v15-production-design-artifact-map-v1",
        "figure_count": len(rows),
        "rows": rows,
    }


def run_pds7_claim_synthesis(
    contract: Mapping[str, Any],
    *,
    evidence_root: Path | str,
    output_root: Path | str,
    source_commit: str,
    stop_decision_commit: str,
) -> dict[str, Any]:
    """Package frozen evidence into paper-facing data without recomputation."""

    normalized = validate_production_design_contract(contract)
    contract_sha256 = canonical_contract_sha256(normalized)
    source_commit = _validate_commit(
        source_commit, field="source_commit"
    )
    stop_decision_commit = _validate_commit(
        stop_decision_commit, field="stop_decision_commit"
    )
    if normalized["evidence_stop_decision"]["decision"] != "E1_stop":
        raise ValueError("PDS7 requires the frozen E1-stop decision")
    locks = normalized["evidence_stop_decision"]["execution_locks"]
    if any(
        bool(locks[field])
        for field in (
            "new_simulation_allowed",
            "new_seed_allowed",
            "new_training_fit_allowed",
            "development_scouting_reopen_allowed",
            "buffer_development_allowed",
            "historical_qualify_d1_allowed",
            "g5_reopen_allowed",
            "g5b_contrast_read_allowed",
            "oa10_open_allowed",
        )
    ):
        raise ValueError("PDS7 execution locks are not all closed")

    evidence_root = Path(evidence_root)
    output_root = Path(output_root)
    sources_before = _source_tree_hashes(evidence_root)
    sources, manifest_audits = _load_sources(evidence_root, normalized)
    context = _frozen_context(sources["pds3b_freeze"])

    stage_dir = output_root / PDS7_STAGE
    stage_dir.mkdir(parents=True, exist_ok=False)

    figures = {
        "figure_baseline_success_transition.json": (
            _baseline_transition_figure(
                sources["pds4b_transition"],
                context,
                manifest_audits,
            )
        ),
        "figure_action_family_phase.json": _action_phase_figure(
            sources["pds5_frontier"],
            sources["pds5_source"],
            normalized,
            context,
            manifest_audits,
        ),
        "figure_cost_success_pareto.json": _pareto_figure(
            sources["pds4_pareto"],
            sources["pds5_frontier"],
            normalized,
            context,
            manifest_audits,
        ),
        "figure_sensitivity_tornado.json": _tornado_figure(
            sources["pds4b_tornado"],
            context,
            manifest_audits,
        ),
        "figure_benefit_cost_no_action_boundary.json": (
            _benefit_cost_boundary_figure(
                sources["pds5_frontier"],
                normalized,
                context,
                manifest_audits,
            )
        ),
        "figure_bad_result_root_cause.json": (
            _negative_closure_figure(
                sources["pds6_ledger"],
                context,
                manifest_audits,
            )
        ),
    }
    for filename, payload in figures.items():
        _write_json(stage_dir / filename, payload)

    claim_ledger = _claim_ledger(
        contract=normalized,
        contract_sha256=contract_sha256,
        sources=sources,
        manifests=manifest_audits,
        stop_decision_commit=stop_decision_commit,
    )
    law_ledger = _design_law_ledger(sources=sources)
    artifact_map = _artifact_map(manifest_audits)
    _write_json(stage_dir / "claim_ledger.json", claim_ledger)
    _write_json(stage_dir / "design_law_ledger.json", law_ledger)
    _write_json(stage_dir / "artifact_to_figure_map.json", artifact_map)

    sources_after = _source_tree_hashes(evidence_root)
    mutation_count = sum(
        sources_before.get(key) != sources_after.get(key)
        for key in set(sources_before) | set(sources_after)
    )
    if mutation_count:
        raise RuntimeError("PDS7 mutated a frozen source artifact")

    gate_result = {
        "schema_version": "v15-production-design-pds7-gate-v1",
        "stage": PDS7_STAGE,
        "status": "passed",
        "contract_sha256": contract_sha256,
        "source_commit": source_commit,
        "stop_decision_commit": stop_decision_commit,
        "source_manifests_verified": True,
        "source_manifest_audits": manifest_audits,
        "e1_stop_bound": True,
        "pds5_full_decisions_only": True,
        "legacy_pds4_phase_labels_consumed": False,
        "unresolved_regret_preserved": True,
        "paper_main_family": "terminal_machine",
        "boundary_families": ["transport_agv", "buffer_spillback"],
        "development_scouting_main_figure_use_count": 0,
        "new_simulation_count": 0,
        "new_seed_count": 0,
        "new_training_fit_count": 0,
        "source_artifact_mutation_count": mutation_count,
    }
    stage_result = {
        "schema_version": "v15-production-design-pds7-result-v1",
        "stage": PDS7_STAGE,
        "status": "claim_synthesis_frozen",
        "contract_sha256": contract_sha256,
        "source_commit": source_commit,
        "stop_decision_commit": stop_decision_commit,
        "figure_dataset_count": len(FIGURE_FILENAMES),
        "claim_count": claim_ledger["claim_count"],
        "design_law_count": law_ledger["law_count"],
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "source_artifact_mutation_count": mutation_count,
        "paper_main_family": "terminal_machine",
        "retained_boundary_families": [
            "transport_agv",
            "buffer_spillback",
        ],
        "next_stage": "Task9_manuscript_and_document_alignment",
    }
    summary = "\n".join(
        [
            "# PDS7 Claim Synthesis",
            "",
            "- Status: `claim_synthesis_frozen`",
            f"- Source commit: `{source_commit}`",
            f"- E1-stop commit: `{stop_decision_commit}`",
            f"- Contract SHA-256: `{contract_sha256}`",
            f"- Figure datasets: `{len(FIGURE_FILENAMES)}`",
            f"- Claims: `{claim_ledger['claim_count']}`",
            f"- Design laws: `{law_ledger['law_count']}`",
            "- Paper-main family: `terminal_machine`",
            "- Retained boundaries: `transport_agv`, `buffer_spillback`",
            "- New simulations: `0`",
            "- New seeds: `0`",
            "- New fits: `0`",
            "- Source mutations: `0`",
            "",
            (
                "PDS7 packages frozen evidence only. Proposal scores remain "
                "screening diagnostics; paired CRN and the full economic "
                "certificate remain the sole final-decision basis."
            ),
        ]
    )
    _write_json(stage_dir / "gate_result.json", gate_result)
    _write_json(stage_dir / "stage_result.json", stage_result)
    (stage_dir / "stage_summary.md").write_text(
        summary + "\n", encoding="utf-8"
    )
    _write_manifest(stage_dir)
    return stage_result


__all__ = [
    "CLAIM_REQUIRED_FIELDS",
    "FIGURE_FILENAMES",
    "PDS7_STAGE",
    "run_pds7_claim_synthesis",
]
