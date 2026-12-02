"""Stage runner for V15 production-design law mapping."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any

for _native_thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_native_thread_variable] = "1"

import numpy as np  # noqa: E402

from configs.case_4stage_doob_h_showcase import (  # noqa: E402
    get_config as get_base_config,
)

from .experiment_protocol import ACTIONS  # noqa: E402
from .production_design_cases import (  # noqa: E402
    audit_pathwise_intuition,
    build_anchor_regimes,
    build_coupled_monotonicity_pairs,
)
from .production_design_contract import (  # noqa: E402
    RUNTIME_ROOT,
    TRACKED_ROOT,
    canonical_contract_sha256,
    validate_production_design_contract,
)
from .production_design_paper import (  # noqa: E402
    PDS7_STAGE,
    run_pds7_claim_synthesis,
)

PDS2_STAGE = "PDS2_exact_small_system"
_ACCEPTED_PDS2_STATUSES = {
    "passed_intuition_contract",
    "scoped_counterexample_recorded",
}
PDS3_STAGE = "PDS3_risk_action_bridge"
PDS3B_STAGE = "PDS3B_scoped_applicability_verification"
PDS4_STAGE = "PDS4_sensitivity_boundary_map"
PDS4B_STAGE = "PDS4B_operating_sensitivity_boundary_map"
PDS5_STAGE = "PDS5_economic_frontier"
PDS6_STAGE = "PDS6_root_cause_iteration"
_PDS3_STATUSES = {
    "bridge_increment_supported",
    "proposal_useful_no_increment",
    "bridge_failed",
}


def scout_seed(cell_index: int, pair_index: int) -> int:
    """Return the frozen development-scouting paired seed."""

    cell = int(cell_index)
    pair = int(pair_index)
    if cell < 0 or pair < 1:
        raise ValueError("scout seed indices must be nonnegative/one-based")
    return 202_612_000_000 + 1_000 * cell + pair


def verification_seed(scoped_index: int, pair_index: int) -> int:
    """Return the disjoint frozen scoped-verification paired seed."""

    scoped = int(scoped_index)
    pair = int(pair_index)
    if scoped < 0 or pair < 1:
        raise ValueError(
            "verification seed indices must be nonnegative/one-based"
        )
    return 202_613_000_000 + 1_000 * scoped + pair


def build_pds3b_candidate_pool() -> list[dict[str, Any]]:
    """Return the outcome-free, lexicographically indexed 12-cell pool."""

    mix = {
        "A": 0.75,
        "B": 1.25,
        "C": 0.75,
        "D": 1.25,
        "E": 0.75,
    }
    specs = {
        "terminal_machine": (
            "mini_terminal_g",
            {
                "base": {},
                "demand_110": {"demand_multiplier": 1.10},
                "due_m8": {"due_shift_min": -8.0},
                "demand_110_due_m8": {
                    "demand_multiplier": 1.10,
                    "due_shift_min": -8.0,
                },
            },
        ),
        "transport_agv": (
            "mini_transport_agv",
            {
                "base": {},
                "transport_115": {
                    "transport_time_multiplier": 1.15,
                },
                "full_route_heavy_mix": {
                    "demand_mix_weights": mix,
                },
                "transport_115_demand_110": {
                    "transport_time_multiplier": 1.15,
                    "demand_multiplier": 1.10,
                },
            },
        ),
        "buffer_spillback": (
            "mini_buffer_propagation",
            {
                "base": {},
                "demand_110": {"demand_multiplier": 1.10},
                "due_m8": {"due_shift_min": -8.0},
                "demand_110_due_m8": {
                    "demand_multiplier": 1.10,
                    "due_shift_min": -8.0,
                },
            },
        ),
    }
    rows = [
        {
            "cell_id": f"{family}__{transform_id}",
            "family": family,
            "base_case_id": case_id,
            "transform_id": transform_id,
            "transform": deepcopy(transform),
            "candidate_pool_preregistered": True,
        }
        for family, (case_id, transforms) in specs.items()
        for transform_id, transform in transforms.items()
    ]
    rows.sort(key=lambda row: row["cell_id"])
    for index, row in enumerate(rows):
        row["cell_index"] = index
    if len(rows) != 12:
        raise RuntimeError("PDS3B candidate pool must contain exactly 12 cells")
    return rows


def _scale_pds3b_counts(
    counts: Mapping[str, Any],
    multiplier: float,
) -> dict[str, int]:
    return {
        str(key): max(1, int(round(float(value) * float(multiplier))))
        for key, value in counts.items()
    }


def _mix_pds3b_counts(
    counts: Mapping[str, Any],
    weights: Mapping[str, Any],
) -> dict[str, int]:
    base = {str(key): max(1, int(value)) for key, value in counts.items()}
    total = sum(base.values())
    weighted = {
        key: float(base[key]) * float(weights.get(key, 1.0))
        for key in base
    }
    raw = {
        key: total * value / sum(weighted.values())
        for key, value in weighted.items()
    }
    output = {
        key: max(1, int(math.floor(value))) for key, value in raw.items()
    }
    remainder = total - sum(output.values())
    order = sorted(
        raw,
        key=lambda key: (
            raw[key] - math.floor(raw[key]),
            raw[key],
            key,
        ),
        reverse=True,
    )
    for index in range(max(0, remainder)):
        output[order[index % len(order)]] += 1
    while sum(output.values()) > total:
        changed = False
        for key in reversed(order):
            if output[key] > 1:
                output[key] -= 1
                changed = True
                if sum(output.values()) == total:
                    break
        if not changed:
            raise RuntimeError("PDS3B demand-mix rounding cannot preserve total")
    return output


def build_pds3b_cell_config(
    candidate_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one exact preregistered mini-cell configuration."""

    from configs.small_case_common import build_small_case

    from .full_state_graph_contract import canonical_sha256

    row = deepcopy(dict(candidate_row))
    cell_id = str(row.get("cell_id", "")).strip()
    case_id = str(row.get("base_case_id", "")).strip()
    transform = deepcopy(dict(row.get("transform", {})))
    if not cell_id or not case_id:
        raise ValueError("PDS3B candidate row is incomplete")
    config = build_small_case(
        case_id,
        profile="validation",
        replicate=-1,
    )
    if "demand_multiplier" in transform:
        config["demand"]["counts"] = _scale_pds3b_counts(
            config["demand"]["counts"],
            float(transform["demand_multiplier"]),
        )
    if "due_shift_min" in transform:
        shift = float(transform["due_shift_min"])
        config["demand"]["due_base_min"] = {
            str(key): float(value) + shift
            for key, value in config["demand"]["due_base_min"].items()
        }
    if "demand_mix_weights" in transform:
        config["demand"]["counts"] = _mix_pds3b_counts(
            config["demand"]["counts"],
            dict(transform["demand_mix_weights"]),
        )
    if "transport_time_multiplier" in transform:
        multiplier = float(transform["transport_time_multiplier"])
        if not math.isfinite(multiplier) or multiplier <= 0.0:
            raise ValueError("transport multiplier must be finite and positive")
        layout = config["layout"]
        layout["speed_m_per_min"] = (
            float(layout["speed_m_per_min"]) / multiplier
        )
        layout["load_min"] = float(layout["load_min"]) * multiplier
        layout["unload_min"] = float(layout["unload_min"]) * multiplier
    config["case_id"] = cell_id
    config.setdefault("runtime_report", {})["pds3b_scoped_applicability"] = {
        "family": str(row["family"]),
        "transform_id": str(row["transform_id"]),
        "transform": transform,
        "development_replicate": -1,
    }
    return {
        "cell_id": cell_id,
        "family": str(row["family"]),
        "config": config,
        "config_sha256": canonical_sha256(config),
    }


def _json_bytes(value: Mapping[str, Any]) -> bytes:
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


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_bytes(_json_bytes(value))


def _write_manifest(
    stage_dir: Path,
    filenames: Sequence[str],
    *,
    schema_version: str = "v15-production-design-pds2-manifest-v1",
) -> dict[str, Any]:
    rows = []
    for filename in sorted(str(value) for value in filenames):
        data = (stage_dir / filename).read_bytes()
        rows.append(
            {
                "path": filename,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest = {
        "schema_version": str(schema_version),
        "verified": True,
        "files": rows,
    }
    _write_json(stage_dir / "sha256_manifest.json", manifest)
    return manifest


def _verify_manifest_files(
    stage_dir: Path,
    *,
    required_paths: Sequence[str] | None = None,
) -> dict[str, Any]:
    manifest_path = stage_dir / "sha256_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("verified") is not True:
        raise ValueError("source SHA-256 manifest is not verified")
    rows = [dict(row) for row in manifest.get("files", ())]
    if not rows:
        raise ValueError("source SHA-256 manifest contains no files")
    required = (
        None
        if required_paths is None
        else {str(PurePosixPath(value)) for value in required_paths}
    )
    if required is not None and not required:
        raise ValueError("source SHA-256 manifest verification scope is empty")
    observed = []
    for row in rows:
        relative = PurePosixPath(str(row.get("path", "")))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
        ):
            raise ValueError("source SHA-256 manifest path is unsafe")
        if required is not None and str(relative) not in required:
            continue
        path = stage_dir.joinpath(*relative.parts)
        data = path.read_bytes()
        if (
            len(data) != int(row.get("bytes", -1))
            or hashlib.sha256(data).hexdigest()
            != str(row.get("sha256", ""))
        ):
            raise ValueError("source SHA-256 manifest file differs")
        observed.append(str(relative))
    if required is not None and set(observed) != required:
        raise ValueError("source SHA-256 manifest required file is absent")
    return {
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "manifest_file_count": len(rows),
        "verified_file_count": len(observed),
        "verified_paths": sorted(observed),
        "verification_scope": (
            "all_manifest_files"
            if required is None
            else "required_ranking_inputs_only"
        ),
    }


def production_design_bridge_actions() -> list[dict[str, Any]]:
    """Return the closed positive-expansion support used by PDS3."""

    rows: list[dict[str, Any]] = []
    for source in ACTIONS:
        source_id = str(source["id"])
        action_id = "no_action" if source_id == "noop" else source_id
        apply = dict(source.get("apply", {}))
        increments = [
            int(amount)
            for key in (
                "machines_per_stage",
                "buffer_in_capacity",
                "buffer_out_capacity",
            )
            for amount in dict(apply.get(key, {})).values()
        ]
        if "agv_count" in apply:
            increments.append(int(apply["agv_count"]))
        if action_id != "no_action" and (
            not increments or any(amount <= 0 for amount in increments)
        ):
            continue
        rows.append(
            {
                "action_id": action_id,
                "source_action_id": source_id,
                "name": str(source.get("name", action_id)),
                "cost": float(source["cost"]),
                "apply": apply,
            }
        )
    expected = [
        "no_action",
        "g_machine_plus_1",
        "agv_plus_1",
        "g_input_buffer_plus_4",
        "d_output_buffer_plus_2",
        "g_machine_plus_1_and_agv_plus_1",
        "g_machine_plus_1_and_g_input_buffer_plus_2",
    ]
    if [row["action_id"] for row in rows] != expected:
        raise RuntimeError("PDS3 positive finite-action support changed")
    return rows


def load_phase2_paired_crn_rows(
    report_path: str | Path,
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Load realized uplift from the frozen paired-CRN report only."""

    path = Path(report_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rounds = list(payload.get("rounds", ()))
    if not rounds:
        raise ValueError("paired CRN report has no completed round")
    rows = list(rounds[-1].get("paired_crn_evaluations", ()))
    by_action = {
        str(row.get("action_id", "")): dict(row)
        for row in rows
        if isinstance(row, Mapping)
    }
    normalized: list[dict[str, Any]] = []
    seed_hashes: set[str] = set()
    pair_counts: set[int] = set()
    for action in actions:
        action_id = str(action["action_id"])
        source_id = str(action.get("source_action_id", action_id))
        if source_id not in by_action:
            raise ValueError(
                f"paired CRN report is missing action {source_id!r}"
            )
        source = by_action[source_id]
        delta = float(source.get("delta_p_hat", math.nan))
        n_pairs = int(source.get("n_pairs", 0))
        seed_hash = str(source.get("seed_vector_hash", "")).strip()
        if (
            not math.isfinite(delta)
            or n_pairs <= 0
            or not seed_hash
        ):
            raise ValueError("paired CRN truth row is invalid")
        pair_counts.add(n_pairs)
        seed_hashes.add(seed_hash)
        normalized.append(
            {
                "action_id": action_id,
                "cost": float(action["cost"]),
                "delta_p_hat": delta,
                "n_pairs": n_pairs,
                "uplift_source": "paired_crn",
                "seed_vector_hash": seed_hash,
            }
        )
    if len(pair_counts) != 1 or len(seed_hashes) != 1:
        raise ValueError("paired CRN action rows do not share one seed vector")
    pair_count = next(iter(pair_counts))
    declared_budget = int(rounds[-1].get("budget", pair_count))
    if declared_budget != pair_count:
        raise ValueError("paired CRN round budget differs from pair count")
    return {
        "schema_version": "v15-production-design-paired-truth-v1",
        "uplift_source": "paired_crn_only",
        "source_path": str(path),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_pairs": pair_count,
        "seed_vector_hash": next(iter(seed_hashes)),
        "paired_rows": normalized,
    }


def resolve_pds3_small_wave_runtime(
    *,
    logical_cpu_count: int,
    outer_units: int,
    inner_workers_per_unit: int,
    native_threads: int,
) -> dict[str, Any]:
    """Validate the bounded within-wave CPU execution contract."""

    logical = int(logical_cpu_count)
    outer = int(outer_units)
    inner = int(inner_workers_per_unit)
    native = int(native_threads)
    available = logical - 4
    allowed_inner = min(16, available // max(outer, 1))
    passed = bool(
        logical == 56
        and 1 <= outer <= 3
        and 1 <= inner <= allowed_inner
        and native == 1
        and outer * inner <= available
    )
    if not passed:
        raise ValueError("PDS3 small-wave runtime violates the frozen CPU contract")
    return {
        "logical_cpu_count": logical,
        "minimum_reserved_logical_cpus": 4,
        "outer_units": outer,
        "inner_workers_per_unit": inner,
        "native_threads_per_worker": native,
        "total_worker_slots": outer * inner,
        "reserved_logical_cpus": logical - outer * inner,
        "parallel_scope": "same_preregistered_small_wave_only",
        "adaptive_waves_sequential": True,
        "contract_passed": True,
    }


def classify_pds3_small_wave(
    cell_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate immutable cell classifications and gate the anchor wave."""

    rows = list(cell_results)
    if not rows:
        raise ValueError("PDS3 small wave requires at least one cell")
    observed: list[str] = []
    failed_cells: list[str] = []
    for row in rows:
        cell_id = str(row.get("cell_id", "")).strip()
        comparison = row.get("comparison")
        status = (
            str(comparison.get("status", ""))
            if isinstance(comparison, Mapping)
            else ""
        )
        if not cell_id or status not in _PDS3_STATUSES:
            raise ValueError("PDS3 small-wave cell result is invalid")
        if status == "bridge_failed" or row.get(
            "exact_successor_gate_passed"
        ) is not True:
            failed_cells.append(cell_id)
        observed.append(status)
    if failed_cells:
        status = "bridge_failed"
    elif "bridge_increment_supported" in observed:
        status = "bridge_increment_supported"
    else:
        status = "proposal_useful_no_increment"
    failed = status == "bridge_failed"
    return {
        "schema_version": "v15-production-design-pds3-small-wave-gate-v1",
        "status": status,
        "cell_count": len(rows),
        "cell_statuses": observed,
        "failed_cell_ids": failed_cells,
        "anchor_wave_authorized": not failed,
        "negative_result_closure_required": failed,
        "next_stage": (
            "PDS6_root_cause_iteration"
            if failed
            else "PDS3_anchor_no_fit_bridge"
        ),
    }


def _load_graph_bank_path_tapes(bank_dir: Path) -> dict[str, Any]:
    manifest = json.loads(
        (bank_dir / "raw_path_tape_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    shards = []
    for raw in manifest.get("shards", ()):
        row = dict(raw)
        relative = PurePosixPath(str(row["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("raw path-tape shard escapes its bank")
        row["path"] = str(bank_dir / Path(*relative.parts))
        shards.append(row)
    path_count = int(manifest.get("n_paths", 0))
    if path_count <= 0 or not shards:
        raise ValueError("raw path-tape manifest is incomplete")
    return {
        "storage": "npz_shards",
        "shards": shards,
        "n_paths": path_count,
    }


def _build_params_for_graph_bank(
    *,
    case_id: str,
    replicate: int,
    source_commit: str,
) -> Any:
    from configs.small_case_common import build_small_case

    from .case_3x4_delta5 import build_case_from_config
    from .full_state_graph_contract import canonical_sha256

    config = build_small_case(
        str(case_id),
        profile="validation",
        replicate=int(replicate),
    )
    config_sha256 = canonical_sha256(config)
    params = build_case_from_config(config)
    params.execution["source_config_sha256"] = config_sha256
    params.execution["source_commit"] = str(source_commit)
    return params


def _build_params_from_frozen_config(
    config: Mapping[str, Any],
    *,
    source_commit: str,
) -> Any:
    from .case_3x4_delta5 import build_case_from_config
    from .full_state_graph_contract import canonical_sha256

    normalized = deepcopy(dict(config))
    config_sha256 = canonical_sha256(normalized)
    params = build_case_from_config(normalized)
    params.execution["source_config_sha256"] = config_sha256
    params.execution["source_commit"] = str(source_commit)
    return params


def _load_pds3_frozen_predictors(
    *,
    development_model_dir: Path,
    graph_protocol_path: Path,
    device: str,
) -> tuple[Any, dict[str, Any]]:
    from .graph_kbe_successor_runner import (
        load_frozen_projected_graph_ridge,
        load_verified_graph_ensemble,
        preflight_graph_kbe_development_model,
    )
    from .production_design_bridge import (
        build_frozen_predictor_bundle,
    )

    graph_protocol = json.loads(
        graph_protocol_path.read_text(encoding="utf-8")
    )
    preflight = preflight_graph_kbe_development_model(
        development_model_dir,
        validation_freeze=graph_protocol["validation_freeze"],
    )
    manifest = dict(preflight["manifest"])
    provenance = dict(manifest["training_data_provenance"])
    graph_models = load_verified_graph_ensemble(
        development_model_dir / "selected_ensemble",
        manifest["selected_ensemble_files"],
        device=str(device),
        expected_training_data_provenance=provenance,
    )
    projected_ridge = load_frozen_projected_graph_ridge(
        development_model_dir,
        manifest=manifest,
    )
    projected_name = str(manifest["projected_ridge_file"])
    identities = {
        "projected_ridge": (
            f"{projected_name}:"
            f"{dict(manifest['files'])[projected_name]}"
        ),
        "G2_KBE_1": (
            "selected_ensemble:"
            f"{dict(manifest['selected_ensemble_files'])['ensemble_manifest.json']}"
        ),
    }
    bundle = build_frozen_predictor_bundle(
        projected_ridge=projected_ridge,
        graph_models=graph_models,
        identities=identities,
        device=str(device),
        graph_batch_size=128,
        graph_weight=0.25,
        ood_max_abs_z_threshold=6.0,
    )
    audit = {
        **{
            key: value
            for key, value in preflight.items()
            if key != "manifest"
        },
        "development_model_dir": str(development_model_dir),
        "selected_candidate": str(
            dict(manifest["selection"])["selected_candidate"]
        ),
        "predictor_identities": identities,
        "fit_reexecution_count": 0,
        "validation_outcomes_parsed": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
    return bundle, audit


def run_pds3b_baseline_risk_audit(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    pds3_dir: str | Path,
    development_model_dir: str | Path,
    graph_protocol_path: str | Path,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Recompute absolute baseline risk on the immutable PDS3 3x2 bank."""

    from .full_state_graph_bank_runner import (
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_bridge import (
        build_baseline_graph_state_bank,
        score_baseline_risk_quality,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    predictors, model_audit = _load_pds3_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=Path(graph_protocol_path),
        device=str(device),
    )
    bank_root = Path(pds3_dir) / "state_banks"
    cell_rows: list[dict[str, Any]] = []
    for bank_dir in sorted(bank_root.iterdir()):
        if not bank_dir.is_dir():
            continue
        verification = verify_graph_kbe_bank_artifacts(bank_dir)
        try:
            state_bank = build_baseline_graph_state_bank(
                _load_graph_bank_path_tapes(bank_dir),
                max_paths=16,
                max_states_per_path=12,
            )
            risk = score_baseline_risk_quality(state_bank, predictors)
        except (KeyError, FileNotFoundError, ValueError) as error:
            risk = {
                "schema_version": (
                    "v15-production-design-baseline-risk-audit-v1"
                ),
                "status": (
                    "baseline_risk_quality_not_identified_from_current_artifact"
                ),
                "reason": f"{type(error).__name__}: {error}",
                "statistical_unit": "whole_path",
            }
        cell_rows.append(
            {
                "cell_id": bank_dir.name,
                "bank_manifest_sha256": verification["manifest_sha256"],
                "bank_source_commit": json.loads(
                    (bank_dir / "run_metadata.json").read_text(
                        encoding="utf-8"
                    )
                )["source_commit"],
                "risk_quality": risk,
            }
        )
    if len(cell_rows) != 6:
        raise ValueError("PDS3B audit requires the immutable 3x2 state bank")
    identified = all(
        row["risk_quality"]["status"]
        == "baseline_risk_quality_identified"
        for row in cell_rows
    )
    result = {
        "schema_version": "v15-production-design-pds3b-baseline-audit-v1",
        "stage": PDS3B_STAGE,
        "mode": "audit-baseline-risk",
        "status": (
            "baseline_risk_quality_identified"
            if identified
            else "baseline_risk_quality_not_identified_from_current_artifact"
        ),
        "contract_sha256": canonical_contract_sha256(validated),
        "source_identity": identity,
        "historical_bank_count": len(cell_rows),
        "statistical_unit": "whole_path",
        "cells": cell_rows,
        "model_preflight": model_audit,
        "fit_reexecution_count": 0,
        "action_outcomes_read": False,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
    stage_dir = Path(output_root) / PDS3B_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    _write_json(stage_dir / "baseline_risk_audit.json", result)
    return result


def _seed_values_from_manifest(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = [int(value) for value in payload.get("seed_values", ())]
    if not values:
        base = int(payload.get("base_seed", 0))
        count = int(payload.get("n_rep", 0))
        if base > 0 and count > 0:
            values = list(range(base, base + count))
    if not values:
        raise ValueError(f"seed manifest has no vector: {path}")
    return values


def _historical_pds3b_seed_sources(
    *,
    pds3_dir: Path,
    phase2_dir: Path,
    g5_seed_manifest_path: Path,
) -> dict[str, list[int]]:
    sources: dict[str, list[int]] = {
        "historical_PDS3": [],
        "historical_phase02": [],
        "historical_G5_metadata_only": [],
    }
    for path in sorted((pds3_dir / "state_banks").glob("*/seed_manifest.json")):
        sources["historical_PDS3"].extend(
            _seed_values_from_manifest(path)
        )
    for config_path in sorted(
        phase2_dir.glob("raw/*/seed_*/paired_crn_resolved_config.json")
    ):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        optimization = dict(config.get("optimization", {}))
        seed = int(optimization.get("seed", 0))
        report_path = config_path.with_name("paired_crn_1000.json")
        if not report_path.is_file():
            raise FileNotFoundError(report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        budget = max(int(value) for value in report.get("budgets", ()))
        if seed <= 0 or budget <= 0:
            raise ValueError("phase02 seed metadata is incomplete")
        sources["historical_phase02"].extend(
            range(seed, seed + budget)
        )
    sources["historical_G5_metadata_only"].extend(
        _seed_values_from_manifest(g5_seed_manifest_path)
    )
    return {
        key: sorted(set(values))
        for key, values in sources.items()
    }


def _build_scoped_runtime_contract(
    *,
    scout_seeds: Sequence[int],
    verification_seeds: Sequence[int],
) -> dict[str, Any]:
    return {
        "schema_version": "v15-production-design-scoped-applicability-v1",
        "evidence_scope": "E0_E1_only",
        "primary_proposal": "G2_KBE_1",
        "proposal_comparators": [
            "projected_ridge",
            "bottleneck_heuristic",
            "no_action",
        ],
        "proposal_ablations": {
            "RA_G2_025": {
                "graph_weight": 0.25,
                "retune_allowed": False,
            }
        },
        "primary_endpoint": "all_jobs_complete_by_due",
        "primary_estimand": "paired_crn_delta_p",
        "scout_paths_per_action": 128,
        "verification_paths_per_action": 512,
        "maximum_candidate_cells": 12,
        "maximum_scoped_cells": 4,
        "maximum_cells_per_family": 2,
        "minimum_verified_cells_same_family": 2,
        "regret_tolerance": 0.03,
        "family_alpha": 0.05,
        "planned_non_no_action_count": 6,
        "simultaneous_action_family_fixed_before_outcomes": True,
        "regret_units": "absolute_success_probability_equivalent",
        "regret_region_rule": (
            "exists_preregistered_region_with_positive_utility_lcb_"
            "and_regret_ucb_le_0.03"
        ),
        "joint_confidence_claim": (
            "two_marginal_95_percent_families_joint_coverage_"
            "lower_bound_0.90"
        ),
        "selected_config_embedded_in_committed_freeze": True,
        "verification_seed_hash_required": True,
        "scout_seed_namespace": {
            "formula": "202612000000 + 1000*cell_index + pair_index",
            "pair_index_origin": 1,
            "seeds": [int(value) for value in scout_seeds],
        },
        "verification_seed_namespace": {
            "formula": "202613000000 + 1000*scoped_index + pair_index",
            "pair_index_origin": 1,
            "seeds": [int(value) for value in verification_seeds],
        },
        "failure_budget": {
            "maximum_discriminating_tests_per_family": 1,
            "maximum_development_repairs_per_family": 1,
            "seed_expansion_rescue_allowed": False,
            "ra_weight_retune_allowed": False,
            "cell_replacement_after_freeze_allowed": False,
        },
        "runtime": {
            "logical_cpu_count": 56,
            "logical_cpu_reserve": 4,
            "maximum_outer_units": 3,
            "native_threads": 1,
            "adaptive_waves_sequential": True,
        },
    }


def prepare_pds3b_candidate_lock(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    plan_path: str | Path,
    pds0_dir: str | Path,
    pds3_dir: str | Path,
    phase2_dir: str | Path,
    g5_seed_manifest_path: str | Path,
) -> dict[str, Any]:
    """Freeze the outcome-free 12-cell pool and both seed namespaces."""

    from .full_state_graph_bank_runner import resolve_git_identity
    from .production_design_sensitivity import (
        audit_seed_collisions,
        validate_scoped_applicability_contract,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    stage_dir = Path(output_root) / PDS3B_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    pool = build_pds3b_candidate_pool()
    config_dir = stage_dir / "candidate_configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    locked_rows: list[dict[str, Any]] = []
    for row in pool:
        built = build_pds3b_cell_config(row)
        relative = (
            PurePosixPath("candidate_configs")
            / f"{built['cell_id']}.json"
        )
        _write_json(
            stage_dir / Path(*relative.parts),
            built["config"],
        )
        locked_rows.append(
            {
                **deepcopy(row),
                "config_sha256": built["config_sha256"],
                "config_path": relative.as_posix(),
            }
        )
    scout_seeds = [
        scout_seed(int(row["cell_index"]), pair_index)
        for row in locked_rows
        for pair_index in range(1, 129)
    ]
    verification_seeds = [
        verification_seed(scoped_index, pair_index)
        for scoped_index in range(4)
        for pair_index in range(1, 513)
    ]
    scoped_contract = validate_scoped_applicability_contract(
        _build_scoped_runtime_contract(
            scout_seeds=scout_seeds,
            verification_seeds=verification_seeds,
        )
    )
    history = _historical_pds3b_seed_sources(
        pds3_dir=Path(pds3_dir),
        phase2_dir=Path(phase2_dir),
        g5_seed_manifest_path=Path(g5_seed_manifest_path),
    )
    collision_audit = audit_seed_collisions(
        scout_seeds=scout_seeds,
        verification_seeds=verification_seeds,
        historical_seed_sources=history,
    )
    plan = Path(plan_path)
    pds0 = Path(pds0_dir)
    if not plan.is_file() or not pds0.is_dir():
        raise FileNotFoundError("PDS3B plan or immutable PDS0 lock is absent")
    pds0_files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(pds0.iterdir())
        if path.is_file()
    }
    if not pds0_files:
        raise ValueError("immutable PDS0 lock has no tracked files")
    actions = production_design_bridge_actions()
    lock = {
        "schema_version": "v15-production-design-pds3b-plan-lock-v1",
        "status": "candidate_pool_and_seed_namespaces_frozen",
        "source_identity": identity,
        "production_contract_sha256": canonical_contract_sha256(validated),
        "plan_path": str(plan),
        "plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "pds0_immutable": {
            "path": str(pds0),
            "status": "immutable",
            "files": pds0_files,
        },
        "candidate_pool": locked_rows,
        "candidate_cell_count": len(locked_rows),
        "candidate_pool_sha256": hashlib.sha256(
            _json_bytes({"rows": locked_rows})
        ).hexdigest(),
        "baseline_only_mechanism_eligibility_rule": {
            "statistical_unit": "whole_path",
            "requires_binary_failure_variation": True,
            "leading_pressure_margin": 0.02,
            "action_outcomes_used": False,
        },
        "actions": actions,
        "primary_endpoint": "all_jobs_complete_by_due",
        "primary_estimand": "paired_crn_delta_p",
        "primary_proposal": "G2_KBE_1",
        "proposal_comparators": [
            "projected_ridge",
            "bottleneck_heuristic",
            "no_action",
        ],
        "proposal_ablation": {
            "id": "RA_G2_025",
            "graph_weight": 0.25,
            "retune_allowed": False,
        },
        "regret_tolerance": 0.03,
        "scoped_runtime_contract": scoped_contract,
        "seed_collision_audit": collision_audit,
        "candidate_outcomes_read": False,
        "g5_metadata_only": True,
        "g5_outcomes_read": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
    _write_json(stage_dir / "candidate_pool.json", {"rows": locked_rows})
    _write_json(stage_dir / "scoped_runtime_contract.json", scoped_contract)
    _write_json(stage_dir / "seed_collision_audit.json", collision_audit)
    _write_json(stage_dir / "plan_revision_lock.json", lock)
    return lock


_PDS3B_RAW_METRICS = (
    "success",
    "shortfall",
    "lateness",
    "util_stage",
    "util_agv",
    "block_sum",
    "avg_W",
    "seeds",
)


def _simulation_arrays(
    config: Mapping[str, Any],
    *,
    base_seed: int,
    n_pairs: int,
    worker_slots: int,
    section_name: str,
) -> dict[str, Any]:
    from .case_3x4_delta5 import build_case_from_config
    from .parallel_runner import run_simulation_batch

    params = build_case_from_config(deepcopy(dict(config)))
    execution = {
        **dict(params.execution),
        "n_jobs": int(worker_slots),
        "chunk_size": 8,
        "max_pending_chunks": int(worker_slots) * 2,
        "fallback_to_serial": False,
        "show_progress": True,
    }
    result = run_simulation_batch(
        params=params,
        tau_min=0.0,
        n_rep=int(n_pairs),
        base_seed=int(base_seed),
        feature_spec=None,
        execution_cfg=execution,
        section_name=str(section_name),
    )
    seeds = np.asarray(result["seeds"], dtype=np.int64)
    expected = np.arange(
        int(base_seed),
        int(base_seed) + int(n_pairs),
        dtype=np.int64,
    )
    if not np.array_equal(seeds, expected):
        raise RuntimeError("paired simulation seed vector changed")
    return {
        "success": np.asarray(result["succ"], dtype=np.uint8),
        "shortfall": np.asarray(result["shortfall"], dtype=np.int32),
        "lateness": np.asarray(result["lateness"], dtype=np.float64),
        "util_stage": np.asarray(result["util_stage"], dtype=np.float64),
        "util_agv": np.asarray(result["util_agv"], dtype=np.float64),
        "block_sum": np.asarray(result["block_sum"], dtype=np.float64),
        "avg_W": np.asarray(result["avg_W"], dtype=np.float64),
        "seeds": seeds,
        "stage_names": [str(value) for value in params.stages],
        "timing": dict(result.get("timing", {})),
    }


def _wave_npz_payload(
    by_action: Mapping[str, Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {}
    stage_names: list[str] | None = None
    for action_id, values in sorted(by_action.items()):
        observed_names = [str(value) for value in values["stage_names"]]
        if stage_names is None:
            stage_names = observed_names
        elif stage_names != observed_names:
            raise ValueError("paired action stage order changed")
        for metric in _PDS3B_RAW_METRICS:
            payload[f"{action_id}__{metric}"] = np.asarray(values[metric])
    payload["stage_names"] = np.asarray(stage_names or (), dtype=np.str_)
    return payload


def _load_wave_npz(
    path: Path,
    action_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        stage_names = [
            str(value)
            for value in np.asarray(payload["stage_names"], dtype=np.str_)
        ]
        output: dict[str, dict[str, Any]] = {}
        for action_id in action_ids:
            values = {
                metric: np.asarray(payload[f"{action_id}__{metric}"])
                for metric in _PDS3B_RAW_METRICS
            }
            values["stage_names"] = stage_names
            values["timing"] = {"resumed_from_raw_npz": True}
            output[str(action_id)] = values
    return output


def _first_divergence_summary(
    baseline: Mapping[str, Any],
    action: Mapping[str, Any],
) -> dict[str, Any]:
    changed = np.asarray(
        np.asarray(baseline["success"]) != np.asarray(action["success"]),
        dtype=bool,
    )
    for metric in (
        "shortfall",
        "lateness",
        "util_stage",
        "util_agv",
        "block_sum",
        "avg_W",
    ):
        left = np.asarray(baseline[metric])
        right = np.asarray(action[metric])
        different = (
            np.any(~np.isclose(left, right, rtol=0.0, atol=1e-12), axis=1)
            if left.ndim > 1
            else ~np.isclose(left, right, rtol=0.0, atol=1e-12)
        )
        changed |= different
    indices = np.flatnonzero(changed)
    return {
        "divergent_path_count": int(indices.size),
        "first_divergent_pair_index": (
            None if indices.size == 0 else int(indices[0]) + 1
        ),
        "first_divergent_seed": (
            None
            if indices.size == 0
            else int(np.asarray(baseline["seeds"])[indices[0]])
        ),
        "success_discordance_count": int(
            np.sum(
                np.asarray(baseline["success"])
                != np.asarray(action["success"])
            )
        ),
    }


def _run_pds3b_paired_cell(
    config: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    *,
    base_seed: int,
    n_pairs: int,
    worker_slots: int,
    raw_path: Path,
    cell_id: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    from .design_utils import apply_action

    action_ids = [str(row["action_id"]) for row in actions]
    if raw_path.is_file():
        by_action = _load_wave_npz(raw_path, action_ids)
    else:
        by_action = {}
        for action in actions:
            action_id = str(action["action_id"])
            candidate = (
                deepcopy(dict(config))
                if action_id == "no_action"
                else apply_action(
                    deepcopy(dict(config)),
                    dict(action.get("apply", {})),
                )
            )
            by_action[action_id] = _simulation_arrays(
                candidate,
                base_seed=int(base_seed),
                n_pairs=int(n_pairs),
                worker_slots=int(worker_slots),
                section_name=f"PDS3B {cell_id} {action_id}",
            )
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(raw_path, **_wave_npz_payload(by_action))
    baseline = by_action["no_action"]
    baseline_seeds = np.asarray(baseline["seeds"], dtype=np.int64)
    expected_seeds = np.arange(
        int(base_seed),
        int(base_seed) + int(n_pairs),
        dtype=np.int64,
    )
    if not np.array_equal(baseline_seeds, expected_seeds):
        raise ValueError(
            "PDS3B raw paired vector differs from the frozen seed vector"
        )
    for action_id, values in by_action.items():
        if not np.array_equal(
            np.asarray(values["seeds"], dtype=np.int64),
            baseline_seeds,
        ):
            raise ValueError("PDS3B actions do not share one CRN seed vector")
    action_rows = []
    divergences = {}
    for action in actions:
        action_id = str(action["action_id"])
        values = by_action[action_id]
        divergences[action_id] = _first_divergence_summary(
            baseline,
            values,
        )
        action_rows.append(
            {
                "action_id": action_id,
                "cost": float(action["cost"]),
                "n_pairs": int(n_pairs),
                "success_hat": float(np.mean(values["success"])),
                "delta_p_hat": float(
                    np.mean(
                        np.asarray(values["success"], dtype=float)
                        - np.asarray(baseline["success"], dtype=float)
                    )
                ),
                "mean_lateness": float(np.mean(values["lateness"])),
                "mean_shortfall": float(np.mean(values["shortfall"])),
                "mean_util_stage": np.mean(
                    values["util_stage"], axis=0
                ).tolist(),
                "mean_util_agv": float(np.mean(values["util_agv"])),
                "mean_block_sum": np.mean(
                    values["block_sum"], axis=0
                ).tolist(),
                "mean_avg_W": np.mean(
                    values["avg_W"], axis=0
                ).tolist(),
            }
        )
    summary = {
        "schema_version": "v15-production-design-pds3b-paired-cell-v1",
        "cell_id": str(cell_id),
        "n_pairs": int(n_pairs),
        "seed_range": [
            int(baseline_seeds[0]),
            int(baseline_seeds[-1]),
        ],
        "seed_vector_sha256": hashlib.sha256(
            baseline_seeds.astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "raw_npz_path": str(raw_path),
        "raw_npz_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "raw_npz_allow_pickle": False,
        "actions": action_rows,
        "first_divergence_by_action": divergences,
    }
    return by_action, summary


def _baseline_mechanism_rows(
    baseline: Mapping[str, Any],
    *,
    horizon_min: float,
) -> list[dict[str, Any]]:
    stage_names = [str(value) for value in baseline["stage_names"]]
    if "G" not in stage_names:
        raise ValueError("PDS3B mechanism audit requires terminal stage G")
    g_index = stage_names.index("G")
    success = np.asarray(baseline["success"], dtype=np.uint8)
    util_stage = np.asarray(baseline["util_stage"], dtype=float)
    util_agv = np.asarray(baseline["util_agv"], dtype=float)
    block_sum = np.asarray(baseline["block_sum"], dtype=float)
    return [
        {
            "failure": int(1 - success[index]),
            "terminal_machine_pressure": float(util_stage[index, g_index]),
            "transport_agv_pressure": float(util_agv[index]),
            "buffer_spillback_pressure": float(
                np.sum(block_sum[index]) / max(float(horizon_min), 1e-12)
            ),
        }
        for index in range(success.size)
    ]


def _mechanism_action_aligned(
    family: str,
    action: Mapping[str, Any],
) -> bool:
    apply = dict(action.get("apply", {}))
    if family == "terminal_machine":
        return int(
            dict(apply.get("machines_per_stage", {})).get("G", 0)
        ) > 0
    if family == "transport_agv":
        return int(apply.get("agv_count", 0)) > 0
    if family == "buffer_spillback":
        return bool(
            dict(apply.get("buffer_in_capacity", {}))
            or dict(apply.get("buffer_out_capacity", {}))
        )
    return False


def _bottleneck_proposal_action(
    family: str,
    actions: Sequence[Mapping[str, Any]],
) -> str:
    preferred = {
        "terminal_machine": "g_machine_plus_1",
        "transport_agv": "agv_plus_1",
        "buffer_spillback": "g_input_buffer_plus_4",
    }[str(family)]
    if preferred not in {str(row["action_id"]) for row in actions}:
        raise ValueError("bottleneck proposal action is outside frozen support")
    return preferred


def run_pds3b_development_scout(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    plan_path: str | Path,
    pds0_dir: str | Path,
    pds3_dir: str | Path,
    phase2_dir: str | Path,
    g5_seed_manifest_path: str | Path,
    development_model_dir: str | Path,
    graph_protocol_path: str | Path,
    device: str = "cuda:0",
    paired_paths: int = 128,
    worker_slots: int = 16,
) -> dict[str, Any]:
    """Run exactly one 12-cell development wave and preserve every result."""

    from .full_state_graph_bank_runner import (
        generate_graph_kbe_bank,
        inspect_formal_process_exclusivity,
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .full_state_graph_contract import canonical_sha256
    from .production_design_bridge import (
        build_exact_action_graph_state_bank,
        score_actions_with_frozen_predictors,
    )
    from .production_design_sensitivity import (
        classify_baseline_mechanism,
    )

    if int(paired_paths) != 128:
        raise ValueError("PDS3B development scouting is frozen at 128 pairs")
    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("PDS3B requires exclusive project execution")
    runtime = resolve_pds3_small_wave_runtime(
        logical_cpu_count=int(os.cpu_count() or 0),
        outer_units=1,
        inner_workers_per_unit=int(worker_slots),
        native_threads=1,
    )
    stage_dir = Path(output_root) / PDS3B_STAGE
    if not (stage_dir / "plan_revision_lock.json").is_file():
        prepare_pds3b_candidate_lock(
            validated,
            repo_root=root,
            output_root=output_root,
            plan_path=plan_path,
            pds0_dir=pds0_dir,
            pds3_dir=pds3_dir,
            phase2_dir=phase2_dir,
            g5_seed_manifest_path=g5_seed_manifest_path,
        )
    lock = json.loads(
        (stage_dir / "plan_revision_lock.json").read_text(encoding="utf-8")
    )
    if (
        str(lock["source_identity"]["source_commit"])
        != str(identity["source_commit"])
        or lock.get("candidate_outcomes_read") is not False
    ):
        raise ValueError("PDS3B plan lock source identity changed")
    predictors, model_audit = _load_pds3_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=Path(graph_protocol_path),
        device=str(device),
    )
    actions = production_design_bridge_actions()
    action_by_id = {
        str(row["action_id"]): dict(row) for row in actions
    }
    cell_results: list[dict[str, Any]] = []
    scout_cell_dir = stage_dir / "scout_cells"
    scout_cell_dir.mkdir(parents=True, exist_ok=True)
    for row in lock["candidate_pool"]:
        cell_id = str(row["cell_id"])
        config_path = stage_dir / Path(
            *PurePosixPath(str(row["config_path"])).parts
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if canonical_sha256(config) != str(row["config_sha256"]):
            raise ValueError("PDS3B candidate config differs from the plan lock")
        raw_path = stage_dir / "raw" / cell_id / "scout_paired_128.npz"
        cell_path = scout_cell_dir / f"{cell_id}.json"
        if cell_path.is_file():
            if not raw_path.is_file():
                raise FileNotFoundError(
                    "completed PDS3B scouting cell has no raw paired vector"
                )
            resumed = json.loads(cell_path.read_text(encoding="utf-8"))
            _arrays, paired = _run_pds3b_paired_cell(
                config,
                actions,
                base_seed=scout_seed(int(row["cell_index"]), 1),
                n_pairs=128,
                worker_slots=int(worker_slots),
                raw_path=raw_path,
                cell_id=cell_id,
            )
            if (
                int(resumed.get("n_pairs", 0)) != 128
                or str(resumed.get("config_sha256", ""))
                != str(row["config_sha256"])
                or str(
                    dict(resumed.get("paired_summary", {})).get(
                        "seed_vector_sha256",
                        "",
                    )
                )
                != str(paired["seed_vector_sha256"])
                or str(
                    dict(resumed.get("paired_summary", {})).get(
                        "raw_npz_sha256",
                        "",
                    )
                )
                != str(paired["raw_npz_sha256"])
            ):
                raise ValueError("completed PDS3B scouting cell identity changed")
            cell_results.append(resumed)
            continue
        params = _build_params_from_frozen_config(
            config,
            source_commit=str(identity["source_commit"]),
        )
        bank_dir = stage_dir / "proposal_state_banks" / cell_id
        if (bank_dir / "sha256_manifest.json").is_file():
            bank_verification = verify_graph_kbe_bank_artifacts(bank_dir)
            metadata = json.loads(
                (bank_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
        else:
            generated = generate_graph_kbe_bank(
                repo_root=root,
                output_dir=bank_dir,
                case_id=cell_id,
                replicate=-1,
                n_rep=16,
                base_seed=scout_seed(int(row["cell_index"]), 1),
                worker_slots=int(worker_slots),
                target_fractions=(0.2, 0.5, 0.8),
                block_length=4,
                require_clean_worktree=True,
                phase="production_design_scoped_scout_proposal",
                evidence_partition="E1_pds3b_development_scout",
                tau_min=0.0,
                doob_successor_mode="exact_event_csr",
                config_override=config,
            )
            bank_verification = dict(generated["verification"])
            metadata = dict(generated["metadata"])
        if (
            str(
                dict(metadata["workload_contract"])[
                    "source_config_sha256"
                ]
            )
            != str(row["config_sha256"])
            or int(metadata["path_count"]) != 16
        ):
            raise ValueError("PDS3B proposal bank identity changed")
        state_bank = build_exact_action_graph_state_bank(
            _load_graph_bank_path_tapes(bank_dir),
            params=params,
            actions=actions,
            max_paths=16,
            max_states_per_path=12,
        )
        proposal = score_actions_with_frozen_predictors(
            state_bank,
            actions,
            predictors,
        )
        if proposal["exact_successor_gate_passed"] is not True:
            raise RuntimeError("PDS3B exact action-state proposal gate failed")
        selected_action_id = str(
            proposal["selected_proposals"]["G2_KBE_1"]
        )
        by_action, paired = _run_pds3b_paired_cell(
            config,
            actions,
            base_seed=scout_seed(int(row["cell_index"]), 1),
            n_pairs=128,
            worker_slots=int(worker_slots),
            raw_path=raw_path,
            cell_id=cell_id,
        )
        baseline = by_action["no_action"]
        mechanism = classify_baseline_mechanism(
            _baseline_mechanism_rows(
                baseline,
                horizon_min=float(config["time"]["horizon_min"]),
            )
        )
        action_deltas = {
            str(action_row["action_id"]): float(
                action_row["delta_p_hat"]
            )
            for action_row in paired["actions"]
        }
        selected_delta = action_deltas[selected_action_id]
        best_delta = max(action_deltas.values())
        selected_success = np.asarray(
            by_action[selected_action_id]["success"], dtype=np.uint8
        )
        baseline_success = np.asarray(
            baseline["success"], dtype=np.uint8
        )
        discordance = selected_success.astype(int) - baseline_success.astype(int)
        selected_action = action_by_id[selected_action_id]
        scout_row = {
            "cell_id": cell_id,
            "family": str(row["family"]),
            "mechanism_eligible": bool(
                mechanism["mechanism_eligible"]
                and mechanism["leading_family"] == str(row["family"])
            ),
            "endpoint_identified": bool(np.any(discordance != 0)),
            "primary_proposal": "G2_KBE_1",
            "selected_action_id": selected_action_id,
            "selected_delta_p_hat": selected_delta,
            "selected_regret_hat": float(best_delta - selected_delta),
            "mechanism_direction_consistent": _mechanism_action_aligned(
                str(row["family"]),
                selected_action,
            ),
            "single_seed_driven": bool(
                selected_delta > 0.0
                and int(np.sum(discordance == 1)) <= 1
            ),
            "bottleneck_heuristic_action_id": (
                _bottleneck_proposal_action(str(row["family"]), actions)
            ),
        }
        cell = {
            "schema_version": "v15-production-design-pds3b-scout-cell-v1",
            "cell_id": cell_id,
            "family": str(row["family"]),
            "cell_index": int(row["cell_index"]),
            "config_sha256": str(row["config_sha256"]),
            "n_pairs": 128,
            "proposal_path_count": 16,
            "proposal_state_bank_manifest_sha256": bank_verification[
                "manifest_sha256"
            ],
            "proposal": proposal,
            "baseline_mechanism": mechanism,
            "paired_summary": paired,
            "scouting_row": scout_row,
            "fit_reexecution_count": 0,
            "g5_reopened": False,
            "g5b_contrast_read": False,
            "oa10_opened": False,
        }
        _write_json(cell_path, cell)
        cell_results.append(cell)
    cell_results.sort(key=lambda value: value["cell_id"])
    result = {
        "schema_version": "v15-production-design-pds3b-scout-v1",
        "stage": PDS3B_STAGE,
        "mode": "scout",
        "status": "development_scouting_complete",
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "runtime": runtime,
        "process_exclusivity_audit": process_audit,
        "model_preflight": model_audit,
        "cell_count": len(cell_results),
        "cells": cell_results,
        "scouting_rows": [
            deepcopy(value["scouting_row"]) for value in cell_results
        ],
        "fit_reexecution_count": 0,
        "new_training_fit_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
    _write_json(stage_dir / "scouting_results.json", result)
    return result


def _copy_pds3b_files(
    source_dir: Path,
    target_dir: Path,
    filenames: Sequence[str],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        source = source_dir / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, target_dir / filename)


def _bind_pds3b_freeze_inputs(
    frozen: Mapping[str, Any],
    *,
    candidate_pool: Sequence[Mapping[str, Any]],
    stage_dir: Path,
) -> dict[str, Any]:
    """Embed exact selected configs so verification has no mutable input."""

    from .full_state_graph_contract import canonical_sha256

    value = deepcopy(dict(frozen))
    selected_ids = sorted(
        str(cell_id) for cell_id in value.get("selected_cell_ids", ())
    )
    selected_rows = {
        str(row.get("cell_id", "")): dict(row)
        for row in value.get("selected_cells", ())
    }
    candidates = {
        str(row.get("cell_id", "")): dict(row)
        for row in candidate_pool
    }
    if (
        set(selected_rows) != set(selected_ids)
        or not set(selected_ids).issubset(candidates)
    ):
        raise ValueError("scoped freeze selected inputs are incomplete")
    snapshots: list[dict[str, Any]] = []
    root = stage_dir.resolve()
    for cell_id in selected_ids:
        candidate = candidates[cell_id]
        relative = PurePosixPath(str(candidate.get("config_path", "")))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
        ):
            raise ValueError("candidate config path escapes the PDS3B stage")
        config_path = stage_dir / Path(*relative.parts)
        try:
            config_path.resolve().relative_to(root)
        except ValueError:
            raise ValueError("candidate config path escapes the PDS3B stage")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        observed_sha256 = canonical_sha256(config)
        expected_sha256 = str(candidate.get("config_sha256", ""))
        if observed_sha256 != expected_sha256:
            raise ValueError("candidate config hash differs before freeze")
        family = str(candidate.get("family", ""))
        if family != str(selected_rows[cell_id].get("family", "")):
            raise ValueError("selected cell family differs from candidate lock")
        snapshots.append(
            {
                "cell_id": cell_id,
                "family": family,
                "config_sha256": observed_sha256,
                "config": config,
            }
        )
    value.pop("freeze_sha256", None)
    value["selected_config_snapshots"] = snapshots
    value["freeze_sha256"] = hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return value


def freeze_pds3b_scoped_set(
    contract: Mapping[str, Any],
    *,
    output_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Freeze the development-selected set and publish a commit-ready gate."""

    from .production_design_diagnostics import (
        validate_hypothesis_ledger,
    )
    from .production_design_sensitivity import (
        freeze_scoped_case_set,
    )

    validated = validate_production_design_contract(contract)
    stage_dir = Path(output_root) / PDS3B_STAGE
    scouting = json.loads(
        (stage_dir / "scouting_results.json").read_text(encoding="utf-8")
    )
    if (
        str(scouting.get("status", ""))
        != "development_scouting_complete"
        or int(scouting.get("cell_count", 0)) != 12
    ):
        raise ValueError("PDS3B freeze requires the complete 12-cell scout")
    frozen = freeze_scoped_case_set(
        scouting["scouting_rows"],
        primary_proposal="G2_KBE_1",
        regret_tolerance=0.03,
    )
    candidate_pool = json.loads(
        (stage_dir / "candidate_pool.json").read_text(encoding="utf-8")
    )["rows"]
    frozen = _bind_pds3b_freeze_inputs(
        frozen,
        candidate_pool=candidate_pool,
        stage_dir=stage_dir,
    )
    families = sorted(
        {str(row["family"]) for row in scouting["scouting_rows"]}
    )
    selected_counts = {
        family: sum(
            str(row["family"]) == family
            for row in frozen["selected_cells"]
        )
        for family in families
    }
    ledger = validate_hypothesis_ledger(
        {
            "schema_version": "v15-production-design-family-ledger-v1",
            "families": [
                {
                    "family": family,
                    "status": (
                        "frozen_for_scoped_verification"
                        if selected_counts[family] > 0
                        else "failed"
                    ),
                    "discriminator_count": 0,
                    "development_repair_count": 0,
                    "terminal_state": (
                        "pending_scoped_verification"
                        if selected_counts[family] > 0
                        else "resolved_as_applicability_boundary"
                    ),
                    "selected_cell_count": selected_counts[family],
                    "scope_interpretation": (
                        "development-only selection; no verification "
                        "outcome has been read"
                    ),
                }
                for family in families
            ],
        }
    )
    gate = {
        "schema_version": "v15-production-design-pds3b-freeze-gate-v1",
        "stage": PDS3B_STAGE,
        "status": "scoped_set_frozen_before_verification",
        "selected_cell_ids": frozen["selected_cell_ids"],
        "selected_families": frozen["selected_families"],
        "selected_cell_count": len(frozen["selected_cell_ids"]),
        "verification_authorized": bool(frozen["selected_cell_ids"]),
        "verification_requires_committed_freeze": True,
        "cell_replacement_allowed": False,
        "seed_expansion_allowed": False,
        "ra_weight_retune_allowed": False,
        "scout_verification_pooling_allowed": False,
    }
    _write_json(stage_dir / "scoped_freeze.json", frozen)
    _write_json(stage_dir / "family_hypothesis_ledger.json", ledger)
    _write_json(stage_dir / "pre_verification_gate.json", gate)
    summary = [
        "# PDS3B Frozen Scoped Applicability Set",
        "",
        f"- Status: `{gate['status']}`",
        f"- Selected cells: `{gate['selected_cell_count']}`",
        (
            "- Selected cell IDs: `"
            + ", ".join(gate["selected_cell_ids"])
            + "`"
        ),
        "- Primary proposal: `G2_KBE_1`",
        "- RA_G2_025: `historical ablation; weight=0.25; no retune`",
        "- Scout paths enter verification: `no`",
        "- Extra/replacement cells after freeze: `forbidden`",
        "- Failed-family budget: `<=1 discriminator, <=1 repair`",
        "- Verification may start only after this freeze is committed.",
    ]
    (stage_dir / "pre_verification_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    tracked_stage = Path(tracked_root) / PDS3B_STAGE
    tracked_files = (
        "baseline_risk_audit.json",
        "plan_revision_lock.json",
        "candidate_pool.json",
        "scoped_runtime_contract.json",
        "seed_collision_audit.json",
        "scouting_results.json",
        "scoped_freeze.json",
        "family_hypothesis_ledger.json",
        "pre_verification_gate.json",
        "pre_verification_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, tracked_files)
    _write_manifest(
        tracked_stage,
        tracked_files,
        schema_version="v15-production-design-pds3b-prefreeze-manifest-v1",
    )
    return {
        "schema_version": "v15-production-design-pds3b-freeze-result-v1",
        "stage": PDS3B_STAGE,
        "status": gate["status"],
        "fit_reexecution_count": 0,
        "contract_sha256": canonical_contract_sha256(validated),
        "gate": gate,
        "freeze": frozen,
        "tracked_stage_dir": str(tracked_stage),
    }


def _verify_committed_file(
    repo_root: Path,
    tracked_path: Path,
    *,
    label: str,
) -> dict[str, Any]:
    relative = tracked_path.resolve().relative_to(
        repo_root.resolve()
    ).as_posix()
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"HEAD:{relative}"],
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise ValueError(
            f"{label} must be committed before evaluation"
        )
    current = tracked_path.read_bytes()
    if completed.stdout != current:
        raise ValueError(
            f"working-tree {label} differs from the committed file"
        )
    return {
        "tracked_path": relative,
        "committed_sha256": hashlib.sha256(completed.stdout).hexdigest(),
        "working_tree_matches_head": True,
    }


def _verify_committed_scoped_freeze(
    repo_root: Path,
    tracked_freeze_path: Path,
) -> dict[str, Any]:
    relative = tracked_freeze_path.resolve().relative_to(
        repo_root.resolve()
    ).as_posix()
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"HEAD:{relative}"],
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise ValueError(
            "scoped freeze must be committed before verification"
        )
    current = tracked_freeze_path.read_bytes()
    if completed.stdout != current:
        raise ValueError(
            "working-tree scoped freeze differs from the committed freeze"
        )
    return {
        "tracked_path": relative,
        "committed_sha256": hashlib.sha256(completed.stdout).hexdigest(),
        "working_tree_matches_head": True,
    }


def _verification_mechanism_secondary(
    family: str,
    baseline: Mapping[str, Any],
    selected: Mapping[str, Any],
) -> dict[str, Any]:
    stage_names = [str(value) for value in baseline["stage_names"]]
    g_index = stage_names.index("G")
    if family == "terminal_machine":
        baseline_values = (
            np.asarray(baseline["avg_W"], dtype=float)[:, g_index]
            + np.asarray(baseline["block_sum"], dtype=float)[:, g_index]
        )
        selected_values = (
            np.asarray(selected["avg_W"], dtype=float)[:, g_index]
            + np.asarray(selected["block_sum"], dtype=float)[:, g_index]
        )
        metric = "terminal_G_wait_plus_block"
    elif family == "transport_agv":
        baseline_values = np.asarray(baseline["util_agv"], dtype=float)
        selected_values = np.asarray(selected["util_agv"], dtype=float)
        metric = "agv_utilization_fraction"
    elif family == "buffer_spillback":
        baseline_values = np.sum(
            np.asarray(baseline["block_sum"], dtype=float), axis=1
        )
        selected_values = np.sum(
            np.asarray(selected["block_sum"], dtype=float), axis=1
        )
        metric = "total_stage_blocking_minutes"
    else:
        raise ValueError("unknown PDS3B mechanism family")
    differences = selected_values - baseline_values
    return {
        "metric": metric,
        "orientation": "lower_is_relief",
        "paired_mean_difference": float(np.mean(differences)),
        "paired_median_difference": float(np.median(differences)),
        "relief_path_fraction": float(np.mean(differences < 0.0)),
        "direction_consistent": bool(float(np.mean(differences)) <= 0.0),
    }


def _failed_verification_classification(
    cell: Mapping[str, Any],
) -> dict[str, Any]:
    decision = dict(cell["decision_certificate"])
    selected = dict(decision["selected_action"])
    interval = dict(selected["paired_interval"])
    mechanism = dict(cell["mechanism_secondary"])
    if float(interval["delta_p_hat"]) <= 0.0:
        classification = "valid_nonpositive_paired_action_effect"
        closure = "resolved_as_applicability_boundary"
    elif float(interval["delta_p_lcb"]) <= 0.0:
        classification = "paired_effect_statistically_nonidentified"
        closure = "resolved_as_nonidentifying_boundary"
    elif selected["robustly_dominated"]:
        classification = "proposal_action_robustly_dominated"
        closure = "resolved_as_applicability_boundary"
    elif float(selected["maximum_utility_lcb"]) <= 0.0:
        classification = "valid_economic_negative"
        closure = "resolved_as_valid_economic_negative"
    elif float(decision["regret_certificate"]["regret_ucb"]) > float(
        decision["regret_tolerance"]
    ):
        classification = "proposal_regret_not_certified"
        closure = "resolved_as_applicability_boundary"
    elif mechanism["direction_consistent"] is not True:
        classification = "secondary_mechanism_direction_mismatch"
        closure = "resolved_by_claim_scope_revision"
    else:
        classification = "insufficient_same_family_replication"
        closure = "resolved_by_claim_scope_revision"
    return {
        "cell_id": str(cell["cell_id"]),
        "classification": classification,
        "terminal_state": closure,
        "minimal_contradiction": {
            "selected_action_id": decision["selected_action_id"],
            "delta_p_hat": float(interval["delta_p_hat"]),
            "delta_p_lcb": float(interval["delta_p_lcb"]),
            "delta_p_ucb": float(interval["delta_p_ucb"]),
            "regret_ucb": float(
                decision["regret_certificate"]["regret_ucb"]
            ),
            "robustly_dominated": bool(selected["robustly_dominated"]),
            "maximum_utility_lcb": float(
                selected["maximum_utility_lcb"]
            ),
            "mechanism_direction_consistent": bool(
                mechanism["direction_consistent"]
            ),
        },
        "discriminating_test": (
            "same-wave paired discordance interval plus frozen secondary "
            "mechanism sign"
        ),
        "development_repair_attempted": False,
        "seed_expansion_attempted": False,
        "ra_weight_retuned": False,
        "cell_replaced": False,
    }


def _build_pds3b_scoped_gate(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the closed-scope terminal gate from immutable cell results."""

    rows = [dict(row) for row in results]
    if not rows:
        raise ValueError("PDS3B scoped gate requires verification cells")
    families = sorted({str(row.get("family", "")) for row in rows})
    if any(not family for family in families):
        raise ValueError("PDS3B scoped gate cell family is absent")
    pass_counts = {
        family: sum(
            str(row["family"]) == family
            and row.get("cell_passed") is True
            for row in rows
        )
        for family in families
    }
    supported = [
        family for family in families if pass_counts[family] >= 2
    ]
    if supported:
        status = "scoped_method_supported"
    elif any(pass_counts.values()):
        status = "insufficient_replication_for_scoped_method_claim"
    else:
        status = "resolved_as_applicability_boundary"
    return {
        "schema_version": "v15-production-design-pds3b-gate-v1",
        "stage": PDS3B_STAGE,
        "status": status,
        "supported_families": supported,
        "family_pass_counts": pass_counts,
        "task5_authorized": bool(supported),
        "failed_family_seed_expansion_allowed": False,
        "failed_family_ra_retune_allowed": False,
        "failed_family_cell_replacement_allowed": False,
        "scoped_actions_certified": {
            str(row["cell_id"]): str(row["selected_action_id"])
            for row in rows
            if row.get("cell_passed") is True
        },
        "broad_cross_topology_claim_authorized": False,
    }


def run_pds3b_scoped_verification(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    tracked_root: str | Path,
    paired_paths: int = 512,
    worker_slots: int = 16,
) -> dict[str, Any]:
    """Run one disjoint 512-pair wave on exactly the committed frozen cells."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity,
        resolve_git_identity,
    )
    from .full_state_graph_contract import canonical_sha256
    from .production_design_diagnostics import (
        validate_hypothesis_ledger,
    )
    from .production_design_sensitivity import (
        build_scoped_decision_certificate,
        verify_scoped_wave,
    )

    if int(paired_paths) != 512:
        raise ValueError("PDS3B scoped verification is frozen at 512 pairs")
    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("PDS3B requires exclusive project execution")
    runtime = resolve_pds3_small_wave_runtime(
        logical_cpu_count=int(os.cpu_count() or 0),
        outer_units=1,
        inner_workers_per_unit=int(worker_slots),
        native_threads=1,
    )
    stage_dir = Path(output_root) / PDS3B_STAGE
    tracked_stage = Path(tracked_root) / PDS3B_STAGE
    committed_freeze = _verify_committed_scoped_freeze(
        root,
        tracked_stage / "scoped_freeze.json",
    )
    frozen = json.loads(
        (stage_dir / "scoped_freeze.json").read_text(encoding="utf-8")
    )
    tracked_frozen = json.loads(
        (tracked_stage / "scoped_freeze.json").read_text(encoding="utf-8")
    )
    if frozen != tracked_frozen:
        raise ValueError("runtime and committed scoped freezes differ")
    if not frozen["selected_cell_ids"]:
        raise ValueError("no scoped cell was frozen for verification")
    by_cell = {
        str(row["cell_id"]): dict(row)
        for row in frozen.get("selected_config_snapshots", ())
    }
    if set(by_cell) != set(frozen["selected_cell_ids"]):
        raise ValueError("committed freeze selected configs are incomplete")
    selected_scout = {
        str(row["cell_id"]): dict(row)
        for row in frozen["selected_cells"]
    }
    actions = production_design_bridge_actions()
    action_ids = [str(row["action_id"]) for row in actions]
    action_costs = {
        str(row["action_id"]): float(row["cost"]) for row in actions
    }
    results: list[dict[str, Any]] = []
    verification_cell_dir = stage_dir / "verification_cells"
    verification_cell_dir.mkdir(parents=True, exist_ok=True)
    for scoped_index, cell_id in enumerate(
        sorted(frozen["selected_cell_ids"])
    ):
        candidate = by_cell[cell_id]
        config = deepcopy(dict(candidate["config"]))
        if canonical_sha256(config) != str(candidate["config_sha256"]):
            raise ValueError("committed scoped config hash differs")
        raw_path = (
            stage_dir / "raw" / cell_id / "verification_paired_512.npz"
        )
        cell_path = verification_cell_dir / f"{cell_id}.json"
        if cell_path.is_file():
            resumed = json.loads(cell_path.read_text(encoding="utf-8"))
            arrays, paired = _run_pds3b_paired_cell(
                config,
                actions,
                base_seed=verification_seed(scoped_index, 1),
                n_pairs=512,
                worker_slots=int(worker_slots),
                raw_path=raw_path,
                cell_id=cell_id,
            )
            if (
                int(resumed.get("n_pairs", 0)) != 512
                or int(resumed.get("scoped_index", -1)) != scoped_index
                or str(resumed.get("config_sha256", ""))
                != str(candidate["config_sha256"])
                or str(resumed.get("seed_vector_sha256", ""))
                != str(paired["seed_vector_sha256"])
                or str(
                    dict(resumed.get("paired_summary", {})).get(
                        "raw_npz_sha256",
                        "",
                    )
                )
                != str(paired["raw_npz_sha256"])
            ):
                raise ValueError("completed verification cell identity changed")
        else:
            arrays, paired = _run_pds3b_paired_cell(
                config,
                actions,
                base_seed=verification_seed(scoped_index, 1),
                n_pairs=512,
                worker_slots=int(worker_slots),
                raw_path=raw_path,
                cell_id=cell_id,
            )
        selected_action_id = str(
            selected_scout[cell_id]["selected_action_id"]
        )
        certificate = build_scoped_decision_certificate(
            baseline_success=np.asarray(
                arrays["no_action"]["success"], dtype=np.uint8
            ),
            action_success={
                action_id: np.asarray(
                    arrays[action_id]["success"], dtype=np.uint8
                )
                for action_id in action_ids
            },
            action_costs=action_costs,
            selected_action_id=selected_action_id,
            benefit_grid=validated["parameter_domains"][
                "benefit_per_success"
            ],
            cost_scale_grid=validated["parameter_domains"]["cost_scale"],
            family_alpha=0.05,
            simultaneous_scope_count=len(frozen["selected_cell_ids"]),
            regret_tolerance=0.03,
        )
        mechanism = _verification_mechanism_secondary(
            str(candidate["family"]),
            arrays["no_action"],
            arrays[selected_action_id],
        )
        cell_passed = bool(
            certificate["selected_action_certified"]
            and mechanism["direction_consistent"]
        )
        result = {
            "schema_version": (
                "v15-production-design-pds3b-verification-cell-v1"
            ),
            "cell_id": cell_id,
            "family": str(candidate["family"]),
            "scoped_index": scoped_index,
            "config_sha256": str(candidate["config_sha256"]),
            "n_pairs": 512,
            "scout_rows_pooled": False,
            "seed_vector_sha256": paired["seed_vector_sha256"],
            "paired_summary": paired,
            "selected_action_id": selected_action_id,
            "decision_certificate": certificate,
            "mechanism_secondary": mechanism,
            "cell_passed": cell_passed,
            "fit_reexecution_count": 0,
            "development_repair_count": 0,
            "cell_replacement_count": 0,
        }
        if not cell_passed:
            result["failure_closure"] = _failed_verification_classification(
                result
            )
        _write_json(cell_path, result)
        results.append(result)
    results.sort(key=lambda value: value["cell_id"])
    wave_check = verify_scoped_wave(
        frozen,
        {
            "schema_version": "v15-production-design-scoped-wave-v1",
            "scout_rows_pooled": False,
            "cells": [
                {
                    "cell_id": row["cell_id"],
                    "seed_vector_sha256": row["seed_vector_sha256"],
                    "n_pairs": row["n_pairs"],
                }
                for row in results
            ],
        },
    )
    gate = _build_pds3b_scoped_gate(results)
    pass_counts = dict(gate["family_pass_counts"])
    supported = list(gate["supported_families"])
    status = str(gate["status"])
    ledger_rows = []
    for family in sorted(
        {
            str(row["family"])
            for row in json.loads(
                (stage_dir / "scouting_results.json").read_text(
                    encoding="utf-8"
                )
            )["scouting_rows"]
        }
    ):
        family_results = [
            row for row in results if str(row["family"]) == family
        ]
        family_supported = pass_counts.get(family, 0) >= 2
        failure_rows = [
            deepcopy(row["failure_closure"])
            for row in family_results
            if not row["cell_passed"]
        ]
        ledger_rows.append(
            {
                "family": family,
                "status": "supported" if family_supported else "failed",
                "discriminator_count": 0 if not family_results else 1,
                "development_repair_count": 0,
                "terminal_state": (
                    "resolved_as_valid_policy_mechanism"
                    if family_supported
                    else "resolved_as_applicability_boundary"
                ),
                "verified_cell_count": len(family_results),
                "passed_cell_count": pass_counts.get(family, 0),
                "failure_cells": failure_rows,
                "stop_loss_applied": not family_supported,
            }
        )
    ledger = validate_hypothesis_ledger(
        {
            "schema_version": "v15-production-design-family-ledger-v1",
            "families": ledger_rows,
        }
    )
    stage_result = {
        "schema_version": "v15-production-design-pds3b-result-v1",
        "stage": PDS3B_STAGE,
        "mode": "verify-scoped",
        "status": status,
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "committed_freeze": committed_freeze,
        "process_exclusivity_audit": process_audit,
        "runtime": runtime,
        "wave_check": wave_check,
        "verification_cells": results,
        "family_hypothesis_ledger": ledger,
        "fit_reexecution_count": 0,
        "new_training_fit_count": 0,
        "scout_path_count_used_for_inference": 0,
        "verification_path_count_per_action": 512,
        "development_repair_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "gate": gate,
    }
    _write_json(stage_dir / "verification_results.json", {
        "cells": results,
        "wave_check": wave_check,
    })
    _write_json(stage_dir / "family_hypothesis_ledger.json", ledger)
    _write_json(stage_dir / "gate_result.json", gate)
    _write_json(stage_dir / "stage_result.json", stage_result)
    summary = [
        "# PDS3B Scoped Applicability Verification",
        "",
        f"- Status: `{status}`",
        f"- Supported families: `{', '.join(supported) or 'none'}`",
        f"- Frozen cells: `{len(results)}`",
        "- Verification pairs per action/cell: `512`",
        "- Scout paths pooled: `0`",
        "- Primary proposal: `G2_KBE_1`",
        "- Primary uplift: `paired CRN discordance CP/Bonferroni`",
        "- Decision certificate: `cost + bound + utility + Pareto + regret`",
        "- Failed-family rescue by seed/RA/cell: `forbidden`",
        "- G5/G5B/OA10 and historical qualify-d1: `closed`",
    ]
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    final_files = (
        "baseline_risk_audit.json",
        "plan_revision_lock.json",
        "candidate_pool.json",
        "scoped_runtime_contract.json",
        "seed_collision_audit.json",
        "scouting_results.json",
        "scoped_freeze.json",
        "verification_results.json",
        "family_hypothesis_ledger.json",
        "gate_result.json",
        "stage_result.json",
        "stage_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, final_files)
    _write_manifest(
        tracked_stage,
        final_files,
        schema_version="v15-production-design-pds3b-final-manifest-v1",
    )
    _write_manifest(
        stage_dir,
        final_files,
        schema_version="v15-production-design-pds3b-runtime-manifest-v1",
    )
    return stage_result


def run_pds4_machine_agv_boundary_map(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Reconcile machine/AGV decisions from immutable Task 4B paired vectors."""

    from .full_state_graph_bank_runner import resolve_git_identity
    from .production_design_sensitivity import (
        build_machine_agv_decision_reconciliation,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    runtime_root = Path(output_root)
    result_root = Path(tracked_root)
    source_runtime = runtime_root / PDS3B_STAGE
    source_tracked = result_root / PDS3B_STAGE
    stage_dir = runtime_root / PDS4_STAGE
    tracked_stage = result_root / PDS4_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    tracked_stage.mkdir(parents=True, exist_ok=True)

    source_manifest = _verify_manifest_files(source_tracked)
    verification = json.loads(
        (source_tracked / "verification_results.json").read_text(
            encoding="utf-8"
        )
    )
    source_gate = json.loads(
        (source_tracked / "gate_result.json").read_text(encoding="utf-8")
    )
    if (
        source_gate.get("task5_authorized") is not True
        or str(source_gate.get("status", "")) != "scoped_method_supported"
    ):
        raise ValueError("PDS4 requires the passed Task 4B scoped gate")
    source_cells = [dict(row) for row in verification.get("cells", ())]
    if (
        len(source_cells) != 4
        or {
            str(row.get("family", "")) for row in source_cells
        }
        != {"terminal_machine", "transport_agv"}
    ):
        raise ValueError(
            "PDS4 machine-AGV reconciliation requires four frozen cells"
        )

    actions = production_design_bridge_actions()
    action_ids = [str(row["action_id"]) for row in actions]
    action_costs = {
        str(row["action_id"]): float(row["cost"]) for row in actions
    }
    cell_inputs = []
    raw_locks = []
    for row in sorted(source_cells, key=lambda value: str(value["cell_id"])):
        cell_id = str(row["cell_id"])
        raw_path = (
            source_runtime
            / "raw"
            / cell_id
            / "verification_paired_512.npz"
        )
        raw_data = raw_path.read_bytes()
        raw_sha256 = hashlib.sha256(raw_data).hexdigest()
        expected_raw_sha256 = str(
            dict(row.get("paired_summary", {})).get(
                "raw_npz_sha256",
                "",
            )
        )
        if raw_sha256 != expected_raw_sha256:
            raise ValueError("PDS4 Task 4B raw paired-vector hash differs")
        arrays = _load_wave_npz(raw_path, action_ids)
        seeds = {
            action_id: np.asarray(
                arrays[action_id]["seeds"], dtype=np.int64
            )
            for action_id in action_ids
        }
        reference_seeds = seeds["no_action"]
        if (
            reference_seeds.size != int(row.get("n_pairs", 0))
            or reference_seeds.size != 512
            or any(
                not np.array_equal(reference_seeds, values)
                for values in seeds.values()
            )
        ):
            raise ValueError("PDS4 Task 4B CRN seed vectors are not aligned")
        seed_sha256 = hashlib.sha256(
            reference_seeds.astype("<i8", copy=False).tobytes()
        ).hexdigest()
        if seed_sha256 != str(row.get("seed_vector_sha256", "")):
            raise ValueError("PDS4 Task 4B seed-vector hash differs")
        source_task4b = {
            "selected_proposal_action_id": str(
                row.get("selected_action_id", "")
            ),
            "cell_passed": row.get("cell_passed") is True,
            "failure_closure": deepcopy(
                dict(row.get("failure_closure", {}))
            ),
        }
        cell_inputs.append(
            {
                "cell_id": cell_id,
                "family": str(row["family"]),
                "action_success": {
                    action_id: np.asarray(
                        arrays[action_id]["success"], dtype=np.uint8
                    )
                    for action_id in action_ids
                },
                "source_task4b": source_task4b,
            }
        )
        raw_locks.append(
            {
                "cell_id": cell_id,
                "family": str(row["family"]),
                "raw_relative_path": (
                    PurePosixPath(PDS3B_STAGE)
                    / "raw"
                    / cell_id
                    / "verification_paired_512.npz"
                ).as_posix(),
                "raw_npz_sha256": raw_sha256,
                "seed_vector_sha256": seed_sha256,
                "n_pairs": 512,
            }
        )

    reconciliation = build_machine_agv_decision_reconciliation(
        cells=cell_inputs,
        action_costs=action_costs,
        benefit_grid=validated["parameter_domains"]["benefit_per_success"],
        cost_scale_grid=validated["parameter_domains"]["cost_scale"],
        family_alpha=0.05,
        regret_tolerance=0.03,
    )
    failed_cells = list(
        reconciliation["gate"]["task4b_failed_cells_preserved"]
    )
    source_lock = {
        "schema_version": "v15-production-design-pds4-source-lock-v1",
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "task4b_stage": PDS3B_STAGE,
        "task4b_manifest": source_manifest,
        "task4b_gate_status": str(source_gate["status"]),
        "task4b_supported_families": list(
            source_gate["supported_families"]
        ),
        "task4b_failed_cells_preserved": failed_cells,
        "raw_paired_vectors": raw_locks,
        "input_action_ids": action_ids,
        "input_action_costs": action_costs,
        "input_mutation_count": 0,
        "simulation_run_count": 0,
        "new_seed_count": 0,
    }
    factorial_payload = {
        "schema_version": (
            "v15-production-design-pds4-machine-agv-diagnostics-v1"
        ),
        "analysis_role": reconciliation["analysis_role"],
        "cells": [
            {
                "cell_id": row["cell_id"],
                "family": row["family"],
                "source_task4b": row["source_task4b"],
                "factorial_diagnostic": row["factorial_diagnostic"],
            }
            for row in reconciliation["cells"]
        ],
    }
    phase_payload = {
        "schema_version": (
            "v15-production-design-pds4-action-phase-map-v1"
        ),
        "selection_rule": reconciliation["final_selection_rule"],
        "benefit_grid": reconciliation["benefit_grid"],
        "cost_scale_grid": reconciliation["cost_scale_grid"],
        "cells": [
            {
                "cell_id": row["cell_id"],
                "family": row["family"],
                "selection_counts": row["selection_counts"],
                "certified_region_count": row["certified_region_count"],
                "no_action_region_count": row["no_action_region_count"],
                "uncertified_selected_region_count": (
                    row["uncertified_selected_region_count"]
                ),
                "selection_boundaries": row["selection_boundaries"],
                "phase_rows": [
                    {
                        key: value
                        for key, value in phase_row.items()
                        if key != "regret_certificate"
                    }
                    for phase_row in row["phase_rows"]
                ],
            }
            for row in reconciliation["cells"]
        ],
    }
    pareto_payload = {
        "schema_version": (
            "v15-production-design-pds4-pareto-break-even-v1"
        ),
        "cells": [
            {
                "cell_id": row["cell_id"],
                "family": row["family"],
                "action_rows": row["action_rows"],
                "robust_pareto": row["robust_pareto"],
                "break_even_rows": row["break_even_rows"],
            }
            for row in reconciliation["cells"]
        ],
    }
    gate = {
        "schema_version": "v15-production-design-pds4-gate-v1",
        "stage": PDS4_STAGE,
        **deepcopy(dict(reconciliation["gate"])),
        "status": str(reconciliation["status"]),
        "source_task4b_status_unchanged": True,
        "operating_parameter_refinement_run_count": 0,
    }
    stage_result = {
        "schema_version": "v15-production-design-pds4-result-v1",
        "stage": PDS4_STAGE,
        "status": str(reconciliation["status"]),
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "source_task4b_manifest_sha256": source_manifest[
            "manifest_sha256"
        ],
        "source_task4b_failure_cells": failed_cells,
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "new_training_fit_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "buffer_development_performed": False,
        "gate": gate,
    }
    _write_json(stage_dir / "source_lock.json", source_lock)
    _write_json(
        stage_dir / "machine_agv_factorial_diagnostics.json",
        factorial_payload,
    )
    _write_json(stage_dir / "action_phase_map.json", phase_payload)
    _write_json(stage_dir / "pareto_break_even_rows.json", pareto_payload)
    _write_json(
        stage_dir / "reconciliation_result.json",
        reconciliation,
    )
    _write_json(stage_dir / "gate_result.json", gate)
    _write_json(stage_dir / "stage_result.json", stage_result)
    summary = [
        "# PDS4 Machine-AGV Decision Reconciliation",
        "",
        f"- Status: `{reconciliation['status']}`",
        "- Source: `existing frozen Task 4B paired CRN only`",
        "- New simulations / seeds / fits: `0 / 0 / 0`",
        (
            "- Final rule: `largest simultaneous utility LCB within the "
            "robust-Pareto and regret-admissible set, else unresolved`"
        ),
        (
            "- Post-selection confidence family: `4 frozen cells × all "
            "21 unordered action pairs`"
        ),
        (
            "- Mechanism: `terminal -> machine dominant; transport -> "
            "AGV dominant; bundle is conditional, not universally synergistic`"
        ),
        (
            "- Task 4B failed cells preserved: `"
            + (", ".join(failed_cells) or "none")
            + "`"
        ),
        "- Buffer development: `not performed`",
        "- G5/G5B/OA10 and historical qualify-d1: `closed`",
        "",
        (
            "This stage repairs the final decision implementation and "
            "does not reclassify the Task 4B proposal-verification results."
        ),
    ]
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    final_files = (
        "source_lock.json",
        "machine_agv_factorial_diagnostics.json",
        "action_phase_map.json",
        "pareto_break_even_rows.json",
        "reconciliation_result.json",
        "gate_result.json",
        "stage_result.json",
        "stage_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, final_files)
    _write_manifest(
        tracked_stage,
        final_files,
        schema_version="v15-production-design-pds4-final-manifest-v1",
    )
    _write_manifest(
        stage_dir,
        final_files,
        schema_version="v15-production-design-pds4-runtime-manifest-v1",
    )
    return stage_result


def run_pds4b_operating_sensitivity_boundary_map(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Map terminal deadline/load boundaries from immutable PDS3B evidence."""

    from .full_state_graph_bank_runner import resolve_git_identity
    from .production_design_sensitivity import (
        build_terminal_operating_boundary_map,
        recensor_deadline_success,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    runtime_root = Path(output_root)
    result_root = Path(tracked_root)
    source_runtime = runtime_root / PDS3B_STAGE
    source_tracked = result_root / PDS3B_STAGE
    source_pds4 = result_root / PDS4_STAGE
    stage_dir = runtime_root / PDS4B_STAGE
    tracked_stage = result_root / PDS4B_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    tracked_stage.mkdir(parents=True, exist_ok=True)

    pds3b_manifest = _verify_manifest_files(source_tracked)
    pds4_manifest = _verify_manifest_files(source_pds4)
    source_gate = json.loads(
        (source_tracked / "gate_result.json").read_text(encoding="utf-8")
    )
    source_pds4_gate = json.loads(
        (source_pds4 / "gate_result.json").read_text(encoding="utf-8")
    )
    if (
        source_gate.get("task5_authorized") is not True
        or str(source_gate.get("status", ""))
        != "scoped_method_supported"
        or list(source_gate.get("supported_families", ()))
        != ["terminal_machine"]
    ):
        raise ValueError("PDS4B requires the terminal Task 4B scoped gate")
    if (
        str(source_pds4_gate.get("status", ""))
        != "machine_agv_decision_logic_reconciled"
        or source_pds4_gate.get("source_task4b_status_unchanged") is not True
    ):
        raise ValueError("PDS4B requires the immutable PDS4 reconciliation")

    verification = json.loads(
        (source_tracked / "verification_results.json").read_text(
            encoding="utf-8"
        )
    )
    scouting = json.loads(
        (source_tracked / "scouting_results.json").read_text(
            encoding="utf-8"
        )
    )
    candidate_pool = json.loads(
        (source_tracked / "candidate_pool.json").read_text(
            encoding="utf-8"
        )
    )
    verification_by_id = {
        str(row["cell_id"]): dict(row)
        for row in verification.get("cells", ())
    }
    scouting_by_id = {
        str(row["cell_id"]): dict(row)
        for row in scouting.get("cells", ())
        if str(row.get("family", "")) == "terminal_machine"
    }
    candidate_by_id = {
        str(row["cell_id"]): dict(row)
        for row in candidate_pool.get("rows", ())
    }
    required_terminal_cells = {
        "terminal_machine__base",
        "terminal_machine__due_m8",
        "terminal_machine__demand_110",
        "terminal_machine__demand_110_due_m8",
    }
    if (
        not {
            "terminal_machine__base",
            "terminal_machine__due_m8",
        }.issubset(verification_by_id)
        or set(scouting_by_id) != required_terminal_cells
        or not required_terminal_cells.issubset(candidate_by_id)
    ):
        raise ValueError("PDS4B terminal source cells are incomplete")

    built_configs = {}
    for cell_id in sorted(required_terminal_cells):
        built = build_pds3b_cell_config(candidate_by_id[cell_id])
        if str(built["config_sha256"]) != str(
            candidate_by_id[cell_id].get("config_sha256", "")
        ):
            raise ValueError("PDS4B candidate config identity differs")
        built_configs[cell_id] = dict(built["config"])
    base_config = built_configs["terminal_machine__base"]
    policy = dict(base_config.get("simulation_policy", {}))
    if (
        str(policy.get("dispatch_rule", "")).lower() != "fcfs"
        or str(policy.get("transport_dispatch_rule", "")).lower()
        != "oldest_ready_first"
    ):
        raise ValueError(
            "PDS4B deadline recensoring requires deadline-invariant dispatch"
        )

    actions = production_design_bridge_actions()
    action_ids = [str(row["action_id"]) for row in actions]
    action_costs = {
        str(row["action_id"]): float(row["cost"]) for row in actions
    }

    def load_locked_wave(
        *,
        cell_id: str,
        filename: str,
        source_row: Mapping[str, Any],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        path = source_runtime / "raw" / cell_id / filename
        data = path.read_bytes()
        raw_sha256 = hashlib.sha256(data).hexdigest()
        paired_summary = dict(source_row.get("paired_summary", {}))
        if raw_sha256 != str(paired_summary.get("raw_npz_sha256", "")):
            raise ValueError("PDS4B source raw paired-vector hash differs")
        arrays = _load_wave_npz(path, action_ids)
        reference = np.asarray(
            arrays["no_action"]["seeds"],
            dtype=np.int64,
        )
        if any(
            not np.array_equal(
                reference,
                np.asarray(values["seeds"], dtype=np.int64),
            )
            for values in arrays.values()
        ):
            raise ValueError("PDS4B action seed vectors are not aligned")
        seed_sha256 = hashlib.sha256(
            reference.astype("<i8", copy=False).tobytes()
        ).hexdigest()
        expected_seed_sha256 = str(
            source_row.get(
                "seed_vector_sha256",
                paired_summary.get("seed_vector_sha256", ""),
            )
        )
        if seed_sha256 != expected_seed_sha256:
            raise ValueError("PDS4B source seed-vector hash differs")
        return arrays, {
            "cell_id": cell_id,
            "filename": filename,
            "raw_npz_sha256": raw_sha256,
            "seed_vector_sha256": seed_sha256,
            "n_pairs": int(reference.size),
        }

    base_verification, base_verification_lock = load_locked_wave(
        cell_id="terminal_machine__base",
        filename="verification_paired_512.npz",
        source_row=verification_by_id["terminal_machine__base"],
    )
    due_verification, due_verification_lock = load_locked_wave(
        cell_id="terminal_machine__due_m8",
        filename="verification_paired_512.npz",
        source_row=verification_by_id["terminal_machine__due_m8"],
    )
    if (
        base_verification_lock["seed_vector_sha256"]
        == due_verification_lock["seed_vector_sha256"]
    ):
        raise ValueError(
            "PDS4B independent due replication unexpectedly shares seeds"
        )
    base_scout, base_scout_lock = load_locked_wave(
        cell_id="terminal_machine__base",
        filename="scout_paired_128.npz",
        source_row=scouting_by_id["terminal_machine__base"],
    )
    due_scout, due_scout_lock = load_locked_wave(
        cell_id="terminal_machine__due_m8",
        filename="scout_paired_128.npz",
        source_row=scouting_by_id["terminal_machine__due_m8"],
    )
    demand_scout, demand_scout_lock = load_locked_wave(
        cell_id="terminal_machine__demand_110",
        filename="scout_paired_128.npz",
        source_row=scouting_by_id["terminal_machine__demand_110"],
    )
    combined_scout, combined_scout_lock = load_locked_wave(
        cell_id="terminal_machine__demand_110_due_m8",
        filename="scout_paired_128.npz",
        source_row=scouting_by_id[
            "terminal_machine__demand_110_due_m8"
        ],
    )
    scout_locks = (
        base_scout_lock,
        due_scout_lock,
        demand_scout_lock,
        combined_scout_lock,
    )
    if len(
        {
            str(row["seed_vector_sha256"])
            for row in scout_locks
        }
    ) != len(scout_locks):
        raise ValueError("PDS4B load cells unexpectedly share seed identity")

    def demand_vector(cell_id: str) -> list[int]:
        counts = dict(built_configs[cell_id]["demand"]["counts"])
        return [int(counts[key]) for key in sorted(counts)]

    base_demand = demand_vector("terminal_machine__base")
    high_demand = demand_vector("terminal_machine__demand_110")
    if sum(base_demand) != 30 or sum(high_demand) != 35:
        raise ValueError("PDS4B realized terminal demand totals changed")

    def boundary_status(cell_id: str) -> str:
        source = scouting_by_id[cell_id]
        explicit = str(source.get("task5_boundary_status", "")).strip()
        if explicit:
            return explicit
        mechanism = dict(source.get("baseline_mechanism", {}))
        scouting_row = dict(source.get("scouting_row", {}))
        if (
            mechanism.get("mechanism_eligible") is False
            or mechanism.get("outcome_identified") is False
            or scouting_row.get("mechanism_eligible") is False
            or scouting_row.get("endpoint_identified") is False
        ):
            return "nonidentifying_boundary"
        if float(
            scouting_row.get("selected_regret_hat", math.inf)
        ) > float(validated["scoped_applicability"]["regret_tolerance"]):
            return "applicability_boundary"
        return "supported"

    def observed_success_by_action(
        wave: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, np.ndarray]:
        result = {}
        for action_id in action_ids:
            observed = np.asarray(
                wave[action_id]["success"],
                dtype=np.uint8,
            )
            reconstructed = recensor_deadline_success(
                np.asarray(wave[action_id]["lateness"], dtype=float),
                due_shift_min=0.0,
            )
            if not np.array_equal(observed, reconstructed):
                raise ValueError(
                    "PDS4B stored success differs from raw lateness"
                )
            result[action_id] = observed
        return result

    load_cells = []
    for (
        due_shift,
        lower_boundary_id,
        upper_boundary_id,
        lower_wave,
        upper_wave,
        lower_lock,
        upper_lock,
    ) in (
        (
            0.0,
            "terminal_machine__base",
            "terminal_machine__demand_110",
            base_scout,
            demand_scout,
            base_scout_lock,
            demand_scout_lock,
        ),
        (
            -8.0,
            "terminal_machine__due_m8",
            "terminal_machine__demand_110_due_m8",
            due_scout,
            combined_scout,
            due_scout_lock,
            combined_scout_lock,
        ),
    ):
        load_cells.extend(
            [
                {
                    "cell_id": (
                        f"terminal_machine__base@due_shift_{due_shift:g}"
                    ),
                    "due_shift_min": due_shift,
                    "realized_total_jobs": 30,
                    "demand_count_vector": base_demand,
                    "boundary_status": boundary_status(lower_boundary_id),
                    "source_cell_id": lower_boundary_id,
                    "raw_npz_sha256": lower_lock["raw_npz_sha256"],
                    "seed_vector_sha256": lower_lock[
                        "seed_vector_sha256"
                    ],
                    "action_success": observed_success_by_action(
                        lower_wave,
                    ),
                },
                {
                    "cell_id": (
                        "terminal_machine__demand_110"
                        f"@due_shift_{due_shift:g}"
                    ),
                    "due_shift_min": due_shift,
                    "realized_total_jobs": 35,
                    "demand_count_vector": high_demand,
                    "boundary_status": boundary_status(upper_boundary_id),
                    "source_cell_id": upper_boundary_id,
                    "raw_npz_sha256": upper_lock["raw_npz_sha256"],
                    "seed_vector_sha256": upper_lock[
                        "seed_vector_sha256"
                    ],
                    "action_success": observed_success_by_action(
                        upper_wave,
                    ),
                },
            ]
        )

    due_shifts = [
        float(value)
        for value in validated["parameter_domains"]["due_shift_min"]
        if float(value) in {0.0, -8.0, -16.0}
    ]
    operating_map = build_terminal_operating_boundary_map(
        base_action_lateness={
            action_id: np.asarray(
                base_verification[action_id]["lateness"],
                dtype=float,
            )
            for action_id in action_ids
        },
        base_action_success={
            action_id: np.asarray(
                base_verification[action_id]["success"],
                dtype=np.uint8,
            )
            for action_id in action_ids
        },
        base_source_lock=base_verification_lock,
        action_costs=action_costs,
        due_shifts=due_shifts,
        load_cells=load_cells,
        benefit_grid=validated["parameter_domains"]["benefit_per_success"],
        cost_scale_grid=validated["parameter_domains"]["cost_scale"],
        family_alpha=0.05,
        regret_tolerance=0.03,
    )
    recensored_due_m8 = {
        action_id: recensor_deadline_success(
            np.asarray(
                base_verification[action_id]["lateness"],
                dtype=float,
            ),
            due_shift_min=-8.0,
        )
        for action_id in action_ids
    }
    replication_rows = [
        {
            "action_id": action_id,
            "same_trace_recensored_success_rate": float(
                np.mean(recensored_due_m8[action_id])
            ),
            "independent_due_m8_success_rate": float(
                np.mean(due_verification[action_id]["success"])
            ),
            "rate_difference": float(
                np.mean(due_verification[action_id]["success"])
                - np.mean(recensored_due_m8[action_id])
            ),
            "pathwise_pairing_authorized": False,
            "analysis_role": "independent_replication_descriptive_only",
            "same_trace_source_raw_npz_sha256": (
                base_verification_lock["raw_npz_sha256"]
            ),
            "same_trace_source_seed_vector_sha256": (
                base_verification_lock["seed_vector_sha256"]
            ),
            "independent_source_raw_npz_sha256": (
                due_verification_lock["raw_npz_sha256"]
            ),
            "independent_source_seed_vector_sha256": (
                due_verification_lock["seed_vector_sha256"]
            ),
        }
        for action_id in action_ids
    ]
    failed_task4b_cells = [
        str(row["cell_id"])
        for row in verification_by_id.values()
        if row.get("cell_passed") is False
    ]
    source_lock = {
        "schema_version": "v15-production-design-pds4b-source-lock-v1",
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "source_pds3b_manifest": pds3b_manifest,
        "source_pds4_manifest": pds4_manifest,
        "source_pds3b_gate_status": str(source_gate["status"]),
        "source_pds4_gate_status": str(source_pds4_gate["status"]),
        "source_task4b_failure_cells_preserved": failed_task4b_cells,
        "deadline_invariant_dispatch": {
            "dispatch_rule": str(policy["dispatch_rule"]),
            "transport_dispatch_rule": str(
                policy["transport_dispatch_rule"]
            ),
            "contract_passed": True,
        },
        "realized_demand": {
            "base_count_vector": base_demand,
            "base_total_jobs": sum(base_demand),
            "nominal_demand_110_count_vector": high_demand,
            "nominal_demand_110_total_jobs": sum(high_demand),
            "realized_multiplier": float(
                sum(high_demand) / sum(base_demand)
            ),
            "nominal_midpoint_1p05_is_duplicate_base_state": True,
        },
        "raw_paired_vectors": [
            base_verification_lock,
            due_verification_lock,
            base_scout_lock,
            due_scout_lock,
            demand_scout_lock,
            combined_scout_lock,
        ],
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
    }
    baseline_transition = {
        "schema_version": (
            "v15-production-design-pds4b-baseline-transition-v1"
        ),
        "axis": "due_shift_min",
        "evidence_role": "same_physical_trace_deadline_recensoring",
        "source_pairing_identity": operating_map[
            "deadline_pairing_identity"
        ],
        "rows": [
            {
                "cell_id": str(row["cell_id"]),
                "due_shift_min": float(row["due_shift_min"]),
                "success_rate_by_action": dict(
                    row["success_rate_by_action"]
                ),
                "pathwise_pairing_authorized": True,
                "source_cell_id": str(row["source_cell_id"]),
                "source_raw_npz_sha256": str(
                    row["source_raw_npz_sha256"]
                ),
                "source_seed_vector_sha256": str(
                    row["source_seed_vector_sha256"]
                ),
            }
            for row in operating_map["deadline_cells"]
        ],
        "independent_due_m8_replication": replication_rows,
    }
    action_phase = {
        "schema_version": (
            "v15-production-design-pds4b-action-phase-map-v1"
        ),
        "selection_rule": operating_map[
            "deadline_decision_reconciliation"
        ]["final_selection_rule"],
        "unresolved_decision_region_count": int(
            operating_map["unresolved_decision_region_count"]
        ),
        "all_grid_regions_resolved": bool(
            operating_map["gate"]["all_grid_regions_resolved"]
        ),
        "cells": [
            {
                "cell_id": str(row["cell_id"]),
                "due_shift_min": float(row["due_shift_min"]),
                "selection_counts": dict(row["selection_counts"]),
                "utility_candidate_selection_counts": dict(
                    row["utility_candidate_selection_counts"]
                ),
                "certified_region_count": int(
                    row["certified_region_count"]
                ),
                "no_action_region_count": int(
                    row["no_action_region_count"]
                ),
                "unresolved_region_count": int(
                    row["unresolved_region_count"]
                ),
                "uncertified_selected_region_count": int(
                    row["uncertified_selected_region_count"]
                ),
                "source_cell_id": str(row["source_cell_id"]),
                "source_raw_npz_sha256": str(
                    row["source_raw_npz_sha256"]
                ),
                "source_seed_vector_sha256": str(
                    row["source_seed_vector_sha256"]
                ),
                "phase_rows": [
                    {
                        key: value
                        for key, value in phase.items()
                        if key != "regret_certificate"
                    }
                    for phase in row["phase_rows"]
                ],
            }
            for row in operating_map["deadline_cells"]
        ],
    }
    pareto = {
        "schema_version": (
            "v15-production-design-pds4b-pareto-break-even-v1"
        ),
        "cells": [
            {
                "cell_id": str(row["cell_id"]),
                "due_shift_min": float(row["due_shift_min"]),
                "action_rows": list(row["action_rows"]),
                "robust_pareto": dict(row["robust_pareto"]),
                "break_even_rows": list(row["break_even_rows"]),
                "source_cell_id": str(row["source_cell_id"]),
                "source_raw_npz_sha256": str(
                    row["source_raw_npz_sha256"]
                ),
                "source_seed_vector_sha256": str(
                    row["source_seed_vector_sha256"]
                ),
            }
            for row in operating_map["deadline_cells"]
        ],
    }
    tornado = {
        "schema_version": (
            "v15-production-design-pds4b-tornado-sensitivity-v1"
        ),
        "deadline_rows": list(
            operating_map["deadline_sensitivity_rows"]
        ),
        "load_rows": list(operating_map["load_sensitivity_rows"]),
    }
    interactions = {
        "schema_version": (
            "v15-production-design-pds4b-interaction-rows-v1"
        ),
        "rows": [
            {
                "cell_id": str(row["cell_id"]),
                "due_shift_min": float(row["due_shift_min"]),
                "factorial_diagnostic": dict(
                    row["factorial_diagnostic"]
                ),
                "pathwise_pairing_authorized": True,
                "source_cell_id": str(row["source_cell_id"]),
                "source_raw_npz_sha256": str(
                    row["source_raw_npz_sha256"]
                ),
                "source_seed_vector_sha256": str(
                    row["source_seed_vector_sha256"]
                ),
            }
            for row in operating_map["deadline_cells"]
        ],
    }
    boundaries = {
        "schema_version": (
            "v15-production-design-pds4b-boundary-intervals-v1"
        ),
        "deadline_selection_boundaries": list(
            operating_map["deadline_selection_boundaries"]
        ),
        "load_boundaries": list(operating_map["load_boundaries"]),
        "load_refinement_run_count": 0,
        "exact_threshold_claimed": False,
    }
    nonidentifying = {
        "schema_version": (
            "v15-production-design-pds4b-nonidentifying-v1"
        ),
        "cells": list(operating_map["non_identifying_cells"]),
        "source_task4b_failure_cells_preserved": failed_task4b_cells,
        "cell_deletion_count": 0,
    }
    gate = {
        "schema_version": "v15-production-design-pds4b-gate-v1",
        "stage": PDS4B_STAGE,
        **deepcopy(dict(operating_map["gate"])),
        "status": str(operating_map["status"]),
        "task4b_status_unchanged": True,
        "source_pds4_unchanged": True,
        "historical_qualify_d1_started": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
    stage_result = {
        "schema_version": "v15-production-design-pds4b-result-v1",
        "stage": PDS4B_STAGE,
        "status": str(operating_map["status"]),
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "source_pds3b_manifest_sha256": pds3b_manifest[
            "manifest_sha256"
        ],
        "source_pds4_manifest_sha256": pds4_manifest["manifest_sha256"],
        "deadline_shift_values": sorted(due_shifts),
        "load_realized_total_jobs": sorted(
            {sum(base_demand), sum(high_demand)}
        ),
        "load_pathwise_pairing_authorized": False,
        "unresolved_decision_region_count": int(
            operating_map["unresolved_decision_region_count"]
        ),
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "new_training_fit_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "buffer_development_performed": False,
        "task4b_results_reclassified": False,
        "gate": gate,
    }
    _write_json(stage_dir / "source_lock.json", source_lock)
    _write_json(
        stage_dir / "baseline_success_transition_map.json",
        baseline_transition,
    )
    _write_json(stage_dir / "action_phase_map.json", action_phase)
    _write_json(stage_dir / "pareto_break_even_rows.json", pareto)
    _write_json(stage_dir / "tornado_sensitivity_rows.json", tornado)
    _write_json(stage_dir / "interaction_rows.json", interactions)
    _write_json(stage_dir / "boundary_intervals.json", boundaries)
    _write_json(stage_dir / "non_identifying_cells.json", nonidentifying)
    _write_json(
        stage_dir / "operating_boundary_result.json",
        operating_map,
    )
    _write_json(stage_dir / "gate_result.json", gate)
    _write_json(stage_dir / "stage_result.json", stage_result)
    summary = [
        "# PDS4B Terminal Operating Sensitivity and Boundary Map",
        "",
        f"- Status: `{operating_map['status']}`",
        "- Supported family: `terminal_machine`",
        "- Deadline axis: `same physical trace recensoring at 0,-8,-16`",
        "- Load axis: `independent N=30/N=35 cells; within-cell paired CRN`",
        "- Cross-load pathwise pairing: `not authorized`",
        "- Exact load threshold: `not claimed`",
        "- Final action: `Pareto/utility/regret-admissible action only`",
        "- Empty admissible set: `explicit unresolved; not forced no_action`",
        (
            "- Unresolved economic-grid regions: "
            f"`{operating_map['unresolved_decision_region_count']}`"
        ),
        "- Uncertified candidate reported as final action: `false`",
        "- New simulations / seeds / fits: `0 / 0 / 0`",
        "- Task 4B/PDS4 reclassification: `none`",
        "- Buffer development: `not performed`",
        "- G5B/OA10/historical qualify-d1: `closed`",
    ]
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    final_files = (
        "source_lock.json",
        "baseline_success_transition_map.json",
        "action_phase_map.json",
        "pareto_break_even_rows.json",
        "tornado_sensitivity_rows.json",
        "interaction_rows.json",
        "boundary_intervals.json",
        "non_identifying_cells.json",
        "operating_boundary_result.json",
        "gate_result.json",
        "stage_result.json",
        "stage_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, final_files)
    _write_manifest(
        tracked_stage,
        final_files,
        schema_version="v15-production-design-pds4b-final-manifest-v1",
    )
    _write_manifest(
        stage_dir,
        final_files,
        schema_version="v15-production-design-pds4b-runtime-manifest-v1",
    )
    return stage_result


def run_pds5_ranking_freeze(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Freeze Task 6 rankings before opening their evaluation artifacts."""

    from .full_state_graph_bank_runner import resolve_git_identity
    from .production_design_sensitivity import (
        freeze_same_budget_proposal_rankings,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    runtime_root = Path(output_root)
    result_root = Path(tracked_root)
    source_stage = result_root / PDS3B_STAGE
    stage_dir = runtime_root / PDS5_STAGE
    tracked_stage = result_root / PDS5_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    tracked_stage.mkdir(parents=True, exist_ok=True)

    input_paths = {
        "scoped_freeze": source_stage / "scoped_freeze.json",
        "scouting_results": source_stage / "scouting_results.json",
    }
    pds3b_manifest = _verify_manifest_files(
        source_stage,
        required_paths=tuple(
            path.name for path in input_paths.values()
        ),
    )
    input_locks = {}
    for label, path in input_paths.items():
        data = path.read_bytes()
        input_locks[label] = {
            "relative_path": path.resolve().relative_to(root).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    scoped_freeze = json.loads(
        input_paths["scoped_freeze"].read_text(encoding="utf-8")
    )
    scouting_results = json.loads(
        input_paths["scouting_results"].read_text(encoding="utf-8")
    )
    ranking_freeze = freeze_same_budget_proposal_rankings(
        scoped_freeze=scoped_freeze,
        scouting_results=scouting_results,
        actions=production_design_bridge_actions(),
        discovery_contract=validated["same_budget_discovery"],
    )
    source_lock = {
        "schema_version": (
            "v15-production-design-pds5-ranking-source-lock-v1"
        ),
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "pds3b_manifest": pds3b_manifest,
        "ranking_input_files": input_locks,
        "files_read_during_ranking_freeze": [
            input_locks["scoped_freeze"]["relative_path"],
            input_locks["scouting_results"]["relative_path"],
        ],
        "verification_artifact_read": False,
        "verification_outcomes_read": False,
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
    }
    gate = {
        "schema_version": (
            "v15-production-design-pds5-pre-evaluation-gate-v1"
        ),
        "stage": PDS5_STAGE,
        "status": "same_budget_rankings_frozen_before_evaluation",
        "ranking_freeze_sha256": ranking_freeze[
            "ranking_freeze_sha256"
        ],
        "selected_cell_ids": ranking_freeze["selected_cell_ids"],
        "method_ids": ranking_freeze["method_ids"],
        "verification_artifact_read": False,
        "evaluation_requires_committed_ranking_freeze": True,
        "broad_model_superiority_claim_authorized": False,
    }
    _write_json(stage_dir / "proposal_ranking_freeze.json", ranking_freeze)
    _write_json(stage_dir / "ranking_source_lock.json", source_lock)
    _write_json(stage_dir / "pre_evaluation_gate.json", gate)
    summary = [
        "# PDS5 Same-Budget Proposal Ranking Freeze",
        "",
        f"- Status: `{gate['status']}`",
        (
            "- Conditional claim scope: `G2-development-selected frozen "
            "applicability domain`"
        ),
        "- Paper main family: `terminal_machine`",
        "- Boundary family: `transport_agv`",
        (
            "- Primary methods: `G2_KBE_1`, `projected_ridge`, "
            "`structural_bottleneck`"
        ),
        "- Verification outcomes read during freeze: `no`",
        "- Simulation / new seed / fit: `0 / 0 / 0`",
        (
            "- Evaluation may start only after this ranking freeze is "
            "committed."
        ),
    ]
    (stage_dir / "pre_evaluation_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    pre_files = (
        "proposal_ranking_freeze.json",
        "ranking_source_lock.json",
        "pre_evaluation_gate.json",
        "pre_evaluation_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, pre_files)
    tracked_manifest = _write_manifest(
        tracked_stage,
        pre_files,
        schema_version=(
            "v15-production-design-pds5-ranking-freeze-manifest-v1"
        ),
    )
    _write_manifest(
        stage_dir,
        pre_files,
        schema_version=(
            "v15-production-design-pds5-ranking-freeze-runtime-manifest-v1"
        ),
    )
    return {
        "schema_version": (
            "v15-production-design-pds5-ranking-freeze-result-v1"
        ),
        "stage": PDS5_STAGE,
        "status": str(gate["status"]),
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "contract_sha256": canonical_contract_sha256(validated),
        "ranking_freeze_sha256": ranking_freeze[
            "ranking_freeze_sha256"
        ],
        "tracked_manifest": tracked_manifest,
        "gate": gate,
    }


def _same_budget_increment_status(
    method_summary: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = {
        str(row["method_id"]): dict(row)
        for row in method_summary
        if str(row.get("stratum", "")) == "paper_main"
        and str(row.get("method_id", ""))
        in {"G2_KBE_1", "projected_ridge", "structural_bottleneck"}
    }
    if set(rows) != {
        "G2_KBE_1",
        "projected_ridge",
        "structural_bottleneck",
    }:
        raise ValueError("PDS5 primary method summary is incomplete")

    def metrics(method_id: str) -> tuple[float, float | None]:
        row = rows[method_id]
        return (
            float(row["discovery_auc_over_k1_to_k6"]),
            (
                None
                if row["mean_first_admissible_intervention_rank"] is None
                else float(row["mean_first_admissible_intervention_rank"])
            ),
        )

    def dominates(left: str, right: str) -> bool:
        left_auc, left_rank = metrics(left)
        right_auc, right_rank = metrics(right)
        left_rank_value = math.inf if left_rank is None else left_rank
        right_rank_value = math.inf if right_rank is None else right_rank
        return bool(
            left_auc >= right_auc
            and left_rank_value <= right_rank_value
            and (
                left_auc > right_auc
                or left_rank_value < right_rank_value
            )
        )

    comparators = ("projected_ridge", "structural_bottleneck")
    if all(dominates("G2_KBE_1", value) for value in comparators):
        status = (
            "G2_finite_grid_descriptively_dominates_primary_comparators"
        )
    elif any(dominates(value, "G2_KBE_1") for value in comparators):
        status = (
            "primary_comparator_finite_grid_descriptively_dominates_G2"
        )
    else:
        status = "mechanism_supported_no_descriptive_increment"
    return {
        "status": status,
        "comparison_rule": (
            "finite_grid_pareto_compare_higher_discovery_auc_and_lower_"
            "mean_first_rank_without_inferential_ci"
        ),
        "method_metrics": {
            method_id: {
                "discovery_auc_over_k1_to_k6": metrics(method_id)[0],
                "mean_first_admissible_intervention_rank": metrics(
                    method_id
                )[1],
            }
            for method_id in sorted(rows)
        },
        "inferential_superiority_claim_authorized": False,
    }


def run_pds5_same_budget_discovery_benchmark(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    tracked_root: str | Path,
) -> dict[str, Any]:
    """Evaluate committed rankings using only authenticated stored evidence."""

    from .full_state_graph_bank_runner import resolve_git_identity
    from .production_design_sensitivity import (
        build_same_budget_discovery_benchmark,
    )

    validated = validate_production_design_contract(contract)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    runtime_root = Path(output_root)
    result_root = Path(tracked_root)
    pds3b_stage = result_root / PDS3B_STAGE
    pds4_stage = result_root / PDS4_STAGE
    pds4b_stage = result_root / PDS4B_STAGE
    tracked_stage = result_root / PDS5_STAGE
    stage_dir = runtime_root / PDS5_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    tracked_stage.mkdir(parents=True, exist_ok=True)

    ranking_manifest = _verify_manifest_files(tracked_stage)
    pre_manifest_bytes = (tracked_stage / "sha256_manifest.json").read_bytes()
    ranking_path = tracked_stage / "proposal_ranking_freeze.json"
    ranking_commit_lock = _verify_committed_file(
        root,
        ranking_path,
        label="PDS5 proposal ranking freeze",
    )
    ranking_freeze = json.loads(ranking_path.read_text(encoding="utf-8"))
    pds3b_manifest = _verify_manifest_files(pds3b_stage)
    pds4_manifest = _verify_manifest_files(pds4_stage)
    pds4b_manifest = _verify_manifest_files(pds4b_stage)
    upstream_manifest_hashes_before = {
        PDS3B_STAGE: hashlib.sha256(
            (pds3b_stage / "sha256_manifest.json").read_bytes()
        ).hexdigest(),
        PDS4_STAGE: hashlib.sha256(
            (pds4_stage / "sha256_manifest.json").read_bytes()
        ).hexdigest(),
        PDS4B_STAGE: hashlib.sha256(
            (pds4b_stage / "sha256_manifest.json").read_bytes()
        ).hexdigest(),
    }
    reconciliation = json.loads(
        (pds4_stage / "reconciliation_result.json").read_text(
            encoding="utf-8"
        )
    )
    pds4b_gate = json.loads(
        (pds4b_stage / "gate_result.json").read_text(encoding="utf-8")
    )
    if (
        reconciliation.get("simulation_run_count") != 0
        or reconciliation.get("new_seed_count") != 0
        or str(pds4b_gate.get("status", ""))
        != "terminal_operating_boundary_mapped"
    ):
        raise ValueError("PDS5 source decision evidence is incomplete")
    benchmark = build_same_budget_discovery_benchmark(
        cells=reconciliation["cells"],
        ranking_freeze=ranking_freeze,
        benefit_grid=validated["parameter_domains"][
            "benefit_per_success"
        ],
        cost_scale_grid=validated["parameter_domains"]["cost_scale"],
        discovery_contract=validated["same_budget_discovery"],
    )
    increment = _same_budget_increment_status(
        benchmark["method_summary"]
    )
    main_summary = next(
        row
        for row in benchmark["stratum_summary"]
        if row["stratum"] == "paper_main"
    )
    main_has_intervention = bool(
        int(main_summary["intervention_resolvable_region_count"]) > 0
    )
    gate_status = (
        "scoped_decision_rule_supported"
        if main_has_intervention
        else "no_robustly_economic_action"
    )
    source_lock = {
        "schema_version": "v15-production-design-pds5-source-lock-v1",
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "ranking_freeze_commit_lock": ranking_commit_lock,
        "ranking_freeze_manifest": ranking_manifest,
        "pds3b_manifest": pds3b_manifest,
        "pds4_manifest": pds4_manifest,
        "pds4b_manifest": pds4b_manifest,
        "pds4_consumed_fields": [
            "cells[].action_rows",
            "cells[].all_pairwise_intervals",
            "benefit_grid",
            "cost_scale_grid",
        ],
        "pds4_legacy_phase_labels_consumed": False,
        "pds4b_numeric_regions_recomputed": False,
        "input_mutation_count": 0,
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
    }
    discovery_payload = {
        "schema_version": (
            "v15-production-design-pds5-discovery-rows-v1"
        ),
        "analysis_role": benchmark["analysis_role"],
        "claim_scope": benchmark["claim_scope"],
        "primary_estimand": benchmark["primary_estimand"],
        "benefit_grid": benchmark["benefit_grid"],
        "cost_scale_grid": benchmark["cost_scale_grid"],
        "top_k_grid": benchmark["top_k_grid"],
        "verification_paths_per_action": benchmark[
            "verification_paths_per_action"
        ],
        "rows": benchmark["discovery_rows"],
    }
    method_payload = {
        "schema_version": (
            "v15-production-design-pds5-method-summary-v1"
        ),
        "method_rate_confidence_intervals_authorized": False,
        "method_summary": benchmark["method_summary"],
        "fixed_policy_rows": benchmark["fixed_policy_rows"],
        "proposal_aliases": benchmark["proposal_aliases"],
        "oracle_reference": benchmark["oracle_reference"],
        "excluded_equal_budget_comparators": benchmark[
            "excluded_equal_budget_comparators"
        ],
        "increment_classification": increment,
    }
    frontier_payload = {
        "schema_version": (
            "v15-production-design-pds5-economic-frontier-reuse-v1"
        ),
        "selection_rule": validated["decision_contract"]["selection_rule"],
        "stratum_summary": benchmark["stratum_summary"],
        "full_decision_rows": benchmark["full_decision_rows"],
        "pds4b_gate_status": str(pds4b_gate["status"]),
        "pds4b_numeric_regions_recomputed": False,
        "simulation_run_count": 0,
    }
    gate = {
        "schema_version": "v15-production-design-pds5-gate-v1",
        "stage": PDS5_STAGE,
        "status": gate_status,
        "increment_classification": increment,
        "paper_main_family": validated["same_budget_discovery"][
            "paper_main_family"
        ],
        "boundary_families": validated["same_budget_discovery"][
            "boundary_families"
        ],
        "transport_boundary_preserved": True,
        "broad_claim_blocked": True,
        "broad_model_superiority_claim_authorized": False,
        "full_action_certificate_only_at_k": 6,
        "all_rankings_converge_at_full_budget": True,
        "finite_difference_local_search_equal_budget_claim_allowed": False,
    }
    stage_result = {
        "schema_version": "v15-production-design-pds5-result-v1",
        "stage": PDS5_STAGE,
        "status": gate_status,
        "source_identity": identity,
        "contract_sha256": canonical_contract_sha256(validated),
        "ranking_freeze_sha256": benchmark["ranking_freeze_sha256"],
        "simulation_run_count": 0,
        "new_seed_count": 0,
        "fit_reexecution_count": 0,
        "new_training_fit_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "buffer_development_performed": False,
        "gate": gate,
    }
    pre_files = (
        "proposal_ranking_freeze.json",
        "ranking_source_lock.json",
        "pre_evaluation_gate.json",
        "pre_evaluation_summary.md",
    )
    _copy_pds3b_files(tracked_stage, stage_dir, pre_files)
    (stage_dir / "ranking_freeze_manifest.json").write_bytes(
        pre_manifest_bytes
    )
    _write_json(stage_dir / "source_lock.json", source_lock)
    _write_json(
        stage_dir / "same_budget_discovery_rows.json",
        discovery_payload,
    )
    _write_json(stage_dir / "method_summary.json", method_payload)
    _write_json(
        stage_dir / "economic_frontier_reuse_audit.json",
        frontier_payload,
    )
    _write_json(stage_dir / "gate_result.json", gate)
    _write_json(stage_dir / "stage_result.json", stage_result)
    main_counts = main_summary["full_final_decision_counts"]
    summary = [
        "# PDS5 Same-Budget Proposal Discovery Benchmark",
        "",
        f"- Status: `{gate_status}`",
        f"- Increment classification: `{increment['status']}`",
        "- New simulations / seeds / fits: `0 / 0 / 0`",
        (
            "- Estimand: `retrospective rank of the first full-contract "
            "admissible intervention`"
        ),
        (
            "- Online early stopping or partial-budget final action: "
            "`not authorized`"
        ),
        (
            "- Paper main: `terminal_machine`; transport cells remain a "
            "reported boundary stratum"
        ),
        f"- Main full-decision counts: `{main_counts}`",
        (
            "- Model superiority inference: `not authorized`; rates are "
            "finite-grid descriptive summaries without confidence intervals"
        ),
        (
            "- Finite-difference local search: `excluded from equal-budget "
            "claim because it lacks a frozen search operator and requires "
            "7x128 development action outcomes`"
        ),
        "- G5B/OA10/historical qualify-d1: `closed`",
    ]
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    final_files = (
        *pre_files,
        "ranking_freeze_manifest.json",
        "source_lock.json",
        "same_budget_discovery_rows.json",
        "method_summary.json",
        "economic_frontier_reuse_audit.json",
        "gate_result.json",
        "stage_result.json",
        "stage_summary.md",
    )
    _copy_pds3b_files(stage_dir, tracked_stage, final_files)
    _write_manifest(
        tracked_stage,
        final_files,
        schema_version="v15-production-design-pds5-final-manifest-v1",
    )
    _write_manifest(
        stage_dir,
        final_files,
        schema_version="v15-production-design-pds5-runtime-manifest-v1",
    )
    upstream_manifest_hashes_after = {
        stage: hashlib.sha256(
            (
                result_root
                / stage
                / "sha256_manifest.json"
            ).read_bytes()
        ).hexdigest()
        for stage in upstream_manifest_hashes_before
    }
    if upstream_manifest_hashes_after != upstream_manifest_hashes_before:
        raise RuntimeError("PDS5 mutated an upstream stage manifest")
    return stage_result


def run_pds3_risk_action_bridge(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    phase2_dir: str | Path,
    development_model_dir: str | Path,
    graph_protocol_path: str | Path,
    device: str = "cuda:0",
    path_count_per_cell: int = 16,
    worker_slots: int = 16,
) -> dict[str, Any]:
    """Run the preregistered 3x2 no-fit bridge and stop before anchors on fail."""

    from .full_state_graph_bank_runner import (
        generate_graph_kbe_bank,
        inspect_formal_process_exclusivity,
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_bridge import (
        build_exact_action_graph_state_bank,
        compare_proposal_to_paired_crn,
        score_actions_with_frozen_predictors,
    )

    validated = validate_production_design_contract(contract)
    contract_sha256 = canonical_contract_sha256(validated)
    compute = dict(validated["compute_contract"])
    runtime = resolve_pds3_small_wave_runtime(
        logical_cpu_count=int(compute["logical_cpu_count"]),
        outer_units=1,
        inner_workers_per_unit=int(worker_slots),
        native_threads=int(compute["native_threads"]),
    )
    count = int(path_count_per_cell)
    if count <= 0:
        raise ValueError("PDS3 small-wave path count must be positive")
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("PDS3 requires exclusive project execution")
    stage_dir = Path(output_root) / PDS3_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    predictors, model_audit = _load_pds3_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=Path(graph_protocol_path),
        device=str(device),
    )
    actions = production_design_bridge_actions()
    cases = (
        "mini_terminal_g",
        "mini_transport_agv",
        "mini_buffer_propagation",
    )
    path_seeds = (2026061911, 2026061912)
    paired_root = Path(phase2_dir)
    cell_results: list[dict[str, Any]] = []
    paired_index: list[dict[str, Any]] = []
    for case_id in cases:
        for replicate, base_seed in enumerate(path_seeds):
            cell_id = f"{case_id}__seed_{replicate}"
            bank_dir = stage_dir / "state_banks" / cell_id
            if (bank_dir / "sha256_manifest.json").is_file():
                bank_verification = verify_graph_kbe_bank_artifacts(bank_dir)
                metadata = json.loads(
                    (bank_dir / "run_metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
            else:
                generated = generate_graph_kbe_bank(
                    repo_root=root,
                    output_dir=bank_dir,
                    case_id=case_id,
                    replicate=replicate,
                    n_rep=count,
                    base_seed=base_seed,
                    worker_slots=int(worker_slots),
                    target_fractions=(0.2, 0.5, 0.8),
                    block_length=4,
                    require_clean_worktree=True,
                    phase="production_design_small_bridge",
                    evidence_partition="E1_pds3_small_wave",
                    tau_min=0.0,
                    doob_successor_mode="exact_event_csr",
                )
                bank_verification = dict(generated["verification"])
                metadata = dict(generated["metadata"])
            if (
                int(metadata["path_count"]) != count
                or int(metadata["worker_slots"]) != int(worker_slots)
                or int(metadata["native_threads_per_worker"]) != 1
                or str(metadata["source_commit"])
                != str(identity["source_commit"])
            ):
                raise ValueError("PDS3 small state-bank identity changed")
            params = _build_params_for_graph_bank(
                case_id=case_id,
                replicate=replicate,
                source_commit=str(identity["source_commit"]),
            )
            state_bank = build_exact_action_graph_state_bank(
                _load_graph_bank_path_tapes(bank_dir),
                params=params,
                actions=actions,
                max_paths=count,
                max_states_per_path=12,
            )
            proposal = score_actions_with_frozen_predictors(
                state_bank,
                actions,
                predictors,
            )
            paired_path = (
                paired_root
                / "raw"
                / case_id
                / f"seed_{replicate}"
                / "paired_crn_1000.json"
            )
            paired = load_phase2_paired_crn_rows(
                paired_path,
                actions,
            )
            comparison = compare_proposal_to_paired_crn(
                proposal["actions"],
                paired["paired_rows"],
            )
            cell = {
                "cell_id": cell_id,
                "case_id": case_id,
                "replicate": replicate,
                "state_bank": {
                    "identity_sha256": state_bank["identity_sha256"],
                    "path_count": state_bank["path_count"],
                    "state_count": state_bank["state_count"],
                    "action_context_sha256": state_bank[
                        "action_context_sha256"
                    ],
                    "raw_bank_manifest_sha256": bank_verification[
                        "manifest_sha256"
                    ],
                },
                "proposal": proposal,
                "comparison": comparison,
                "exact_successor_gate_passed": bool(
                    proposal["exact_successor_gate_passed"]
                ),
            }
            cell_results.append(cell)
            paired_index.append(
                {
                    "cell_id": cell_id,
                    **{
                        key: value
                        for key, value in paired.items()
                        if key != "paired_rows"
                    },
                }
            )

    gate = classify_pds3_small_wave(cell_results)
    stage_result = {
        "schema_version": "v15-production-design-pds3-result-v1",
        "stage": PDS3_STAGE,
        "status": gate["status"],
        "contract_sha256": contract_sha256,
        "source_identity": identity,
        "process_exclusivity_audit": process_audit,
        "runtime_contract": runtime,
        "small_wave": {
            "preregistered": True,
            "cases": list(cases),
            "replicates": [0, 1],
            "path_count_per_state_bank_cell": count,
            "paired_truth_paths_per_action": sorted(
                {int(row["n_pairs"]) for row in paired_index}
            ),
            "cells": cell_results,
        },
        "model_preflight": model_audit,
        "gate": gate,
        "fit_reexecution_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "decision_authorized": False,
        "missing_final_certificates": [
            "simultaneous_confidence_bound",
            "robust_pareto_frontier",
            "final_utility_lcb",
            "final_regret_certificate",
        ],
        "anchor_wave_started": False,
    }
    summary_lines = [
        "# PDS3 Frozen Risk-to-Action Small Bridge",
        "",
        f"- Status: `{gate['status']}`",
        f"- Cells: `{len(cell_results)}` (3 cases x 2 seeds)",
        f"- State-bank paths per cell: `{count}`",
        "- Paired uplift source: `existing paired CRN only`",
        "- Risk-model role: `proposal only`",
        "- Training fits: `0`",
        "- Historical qualify-d1: `not started`",
        "- G5/G5B/OA10: `closed`",
        f"- Anchor wave authorized: `{str(gate['anchor_wave_authorized']).lower()}`",
        f"- Next stage: `{gate['next_stage']}`",
        "",
        "No final action is authorized before cost, simultaneous confidence "
        "bounds, utility, robust Pareto, and regret certification.",
    ]
    serializable_cells = {
        "schema_version": "v15-production-design-pds3-small-wave-v1",
        "cells": cell_results,
    }
    _write_json(stage_dir / "small_wave_cells.json", serializable_cells)
    _write_json(stage_dir / "paired_truth_index.json", {
        "schema_version": "v15-production-design-pds3-paired-index-v1",
        "rows": paired_index,
    })
    _write_json(stage_dir / "model_preflight.json", model_audit)
    _write_json(stage_dir / "gate_result.json", gate)
    _write_json(stage_dir / "stage_result.json", stage_result)
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    _write_manifest(
        stage_dir,
        (
            "small_wave_cells.json",
            "paired_truth_index.json",
            "model_preflight.json",
            "gate_result.json",
            "stage_result.json",
            "stage_summary.md",
        ),
        schema_version="v15-production-design-pds3-manifest-v1",
    )
    return stage_result


def _verify_stage_summary_manifest(stage_dir: Path) -> dict[str, Any]:
    manifest_path = stage_dir / "sha256_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in manifest.get("files", ()):
        path = stage_dir / str(row["path"])
        data = path.read_bytes()
        if (
            len(data) != int(row["bytes"])
            or hashlib.sha256(data).hexdigest() != str(row["sha256"])
        ):
            raise ValueError(
                f"stage summary manifest mismatch: {row['path']}"
            )
    return {
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "verified_file_count": len(manifest.get("files", ())),
    }


def refresh_pds3_joined_action_reporting(
    *,
    pds3_dir: str | Path,
    phase2_dir: str | Path,
    reporting_source_commit: str,
) -> dict[str, Any]:
    """Add complete paired rows without changing any PDS3 score or gate."""

    from .production_design_bridge import (
        compare_proposal_to_paired_crn,
    )

    stage_dir = Path(pds3_dir)
    preflight = _verify_stage_summary_manifest(stage_dir)
    cells_path = stage_dir / "small_wave_cells.json"
    scientific_before = hashlib.sha256(
        cells_path.read_bytes()
    ).hexdigest()
    payload = json.loads(cells_path.read_text(encoding="utf-8"))
    cells = list(payload["cells"])
    actions = production_design_bridge_actions()
    paired_by_cell: dict[str, list[dict[str, Any]]] = {}
    paired_sources: dict[str, dict[str, Any]] = {}
    for cell in cells:
        cell_id = str(cell["cell_id"])
        paired = load_phase2_paired_crn_rows(
            Path(phase2_dir)
            / "raw"
            / str(cell["case_id"])
            / f"seed_{int(cell['replicate'])}"
            / "paired_crn_1000.json",
            actions,
        )
        comparison = compare_proposal_to_paired_crn(
            list(dict(cell["proposal"])["actions"]),
            paired["paired_rows"],
        )
        original = dict(cell["comparison"])
        comparable = {
            key: value
            for key, value in comparison.items()
            if key != "joined_action_rows"
        }
        if original != comparable:
            raise ValueError(
                f"PDS3 reporting repair changed scientific result: {cell_id}"
            )
        cell["comparison"] = comparison
        paired_by_cell[cell_id] = list(paired["paired_rows"])
        paired_sources[cell_id] = {
            key: value
            for key, value in paired.items()
            if key != "paired_rows"
        }
    repaired_payload = {**payload, "cells": cells}
    _write_json(cells_path, repaired_payload)
    scientific_after = hashlib.sha256(cells_path.read_bytes()).hexdigest()

    stage_result_path = stage_dir / "stage_result.json"
    stage_result = json.loads(
        stage_result_path.read_text(encoding="utf-8")
    )
    original_source_commit = str(
        dict(stage_result["source_identity"])["source_commit"]
    )
    stage_result["small_wave"]["cells"] = cells
    stage_result["derived_reporting_repair"] = {
        "status": "resolved_by_code_repair",
        "defect": (
            "per-action paired delta-p was used by metrics but omitted from "
            "the serialized joined action rows"
        ),
        "scientific_status_changed": False,
        "scientific_source_commit": original_source_commit,
        "reporting_source_commit": str(reporting_source_commit),
        "scientific_payload_sha256_before": scientific_before,
        "scientific_payload_sha256_after_joined_reporting": (
            scientific_after
        ),
    }
    _write_json(stage_result_path, stage_result)
    summary_path = stage_dir / "stage_summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    repair_line = (
        f"- Derived reporting repair: paired rows joined at "
        f"`{str(reporting_source_commit)}`; scientific status unchanged."
    )
    if repair_line not in summary:
        summary = summary.rstrip() + "\n" + repair_line + "\n"
        summary_path.write_text(summary, encoding="utf-8")
    _write_manifest(
        stage_dir,
        (
            "small_wave_cells.json",
            "paired_truth_index.json",
            "model_preflight.json",
            "gate_result.json",
            "stage_result.json",
            "stage_summary.md",
        ),
        schema_version="v15-production-design-pds3-manifest-v1",
    )
    return {
        "pre_repair_manifest": preflight,
        "scientific_payload_sha256_before": scientific_before,
        "scientific_payload_sha256_after": scientific_after,
        "cells": cells,
        "paired_rows_by_cell": paired_by_cell,
        "paired_sources": paired_sources,
        "scientific_source_commit": original_source_commit,
        "reporting_source_commit": str(reporting_source_commit),
    }


def run_pds6_root_cause_iteration(
    contract: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_root: str | Path,
    pds3_dir: str | Path,
    phase2_dir: str | Path,
    first_scientific_result_sha256: str,
    reproduced_scientific_result_sha256: str,
) -> dict[str, Any]:
    """Close the preserved PDS3 failure without training or new simulation."""

    from .full_state_graph_bank_runner import (
        resolve_git_identity,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_diagnostics import (
        close_pds3_negative_result,
    )

    validated = validate_production_design_contract(contract)
    contract_sha256 = canonical_contract_sha256(validated)
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=True)
    pds3_path = Path(pds3_dir)
    bank_verifications = {
        path.name: verify_graph_kbe_bank_artifacts(path)
        for path in sorted((pds3_path / "state_banks").iterdir())
        if path.is_dir()
    }
    if len(bank_verifications) != 6:
        raise ValueError("PDS6 requires all six verified PDS3 state banks")
    refreshed = refresh_pds3_joined_action_reporting(
        pds3_dir=pds3_path,
        phase2_dir=phase2_dir,
        reporting_source_commit=str(identity["source_commit"]),
    )
    first_sha = str(first_scientific_result_sha256).lower()
    reproduced_sha = str(reproduced_scientific_result_sha256).lower()
    if (
        refreshed["scientific_payload_sha256_before"]
        != reproduced_sha
    ):
        raise ValueError(
            "PDS6 input no longer matches reproduced scientific payload"
        )
    failed_cells = [
        cell
        for cell in refreshed["cells"]
        if str(dict(cell["comparison"])["status"]) == "bridge_failed"
    ]
    failed_ids = {str(cell["cell_id"]) for cell in failed_cells}
    ledger = close_pds3_negative_result(
        failed_cells,
        paired_rows_by_cell={
            cell_id: rows
            for cell_id, rows in refreshed[
                "paired_rows_by_cell"
            ].items()
            if cell_id in failed_ids
        },
        first_scientific_result_sha256=first_sha,
        reproduced_scientific_result_sha256=reproduced_sha,
    )
    ledger["reporting_contract_repair"] = {
        "terminal_state": "resolved_by_code_repair",
        "scientific_status_changed": False,
        "details": "complete paired delta-p rows are now serialized",
        "scientific_payload_sha256_after": refreshed[
            "scientific_payload_sha256_after"
        ],
    }
    ledger["source_identity"] = {
        "scientific_source_commit": refreshed[
            "scientific_source_commit"
        ],
        "diagnostic_source_commit": str(identity["source_commit"]),
        "source_tree_clean": True,
    }
    ledger["bank_verifications"] = bank_verifications

    stage_dir = Path(output_root) / PDS6_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    reproduction = {
        "schema_version": "v15-production-design-pds6-reproduction-v1",
        **ledger["reproduction"],
        "pds3_pre_repair_manifest": refreshed["pre_repair_manifest"],
        "verified_state_bank_count": len(bank_verifications),
        "reproduction_interpretation": (
            "scientific small_wave_cells payload was byte-identical; only "
            "volatile process PID/count fields differed in stage_result"
        ),
    }
    discriminating = {
        "schema_version": (
            "v15-production-design-pds6-discriminating-tests-v1"
        ),
        "tests": [
            {
                "cell_id": row["cell_id"],
                "classification": row["classification"],
                "minimal_contradiction": row["minimal_contradiction"],
                "weight_sweep": row["weight_sweep"],
            }
            for row in ledger["cell_diagnostics"]
        ],
    }
    joined = {
        "schema_version": "v15-production-design-pds6-joined-evidence-v1",
        "cells": [
            {
                "cell_id": row["cell_id"],
                "joined_action_rows": row["joined_action_rows"],
            }
            for row in ledger["cell_diagnostics"]
        ],
    }
    gate_result = {
        "schema_version": "v15-production-design-pds6-gate-v1",
        "stage": PDS6_STAGE,
        "status": "closed_by_claim_scope_revision",
        "pds3_bridge_authorized": False,
        "pds3_anchor_wave_authorized": False,
        "pds4_authorized": False,
        "final_action_authorized": False,
        "allowed_next_step": (
            "PDS7_claim_synthesis_or_new_preregistered_model_target"
        ),
    }
    stage_result = {
        "schema_version": "v15-production-design-pds6-result-v1",
        "stage": PDS6_STAGE,
        "status": ledger["status"],
        "terminal_state": ledger["terminal_state"],
        "contract_sha256": contract_sha256,
        "source_identity": identity,
        "pds3_scientific_source_commit": refreshed[
            "scientific_source_commit"
        ],
        "failed_cell_ids": ledger["failed_cell_ids"],
        "classifications": {
            row["cell_id"]: row["classification"]
            for row in ledger["cell_diagnostics"]
        },
        "reporting_contract_repair": ledger[
            "reporting_contract_repair"
        ],
        "claim_scope_revision": ledger["claim_scope_revision"],
        "fit_reexecution_count": 0,
        "new_paired_simulation_count": 0,
        "anchor_wave_started": False,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "final_action_authorized": False,
        "gate": gate_result,
    }
    summary_lines = [
        "# PDS6 PDS3 Negative-Result Closure",
        "",
        f"- Status: `{stage_result['status']}`",
        f"- Terminal state: `{stage_result['terminal_state']}`",
        "- Scientific reproduction: `byte-identical small_wave_cells`",
        "- terminal-G failure: `ridge-anchored mixture dilution`",
        "- buffer failure: `frozen target/support mismatch`",
        "- Reporting omission: `resolved_by_code_repair`",
        "- Scientific claim: `resolved_by_claim_scope_revision`",
        "- New training fits: `0`",
        "- New paired simulations: `0`",
        "- Anchors: `not started`",
        "- G5/G5B/OA10 and historical qualify-d1: `closed`",
        "- Final action: `not authorized`",
    ]
    _write_json(stage_dir / "hypothesis_ledger.json", ledger)
    _write_json(stage_dir / "reproduction_certificate.json", reproduction)
    _write_json(
        stage_dir / "discriminating_weight_sweep.json",
        discriminating,
    )
    _write_json(stage_dir / "joined_action_evidence.json", joined)
    _write_json(stage_dir / "gate_result.json", gate_result)
    _write_json(stage_dir / "stage_result.json", stage_result)
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    _write_manifest(
        stage_dir,
        (
            "hypothesis_ledger.json",
            "reproduction_certificate.json",
            "discriminating_weight_sweep.json",
            "joined_action_evidence.json",
            "gate_result.json",
            "stage_result.json",
            "stage_summary.md",
        ),
        schema_version="v15-production-design-pds6-manifest-v1",
    )
    return stage_result


def run_pds2_exact_small_system(
    contract: Mapping[str, Any],
    *,
    output_root: str | Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run the no-fit exact pathwise audit and write its evidence bundle."""

    validated = validate_production_design_contract(contract)
    contract_sha256 = canonical_contract_sha256(validated)
    base_config = get_base_config(smoke=bool(smoke))
    anchors = build_anchor_regimes(base_config)
    pairs = build_coupled_monotonicity_pairs(base_config)
    audit = audit_pathwise_intuition(pairs)

    stage_dir = Path(output_root) / PDS2_STAGE
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_result = {
        "schema_version": "v15-production-design-pds2-result-v1",
        "stage": PDS2_STAGE,
        "status": audit["status"],
        "contract_sha256": contract_sha256,
        "smoke": bool(smoke),
        "anchor_regime_ids": list(anchors),
        "path_ids": list(audit["path_ids"]),
        "fit_reexecution_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "audit": audit,
    }
    accepted = audit["status"] in _ACCEPTED_PDS2_STATUSES
    gate_result = {
        "schema_version": "v15-production-design-pds2-gate-v1",
        "stage": PDS2_STAGE,
        "status": "passed" if accepted else "blocked",
        "observed_audit_status": audit["status"],
        "pds3_authorized": accepted,
        "requirements": {
            "simulator_or_coupling_violations_zero": not audit["violations"],
            "counterexamples_have_mechanism_evidence": all(
                row.get("classification") == "policy_response_mechanism"
                and row.get("first_event_divergence")
                and row.get("mechanism_trace")
                for row in audit["counterexamples"]
            ),
            "independent_partition_remained_closed": True,
        },
    }
    summary_lines = [
        "# PDS2 Exact Small-System Audit",
        "",
        f"- Status: `{audit['status']}`",
        f"- Contract SHA-256: `{contract_sha256}`",
        f"- Anchor regimes: `{len(anchors)}`",
        f"- Coupled pairs: `{len(audit['pair_results'])}`",
        f"- Violations: `{len(audit['violations'])}`",
        f"- Scoped counterexamples: `{len(audit['counterexamples'])}`",
        "- Training fits: `0`",
        "- Historical qualify-d1: `not started`",
        "- G5/G5B/OA10: `closed`",
        "",
        "This E0 result validates only the frozen conditional replay contract.",
    ]

    _write_json(stage_dir / "exact_pathwise_audit.json", audit)
    _write_json(stage_dir / "gate_result.json", gate_result)
    _write_json(stage_dir / "stage_result.json", stage_result)
    (stage_dir / "stage_summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    _write_manifest(
        stage_dir,
        (
            "exact_pathwise_audit.json",
            "gate_result.json",
            "stage_result.json",
            "stage_summary.md",
        ),
    )
    return stage_result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a frozen V15 production-design stage."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument(
        "--output-root",
        default=RUNTIME_ROOT,
    )
    parser.add_argument(
        "--resume-root",
        default=None,
    )
    parser.add_argument(
        "--tracked-root",
        default=TRACKED_ROOT,
    )
    parser.add_argument(
        "--mode",
        choices=(
            "audit-baseline-risk",
            "scout",
            "freeze-scoped-set",
            "verify-scoped",
            "freeze-baseline-rankings",
            "evaluate-baselines",
        ),
    )
    parser.add_argument("--paired-paths", type=int)
    parser.add_argument(
        "--axes-from-scoped-freeze",
        action="store_true",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument(
        "--phase2-dir",
        default=(
            "artifacts/results/current/"
            "phase02_controlled_baseline_action_audit"
        ),
    )
    parser.add_argument(
        "--development-model-dir",
        default=(
            "artifacts/runs/v15_t0/full_state_graph_kbe/"
            "development/model_selection_v3"
        ),
    )
    parser.add_argument(
        "--graph-protocol",
        default="configs/full_state_graph_kbe_preregistration.json",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--path-count-per-cell", type=int, default=16)
    parser.add_argument("--worker-slots", type=int, default=16)
    parser.add_argument(
        "--pds3-dir",
        default=(
            "artifacts/runs/main/production_design_law_mapping/"
            "PDS3_risk_action_bridge"
        ),
    )
    parser.add_argument("--first-scientific-result-sha256")
    parser.add_argument("--reproduced-scientific-result-sha256")
    parser.add_argument("--source-commit")
    parser.add_argument("--stop-decision-commit")
    parser.add_argument(
        "--evidence-root",
        default=TRACKED_ROOT,
    )
    parser.add_argument(
        "--plan-path",
        default=(
            "docs/superpowers/plans/"
            "2026-07-27-v15-production-design-risk-action-"
            "sensitivity-closure-plan.md"
        ),
    )
    parser.add_argument(
        "--pds0-dir",
        default=(
            "artifacts/results/current/production_design_law_mapping/"
            "PDS0_evidence_lock"
        ),
    )
    parser.add_argument(
        "--g5-seed-manifest",
        default=(
            "artifacts/runs/main/full_state_graph_kbe/validation/"
            "bank_n7900_seed2026110001/seed_manifest.json"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    contract = json.loads(
        Path(args.config).read_text(encoding="utf-8")
    )
    if str(args.stage) == PDS2_STAGE:
        result = run_pds2_exact_small_system(
            contract,
            output_root=args.output_root,
            smoke=bool(args.smoke),
        )
        accepted = result["status"] in _ACCEPTED_PDS2_STATUSES
    elif str(args.stage) == PDS3_STAGE:
        if bool(args.smoke):
            raise ValueError("PDS3 uses the frozen 3x2 small wave, not smoke")
        root = Path(args.repo_root).resolve()

        def rooted(value: str) -> Path:
            path = Path(value)
            return path if path.is_absolute() else root / path

        result = run_pds3_risk_action_bridge(
            contract,
            repo_root=root,
            output_root=rooted(args.output_root),
            phase2_dir=rooted(args.phase2_dir),
            development_model_dir=rooted(args.development_model_dir),
            graph_protocol_path=rooted(args.graph_protocol),
            device=str(args.device),
            path_count_per_cell=int(args.path_count_per_cell),
            worker_slots=int(args.worker_slots),
        )
        accepted = result["status"] != "bridge_failed"
    elif str(args.stage) == PDS3B_STAGE:
        if not args.mode:
            raise ValueError("PDS3B requires an explicit --mode")
        root = Path(args.repo_root).resolve()

        def rooted(value: str | None) -> Path:
            if value is None:
                raise ValueError("required PDS3B path is absent")
            path = Path(value)
            return path if path.is_absolute() else root / path

        run_root = rooted(args.resume_root or args.output_root)
        tracked_root = rooted(args.tracked_root)
        if args.mode == "audit-baseline-risk":
            result = run_pds3b_baseline_risk_audit(
                contract,
                repo_root=root,
                output_root=run_root,
                pds3_dir=rooted(args.pds3_dir),
                development_model_dir=rooted(
                    args.development_model_dir
                ),
                graph_protocol_path=rooted(args.graph_protocol),
                device=str(args.device),
            )
        elif args.mode == "scout":
            result = run_pds3b_development_scout(
                contract,
                repo_root=root,
                output_root=run_root,
                plan_path=rooted(args.plan_path),
                pds0_dir=rooted(args.pds0_dir),
                pds3_dir=rooted(args.pds3_dir),
                phase2_dir=rooted(args.phase2_dir),
                g5_seed_manifest_path=rooted(args.g5_seed_manifest),
                development_model_dir=rooted(
                    args.development_model_dir
                ),
                graph_protocol_path=rooted(args.graph_protocol),
                device=str(args.device),
                paired_paths=int(args.paired_paths or 128),
                worker_slots=int(args.worker_slots),
            )
        elif args.mode == "freeze-scoped-set":
            result = freeze_pds3b_scoped_set(
                contract,
                output_root=run_root,
                tracked_root=tracked_root,
            )
        elif args.mode == "verify-scoped":
            result = run_pds3b_scoped_verification(
                contract,
                repo_root=root,
                output_root=run_root,
                tracked_root=tracked_root,
                paired_paths=int(args.paired_paths or 512),
                worker_slots=int(args.worker_slots),
            )
        else:
            raise ValueError(f"unsupported PDS3B mode={args.mode!r}")
        accepted = True
    elif str(args.stage) == PDS4_STAGE:
        root = Path(args.repo_root).resolve()

        def rooted(value: str | None) -> Path:
            if value is None:
                raise ValueError("required PDS4 path is absent")
            path = Path(value)
            return path if path.is_absolute() else root / path

        result = run_pds4_machine_agv_boundary_map(
            contract,
            repo_root=root,
            output_root=rooted(args.resume_root or args.output_root),
            tracked_root=rooted(args.tracked_root),
        )
        accepted = (
            result["status"] == "machine_agv_decision_logic_reconciled"
        )
    elif str(args.stage) == PDS4B_STAGE:
        if args.axes_from_scoped_freeze is not True:
            raise ValueError(
                "PDS4B requires --axes-from-scoped-freeze"
            )
        root = Path(args.repo_root).resolve()

        def rooted(value: str | None) -> Path:
            if value is None:
                raise ValueError("required PDS4B path is absent")
            path = Path(value)
            return path if path.is_absolute() else root / path

        result = run_pds4b_operating_sensitivity_boundary_map(
            contract,
            repo_root=root,
            output_root=rooted(args.resume_root or args.output_root),
            tracked_root=rooted(args.tracked_root),
        )
        accepted = (
            result["status"] == "terminal_operating_boundary_mapped"
        )
    elif str(args.stage) == PDS5_STAGE:
        if args.mode not in {
            "freeze-baseline-rankings",
            "evaluate-baselines",
        }:
            raise ValueError(
                "PDS5 requires --mode freeze-baseline-rankings or "
                "evaluate-baselines"
            )
        root = Path(args.repo_root).resolve()

        def rooted(value: str | None) -> Path:
            if value is None:
                raise ValueError("required PDS5 path is absent")
            path = Path(value)
            return path if path.is_absolute() else root / path

        if args.mode == "freeze-baseline-rankings":
            result = run_pds5_ranking_freeze(
                contract,
                repo_root=root,
                output_root=rooted(args.resume_root or args.output_root),
                tracked_root=rooted(args.tracked_root),
            )
            accepted = (
                result["status"]
                == "same_budget_rankings_frozen_before_evaluation"
            )
        else:
            result = run_pds5_same_budget_discovery_benchmark(
                contract,
                repo_root=root,
                output_root=rooted(args.resume_root or args.output_root),
                tracked_root=rooted(args.tracked_root),
            )
            accepted = result["status"] in {
                "scoped_decision_rule_supported",
                "no_robustly_economic_action",
            }
    elif str(args.stage) == PDS6_STAGE:
        root = Path(args.repo_root).resolve()

        def rooted(value: str) -> Path:
            path = Path(value)
            return path if path.is_absolute() else root / path

        if (
            not args.first_scientific_result_sha256
            or not args.reproduced_scientific_result_sha256
        ):
            raise ValueError(
                "PDS6 requires both scientific reproduction hashes"
            )
        result = run_pds6_root_cause_iteration(
            contract,
            repo_root=root,
            output_root=rooted(args.output_root),
            pds3_dir=rooted(args.pds3_dir),
            phase2_dir=rooted(args.phase2_dir),
            first_scientific_result_sha256=str(
                args.first_scientific_result_sha256
            ),
            reproduced_scientific_result_sha256=str(
                args.reproduced_scientific_result_sha256
            ),
        )
        accepted = (
            result["status"] == "pds3_negative_result_closed"
        )
    elif str(args.stage) == PDS7_STAGE:
        root = Path(args.repo_root).resolve()

        def rooted(value: str) -> Path:
            path = Path(value)
            return path if path.is_absolute() else root / path

        if not args.source_commit or not args.stop_decision_commit:
            raise ValueError(
                "PDS7 requires --source-commit and "
                "--stop-decision-commit"
            )
        result = run_pds7_claim_synthesis(
            contract,
            evidence_root=rooted(args.evidence_root),
            output_root=rooted(args.output_root),
            source_commit=str(args.source_commit),
            stop_decision_commit=str(args.stop_decision_commit),
        )
        accepted = result["status"] == "claim_synthesis_frozen"
    else:
        raise ValueError(
            f"unsupported implemented production-design stage={args.stage!r}"
        )
    print(
        json.dumps(
            {
                "stage": result["stage"],
                "status": result["status"],
                "fit_reexecution_count": result["fit_reexecution_count"],
            },
            sort_keys=True,
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
