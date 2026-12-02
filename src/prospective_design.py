"""Prospective, model-first engineering design protocol for .

The module freezes a finite resource-action grammar, a full factorial case
design, seed namespaces, and a fixed-look precision budget before formal
paired-CRN outcomes are generated.  Completeness is always relative to the
declared synthetic engineering grammar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta

from .engineering_action_catalog import (
    build_engineering_action_catalog,
    canonical_sha256,
)

PROTOCOL_SCHEMA_VERSION = "prospective-engineering-design-protocol-v1"
FREEZE_SCHEMA_VERSION = "prospective-engineering-design-freeze-v1"
PHYSICAL_CELL_COUNT = 4
ANALYSIS_CONTEXT_COUNT = 8
PROPOSAL_SEED_ROOT = 202_620_000_000
TRUTH_SEED_ROOT = 202_621_000_000
SEED_STRIDE = 10_000

EXPECTED_ACTION_IDS = [
    "no_action",
    "g_machine_plus_1",
    "agv_plus_1",
    "g_input_buffer_plus_2",
    "g_input_buffer_plus_4",
    "d_output_buffer_plus_2",
    "g_machine_plus_1_and_agv_plus_1",
    "g_machine_plus_1_and_g_input_buffer_plus_2",
]

_FORBIDDEN_DESIGN_KEY_FRAGMENTS = (
    "observed",
    "outcome",
    "success",
    "delta_p",
    "utility",
    "regret",
    "proposal_score",
    "paired_crn",
    "verification_result",
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_vector_sha256(values: Sequence[int]) -> str:
    vector = np.asarray([int(value) for value in values], dtype="<i8")
    return hashlib.sha256(vector.tobytes()).hexdigest()


def _reject_outcome_dependent_fields(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _FORBIDDEN_DESIGN_KEY_FRAGMENTS):
                raise ValueError(
                    f"prospective design contains outcome-dependent field {path}.{raw_key}"
                )
            _reject_outcome_dependent_fields(nested, path=f"{path}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_outcome_dependent_fields(nested, path=f"{path}[{index}]")


def _protocol_path(protocol: Mapping[str, Any], repo_root: Path) -> Path:
    source = str(protocol["action_catalog"]["source_spec_path"])
    path = (repo_root / source).resolve()
    try:
        path.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise ValueError(
            "action catalog source must stay inside the repository"
        ) from exc
    return path


def proposal_seed(context_index: int, pair_index: int) -> int:
    context = int(context_index)
    pair = int(pair_index)
    if context < 0 or pair < 1:
        raise ValueError("proposal seed indices must be nonnegative/one-based")
    return PROPOSAL_SEED_ROOT + SEED_STRIDE * context + pair


def truth_seed(physical_cell_index: int, pair_index: int) -> int:
    cell = int(physical_cell_index)
    pair = int(pair_index)
    if cell < 0 or pair < 1:
        raise ValueError("truth seed indices must be nonnegative/one-based")
    return TRUTH_SEED_ROOT + SEED_STRIDE * cell + pair


def build_prospective_action_catalog(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    action_contract = dict(protocol.get("action_catalog", {}))
    spec_path = _protocol_path(protocol, root)
    if not spec_path.is_file():
        raise FileNotFoundError(spec_path)
    expected_file_hash = str(action_contract.get("source_spec_file_sha256", ""))
    if _file_sha256(spec_path) != expected_file_hash:
        raise ValueError("engineering grammar file SHA-256 differs from the freeze")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    catalog = build_engineering_action_catalog(
        spec["expected_baseline_resources"],
        spec,
        variant_id=str(action_contract.get("variant_id", "")),
    )
    expected_ids = [
        str(value) for value in action_contract.get("expected_action_ids", ())
    ]
    if catalog["action_ids"] != expected_ids or expected_ids != EXPECTED_ACTION_IDS:
        raise ValueError(
            "prospective action support differs from the frozen eight actions"
        )
    if catalog["max_bundle_order"] != 2 or len(catalog["actions"]) != 8:
        raise ValueError("prospective action catalog cardinality changed")
    return catalog


def _physical_factor_levels(
    protocol: Mapping[str, Any],
) -> tuple[list[float], list[float]]:
    case_design = dict(protocol.get("case_design", {}))
    factors = list(case_design.get("physical_factors", ()))
    if [str(row.get("factor_id", "")) for row in factors] != [
        "g_process_time_multiplier",
        "transport_time_multiplier",
    ]:
        raise ValueError("prospective physical factors changed")
    process_levels = [float(value) for value in factors[0].get("levels", ())]
    transport_levels = [float(value) for value in factors[1].get("levels", ())]
    if process_levels != [1.0, 1.10] or transport_levels != [1.0, 1.15]:
        raise ValueError("prospective physical factor levels changed")
    return process_levels, transport_levels


def _factor_token(prefix: str, value: float) -> str:
    return f"{prefix}_{round(float(value) * 100):03d}"


def build_physical_factorial_cells(
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build all four physical cells without consulting any result."""

    from configs.small_case_common import build_small_case

    case_design = dict(protocol.get("case_design", {}))
    if (
        str(case_design.get("base_case_id", "")) != "mini_terminal_g"
        or str(case_design.get("base_profile", "")) != "validation"
        or int(case_design.get("base_replicate", 0)) != -1
        or str(case_design.get("physical_factorial", "")) != "full_2_by_2_cartesian"
    ):
        raise ValueError("prospective base case or factorial contract changed")
    process_levels, transport_levels = _physical_factor_levels(protocol)
    rows: list[dict[str, Any]] = []
    for cell_index, (process_multiplier, transport_multiplier) in enumerate(
        product(process_levels, transport_levels)
    ):
        config = build_small_case(
            "mini_terminal_g",
            profile="validation",
            replicate=-1,
            due_shift_min=0.0,
        )
        for by_stage in config["products"]["proc_time_normal_min"].values():
            if "G" in by_stage:
                by_stage["G"] = [
                    float(value) * process_multiplier for value in by_stage["G"]
                ]
        layout = config["layout"]
        layout["speed_m_per_min"] = (
            float(layout["speed_m_per_min"]) / transport_multiplier
        )
        layout["load_min"] = float(layout["load_min"]) * transport_multiplier
        layout["unload_min"] = float(layout["unload_min"]) * transport_multiplier
        physical_cell_id = "__".join(
            (
                _factor_token("gproc", process_multiplier),
                _factor_token("transport", transport_multiplier),
            )
        )
        config["case_id"] = physical_cell_id
        config.setdefault("runtime_report", {})["prospective_engineering_design"] = {
            "physical_cell_id": physical_cell_id,
            "physical_cell_index": cell_index,
            "g_process_time_multiplier": process_multiplier,
            "transport_time_multiplier": transport_multiplier,
            "due_shift_min": 0.0,
            "factorial_preregistered": True,
        }
        config.setdefault("case_options_resolved", {})["due_shift_min"] = 0.0
        rows.append(
            {
                "physical_cell_id": physical_cell_id,
                "physical_cell_index": cell_index,
                "g_process_time_multiplier": process_multiplier,
                "transport_time_multiplier": transport_multiplier,
                "due_shift_min": 0.0,
                "factorial_preregistered": True,
                "config": config,
                "config_sha256": canonical_sha256(config),
            }
        )
    if len(rows) != PHYSICAL_CELL_COUNT:
        raise RuntimeError("prospective physical factorial must contain four cells")
    return rows


def _deadline_token(due_shift_min: float) -> str:
    value = float(due_shift_min)
    if value == 0.0:
        return "due_0"
    if value < 0.0:
        return f"due_m{abs(int(value))}"
    return f"due_p{int(value)}"


def build_analysis_contexts(
    protocol: Mapping[str, Any],
    *,
    physical_cells: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cross four physical cells with two fixed delivery thresholds."""

    cells = (
        build_physical_factorial_cells(protocol)
        if physical_cells is None
        else [deepcopy(dict(row)) for row in physical_cells]
    )
    due_shifts = [
        float(value)
        for value in dict(protocol.get("case_design", {})).get(
            "deadline_contexts_min", ()
        )
    ]
    if due_shifts != [0.0, -8.0] or len(cells) != PHYSICAL_CELL_COUNT:
        raise ValueError("prospective deadline contexts or physical cells changed")
    contexts: list[dict[str, Any]] = []
    for physical in cells:
        for due_shift in due_shifts:
            context_index = len(contexts)
            context_id = f"{physical['physical_cell_id']}__{_deadline_token(due_shift)}"
            proposal_config = deepcopy(dict(physical["config"]))
            proposal_config["case_id"] = context_id
            proposal_config["demand"]["due_base_min"] = {
                str(key): float(value) + due_shift
                for key, value in proposal_config["demand"]["due_base_min"].items()
            }
            proposal_config.setdefault("case_options_resolved", {})["due_shift_min"] = (
                due_shift
            )
            proposal_config.setdefault("runtime_report", {})[
                "prospective_engineering_design"
            ]["analysis_context_id"] = context_id
            proposal_config["runtime_report"]["prospective_engineering_design"][
                "due_shift_min"
            ] = due_shift
            contexts.append(
                {
                    "analysis_context_id": context_id,
                    "analysis_context_index": context_index,
                    "physical_cell_id": str(physical["physical_cell_id"]),
                    "physical_cell_index": int(physical["physical_cell_index"]),
                    "physical_config_sha256": str(physical["config_sha256"]),
                    "g_process_time_multiplier": float(
                        physical["g_process_time_multiplier"]
                    ),
                    "transport_time_multiplier": float(
                        physical["transport_time_multiplier"]
                    ),
                    "due_shift_min": due_shift,
                    "truth_source": "same_physical_trace_deadline_recensoring",
                    "additional_truth_simulation_count": 0,
                    "proposal_config": proposal_config,
                    "proposal_config_sha256": canonical_sha256(proposal_config),
                }
            )
    if len(contexts) != ANALYSIS_CONTEXT_COUNT:
        raise RuntimeError("prospective analysis must contain eight contexts")
    return contexts


def _clopper_pearson(
    count: int, n: int, *, interval_alpha: float
) -> tuple[float, float]:
    lower = (
        0.0
        if count == 0
        else float(beta.ppf(interval_alpha / 2.0, count, n - count + 1))
    )
    upper = (
        1.0
        if count == n
        else float(beta.ppf(1.0 - interval_alpha / 2.0, count + 1, n - count))
    )
    return lower, upper


def build_precision_budget(protocol: Mapping[str, Any]) -> dict[str, Any]:
    sampling = dict(protocol.get("sampling", {}))
    n_pairs = int(sampling.get("truth_pairs_per_action_cell", 0))
    contexts = int(sampling.get("simultaneous_analysis_context_count", 0))
    candidates = int(sampling.get("planned_non_no_action_count", 0))
    family_alpha = float(sampling.get("family_alpha", math.nan))
    target = float(sampling.get("all_tie_width_target", math.nan))
    if (
        n_pairs != 1024
        or contexts != ANALYSIS_CONTEXT_COUNT
        or candidates != 7
        or family_alpha != 0.05
        or not math.isfinite(target)
        or target <= 0.0
    ):
        raise ValueError("prospective precision budget changed")
    cell_family_alpha = family_alpha / contexts
    component_interval_alpha = cell_family_alpha / (2.0 * candidates)
    zero_upper = _clopper_pearson(
        0,
        n_pairs,
        interval_alpha=component_interval_alpha,
    )[1]
    all_tie_width = 2.0 * zero_upper
    half = n_pairs // 2
    half_interval = _clopper_pearson(
        half,
        n_pairs,
        interval_alpha=component_interval_alpha,
    )
    balanced_width = 2.0 * (half_interval[1] - half_interval[0])
    if all_tie_width >= target:
        raise ValueError("fixed sample size misses the preregistered all-tie target")
    return {
        "schema_version": "prospective-engineering-precision-budget-v1",
        "n_pairs": n_pairs,
        "analysis_context_count": contexts,
        "non_no_action_count": candidates,
        "global_family_alpha": family_alpha,
        "cell_family_alpha": cell_family_alpha,
        "component_interval_alpha": component_interval_alpha,
        "all_tie_width_target": target,
        "all_tie_simultaneous_interval_width": all_tie_width,
        "balanced_discordance_reference_width": balanced_width,
        "worst_case_width_guarantee_claimed": False,
        "unresolved_result_allowed": True,
        "sample_size_role": (
            "fixed_sparse-discordance_resolution_budget_not_universal_regret_guarantee"
        ),
    }


def validate_prospective_protocol(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    if not isinstance(protocol, Mapping):
        raise TypeError("prospective protocol must be a mapping")
    value = deepcopy(dict(protocol))
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("prospective protocol schema version differs")
    if value.get("status") != "prospective_protocol_frozen_before_outcomes":
        raise ValueError("prospective protocol status differs")
    chronology = dict(value.get("chronology", {}))
    required_chronology = {
        "formal_outcomes_opened": False,
        "formal_truth_stage_must_follow_committed_protocol": True,
        "proposal_rankings_must_be_committed_before_truth": True,
        "post_outcome_retuning_allowed": False,
        "cell_replacement_allowed": False,
        "adaptive_sample_size_allowed": False,
        "failed_and_unresolved_cells_retained": True,
    }
    if chronology != required_chronology:
        raise ValueError("prospective chronology contract changed")
    predictor = dict(value.get("frozen_predictor", {}))
    expected_predictor = {
        "model_family": "ridge_anchored_full_state_graph_KBE",
        "selected_candidate": "G2_KBE_1",
        "model_identity_sha256": (
            "0c33fefc9a469935ebe448cc668490795c123cb9c234fc518528c30d67e46fb5"
        ),
        "development_manifest_sha256": (
            "e57f19276334a3603d32eeb4cb4cc446093881a442829ed157be96faabf95a38"
        ),
        "training_data_provenance_sha256": (
            "2c0da0bd98afaf3feee2e651d3b14615316d90f7fe4066028e5be7d6469cbf51"
        ),
        "predictor_identities": {
            "G2_KBE_1": (
                "selected_ensemble:"
                "fe1740d74d27b06dad5ccbd4d895146b9cf5d697f6fac9eeda543b6f4fe5ff5a"
            ),
            "projected_ridge": (
                "projected_ridge.json:"
                "9514c444f2e383c89902bf19b1f811f6164ac17ef97ef33f009a1af76bd4aca2"
            ),
        },
        "graph_protocol_path": "configs/full_state_graph_kbe_preregistration.json",
        "graph_protocol_file_sha256": (
            "46d15d33d2ef4176e7ddab412df7aa662fd9ce8ea74c271dae82867ce82a761e"
        ),
        "fit_reexecution_allowed": False,
        "weight_retuning_allowed": False,
        "validation_outcomes_may_be_reopened": False,
    }
    if predictor != expected_predictor:
        raise ValueError("frozen predictor identity contract changed")
    graph_protocol_path = Path(repo_root).resolve() / predictor["graph_protocol_path"]
    if (
        not graph_protocol_path.is_file()
        or _file_sha256(graph_protocol_path) != predictor["graph_protocol_file_sha256"]
    ):
        raise ValueError("frozen graph protocol file SHA-256 differs")
    _reject_outcome_dependent_fields(
        value.get("action_catalog", {}), path="action_catalog"
    )
    _reject_outcome_dependent_fields(value.get("case_design", {}), path="case_design")
    scope = dict(value.get("scope", {}))
    if (
        scope.get("global_engineering_feasible_domain_complete") is not False
        or scope.get("real_plant_feasibility_verified") is not False
        or scope.get("broad_topology_generalization_authorized") is not False
    ):
        raise ValueError("prospective claim boundary changed")
    catalog = build_prospective_action_catalog(value, repo_root=repo_root)
    cells = build_physical_factorial_cells(value)
    contexts = build_analysis_contexts(value, physical_cells=cells)
    precision = build_precision_budget(value)
    sampling = dict(value.get("sampling", {}))
    if (
        int(sampling.get("proposal_paths_per_context", 0)) != 32
        or str(sampling.get("proposal_seed_formula", ""))
        != "202620000000 + 10000*context_index + pair_index"
        or str(sampling.get("truth_seed_formula", ""))
        != "202621000000 + 10000*physical_cell_index + pair_index"
        or int(sampling.get("pair_index_origin", 0)) != 1
        or int(sampling.get("fixed_look_count", 0)) != 1
    ):
        raise ValueError("prospective seed or fixed-look contract changed")
    runtime = dict(value.get("runtime", {}))
    expected_runtime = {
        "logical_cpu_count": 56,
        "outer_physical_cells": 3,
        "inner_workers_per_cell": 16,
        "native_threads_per_worker": 1,
        "reserved_logical_cpus": 8,
        "gpu_device": "cuda:0",
    }
    if runtime != expected_runtime:
        raise ValueError("prospective runtime contract changed")
    proposal_seeds = {
        proposal_seed(context_index, pair_index)
        for context_index in range(len(contexts))
        for pair_index in range(1, int(sampling["proposal_paths_per_context"]) + 1)
    }
    truth_seeds = {
        truth_seed(cell_index, pair_index)
        for cell_index in range(len(cells))
        for pair_index in range(1, int(sampling["truth_pairs_per_action_cell"]) + 1)
    }
    if (
        len(proposal_seeds) != len(contexts) * 32
        or len(truth_seeds) != len(cells) * 1024
        or proposal_seeds & truth_seeds
    ):
        raise ValueError("prospective seed namespaces collide")
    if catalog["positive_action_count"] != precision["non_no_action_count"]:
        raise ValueError("catalog and precision action counts differ")
    return value


def build_protocol_freeze(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    validated = validate_prospective_protocol(protocol, repo_root=repo_root)
    root = Path(repo_root).resolve()
    catalog = build_prospective_action_catalog(validated, repo_root=root)
    cells = build_physical_factorial_cells(validated)
    contexts = build_analysis_contexts(validated, physical_cells=cells)
    sampling = dict(validated["sampling"])
    proposal_count = int(sampling["proposal_paths_per_context"])
    truth_count = int(sampling["truth_pairs_per_action_cell"])
    proposal_vectors = []
    for row in contexts:
        seeds = [
            proposal_seed(int(row["analysis_context_index"]), pair_index)
            for pair_index in range(1, proposal_count + 1)
        ]
        proposal_vectors.append(
            {
                "analysis_context_id": row["analysis_context_id"],
                "seeds": seeds,
                "seed_vector_sha256": _seed_vector_sha256(seeds),
            }
        )
    truth_vectors = []
    for row in cells:
        seeds = [
            truth_seed(int(row["physical_cell_index"]), pair_index)
            for pair_index in range(1, truth_count + 1)
        ]
        truth_vectors.append(
            {
                "physical_cell_id": row["physical_cell_id"],
                "seeds": seeds,
                "seed_vector_sha256": _seed_vector_sha256(seeds),
            }
        )
    freeze = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "prospective_protocol_frozen_before_outcomes",
        "formal_outcomes_opened": False,
        "formal_result_fields": [],
        "protocol_sha256": canonical_sha256(validated),
        "engineering_grammar_file_sha256": _file_sha256(
            _protocol_path(validated, root)
        ),
        "action_catalog_sha256": catalog["catalog_sha256"],
        "action_count": len(catalog["actions"]),
        "actions": deepcopy(catalog["actions"]),
        "physical_cell_count": len(cells),
        "physical_cells": cells,
        "analysis_context_count": len(contexts),
        "analysis_contexts": contexts,
        "proposal_seed_vectors": proposal_vectors,
        "truth_seed_vectors": truth_vectors,
        "precision_budget": build_precision_budget(validated),
        "frozen_predictor": deepcopy(validated["frozen_predictor"]),
        "estimands": deepcopy(validated["estimands"]),
        "runtime": deepcopy(validated["runtime"]),
        "chronology": deepcopy(validated["chronology"]),
        "claim_boundary": deepcopy(validated["scope"]),
    }
    freeze["freeze_identity_sha256"] = canonical_sha256(freeze)
    return freeze


def write_protocol_freeze(
    protocol_path: str | Path,
    *,
    repo_root: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    source = Path(protocol_path)
    protocol = json.loads(source.read_text(encoding="utf-8"))
    freeze = build_protocol_freeze(protocol, repo_root=repo_root)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            freeze, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    return freeze


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze the prospective engineering-design protocol"
    )
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    freeze = write_protocol_freeze(
        args.protocol,
        repo_root=args.repo_root,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "status": freeze["status"],
                "freeze_identity_sha256": freeze["freeze_identity_sha256"],
                "action_count": freeze["action_count"],
                "physical_cell_count": freeze["physical_cell_count"],
                "analysis_context_count": freeze["analysis_context_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
