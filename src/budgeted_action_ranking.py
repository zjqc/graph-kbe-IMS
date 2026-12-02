"""Outcome-disciplined protocol and metrics for the 52-action budgeted study.

The module owns the finite-catalog freeze, development/confirmation split,
proposal-only rankings, nested-budget metrics, runtime-profile selection, and
iteration guards.  It deliberately does not run simulation or load paired
truth while constructing proposals.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, spearmanr

from .compute_profile import select_cpu_worker_budget
from .engineering_action_catalog import (
    build_engineering_action_catalog,
    canonical_sha256,
)
from .prospective_design import (
    build_analysis_contexts,
    build_physical_factorial_cells,
    validate_prospective_protocol,
)

PROTOCOL_SCHEMA_VERSION = "budgeted-action-ranking-protocol-v1"
FREEZE_SCHEMA_VERSION = "budgeted-action-ranking-freeze-v1"
METHOD_FREEZE_SCHEMA_VERSION = "budgeted-action-method-freeze-v1"
EPSILON_COST_METHOD_ID = "G2_KBE_1_epsilon_cost_025"
SAFETY_GUARDED_METHOD_ID = "G2_KBE_1_epsilon_cost_safety"
PILOT_PENDING_STATUS = "protocol_pilot_pending_before_52_action_outcomes"
RUNTIME_SELECTED_STATUS = "protocol_runtime_selected_before_52_action_outcomes"
PARTITION_IDS = ("development", "confirmation")
PRIMARY_METRIC_IDS = (
    "oracle_top5_recall_at_10",
    "ndcg_at_10",
    "selected_action_uplift_regret",
)
_HEX = set("0123456789abcdef")
_PROPOSAL_FORBIDDEN_KEY_FRAGMENTS = (
    "paired_crn",
    "paired_delta",
    "truth",
    "delta_p",
    "success_hat",
    "observed_outcome",
    "utility",
    "regret",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in _HEX for character in digest):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _sequence(value: Any, *, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    return value


def _repo_file(
    repo_root: Path,
    relative_text: str,
    expected_sha256: str,
) -> Path:
    path = (repo_root / relative_text).resolve()
    try:
        path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError("protocol source path escapes the repository") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    if _file_sha256(path) != _require_sha256(
        expected_sha256,
        name=f"{relative_text} file identity",
    ):
        raise ValueError(f"protocol source file hash differs: {relative_text}")
    return path


def _budget_key(value: float) -> str:
    return format(float(value), ".12g")


def _integer_buffer_increments(
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, list[int]]:
    result = {"buffer_in_G": [], "buffer_out_D": []}
    for action in actions:
        if str(action.get("action_kind", "")) != "atomic":
            continue
        apply = dict(action.get("apply", {}))
        if set(apply) == {"buffer_in_capacity"}:
            values = dict(apply["buffer_in_capacity"])
            if set(values) == {"G"}:
                result["buffer_in_G"].append(int(values["G"]))
        if set(apply) == {"buffer_out_capacity"}:
            values = dict(apply["buffer_out_capacity"])
            if set(values) == {"D"}:
                result["buffer_out_D"].append(int(values["D"]))
    return {
        key: sorted(set(values))
        for key, values in result.items()
    }


def compile_budgeted_ranking_catalog(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Compile and authenticate the unchanged catalog 52-action catalog."""

    value = _mapping(protocol, name="budgeted ranking protocol")
    root = Path(repo_root).resolve()
    sources = _mapping(value.get("sources"), name="protocol sources")
    catalog_path = _repo_file(
        root,
        str(sources.get("catalog_spec_path", "")),
        str(sources.get("catalog_spec_file_sha256", "")),
    )
    spec = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog = build_engineering_action_catalog(
        spec["expected_baseline_resources"],
        spec,
        variant_id=str(sources.get("catalog_variant_id", "")),
    )
    contract = _mapping(value.get("catalog"), name="catalog contract")
    expected_count = int(contract.get("expected_action_count", -1))
    if len(catalog["actions"]) != expected_count:
        raise ValueError("compiled action count differs from the protocol contract")
    if expected_count > int(contract.get("maximum_action_count", -1)):
        raise ValueError("compiled action count exceeds the protocol maximum")
    if catalog["catalog_sha256"] != str(
        contract.get("expected_catalog_sha256", "")
    ):
        raise ValueError("catalog semantic hash differs from catalog")
    if catalog["grammar_sha256"] != str(
        contract.get("expected_grammar_sha256", "")
    ):
        raise ValueError("catalog grammar hash differs from catalog")
    levels = [float(value) for value in contract.get("budget_levels", ())]
    expected_counts = [
        int(value) for value in contract.get("expected_budget_action_counts", ())
    ]
    observed_counts = [
        int(catalog["budget_level_action_counts"][_budget_key(level)])
        for level in levels
    ]
    if observed_counts != expected_counts:
        raise ValueError("budget action counts differ from catalog")
    if int(catalog["max_bundle_order"]) != int(
        contract.get("maximum_changed_opportunities", -1)
    ):
        raise ValueError("maximum changed-opportunity count differs from catalog")
    expected_buffers = {
        str(key): [int(item) for item in values]
        for key, values in _mapping(
            contract.get("integer_buffer_increments"),
            name="integer buffer increments",
        ).items()
    }
    if _integer_buffer_increments(catalog["actions"]) != expected_buffers:
        raise ValueError("integer buffer increments differ from catalog")
    return catalog


def _partition_seed(
    root: int,
    stride: int,
    unit_index: int,
    pair_index: int,
) -> int:
    if int(pair_index) < 1 or int(unit_index) < 0:
        raise ValueError("seed indices must be nonnegative and one-based")
    return int(root) + int(stride) * int(unit_index) + int(pair_index)


def _build_partitions(
    protocol: Mapping[str, Any],
    *,
    physical_cells: Sequence[Mapping[str, Any]],
    contexts: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    contract = _mapping(protocol.get("partitions"), name="partition contract")
    stride = int(contract.get("seed_stride", 0))
    if stride <= 0 or int(contract.get("pair_index_origin", 0)) != 1:
        raise ValueError("partition seed stride or pair origin differs")
    expected_deadlines = [0.0, -8.0]
    if [float(value) for value in contract.get("deadline_contexts_min", ())] != (
        expected_deadlines
    ):
        raise ValueError("partition deadline contexts differ")
    cells_by_id = {
        str(row["physical_cell_id"]): deepcopy(dict(row))
        for row in physical_cells
    }
    context_rows = [deepcopy(dict(row)) for row in contexts]
    output: dict[str, dict[str, Any]] = {}
    observed_cell_ids: set[str] = set()
    all_seed_values: list[set[int]] = []
    for partition_id in PARTITION_IDS:
        source = _mapping(contract.get(partition_id), name=f"{partition_id} partition")
        cell_ids = [str(value) for value in source.get("physical_cell_ids", ())]
        if len(cell_ids) != 2 or len(set(cell_ids)) != 2:
            raise ValueError("each protocol partition requires two physical cells")
        if any(cell_id not in cells_by_id for cell_id in cell_ids):
            raise ValueError("partition references an unknown physical cell")
        if observed_cell_ids.intersection(cell_ids):
            raise ValueError("development and confirmation cells must be disjoint")
        observed_cell_ids.update(cell_ids)
        partition_cells = [cells_by_id[cell_id] for cell_id in cell_ids]
        partition_contexts = [
            row for row in context_rows if str(row["physical_cell_id"]) in cell_ids
        ]
        partition_contexts.sort(key=lambda row: int(row["analysis_context_index"]))
        if len(partition_contexts) != 4:
            raise ValueError("each partition must contain four analysis contexts")
        proposal_count = int(source.get("proposal_paths_per_context", 0))
        truth_count = int(source.get("truth_pairs_per_action_cell", 0))
        if proposal_count != 64:
            raise ValueError("protocol proposal path count must remain 64")
        expected_truth_count = 512 if partition_id == "development" else 1024
        if truth_count != expected_truth_count:
            raise ValueError(f"{partition_id} truth pair count differs")
        proposal_root = int(source.get("proposal_seed_root", 0))
        truth_root = int(source.get("truth_seed_root", 0))
        proposal_vectors = []
        proposal_flat: list[int] = []
        for context in partition_contexts:
            values = [
                _partition_seed(
                    proposal_root,
                    stride,
                    int(context["analysis_context_index"]),
                    pair_index,
                )
                for pair_index in range(1, proposal_count + 1)
            ]
            proposal_flat.extend(values)
            proposal_vectors.append(
                {
                    "analysis_context_id": context["analysis_context_id"],
                    "seeds": values,
                    "seed_vector_sha256": hashlib.sha256(
                        np.asarray(values, dtype="<i8").tobytes()
                    ).hexdigest(),
                }
            )
        truth_vectors = []
        truth_flat: list[int] = []
        for cell in partition_cells:
            values = [
                _partition_seed(
                    truth_root,
                    stride,
                    int(cell["physical_cell_index"]),
                    pair_index,
                )
                for pair_index in range(1, truth_count + 1)
            ]
            truth_flat.extend(values)
            truth_vectors.append(
                {
                    "physical_cell_id": cell["physical_cell_id"],
                    "seeds": values,
                    "seed_vector_sha256": hashlib.sha256(
                        np.asarray(values, dtype="<i8").tobytes()
                    ).hexdigest(),
                }
            )
        if len(set(proposal_flat)) != len(proposal_flat):
            raise ValueError("proposal seed vector contains collisions")
        if len(set(truth_flat)) != len(truth_flat):
            raise ValueError("truth seed vector contains collisions")
        all_seed_values.extend((set(proposal_flat), set(truth_flat)))
        output[partition_id] = {
            "role": str(source.get("role", "")),
            "physical_cell_ids": cell_ids,
            "physical_cells": partition_cells,
            "analysis_context_count": len(partition_contexts),
            "analysis_contexts": partition_contexts,
            "proposal_paths_per_context": proposal_count,
            "truth_pairs_per_action_cell": truth_count,
            "proposal_seed_vectors": proposal_vectors,
            "truth_seed_vectors": truth_vectors,
            "proposal_seeds": proposal_flat,
            "truth_seeds": truth_flat,
        }
    if observed_cell_ids != set(cells_by_id):
        raise ValueError("protocol partitions must cover the complete four-cell factorial")
    for index, left in enumerate(all_seed_values):
        for right in all_seed_values[index + 1 :]:
            if left.intersection(right):
                raise ValueError("protocol seed namespaces must be disjoint")
    return output


def _validate_chronology(protocol: Mapping[str, Any]) -> None:
    chronology = _mapping(protocol.get("chronology"), name="chronology")
    required = {
        "large_catalog_proposal_outcomes_opened": False,
        "large_catalog_truth_outcomes_opened": False,
        "runtime_calibration_must_precede_development_truth": True,
        "proposal_artifact_must_be_committed_before_partition_truth": True,
        "development_iteration_may_use_development_truth": True,
        "confirmation_truth_may_change_method": False,
        "confirmation_fixed_look_count": 1,
        "adaptive_confirmation_sample_size_allowed": False,
        "failed_and_unresolved_results_retained": True,
    }
    if dict(chronology) != required:
        raise ValueError("confirmation chronology or one-look boundary differs")


def _candidate_truth_plans(protocol: Mapping[str, Any]) -> list[dict[str, int]]:
    runtime = _mapping(protocol.get("runtime"), name="runtime")
    hardware = _mapping(runtime.get("hardware"), name="runtime hardware")
    if (
        int(hardware.get("logical_cpu_count", 0)) != 56
        or int(hardware.get("physical_core_count", 0)) != 28
        or abs(float(hardware.get("ram_total_gib", 0.0)) - 127.25) > 1e-9
        or str(hardware.get("gpu_device", "")) != "cuda:0"
    ):
        raise ValueError("audited remote hardware contract differs")
    if int(runtime.get("native_threads_per_worker", 0)) != 1:
        raise ValueError("truth workers require one native numerical thread")
    pilot = _mapping(runtime.get("truth_pilot"), name="truth pilot")
    plans = []
    for row in _sequence(pilot.get("candidate_plans"), name="candidate plans"):
        value = _mapping(row, name="candidate plan")
        plan = {
            "worker_slots": int(value.get("worker_slots", 0)),
            "outer_action_units": int(value.get("outer_action_units", 0)),
            "inner_workers_per_unit": int(value.get("inner_workers_per_unit", 0)),
        }
        if (
            plan["worker_slots"] <= 0
            or plan["outer_action_units"] <= 0
            or plan["inner_workers_per_unit"] <= 0
            or plan["outer_action_units"] * plan["inner_workers_per_unit"]
            != plan["worker_slots"]
        ):
            raise ValueError("truth candidate worker arithmetic differs")
        plans.append(plan)
    if [row["worker_slots"] for row in plans] != [28, 42, 48, 52]:
        raise ValueError("truth worker candidates differ from the protocol freeze")
    if int(pilot.get("measured_repeats_per_candidate", 0)) != 3:
        raise ValueError("truth pilot must keep three measured repeats")
    if int(pilot.get("warmup_repeats_per_candidate", 0)) != 1:
        raise ValueError("truth pilot must keep one warm-up repeat")
    if int(pilot.get("pilot_pairs_per_action", 0)) != 128:
        raise ValueError("truth pilot workload differs")
    if int(pilot.get("pilot_seed_root", 0)) != 202629000000:
        raise ValueError("truth pilot seed namespace differs")
    if len(list(pilot.get("pilot_action_ids", ()))) != 6:
        raise ValueError("truth pilot action workload differs")
    if pilot.get("confirmation_outcomes_forbidden") is not True:
        raise ValueError("confirmation outcomes must be forbidden from tuning")
    return plans


def validate_budgeted_ranking_protocol(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Validate all protocol scientific and compute fields before outcomes."""

    value = deepcopy(dict(_mapping(protocol, name="budgeted ranking protocol")))
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("budgeted ranking protocol schema differs")
    status = str(value.get("status", ""))
    if status not in {PILOT_PENDING_STATUS, RUNTIME_SELECTED_STATUS}:
        raise ValueError("budgeted ranking protocol status differs")
    _validate_chronology(value)
    root = Path(repo_root).resolve()
    sources = _mapping(value.get("sources"), name="protocol sources")
    case_path = _repo_file(
        root,
        str(sources.get("case_protocol_path", "")),
        str(sources.get("case_protocol_file_sha256", "")),
    )
    _repo_file(
        root,
        str(sources.get("graph_protocol_path", "")),
        str(sources.get("graph_protocol_file_sha256", "")),
    )
    case_protocol = json.loads(case_path.read_text(encoding="utf-8"))
    validate_prospective_protocol(case_protocol, repo_root=root)
    compile_budgeted_ranking_catalog(value, repo_root=root)
    metrics = _mapping(value.get("metrics"), name="metrics")
    if tuple(metrics.get("primary_metric_ids", ())) != PRIMARY_METRIC_IDS:
        raise ValueError("protocol primary metrics differ")
    if (
        int(metrics.get("oracle_top_k", 0)) != 5
        or int(metrics.get("proposal_top_k", 0)) != 10
        or str(metrics.get("macro_average_unit", ""))
        != "partition_context_by_budget"
    ):
        raise ValueError("protocol top-k or averaging contract differs")
    methods = _mapping(value.get("methods"), name="methods")
    if (
        str(methods.get("primary_method_id", "")) != "G2_KBE_1"
        or int(methods.get("random_permutation_replicates", 0)) != 1000
        or int(methods.get("training_fit_count", -1)) != 0
        or str(methods.get("bundle_scoring", ""))
        != "exact_transformed_state_not_atomic_score_addition"
    ):
        raise ValueError("protocol method contract differs")
    scope = _mapping(value.get("scope"), name="scope")
    if (
        scope.get("complete_only_within_declared_budgeted_synthetic_grammar")
        is not True
        or scope.get("global_engineering_feasible_domain_complete") is not False
        or scope.get("real_plant_feasibility_verified") is not False
        or scope.get("simulator_replacement_claimed") is not False
        or scope.get("confirmation_contexts_historically_untouched_claimed")
        is not False
    ):
        raise ValueError("protocol claim boundary differs")
    plans = _candidate_truth_plans(value)
    pilot = _mapping(
        _mapping(value.get("runtime"), name="runtime").get("truth_pilot"),
        name="truth pilot",
    )
    if status == PILOT_PENDING_STATUS:
        if pilot.get("status") != "pilot_pending":
            raise ValueError("pilot-pending protocol contains selected runtime")
        if pilot.get("selected_plan") is not None or pilot.get(
            "selection_evidence"
        ) is not None:
            raise ValueError("pilot-pending protocol must not contain selection")
    else:
        if pilot.get("status") != "selected_before_52_action_outcomes":
            raise ValueError("selected runtime status differs")
        selected = dict(_mapping(pilot.get("selected_plan"), name="selected plan"))
        if selected not in plans:
            raise ValueError("selected truth plan is not a candidate")
        evidence = _mapping(pilot.get("selection_evidence"), name="selection evidence")
        if evidence.get("result_identity_verified") is not True:
            raise ValueError("selected runtime lacks exact result identity")
        if (
            int(evidence.get("measured_repeats_per_candidate", 0)) != 3
            or evidence.get("all_result_identities_equal") is not True
            or evidence.get("confirmation_outcomes_used") is not False
        ):
            raise ValueError("selected runtime evidence boundary differs")
        _repo_file(
            root,
            str(evidence.get("selected_profile_path", "")),
            str(evidence.get("selected_profile_sha256", "")),
        )
        _repo_file(
            root,
            str(evidence.get("pilot_summary_path", "")),
            str(evidence.get("pilot_summary_sha256", "")),
        )
    return value


def build_budgeted_ranking_freeze(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Build the complete zero-large-catalog-outcome protocol freeze."""

    value = validate_budgeted_ranking_protocol(protocol, repo_root=repo_root)
    root = Path(repo_root).resolve()
    catalog = compile_budgeted_ranking_catalog(value, repo_root=root)
    sources = dict(value["sources"])
    case_protocol = json.loads(
        (root / sources["case_protocol_path"]).read_text(encoding="utf-8")
    )
    cells = build_physical_factorial_cells(case_protocol)
    contexts = build_analysis_contexts(case_protocol, physical_cells=cells)
    partitions = _build_partitions(
        value,
        physical_cells=cells,
        contexts=contexts,
    )
    freeze = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": value["status"],
        "formal_proposal_authorized": value["status"] == RUNTIME_SELECTED_STATUS,
        "formal_truth_authorized": False,
        "action_count": len(catalog["actions"]),
        "action_ids": list(catalog["action_ids"]),
        "actions": deepcopy(catalog["actions"]),
        "catalog_sha256": catalog["catalog_sha256"],
        "grammar_sha256": catalog["grammar_sha256"],
        "budget_level_action_counts": deepcopy(
            catalog["budget_level_action_counts"]
        ),
        "integer_buffer_increments": _integer_buffer_increments(
            catalog["actions"]
        ),
        "partitions": partitions,
        "primary_metric_ids": list(PRIMARY_METRIC_IDS),
        "confirmation_fixed_look_count": int(
            value["chronology"]["confirmation_fixed_look_count"]
        ),
        "training_fit_count": int(value["methods"]["training_fit_count"]),
        "candidate_truth_worker_plans": _candidate_truth_plans(value),
        "selected_truth_worker_plan": deepcopy(
            value["runtime"]["truth_pilot"]["selected_plan"]
        ),
        "frozen_predictor": deepcopy(value["frozen_predictor"]),
        "metrics": deepcopy(value["metrics"]),
        "methods": deepcopy(value["methods"]),
        "chronology": deepcopy(value["chronology"]),
        "runtime_capture": deepcopy(value["runtime_capture"]),
        "development_iteration_policy": deepcopy(
            value["development_iteration_policy"]
        ),
        "claim_boundary": deepcopy(value["scope"]),
        "protocol_sha256": canonical_sha256(value),
    }
    freeze["freeze_identity_sha256"] = canonical_sha256(freeze)
    return freeze


def verify_budgeted_ranking_freeze(
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the self-authenticated protocol freeze without reading outcomes."""

    value = deepcopy(dict(_mapping(freeze, name="budgeted ranking freeze")))
    identity = str(value.pop("freeze_identity_sha256", ""))
    if not identity or canonical_sha256(value) != identity:
        raise ValueError("budgeted ranking freeze identity differs")
    value["freeze_identity_sha256"] = identity
    if (
        value.get("schema_version") != FREEZE_SCHEMA_VERSION
        or int(value.get("action_count", 0)) != 52
        or value.get("formal_truth_authorized") is not False
        or tuple(value.get("primary_metric_ids", ())) != PRIMARY_METRIC_IDS
        or int(value.get("confirmation_fixed_look_count", 0)) != 1
        or int(value.get("training_fit_count", -1)) != 0
    ):
        raise ValueError("budgeted ranking freeze contract differs")
    actions = canonicalize_budgeted_actions(
        value.get("actions", ()),
        canonical_action_ids=value.get("action_ids", ()),
    )
    if len(actions) != 52:
        raise ValueError("budgeted ranking freeze action support differs")
    return value


def write_budgeted_ranking_freeze(
    protocol_path: str | Path,
    *,
    repo_root: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Write a deterministic protocol freeze from its protocol JSON."""

    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    freeze = build_budgeted_ranking_freeze(protocol, repo_root=repo_root)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            freeze,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return freeze


def canonicalize_budgeted_actions(
    actions: Sequence[Mapping[str, Any]],
    *,
    canonical_action_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate exact support and restore the authenticated catalog order."""

    by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="action")))
        action_id = str(action.get("action_id", ""))
        if not action_id or action_id in by_id:
            raise ValueError("actions require unique nonempty IDs")
        cost = float(action.get("cost", math.nan))
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("action cost must be finite and nonnegative")
        if not isinstance(action.get("apply", {}), Mapping):
            raise TypeError("action apply payload must be a mapping")
        action["cost"] = cost
        action["apply"] = deepcopy(dict(action.get("apply", {})))
        by_id[action_id] = action
    expected = [str(value) for value in canonical_action_ids]
    if set(by_id) != set(expected) or len(by_id) != len(expected):
        raise ValueError("action support differs from the canonical catalog")
    return [by_id[action_id] for action_id in expected]


def _reject_proposal_outcomes(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _PROPOSAL_FORBIDDEN_KEY_FRAGMENTS):
                raise ValueError(
                    f"proposal payload contains outcome-dependent field {path}.{raw_key}"
                )
            _reject_proposal_outcomes(nested, path=f"{path}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_proposal_outcomes(nested, path=f"{path}[{index}]")


def _structural_bottleneck_score(
    context: Mapping[str, Any],
    action: Mapping[str, Any],
) -> float:
    apply = dict(action.get("apply", {}))
    process_high = float(context.get("g_process_time_multiplier", 1.0)) > 1.0 + 1e-12
    transport_high = (
        float(context.get("transport_time_multiplier", 1.0)) > 1.0 + 1e-12
    )
    action_id = str(action["action_id"])
    if not process_high and not transport_high:
        return 1.0 if action_id == "no_action" else -float(action["cost"])
    machine = int(dict(apply.get("machines_per_stage", {})).get("G", 0))
    agv = int(apply.get("agv_count", 0))
    buffer_in = int(dict(apply.get("buffer_in_capacity", {})).get("G", 0))
    buffer_out = int(dict(apply.get("buffer_out_capacity", {})).get("D", 0))
    return float(
        (4.0 * min(machine, 1) + 0.25 * min(buffer_in, 4) / 4.0)
        * int(process_high)
        + (4.0 * min(agv, 1) + 0.25 * min(buffer_out, 2) / 2.0)
        * int(transport_high)
        - 1e-6 * float(action["cost"])
    )


def _stable_random_score(seed: int, context_id: str, action_id: str) -> float:
    digest = hashlib.sha256(
        f"{int(seed)}|{context_id}|{action_id}".encode()
    ).digest()
    return float(int.from_bytes(digest[:8], "big") / 2**64)


def build_seeded_random_ranking(
    actions: Sequence[Mapping[str, Any]],
    *,
    context_id: str,
    seed: int,
) -> list[str]:
    """Return an order-invariant deterministic random comparator ranking."""

    rows = []
    observed: set[str] = set()
    for raw in actions:
        row = _mapping(raw, name="random comparator action")
        action_id = str(row.get("action_id", ""))
        cost = float(row.get("cost", math.nan))
        if (
            not action_id
            or action_id in observed
            or not math.isfinite(cost)
            or cost < 0.0
        ):
            raise ValueError("random comparator actions are invalid")
        observed.add(action_id)
        rows.append((action_id, cost))
    identity = str(context_id).strip()
    if not identity or not rows:
        raise ValueError("random comparator requires actions and context")
    return [
        action_id
        for action_id, _cost in sorted(
            rows,
            key=lambda row: (
                -_stable_random_score(int(seed), identity, row[0]),
                row[1],
                row[0],
            ),
        )
    ]


def build_budgeted_proposal_rankings(
    *,
    context: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    proposal_rows: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Build deterministic proposal-only rankings for all frozen methods."""

    _reject_proposal_outcomes(proposal_rows, path="proposal_rows")
    catalog_ids = [
        str(action["action_id"])
        for action in compile_budgeted_ranking_catalog(
            protocol,
            repo_root=Path(__file__).resolve().parents[1],
        )["actions"]
    ]
    canonical_actions = canonicalize_budgeted_actions(
        actions,
        canonical_action_ids=catalog_ids,
    )
    rows_by_id: dict[str, dict[str, Any]] = {}
    for raw in proposal_rows:
        row = deepcopy(dict(_mapping(raw, name="proposal row")))
        action_id = str(row.get("action_id", ""))
        if not action_id or action_id in rows_by_id:
            raise ValueError("proposal rows require unique action IDs")
        rows_by_id[action_id] = row
    if set(rows_by_id) != set(catalog_ids):
        raise ValueError("proposal rows and canonical action support differ")
    context_id = str(context.get("analysis_context_id", "")).strip()
    if not context_id:
        raise ValueError("proposal context requires an identity")
    methods = _mapping(protocol.get("methods"), name="method contract")
    random_seed = int(methods.get("random_seed_root", 0))
    scores: dict[str, dict[str, float]] = {
        "G2_KBE_1": {},
        "structural_bottleneck": {},
        "G2_score_per_cost": {},
        "projected_ridge": {},
        "seeded_random": {},
    }
    for action in canonical_actions:
        action_id = str(action["action_id"])
        proposal_scores = _mapping(
            rows_by_id[action_id].get("proposal_scores"),
            name="proposal scores",
        )
        g2 = float(proposal_scores.get("G2_KBE_1", math.nan))
        ridge = float(proposal_scores.get("projected_ridge", math.nan))
        if not math.isfinite(g2) or not math.isfinite(ridge):
            raise ValueError("proposal scores must be finite")
        cost = float(action["cost"])
        scores["G2_KBE_1"][action_id] = g2
        scores["projected_ridge"][action_id] = ridge
        scores["G2_score_per_cost"][action_id] = (
            g2 if action_id == "no_action" else g2 / cost
        )
        scores["structural_bottleneck"][action_id] = _structural_bottleneck_score(
            context,
            action,
        )
        scores["seeded_random"][action_id] = _stable_random_score(
            random_seed,
            context_id,
            action_id,
        )
    action_by_id = {str(row["action_id"]): row for row in canonical_actions}
    method_order = [
        str(methods["primary_method_id"]),
        *[str(value) for value in methods["deterministic_comparator_ids"]],
        str(methods["random_comparator_id"]),
    ]
    if method_order != list(scores):
        raise ValueError("proposal method IDs differ from the implementation")
    return {
        method_id: sorted(
            catalog_ids,
            key=lambda action_id: (
                -float(scores[method_id][action_id]),
                float(action_by_id[action_id]["cost"]),
                action_id,
            ),
        )
        for method_id in method_order
    }


def build_epsilon_cost_budget_rankings(
    *,
    actions: Sequence[Mapping[str, Any]],
    proposal_rows: Sequence[Mapping[str, Any]],
    budget_levels: Sequence[float],
    epsilon_fraction: float,
) -> dict[str, list[str]]:
    """Rerank proposal-near-ties by cost inside each declared budget.

    The highest raw G2 action remains first for every budget.  Subsequent
    actions are selected greedily: candidates inside ``epsilon_fraction`` of
    the admissible G2 score range below the current maximum form one practical
    score band, and the lowest-cost candidate in that band is emitted first.
    No outcome-bearing field is accepted.
    """

    _reject_proposal_outcomes(proposal_rows, path="proposal_rows")
    epsilon = float(epsilon_fraction)
    if not math.isfinite(epsilon) or not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon fraction must be finite and strictly between zero and one")
    action_by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="epsilon-cost action")))
        action_id = str(action.get("action_id", ""))
        cost = float(action.get("cost", math.nan))
        if (
            not action_id
            or action_id in action_by_id
            or not math.isfinite(cost)
            or cost < 0.0
        ):
            raise ValueError("epsilon-cost actions require unique IDs and finite costs")
        action["cost"] = cost
        action_by_id[action_id] = action
    if not action_by_id or "no_action" not in action_by_id:
        raise ValueError("epsilon-cost ranking requires a no_action candidate")
    g2_by_id: dict[str, float] = {}
    for raw in proposal_rows:
        row = _mapping(raw, name="epsilon-cost proposal row")
        action_id = str(row.get("action_id", ""))
        scores = _mapping(row.get("proposal_scores"), name="proposal scores")
        score = float(scores.get("G2_KBE_1", math.nan))
        if (
            not action_id
            or action_id in g2_by_id
            or not math.isfinite(score)
        ):
            raise ValueError("epsilon-cost proposal rows require unique finite G2 scores")
        g2_by_id[action_id] = score
    if set(g2_by_id) != set(action_by_id):
        raise ValueError("epsilon-cost action and proposal support differ")

    budgets = [float(value) for value in budget_levels]
    if (
        not budgets
        or any(not math.isfinite(value) or value < 0.0 for value in budgets)
        or budgets != sorted(set(budgets))
    ):
        raise ValueError("epsilon-cost budget levels must be finite, unique, and increasing")

    def raw_order(action_ids: Iterable[str]) -> list[str]:
        return sorted(
            action_ids,
            key=lambda action_id: (
                -g2_by_id[action_id],
                action_by_id[action_id]["cost"],
                action_id,
            ),
        )

    output: dict[str, list[str]] = {}
    previous: set[str] = set()
    all_ids = set(action_by_id)
    for budget in budgets:
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        if "no_action" not in admissible or not previous.issubset(admissible):
            raise ValueError("epsilon-cost budget supports must be nested")
        previous = admissible
        baseline = raw_order(admissible)
        score_range = max(g2_by_id[action_id] for action_id in admissible) - min(
            g2_by_id[action_id] for action_id in admissible
        )
        width = max(1e-15, epsilon * score_range)
        remaining = set(admissible)
        band_order: list[str] = []
        while remaining:
            current_max = max(g2_by_id[action_id] for action_id in remaining)
            band = [
                action_id
                for action_id in remaining
                if g2_by_id[action_id] >= current_max - width - 1e-15
            ]
            selected = min(
                band,
                key=lambda action_id: (
                    action_by_id[action_id]["cost"],
                    action_id,
                ),
            )
            band_order.append(selected)
            remaining.remove(selected)
        top = baseline[0]
        admissible_order = [top, *[value for value in band_order if value != top]]
        complete_order = [*admissible_order, *raw_order(all_ids - admissible)]
        if len(complete_order) != len(all_ids) or set(complete_order) != all_ids:
            raise RuntimeError("epsilon-cost ranking lost action support")
        output[_budget_key(budget)] = complete_order
    return output


def build_safety_guarded_budget_rankings(
    *,
    context: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    proposal_rows: Sequence[Mapping[str, Any]],
    budget_levels: Sequence[float],
    epsilon_fraction: float,
    shortlist_size: int,
) -> dict[str, list[str]]:
    """Add an OOD tight-deadline safety guard to epsilon-cost rankings.

    The guard is active only for a tightened due date, an OOD admissible set,
    and budgets no larger than the largest atomic capacity-action cost.  When
    no capacity action is affordable it abstains to ``no_action`` and exposes
    D-side atomic buffers next.  Once capacity is affordable it preserves the
    epsilon-cost top action and guarantees the no-action, D-side, machine, and
    AGV atomic alternatives inside the declared shortlist.
    """

    _reject_proposal_outcomes(proposal_rows, path="proposal_rows")
    context_id = str(context.get("analysis_context_id", "")).strip()
    due_shift = float(context.get("due_shift_min", math.nan))
    limit = int(shortlist_size)
    if not context_id or not math.isfinite(due_shift):
        raise ValueError("safety-guarded ranking requires a finite context")
    if limit <= 0:
        raise ValueError("safety shortlist size must be positive")
    action_by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="safety action")))
        action_id = str(action.get("action_id", ""))
        cost = float(action.get("cost", math.nan))
        apply = action.get("apply")
        if (
            not action_id
            or action_id in action_by_id
            or not math.isfinite(cost)
            or cost < 0.0
            or not isinstance(apply, Mapping)
        ):
            raise ValueError("safety actions require unique IDs, costs, and apply maps")
        action["cost"] = cost
        action["apply"] = deepcopy(dict(apply))
        action_by_id[action_id] = action
    support_by_id: dict[str, bool] = {}
    for raw in proposal_rows:
        row = _mapping(raw, name="safety proposal row")
        action_id = str(row.get("action_id", ""))
        support = _mapping(
            row.get("action_state_support"),
            name="safety action state support",
        )
        out_of_distribution = support.get("out_of_distribution")
        if (
            not action_id
            or action_id in support_by_id
            or not isinstance(out_of_distribution, bool)
        ):
            raise ValueError("safety proposal support rows are invalid")
        support_by_id[action_id] = out_of_distribution
    if set(support_by_id) != set(action_by_id):
        raise ValueError("safety action and proposal support differ")

    base = build_epsilon_cost_budget_rankings(
        actions=actions,
        proposal_rows=proposal_rows,
        budget_levels=budget_levels,
        epsilon_fraction=epsilon_fraction,
    )
    capacity_atomic_ids = {
        action_id
        for action_id, action in action_by_id.items()
        if str(action.get("action_kind", "")) == "atomic"
        and (
            "machines_per_stage" in action["apply"]
            or "agv_count" in action["apply"]
        )
    }
    if not capacity_atomic_ids:
        raise ValueError("safety guard requires atomic machine or AGV actions")
    low_budget_ceiling = max(
        float(action_by_id[action_id]["cost"])
        for action_id in capacity_atomic_ids
    )
    output: dict[str, list[str]] = {}
    for budget_raw in budget_levels:
        budget = float(budget_raw)
        key = _budget_key(budget)
        order = list(base[key])
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        guard_active = (
            due_shift < -1e-12
            and budget <= low_budget_ceiling + 1e-12
            and all(support_by_id[action_id] for action_id in admissible)
        )
        if not guard_active:
            output[key] = order
            continue
        d_atomic_ids = {
            action_id
            for action_id in admissible
            if str(action_by_id[action_id].get("action_kind", "")) == "atomic"
            and "buffer_out_capacity" in action_by_id[action_id]["apply"]
        }
        admissible_capacity = capacity_atomic_ids.intersection(admissible)
        required = {"no_action", *d_atomic_ids, *admissible_capacity}
        if not admissible_capacity:
            front = [
                "no_action",
                *sorted(
                    d_atomic_ids,
                    key=lambda action_id: (
                        action_by_id[action_id]["cost"],
                        action_id,
                    ),
                ),
            ]
            front_set = set(front)
            output[key] = [*front, *[value for value in order if value not in front_set]]
            continue
        shortlist_count = min(limit, len(admissible))
        front = [value for value in order if value in admissible][:shortlist_count]
        missing = [value for value in order if value in required and value not in front]
        for anchor in missing:
            replace_index = next(
                (
                    index
                    for index in range(len(front) - 1, 0, -1)
                    if front[index] not in required
                ),
                None,
            )
            if replace_index is None:
                raise ValueError("safety anchors exceed the available shortlist")
            front[replace_index] = anchor
        front_set = set(front)
        output[key] = [*front, *[value for value in order if value not in front_set]]
    return output


def build_confirmation_method_freeze(
    *,
    protocol_freeze_identity_sha256: str,
    development_truth_artifact_sha256: str,
    development_method_proposal_sha256: str,
    development_evaluation_sha256: str,
    epsilon_fraction: float,
) -> dict[str, Any]:
    """Freeze the single development-selected method before confirmation."""

    epsilon = float(epsilon_fraction)
    if not math.isclose(epsilon, 0.025, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("confirmation epsilon fraction must remain 0.025")
    payload: dict[str, Any] = {
        "schema_version": METHOD_FREEZE_SCHEMA_VERSION,
        "status": "confirmation_method_frozen_after_development_before_confirmation_truth",
        "primary_method_id": SAFETY_GUARDED_METHOD_ID,
        "source_score_id": "G2_KBE_1",
        "epsilon_fraction": epsilon,
        "epsilon_scale": "within_budget_G2_score_range",
        "top_action_policy": (
            "OOD_tight_deadline_abstention_else_preserve_epsilon_cost_top1"
        ),
        "near_tie_policy": "greedy_lowest_cost_then_action_id_within_current_epsilon_band",
        "ranking_conditioning": "declared_budget_level",
        "proposal_only_input_fields": [
            "analysis_context_id",
            "due_shift_min",
            "action_id",
            "action_kind",
            "apply",
            "cost",
            "proposal_scores.G2_KBE_1",
            "action_state_support.out_of_distribution",
        ],
        "safety_guard": {
            "active_only_when_due_shift_is_negative": True,
            "active_only_when_admissible_actions_are_all_ood": True,
            "low_budget_ceiling": "maximum_atomic_machine_or_AGV_cost",
            "abstain_when_no_capacity_action_is_affordable": "no_action",
            "abstention_followups": "lower_cost_D_side_atomic_buffers",
            "capacity_affordable_shortlist_anchors": [
                "no_action",
                "D_side_atomic_buffers",
                "atomic_machine_actions",
                "atomic_AGV_actions",
            ],
            "proposal_top_k": 10,
        },
        "protocol_freeze_identity_sha256": _require_sha256(
            protocol_freeze_identity_sha256,
            name="protocol freeze identity",
        ),
        "development_truth_artifact_sha256": _require_sha256(
            development_truth_artifact_sha256,
            name="development truth artifact",
        ),
        "development_method_proposal_sha256": _require_sha256(
            development_method_proposal_sha256,
            name="development method proposal",
        ),
        "development_evaluation_sha256": _require_sha256(
            development_evaluation_sha256,
            name="development evaluation",
        ),
        "development_gate_passed": True,
        "development_truth_used_for_method_selection": True,
        "new_training_fit_count": 0,
        "new_development_truth_simulation_count": 0,
        "method_axis_change_count": 1,
        "cumulative_method_axis_change_count": 2,
        "confirmation_fixed_look_count": 1,
        "confirmation_truth_outcome_read_count": 0,
        "confirmation_post_truth_retuning_allowed": False,
    }
    payload["method_freeze_identity_sha256"] = canonical_sha256(payload)
    return payload


def verify_confirmation_method_freeze(
    method_freeze: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the final method lock without reading confirmation outcomes."""

    value = deepcopy(dict(_mapping(method_freeze, name="confirmation method freeze")))
    observed_identity = _require_sha256(
        value.pop("method_freeze_identity_sha256", ""),
        name="method freeze identity",
    )
    if canonical_sha256(value) != observed_identity:
        raise ValueError("method freeze identity differs")
    value["method_freeze_identity_sha256"] = observed_identity
    if (
        value.get("schema_version") != METHOD_FREEZE_SCHEMA_VERSION
        or value.get("status")
        != "confirmation_method_frozen_after_development_before_confirmation_truth"
        or value.get("primary_method_id") != SAFETY_GUARDED_METHOD_ID
        or value.get("source_score_id") != "G2_KBE_1"
        or not math.isclose(
            float(value.get("epsilon_fraction", math.nan)),
            0.025,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        or value.get("development_gate_passed") is not True
        or value.get("development_truth_used_for_method_selection") is not True
        or int(value.get("new_training_fit_count", -1)) != 0
        or int(value.get("new_development_truth_simulation_count", -1)) != 0
        or int(value.get("method_axis_change_count", -1)) != 1
        or int(value.get("cumulative_method_axis_change_count", -1)) != 2
        or int(value.get("confirmation_fixed_look_count", -1)) != 1
        or value.get("confirmation_post_truth_retuning_allowed") is not False
        or not isinstance(value.get("safety_guard"), Mapping)
    ):
        raise ValueError("confirmation method freeze semantics differ")
    if int(value.get("confirmation_truth_outcome_read_count", -1)) != 0:
        raise ValueError("confirmation truth must remain unopened at method freeze")
    for key in (
        "protocol_freeze_identity_sha256",
        "development_truth_artifact_sha256",
        "development_method_proposal_sha256",
        "development_evaluation_sha256",
    ):
        _require_sha256(value.get(key, ""), name=key)
    return value


def _rank_correlation(
    proposal_order: Sequence[str],
    truth_delta: Mapping[str, float],
) -> tuple[float | None, float | None]:
    rank = {action_id: index for index, action_id in enumerate(proposal_order)}
    action_ids = sorted(truth_delta)
    proposal_values = np.asarray([-rank[action_id] for action_id in action_ids])
    truth_values = np.asarray([truth_delta[action_id] for action_id in action_ids])
    kendall = float(kendalltau(proposal_values, truth_values).statistic)
    spearman = float(spearmanr(proposal_values, truth_values).statistic)
    return (
        None if not math.isfinite(kendall) else kendall,
        None if not math.isfinite(spearman) else spearman,
    )


def _ndcg_at_k(
    proposal_order: Sequence[str],
    truth_order: Sequence[str],
    truth_delta: Mapping[str, float],
    *,
    k: int,
) -> float:
    minimum = min(float(value) for value in truth_delta.values())

    def dcg(order: Sequence[str]) -> float:
        return float(
            sum(
                (2.0 ** max(float(truth_delta[action_id]) - minimum, 0.0) - 1.0)
                / math.log2(index + 2.0)
                for index, action_id in enumerate(order[:k])
            )
        )

    ideal = dcg(truth_order)
    if ideal <= 1e-15:
        return 1.0
    return min(1.0, max(0.0, dcg(proposal_order) / ideal))


def evaluate_budgeted_context_rankings(
    *,
    actions: Sequence[Mapping[str, Any]],
    truth_rows: Sequence[Mapping[str, Any]],
    rankings: Mapping[str, Sequence[str]],
    budget_levels: Sequence[float],
    oracle_top_k: int,
    proposal_top_k: int,
) -> list[dict[str, Any]]:
    """Slice one exhaustive truth matrix into nested budget metrics."""

    action_by_id: dict[str, dict[str, Any]] = {}
    for raw in actions:
        action = deepcopy(dict(_mapping(raw, name="action")))
        action_id = str(action.get("action_id", ""))
        if not action_id or action_id in action_by_id:
            raise ValueError("actions require unique IDs")
        cost = float(action.get("cost", math.nan))
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("action costs must be finite and nonnegative")
        action["cost"] = cost
        action_by_id[action_id] = action
    truth_delta: dict[str, float] = {}
    for raw in truth_rows:
        row = _mapping(raw, name="truth row")
        action_id = str(row.get("action_id", ""))
        delta = float(row.get("delta_p_hat", math.nan))
        if not action_id or action_id in truth_delta or not math.isfinite(delta):
            raise ValueError("truth rows require unique finite action effects")
        truth_delta[action_id] = delta
    if set(truth_delta) != set(action_by_id):
        raise ValueError("truth and action support differ")
    expected_ids = set(action_by_id)
    normalized_rankings: dict[str, list[str]] = {}
    for method_id, order_raw in rankings.items():
        order = [str(value) for value in order_raw]
        if len(order) != len(expected_ids) or set(order) != expected_ids:
            raise ValueError("proposal ranking must cover every truth action once")
        normalized_rankings[str(method_id)] = order
    truth_source_identity = canonical_sha256(
        [
            {
                "action_id": action_id,
                "cost": float(action_by_id[action_id]["cost"]),
                "delta_p_hat": float(truth_delta[action_id]),
            }
            for action_id in sorted(action_by_id)
        ]
    )
    top_truth_count = int(oracle_top_k)
    top_proposal_count = int(proposal_top_k)
    if top_truth_count <= 0 or top_proposal_count <= 0:
        raise ValueError("top-k values must be positive")
    results = []
    previous: set[str] = set()
    for budget_raw in budget_levels:
        budget = float(budget_raw)
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        if not previous.issubset(admissible) or "no_action" not in admissible:
            raise ValueError("budget action sets must be nested and retain no_action")
        previous = admissible
        truth_order = sorted(
            admissible,
            key=lambda action_id: (
                -float(truth_delta[action_id]),
                float(action_by_id[action_id]["cost"]),
                action_id,
            ),
        )
        budget_truth = {action_id: truth_delta[action_id] for action_id in admissible}
        oracle_count = min(top_truth_count, len(truth_order))
        oracle_set = set(truth_order[:oracle_count])
        method_rows = {}
        for method_id, full_order in normalized_rankings.items():
            order = [action_id for action_id in full_order if action_id in admissible]
            proposal_count = min(top_proposal_count, len(order))
            selected = order[0]
            oracle = truth_order[0]
            kendall, spearman = _rank_correlation(order, budget_truth)
            method_rows[method_id] = {
                "oracle_top5_recall_at_10": float(
                    len(oracle_set.intersection(order[:proposal_count]))
                    / oracle_count
                ),
                "ndcg_at_10": _ndcg_at_k(
                    order,
                    truth_order,
                    budget_truth,
                    k=proposal_count,
                ),
                "selected_action_uplift_regret": max(
                    0.0,
                    float(truth_delta[oracle]) - float(truth_delta[selected]),
                ),
                "selected_action_id": selected,
                "oracle_action_id": oracle,
                "selected_action_delta_p_hat": float(truth_delta[selected]),
                "oracle_action_delta_p_hat": float(truth_delta[oracle]),
                "kendall_tau_b": kendall,
                "spearman_rho": spearman,
                "proposal_order": order,
                "truth_order": truth_order,
            }
        results.append(
            {
                "budget_level": budget,
                "evaluated_action_count": len(admissible),
                "truth_source_identity": truth_source_identity,
                "truth_simulation_rerun_count": 0,
                "methods": method_rows,
            }
        )
    return results


def evaluate_budget_conditioned_context_rankings(
    *,
    actions: Sequence[Mapping[str, Any]],
    truth_rows: Sequence[Mapping[str, Any]],
    rankings_by_budget: Mapping[str, Mapping[str, Sequence[str]]],
    budget_levels: Sequence[float],
    oracle_top_k: int,
    proposal_top_k: int,
) -> list[dict[str, Any]]:
    """Evaluate a separately frozen full-support ranking at each budget."""

    budgets = [float(value) for value in budget_levels]
    expected_keys = [_budget_key(value) for value in budgets]
    observed = {str(key): value for key, value in rankings_by_budget.items()}
    if list(observed) != expected_keys:
        raise ValueError("budget ranking keys must exactly match increasing budget levels")
    results = []
    truth_identity: str | None = None
    for budget, key in zip(budgets, expected_keys, strict=True):
        rankings = _mapping(observed[key], name=f"rankings for budget {key}")
        evaluated = evaluate_budgeted_context_rankings(
            actions=actions,
            truth_rows=truth_rows,
            rankings=rankings,
            budget_levels=[budget],
            oracle_top_k=oracle_top_k,
            proposal_top_k=proposal_top_k,
        )[0]
        current_identity = str(evaluated["truth_source_identity"])
        if truth_identity is None:
            truth_identity = current_identity
        elif current_identity != truth_identity:
            raise RuntimeError("budget-conditioned evaluation changed truth identity")
        results.append(evaluated)
    return results


def summarize_budgeted_partition_metrics(
    context_budget_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Macro-average context-by-budget rows without dropping failures or ties."""

    rows = [deepcopy(dict(_mapping(row, name="context budget row"))) for row in context_budget_rows]
    if not rows:
        raise ValueError("partition metric summary requires context-budget rows")
    method_ids: list[str] | None = None
    observed_units: set[tuple[str, float]] = set()
    accumulators: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        context_id = str(row.get("analysis_context_id", "")).strip()
        budget = float(row.get("budget_level", math.nan))
        methods = _mapping(row.get("methods"), name="context budget methods")
        current_method_ids = [str(value) for value in methods]
        if not context_id or not math.isfinite(budget):
            raise ValueError("context-budget unit identity is invalid")
        unit = (context_id, budget)
        if unit in observed_units:
            raise ValueError("context-budget units must be unique")
        observed_units.add(unit)
        if method_ids is None:
            method_ids = current_method_ids
            accumulators = {
                method_id: {metric_id: [] for metric_id in PRIMARY_METRIC_IDS}
                for method_id in method_ids
            }
        elif current_method_ids != method_ids:
            raise ValueError("context-budget method order differs")
        for method_id in method_ids:
            metrics = _mapping(methods[method_id], name="method metrics")
            for metric_id in PRIMARY_METRIC_IDS:
                value = float(metrics.get(metric_id, math.nan))
                if not math.isfinite(value):
                    raise ValueError("primary partition metric must be finite")
                accumulators[method_id][metric_id].append(value)
    return {
        "macro_average_unit": "partition_context_by_budget",
        "context_budget_unit_count": len(rows),
        "all_context_budget_units_retained": True,
        "methods": {
            method_id: {
                f"mean_{metric_id}": float(np.mean(values))
                for metric_id, values in accumulators[method_id].items()
            }
            for method_id in method_ids or ()
        },
    }


def evaluate_budgeted_partition_gate(
    summary: Mapping[str, Any],
    *,
    primary_method_id: str,
    gate_contract: Mapping[str, Any],
    seeded_random_95_percentiles: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate frozen absolute and random-baseline ranking thresholds."""

    methods = _mapping(summary.get("methods"), name="partition summary methods")
    primary_id = str(primary_method_id)
    if primary_id not in methods:
        raise ValueError("primary method is absent from the partition summary")
    primary = _mapping(methods[primary_id], name="primary method summary")
    checks = {
        "minimum_mean_oracle_top5_recall_at_10": (
            float(primary["mean_oracle_top5_recall_at_10"])
            >= float(gate_contract["minimum_mean_oracle_top5_recall_at_10"])
        ),
        "minimum_mean_ndcg_at_10": (
            float(primary["mean_ndcg_at_10"])
            >= float(gate_contract["minimum_mean_ndcg_at_10"])
        ),
        "maximum_mean_selected_action_uplift_regret": (
            float(primary["mean_selected_action_uplift_regret"])
            <= float(gate_contract["maximum_mean_selected_action_uplift_regret"])
        ),
    }
    random_checks = {}
    for metric_id in gate_contract.get(
        "must_exceed_seeded_random_95_percentile_for",
        (),
    ):
        metric = str(metric_id)
        primary_value = float(primary[f"mean_{metric}"])
        random_value = float(seeded_random_95_percentiles[metric])
        random_checks[f"exceeds_seeded_random_95_percentile_{metric}"] = (
            primary_value > random_value
        )
    all_checks = {**checks, **random_checks}
    return {
        "status": "pass" if all(all_checks.values()) else "fail",
        "passed": bool(all(all_checks.values())),
        "checks": all_checks,
        "primary_method_id": primary_id,
        "primary_macro_metrics": deepcopy(dict(primary)),
        "seeded_random_95_percentiles": {
            str(key): float(value)
            for key, value in seeded_random_95_percentiles.items()
        },
        "thresholds_frozen_before_partition_truth": True,
    }


def select_budgeted_truth_worker_plan(
    measurements: Iterable[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Select the smallest exact-result plan inside the 97% throughput band."""

    plans = _candidate_truth_plans(protocol)
    runtime = dict(protocol["runtime"])
    hardware = dict(runtime["hardware"])
    pilot = dict(runtime["truth_pilot"])
    candidates = [row["worker_slots"] for row in plans]
    policy = {
        "status": "pilot_pending",
        "cpu": {
            "pilot_worker_slot_candidates": candidates,
            "logical_cpu_reserve": int(hardware["logical_cpu_count"]) - max(candidates),
            "native_threads_per_worker": 1,
            "pilot_repeats_per_candidate": int(
                pilot["measured_repeats_per_candidate"]
            ),
            "selection_metric": "median_completed_replications_per_second",
            "near_optimal_fraction": float(pilot["near_optimal_fraction"]),
            "maximum_ram_fraction": float(pilot["maximum_ram_fraction"]),
            "result_identity_required": bool(pilot["result_identity_required"]),
        },
        "gpu": {
            "device": str(hardware["gpu_device"]),
            "single_training_process": True,
            "phase_separated_from_saturated_cpu_simulation": True,
        },
        "pilot": {
            "evidence_partition": "calibration_only",
            "confirmation_outcomes_forbidden": True,
            "fixed_seed_manifest_required": True,
        },
    }
    selected = select_cpu_worker_budget(
        list(measurements),
        policy,
        logical_cpu_count=int(hardware["logical_cpu_count"]),
        ram_total_gib=float(hardware["ram_total_gib"]),
    )
    selected_plan = next(
        row for row in plans if row["worker_slots"] == selected["selected_worker_slots"]
    )
    return {**selected, "selected_plan": deepcopy(selected_plan)}


def action_matrix_scientific_sha256(
    rows: Iterable[Mapping[str, Any]],
) -> str:
    """Hash ordered scientific identities independently of completion order."""

    normalized = []
    observed: set[tuple[str, str]] = set()
    for raw in rows:
        row = _mapping(raw, name="action matrix identity row")
        cell_id = str(row.get("physical_cell_id", "")).strip()
        action_id = str(row.get("action_id", "")).strip()
        key = (cell_id, action_id)
        if not all(key) or key in observed:
            raise ValueError("action matrix identities must be unique")
        observed.add(key)
        normalized.append(
            {
                "physical_cell_id": cell_id,
                "action_id": action_id,
                "seed_vector_sha256": _require_sha256(
                    row.get("seed_vector_sha256"),
                    name="seed vector identity",
                ),
                "metrics_sha256": _require_sha256(
                    row.get("metrics_sha256"),
                    name="action metrics identity",
                ),
            }
        )
    if not normalized:
        raise ValueError("action matrix identity rows must be nonempty")
    normalized.sort(key=lambda row: (row["physical_cell_id"], row["action_id"]))
    return canonical_sha256(normalized)


def build_budgeted_runtime_row(
    *,
    stage_id: str,
    partition_id: str,
    context_id: str,
    budget_level: float | None,
    catalog_action_count: int,
    evaluated_action_count: int,
    proposal_path_count: int,
    truth_pair_count: int,
    action_state_count: int,
    worker_contract: Mapping[str, Any],
    wall_seconds: float,
) -> dict[str, Any]:
    """Build one plot-ready aggregate runtime row."""

    if str(stage_id) not in {
        "catalog_compile",
        "state_bank",
        "action_scoring",
        "paired_truth",
        "analysis",
    }:
        raise ValueError("runtime stage ID is unsupported")
    if str(partition_id) not in {
        *PARTITION_IDS,
        "calibration",
        "independent_seed_replication",
    }:
        raise ValueError("runtime partition ID is unsupported")
    seconds = float(wall_seconds)
    counts = [
        int(catalog_action_count),
        int(evaluated_action_count),
        int(proposal_path_count),
        int(truth_pair_count),
        int(action_state_count),
    ]
    if not math.isfinite(seconds) or seconds < 0.0 or any(value < 0 for value in counts):
        raise ValueError("runtime seconds and counts must be finite nonnegative")
    return {
        "stage_id": str(stage_id),
        "partition_id": str(partition_id),
        "context_id": str(context_id),
        "budget_level": None if budget_level is None else float(budget_level),
        "catalog_action_count": counts[0],
        "evaluated_action_count": counts[1],
        "proposal_path_count": counts[2],
        "truth_pair_count": counts[3],
        "action_state_count": counts[4],
        "worker_contract": deepcopy(dict(worker_contract)),
        "wall_seconds": seconds,
        "timer": "time.perf_counter",
    }


def validate_development_iteration_ledger(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Reject confirmation retuning and mutable or multi-axis iterations."""

    output = []
    observed: set[str] = set()
    for raw in rows:
        row = deepcopy(dict(_mapping(raw, name="development iteration")))
        iteration_id = str(row.get("iteration_id", "")).strip()
        if not iteration_id or iteration_id in observed:
            raise ValueError("development iteration IDs must be unique")
        observed.add(iteration_id)
        if str(row.get("partition_id", "")) != "development":
            raise ValueError("confirmation truth cannot enter the development ledger")
        if row.get("immutable") is not True:
            raise ValueError("development iterations must be immutable")
        changes = int(row.get("method_axis_change_count", -1))
        if changes not in (0, 1):
            raise ValueError("each development iteration may change at most one axis")
        output.append(row)
    return output
