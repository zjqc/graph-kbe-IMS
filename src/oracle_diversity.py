"""Oracle-diversity protocol and method-blind analysis for .

The module compiles the frozen budgeted action support, builds contexts and
seed namespaces, and selects contexts from paired development truth without
reading proposal, model, or comparator fields.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import combinations, pairwise, product
from pathlib import Path
from typing import Any

import numpy as np

from .engineering_action_catalog import (
    build_engineering_action_catalog,
    canonical_sha256,
)

PROTOCOL_SCHEMA_VERSION = "oracle-diversity-protocol-v1"
PROTOCOL_STATUS = "preflight_design_approved_before_new_truth"
PRIMARY_BUDGET = 1.0
FULL_ACTION_COUNT = 52
PRIMARY_ACTION_COUNT = 18
PHYSICAL_CELL_COUNT = 48
CANDIDATE_CONTEXT_COUNT = 336
_HEX = set("0123456789abcdef")
_GRID_STAGE_IDS = ("context_scout", "context_qualification")
_SIMULATION_STAGE_IDS = (
    "context_scout",
    "context_qualification",
    "method_proposal",
    "method_truth",
    "confirmation_proposal",
    "confirmation_truth",
)


def file_sha256(path: str | Path) -> str:
    """Return a streaming SHA-256 digest for one file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in _HEX for character in digest):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _repo_file(root: Path, relative_path: Any, *, name: str) -> Path:
    path = (root / str(relative_path)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} must stay inside the repository") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _finite_levels(
    values: Any,
    *,
    name: str,
    minimum: float,
) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence")
    levels = [float(value) for value in values]
    if (
        not levels
        or len(levels) != len(set(levels))
        or any(not math.isfinite(value) or value < minimum for value in levels)
    ):
        raise ValueError(f"{name} levels must be unique and at least {minimum}")
    return levels


def _integer_levels(values: Any, *, name: str, minimum: int) -> list[int]:
    levels = _finite_levels(values, name=name, minimum=float(minimum))
    integers = [int(value) for value in levels]
    if any(float(integer) != value for integer, value in zip(integers, levels)):
        raise ValueError(f"{name} levels must be integers")
    return integers


def _validate_context_action_binding(protocol: Mapping[str, Any]) -> None:
    binding = dict(protocol.get("context_action_binding", {}))
    required = {
        "reference_catalog_resources_unchanged": True,
        "physical_baseline_overrides": [
            "resources.buffer_in_capacity.G",
            "resources.buffer_out_capacity.D",
        ],
        "action_transforms_remain_incremental": True,
        "action_ids_costs_and_increment_envelopes_remain_frozen": True,
        "context_envelope_is_synthetic_not_real_plant_feasibility": True,
    }
    for key, expected in required.items():
        if binding.get(key) != expected:
            raise ValueError(f"oracle context-action binding changed at {key}")
    if int(binding.get("minimum_physical_buffer_capacity", 0)) != 1:
        raise ValueError("oracle minimum physical buffer capacity changed")


def load_oracle_protocol(
    path: str | Path,
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Load and authenticate the approved oracle protocol."""

    root = Path(repo_root).resolve()
    protocol_path = Path(path)
    if not protocol_path.is_absolute():
        protocol_path = root / protocol_path
    protocol_path = protocol_path.resolve()
    try:
        protocol_path.relative_to(root)
    except ValueError as exc:
        raise ValueError("oracle protocol must stay inside the repository") from exc
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    if value.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("oracle protocol schema differs")
    if value.get("status") != PROTOCOL_STATUS:
        raise ValueError("oracle protocol status differs")
    sources = dict(value.get("sources", {}))
    for path_field, hash_field, label in (
        (
            "graph_protocol_path",
            "graph_protocol_file_sha256",
            "graph protocol",
        ),
        ("design_spec_path", "design_spec_file_sha256", "design spec"),
    ):
        source = _repo_file(root, sources.get(path_field), name=label)
        expected = _require_sha256(sources.get(hash_field), name=label)
        if file_sha256(source) != expected:
            raise ValueError(f"oracle {label} source hash differs")
    _repo_file(root, sources.get("catalog_spec_path"), name="catalog spec")
    _validate_context_action_binding(value)
    if float(value.get("primary_estimand", {}).get("budget_level", math.nan)) != (
        PRIMARY_BUDGET
    ):
        raise ValueError("oracle primary budget differs")
    return deepcopy(value)


def validate_diagnosis_bound_grid_revision(
    protocol: Mapping[str, Any],
    previous_protocol: Mapping[str, Any],
    *,
    previous_failure_category: str,
    expected_grid_version: int,
) -> dict[str, Any]:
    """Validate an approved one-step development-grid revision."""

    current = deepcopy(dict(protocol))
    previous = deepcopy(dict(previous_protocol))
    version = int(expected_grid_version)
    current_development = dict(current.pop("context_development", {}))
    previous_development = dict(previous.pop("context_development", {}))
    if (
        version <= 1
        or int(current_development.get("grid_version", 0)) != version
        or int(previous_development.get("grid_version", 0)) != version - 1
    ):
        raise ValueError("oracle grid revision must advance exactly one version")
    for value in (current, previous):
        runtime = dict(value.get("runtime", {}))
        runtime.pop("selected_plan", None)
        runtime.pop("selection_evidence", None)
        value["runtime"] = runtime
    if current != previous:
        raise ValueError("oracle grid revision changed a non-development field")

    failure = str(previous_failure_category)
    expected = deepcopy(previous_development)
    expected["grid_version"] = version
    if failure == "missing_buffer_package":
        expected.update(
            {
                "g_process_time_multiplier": [0.8, 1.0, 1.25],
                "transport_time_multiplier": [0.75, 1.0, 1.35],
                "g_input_buffer_capacity": [1, 2],
                "d_output_buffer_capacity": [1, 2],
            }
        )
        branch = "approved_missing_buffer_grid"
    elif failure == "missing_agv_package":
        expected.update(
            {
                "g_process_time_multiplier": [0.7, 0.8, 1.0],
                "transport_time_multiplier": [1.75, 2.0, 2.4],
            }
        )
        branch = "approved_missing_agv_grid"
    elif failure == "paired_variance_or_insufficient_precision":
        expected["qualification_pairs_per_action_cell"] = 512
        branch = "approved_precision_extension"
    else:
        raise ValueError("oracle grid failure lacks an implemented approved branch")
    if current_development != expected:
        raise ValueError("oracle grid revision differs from its diagnostic branch")
    return {
        "schema_version": "oracle-grid-revision-audit-v1",
        "valid": True,
        "previous_grid_version": version - 1,
        "grid_version": version,
        "previous_failure_category": failure,
        "diagnostic_branch": branch,
        "previous_configuration_sha256": canonical_sha256(previous_development),
        "configuration_sha256": canonical_sha256(current_development),
        "confirmation_truth_used": False,
    }


def resource_vector(action: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Return componentwise G-machine, AGV, G-input, and D-output increments."""

    apply = dict(action.get("apply", {}))
    return (
        int(dict(apply.get("machines_per_stage", {})).get("G", 0)),
        int(apply.get("agv_count", 0)),
        int(dict(apply.get("buffer_in_capacity", {})).get("G", 0)),
        int(dict(apply.get("buffer_out_capacity", {})).get("D", 0)),
    )


def componentwise_maximal_actions(
    actions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Retain actions not strictly dominated in every resource component."""

    rows = [deepcopy(dict(row)) for row in actions]
    maxima = []
    for row in rows:
        vector = resource_vector(row)
        dominated = any(
            all(
                left >= right
                for left, right in zip(resource_vector(other), vector, strict=True)
            )
            and any(
                left > right
                for left, right in zip(resource_vector(other), vector, strict=True)
            )
            for other in rows
        )
        if not dominated:
            maxima.append(row)
    return maxima


def compile_primary_action_support(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Compile and verify the full and budget-fair action supports."""

    root = Path(repo_root).resolve()
    sources = dict(protocol.get("sources", {}))
    spec_path = _repo_file(
        root,
        sources.get("catalog_spec_path"),
        name="catalog spec",
    )
    expected_source_hash = _require_sha256(
        sources.get("catalog_spec_file_sha256"),
        name="catalog source",
    )
    if file_sha256(spec_path) != expected_source_hash:
        raise ValueError("oracle catalog source hash differs")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    catalog = build_engineering_action_catalog(
        spec["expected_baseline_resources"],
        spec,
        variant_id=str(sources.get("catalog_variant_id", "")),
    )
    full_actions = [deepcopy(dict(row)) for row in catalog["actions"]]
    budget = float(protocol["primary_estimand"]["budget_level"])
    primary_actions = [
        row for row in full_actions if float(row["cost"]) <= budget + 1e-12
    ]
    maximal = componentwise_maximal_actions(primary_actions)
    expected_maximal = [
        str(value)
        for value in protocol["primary_estimand"]["expected_maximal_action_ids"]
    ]
    if len(full_actions) != FULL_ACTION_COUNT:
        raise ValueError("oracle full action cardinality differs")
    if len(primary_actions) != int(
        protocol["primary_estimand"]["expected_action_count"]
    ):
        raise ValueError("oracle primary action cardinality differs")
    maximal_ids = [str(row["action_id"]) for row in maximal]
    if maximal_ids != expected_maximal:
        raise ValueError("oracle structural maximal support differs")
    return {
        "full_actions": full_actions,
        "primary_actions": primary_actions,
        "maximal_action_ids": maximal_ids,
        "catalog_sha256": str(catalog["catalog_sha256"]),
        "catalog_source_file_sha256": expected_source_hash,
    }


def _factor_token(prefix: str, value: float) -> str:
    return f"{prefix}_{round(float(value) * 100):03d}"


def _deadline_token(due_shift_min: float) -> str:
    value = float(due_shift_min)
    if value == 0.0:
        return "due_0"
    if not value.is_integer():
        raise ValueError("oracle deadline shifts must be whole minutes")
    if value < 0.0:
        return f"due_m{abs(int(value))}"
    return f"due_p{int(value)}"


def build_oracle_physical_cells(
    protocol: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build one frozen physical development grid.

    Grid v001 is the preregistered 48-cell scout.  Later, diagnosis-bound
    grid versions may contain fewer cells (for example, the approved
    36-cell missing-buffer branch) but may never silently expand beyond the
    initial 48-cell envelope.
    """

    from configs.small_case_common import build_small_case

    development = dict(protocol.get("context_development", {}))
    process_levels = _finite_levels(
        development.get("g_process_time_multiplier"),
        name="G process multiplier",
        minimum=0.01,
    )
    transport_levels = _finite_levels(
        development.get("transport_time_multiplier"),
        name="transport multiplier",
        minimum=0.01,
    )
    g_buffer_levels = _integer_levels(
        development.get("g_input_buffer_capacity"),
        name="G input-buffer capacity",
        minimum=1,
    )
    d_buffer_levels = _integer_levels(
        development.get("d_output_buffer_capacity"),
        name="D output-buffer capacity",
        minimum=1,
    )
    rows: list[dict[str, Any]] = []
    factor_rows = product(
        process_levels,
        transport_levels,
        g_buffer_levels,
        d_buffer_levels,
    )
    for cell_index, (
        process_multiplier,
        transport_multiplier,
        g_input_capacity,
        d_output_capacity,
    ) in enumerate(factor_rows):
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
        resources = config["resources"]
        resources["buffer_in_capacity"]["G"] = int(g_input_capacity)
        resources["buffer_out_capacity"]["D"] = int(d_output_capacity)
        physical_cell_id = "__".join(
            (
                _factor_token("gproc", process_multiplier),
                _factor_token("transport", transport_multiplier),
                f"gbuf_{g_input_capacity}",
                f"dbuf_{d_output_capacity}",
            )
        )
        config["case_id"] = physical_cell_id
        config.setdefault("case_options_resolved", {})["due_shift_min"] = 0.0
        config.setdefault("runtime_report", {})["oracle_diversity"] = {
            "physical_cell_id": physical_cell_id,
            "physical_cell_index": cell_index,
            "g_process_time_multiplier": process_multiplier,
            "transport_time_multiplier": transport_multiplier,
            "g_input_buffer_capacity": g_input_capacity,
            "d_output_buffer_capacity": d_output_capacity,
            "due_shift_min": 0.0,
            "grid_version": int(development["grid_version"]),
            "method_blind_context_development": True,
        }
        rows.append(
            {
                "physical_cell_id": physical_cell_id,
                "physical_cell_index": cell_index,
                "g_process_time_multiplier": process_multiplier,
                "transport_time_multiplier": transport_multiplier,
                "g_input_buffer_capacity": g_input_capacity,
                "d_output_buffer_capacity": d_output_capacity,
                "due_shift_min": 0.0,
                "grid_version": int(development["grid_version"]),
                "config": config,
                "config_sha256": canonical_sha256(config),
            }
        )
    grid_version = int(development["grid_version"])
    if grid_version < 1:
        raise ValueError("oracle physical grid version must be positive")
    if grid_version == 1 and len(rows) != PHYSICAL_CELL_COUNT:
        raise ValueError("oracle initial physical grid must contain 48 cells")
    if grid_version > 1 and not 1 <= len(rows) <= PHYSICAL_CELL_COUNT:
        raise ValueError("oracle revised physical grid exceeds the 48-cell envelope")
    return rows


def build_candidate_contexts(
    protocol: Mapping[str, Any],
    *,
    physical_cells: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cross physical cells with frozen same-trace deadline contexts."""

    cells = (
        build_oracle_physical_cells(protocol)
        if physical_cells is None
        else [deepcopy(dict(row)) for row in physical_cells]
    )
    due_shifts = _finite_levels(
        protocol["context_development"]["deadline_contexts_min"],
        name="deadline context",
        minimum=-10_000.0,
    )
    contexts = []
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
            report = proposal_config.setdefault("runtime_report", {})[
                "oracle_diversity"
            ]
            report["analysis_context_id"] = context_id
            report["due_shift_min"] = due_shift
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
                    "g_input_buffer_capacity": int(physical["g_input_buffer_capacity"]),
                    "d_output_buffer_capacity": int(
                        physical["d_output_buffer_capacity"]
                    ),
                    "due_shift_min": due_shift,
                    "grid_version": int(physical["grid_version"]),
                    "truth_source": ("same_physical_trace_deadline_recensoring"),
                    "additional_truth_simulation_count": 0,
                    "proposal_config": proposal_config,
                    "proposal_config_sha256": canonical_sha256(proposal_config),
                }
            )
    expected = len(cells) * len(due_shifts)
    if len(contexts) != expected:
        raise RuntimeError("oracle candidate context cross changed")
    if (
        cells
        and int(cells[0]["grid_version"]) == 1
        and len(contexts) != CANDIDATE_CONTEXT_COUNT
    ):
        raise ValueError("oracle candidate grid must contain 336 contexts")
    return contexts


def _range_row(
    *,
    start: int,
    unit_count: int,
    stride: int,
    n_pairs_max: int,
    uses_consecutive_simulation_seeds: bool,
) -> dict[str, Any]:
    stop = (
        int(start) + int(unit_count) * int(stride)
        if uses_consecutive_simulation_seeds
        else int(start) + int(unit_count)
    )
    return {
        "start": int(start),
        "stop": stop,
        "unit_count": int(unit_count),
        "stride": int(stride),
        "n_pairs_max": int(n_pairs_max),
        "uses_consecutive_simulation_seeds": bool(uses_consecutive_simulation_seeds),
    }


def build_seed_registry(
    protocol: Mapping[str, Any],
    *,
    grid_version: int,
) -> dict[str, Any]:
    """Allocate disjoint half-open seed ranges for every oracle evidence stage."""

    version = int(grid_version)
    limit = int(protocol["context_development"]["formal_grid_limit_per_major_version"])
    if version < 1 or version > limit:
        raise ValueError("oracle grid version is outside the formal limit")
    sampling = dict(protocol.get("sampling", {}))
    roots = {str(key): int(value) for key, value in sampling["seed_roots"].items()}
    if len(roots) != 8 or len(set(roots.values())) != len(roots):
        raise ValueError("oracle seed roots must be eight unique values")
    stride = int(sampling["seed_stride"])
    offset = (version - 1) * int(sampling["grid_version_seed_offset"])
    ranges = {
        "context_scout": _range_row(
            start=roots["context_scout"] + offset,
            unit_count=PHYSICAL_CELL_COUNT,
            stride=stride,
            n_pairs_max=int(
                protocol["context_development"]["scout_pairs_per_action_cell"]
            ),
            uses_consecutive_simulation_seeds=True,
        ),
        "context_qualification": _range_row(
            start=roots["context_qualification"] + offset,
            unit_count=int(
                protocol["context_development"]["qualification_physical_cell_limit"]
            ),
            stride=stride,
            n_pairs_max=int(
                protocol["context_development"]["qualification_pairs_per_action_cell"]
            ),
            uses_consecutive_simulation_seeds=True,
        ),
        "method_proposal": _range_row(
            start=roots["method_proposal"],
            unit_count=8,
            stride=stride,
            n_pairs_max=int(sampling["proposal_paths_per_context"]),
            uses_consecutive_simulation_seeds=True,
        ),
        "method_truth": _range_row(
            start=roots["method_truth"],
            unit_count=4,
            stride=stride,
            n_pairs_max=int(sampling["method_development_pairs_per_action_cell"]),
            uses_consecutive_simulation_seeds=True,
        ),
        "confirmation_proposal": _range_row(
            start=roots["confirmation_proposal"],
            unit_count=8,
            stride=stride,
            n_pairs_max=int(sampling["proposal_paths_per_context"]),
            uses_consecutive_simulation_seeds=True,
        ),
        "confirmation_truth": _range_row(
            start=roots["confirmation_truth"],
            unit_count=4,
            stride=stride,
            n_pairs_max=int(sampling["confirmation_pairs_per_action_cell"]),
            uses_consecutive_simulation_seeds=True,
        ),
        "bootstrap": _range_row(
            start=roots["bootstrap"],
            unit_count=1,
            stride=1,
            n_pairs_max=int(protocol["confirmation"]["bootstrap_resamples"]),
            uses_consecutive_simulation_seeds=False,
        ),
        "seeded_random": _range_row(
            start=roots["seeded_random"],
            unit_count=int(protocol["method_gate"]["random_permutation_replicates"]),
            stride=1,
            n_pairs_max=1,
            uses_consecutive_simulation_seeds=False,
        ),
    }
    registry = {
        "schema_version": "oracle-seed-registry-v1",
        "grid_version": version,
        "seed_stride": stride,
        "ranges": ranges,
        "historical_ranges": [
            deepcopy(dict(row)) for row in sampling.get("historical_seed_ranges", ())
        ],
    }
    validate_seed_registry(registry)
    registry["seed_registry_sha256"] = canonical_sha256(registry)
    return registry


def validate_seed_registry(
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    """Prove all oracle and historical seed allocations are pairwise disjoint."""

    value = deepcopy(dict(registry))
    stride = int(value.get("seed_stride", 0))
    if stride <= 0:
        raise ValueError("oracle seed stride must be positive")
    ranges = dict(value.get("ranges", {}))
    if set(ranges) != {
        "context_scout",
        "context_qualification",
        "method_proposal",
        "method_truth",
        "confirmation_proposal",
        "confirmation_truth",
        "bootstrap",
        "seeded_random",
    }:
        raise ValueError("oracle seed range support differs")
    intervals = []
    for range_id, raw in ranges.items():
        row = dict(raw)
        start = int(row.get("start", 0))
        stop = int(row.get("stop", 0))
        n_pairs = int(row.get("n_pairs_max", 0))
        if start < 0 or stop <= start or n_pairs <= 0:
            raise ValueError("oracle seed range is invalid")
        if range_id in _SIMULATION_STAGE_IDS and n_pairs > stride:
            raise ValueError("oracle pair count exceeds the seed stride")
        intervals.append((start, stop, f"oracle:{range_id}"))
    for raw in value.get("historical_ranges", ()):
        row = dict(raw)
        start = int(row.get("start", 0))
        stop = int(row.get("stop", 0))
        range_id = str(row.get("range_id", "")).strip()
        if not range_id or start < 0 or stop <= start:
            raise ValueError("historical seed range is invalid")
        intervals.append((start, stop, f"historical:{range_id}"))
    ordered = sorted(intervals)
    for left, right in pairwise(ordered):
        if left[1] > right[0]:
            raise ValueError(f"oracle seed range overlap: {left[2]} and {right[2]}")
    expected_identity = value.pop("seed_registry_sha256", None)
    if expected_identity is not None:
        expected = _require_sha256(
            expected_identity,
            name="oracle seed registry",
        )
        if canonical_sha256(value) != expected:
            raise ValueError("oracle seed registry identity differs")
    return {
        "schema_version": "oracle-seed-audit-v1",
        "all_ranges_disjoint": True,
        "range_count": len(intervals),
        "ordered_ranges": [
            {"start": start, "stop": stop, "range_id": range_id}
            for start, stop, range_id in ordered
        ],
    }


def action_resource_signature(action: Mapping[str, Any]) -> str:
    """Return the ordered resource-lever signature for an action."""

    machine, agv, buffer_in, buffer_out = resource_vector(action)
    labels = []
    if machine:
        labels.append("G_machine")
    if agv:
        labels.append("AGV")
    if buffer_in:
        labels.append("G_input_buffer")
    if buffer_out:
        labels.append("D_output_buffer")
    return "+".join(labels) if labels else "no_action"


def _ordered_effects(
    action_success: Mapping[str, np.ndarray],
    *,
    actions: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    action_by_id = {str(row["action_id"]): dict(row) for row in actions}
    if set(action_success) != set(action_by_id) or "no_action" not in action_by_id:
        raise ValueError("oracle action success and action support differ")
    baseline = np.asarray(action_success["no_action"], dtype=np.uint8).reshape(-1)
    if indices.size == 0:
        raise ValueError("oracle effect split must be nonempty")
    success_hat = {}
    delta = {}
    for action_id in action_by_id:
        values = np.asarray(action_success[action_id], dtype=np.uint8).reshape(-1)
        if values.size != baseline.size:
            raise ValueError("oracle action success vectors are not aligned")
        selected = values[indices].astype(float)
        reference = baseline[indices].astype(float)
        success_hat[action_id] = float(np.mean(selected))
        delta[action_id] = float(np.mean(selected - reference))
    order = sorted(
        action_by_id,
        key=lambda action_id: (
            -delta[action_id],
            float(action_by_id[action_id]["cost"]),
            action_id,
        ),
    )
    return order, success_hat, delta


def assess_candidate_context(
    *,
    context: Mapping[str, Any],
    arrays_by_action: Mapping[str, Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    gate: Mapping[str, Any],
    seed_vector_sha256: str,
) -> dict[str, Any]:
    """Assess one development context without reading any proposal field."""

    from .prospective_design_runner import (
        recensor_action_success,
    )

    action_rows = [deepcopy(dict(row)) for row in actions]
    if len(action_rows) != PRIMARY_ACTION_COUNT:
        raise ValueError("oracle candidate assessment requires exactly 18 actions")
    action_ids = [str(row.get("action_id", "")) for row in action_rows]
    if (
        len(action_ids) != len(set(action_ids))
        or "no_action" not in action_ids
        or set(arrays_by_action) != set(action_ids)
    ):
        raise ValueError("oracle candidate action support differs")
    seed_hash = _require_sha256(
        seed_vector_sha256,
        name="oracle candidate seed vector",
    )
    baseline_seeds = np.asarray(
        arrays_by_action["no_action"].get("seeds"),
        dtype=np.int64,
    ).reshape(-1)
    if baseline_seeds.size < 2 or len(set(baseline_seeds.tolist())) != (
        baseline_seeds.size
    ):
        raise ValueError("oracle candidate seeds must be unique and nonempty")
    if hashlib.sha256(baseline_seeds.tobytes()).hexdigest() != seed_hash:
        raise ValueError("oracle candidate seed vector hash differs")
    for action_id in action_ids:
        seeds = np.asarray(
            arrays_by_action[action_id].get("seeds"),
            dtype=np.int64,
        ).reshape(-1)
        if not np.array_equal(seeds, baseline_seeds):
            raise ValueError("oracle candidate action seed vectors differ")
    due_shift = float(context.get("due_shift_min", math.nan))
    if not math.isfinite(due_shift):
        raise ValueError("oracle candidate due shift must be finite")
    action_success = recensor_action_success(
        arrays_by_action,
        due_shift_min=due_shift,
    )
    all_indices = np.arange(baseline_seeds.size, dtype=np.int64)
    split_indices = (
        np.flatnonzero(baseline_seeds % 2 == 0),
        np.flatnonzero(baseline_seeds % 2 == 1),
    )
    pooled_order, pooled_success, pooled_delta = _ordered_effects(
        action_success,
        actions=action_rows,
        indices=all_indices,
    )
    split_results = [
        _ordered_effects(
            action_success,
            actions=action_rows,
            indices=indices,
        )
        for indices in split_indices
    ]
    oracle_id, runner_up_id = pooled_order[:2]
    split_oracle_ids = [order[0] for order, _success, _delta in split_results]
    split_oracle_uplifts = [delta[order[0]] for order, _success, delta in split_results]
    split_margins = [
        delta[order[0]] - delta[order[1]] for order, _success, delta in split_results
    ]
    pooled_uplift = float(pooled_delta[oracle_id])
    pooled_margin = float(pooled_delta[oracle_id] - pooled_delta[runner_up_id])
    baseline_success = float(pooled_success["no_action"])
    split_baseline_success = [
        float(success["no_action"]) for _order, success, _delta in split_results
    ]
    rejection_reasons = []
    if not (
        float(gate["pooled_baseline_success_min"])
        <= baseline_success
        <= float(gate["pooled_baseline_success_max"])
    ):
        rejection_reasons.append("pooled_baseline_saturation")
    if any(
        not (
            float(gate["split_baseline_success_min"])
            <= value
            <= float(gate["split_baseline_success_max"])
        )
        for value in split_baseline_success
    ):
        rejection_reasons.append("split_baseline_saturation")
    if split_oracle_ids != [oracle_id, oracle_id]:
        rejection_reasons.append("split_oracle_instability")
    if pooled_uplift < float(gate["pooled_oracle_uplift_min"]):
        rejection_reasons.append("pooled_oracle_uplift_below_gate")
    if any(value <= 0.0 for value in split_oracle_uplifts):
        rejection_reasons.append("split_oracle_uplift_nonpositive")
    if pooled_margin < float(gate["pooled_oracle_margin_min"]):
        rejection_reasons.append("pooled_oracle_margin_below_gate")
    if any(value < float(gate["split_oracle_margin_min"]) for value in split_margins):
        rejection_reasons.append("split_oracle_margin_below_gate")
    maximal_ids = {
        str(row["action_id"]) for row in componentwise_maximal_actions(action_rows)
    }
    if oracle_id not in maximal_ids:
        rejection_reasons.append("oracle_is_structurally_dominated")
    paired_truth_rows = [
        {
            "action_id": str(row["action_id"]),
            "cost": float(row["cost"]),
            "n_pairs": int(baseline_seeds.size),
            "success_hat": float(pooled_success[str(row["action_id"])]),
            "delta_p_hat": float(pooled_delta[str(row["action_id"])]),
            "seed_vector_sha256": seed_hash,
        }
        for row in action_rows
    ]
    return {
        "schema_version": "oracle-diversity-candidate-assessment-v1",
        "analysis_context_id": str(context.get("analysis_context_id", "")),
        "physical_cell_id": str(context.get("physical_cell_id", "")),
        "g_process_time_multiplier": float(
            context.get("g_process_time_multiplier", math.nan)
        ),
        "transport_time_multiplier": float(
            context.get("transport_time_multiplier", math.nan)
        ),
        "g_input_buffer_capacity": int(context.get("g_input_buffer_capacity", 0)),
        "d_output_buffer_capacity": int(context.get("d_output_buffer_capacity", 0)),
        "due_shift_min": due_shift,
        "eligible": not rejection_reasons,
        "rejection_reasons": rejection_reasons,
        "baseline_success": baseline_success,
        "split_baseline_success": split_baseline_success,
        "oracle_action_id": oracle_id,
        "oracle_signature": action_resource_signature(
            next(row for row in action_rows if row["action_id"] == oracle_id)
        ),
        "runner_up_action_id": runner_up_id,
        "pooled_oracle_uplift": pooled_uplift,
        "pooled_oracle_margin": pooled_margin,
        "split_oracle_action_ids": split_oracle_ids,
        "split_seed_parities": ["even", "odd"],
        "split_oracle_uplifts": split_oracle_uplifts,
        "split_oracle_margins": split_margins,
        "paired_truth_rows": paired_truth_rows,
        "seed_vector_sha256": seed_hash,
        "proposal_fields_read": [],
    }


_FORBIDDEN_SELECTION_KEY_FRAGMENTS = (
    "proposal_score",
    "method",
    "model",
    "comparator",
    "predicted",
    "selected_action",
)


def _reject_method_dependent_selection_fields(
    value: Any,
    *,
    path: str,
) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if key == "proposal_fields_read":
                if nested != []:
                    raise ValueError(
                        "oracle selection contains method-dependent proposal reads"
                    )
                continue
            if any(
                fragment in lowered for fragment in _FORBIDDEN_SELECTION_KEY_FRAGMENTS
            ):
                raise ValueError(
                    f"oracle selection contains method-dependent field {path}.{key}"
                )
            _reject_method_dependent_selection_fields(
                nested,
                path=f"{path}.{key}",
            )
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_method_dependent_selection_fields(
                nested,
                path=f"{path}[{index}]",
            )


def _shortlist_row_score(
    row: Mapping[str, Any],
    *,
    gate: Mapping[str, Any],
) -> tuple[float, ...]:
    baseline_success = float(row["baseline_success"])
    split_baseline = [float(value) for value in row["split_baseline_success"]]
    oracle_id = str(row["oracle_action_id"])
    stable = list(row["split_oracle_action_ids"]) == [oracle_id, oracle_id]
    nonsaturated = float(
        gate["pooled_baseline_success_min"]
    ) <= baseline_success <= float(gate["pooled_baseline_success_max"]) and all(
        float(gate["split_baseline_success_min"])
        <= value
        <= float(gate["split_baseline_success_max"])
        for value in split_baseline
    )
    return (
        float(bool(row.get("eligible", False))),
        float(stable),
        float(nonsaturated),
        min(float(value) for value in row["split_oracle_margins"]),
        float(row["pooled_oracle_margin"]),
        float(row["pooled_oracle_uplift"]),
        min(baseline_success, 1.0 - baseline_success),
    )


def select_qualification_shortlist(
    scout_assessments: Sequence[Mapping[str, Any]],
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Choose a deterministic, method-blind qualification cell shortlist."""

    rows = [deepcopy(dict(row)) for row in scout_assessments]
    if not rows:
        raise ValueError("oracle qualification shortlist requires scout assessments")
    _reject_method_dependent_selection_fields(rows, path="scout_assessments")
    gate = dict(protocol.get("context_gate", {}))
    required_oracles = [
        str(value) for value in gate.get("required_oracle_action_ids", ())
    ]
    if len(required_oracles) != 3 or len(set(required_oracles)) != 3:
        raise ValueError("oracle qualification shortlist requires three oracles")
    limit = int(
        dict(protocol.get("context_development", {})).get(
            "qualification_physical_cell_limit",
            0,
        )
    )
    if limit <= 0:
        raise ValueError("oracle qualification shortlist limit must be positive")
    best_by_cell_oracle: dict[tuple[str, str], dict[str, Any]] = {}
    best_by_cell: dict[str, dict[str, Any]] = {}
    for row in rows:
        cell_id = str(row.get("physical_cell_id", "")).strip()
        context_id = str(row.get("analysis_context_id", "")).strip()
        oracle_id = str(row.get("oracle_action_id", "")).strip()
        if not cell_id or not context_id:
            raise ValueError("oracle scout assessment identity is incomplete")
        if oracle_id not in required_oracles:
            continue
        score = _shortlist_row_score(row, gate=gate)
        candidate = {
            "physical_cell_id": cell_id,
            "analysis_context_id": context_id,
            "oracle_action_id": oracle_id,
            "score": score,
        }
        for key in ((cell_id, oracle_id), cell_id):
            target = best_by_cell_oracle if isinstance(key, tuple) else best_by_cell
            current = target.get(key)
            if (
                current is None
                or score > tuple(current["score"])
                or (
                    score == tuple(current["score"])
                    and context_id < str(current["analysis_context_id"])
                )
            ):
                target[key] = candidate
    if not best_by_cell:
        raise ValueError("oracle scout produced no required-oracle cell")

    def ranked(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            (deepcopy(dict(value)) for value in values),
            key=lambda value: (
                *(-float(item) for item in value["score"]),
                str(value["physical_cell_id"]),
                str(value["analysis_context_id"]),
            ),
        )

    selected: set[str] = set()
    per_oracle_quota = math.ceil(limit / len(required_oracles))
    oracle_rankings = {}
    for oracle_id in required_oracles:
        ranking = ranked(
            [
                value
                for (cell_id, candidate_oracle), value in best_by_cell_oracle.items()
                if cell_id and candidate_oracle == oracle_id
            ]
        )
        oracle_rankings[oracle_id] = [
            str(value["physical_cell_id"]) for value in ranking
        ]
        selected.update(oracle_rankings[oracle_id][:per_oracle_quota])
    if len(selected) > limit:
        selected = {
            str(value["physical_cell_id"])
            for value in ranked([best_by_cell[cell_id] for cell_id in selected])[:limit]
        }
    if len(selected) < limit:
        for value in ranked(list(best_by_cell.values())):
            selected.add(str(value["physical_cell_id"]))
            if len(selected) == min(limit, len(best_by_cell)):
                break
    physical_cell_ids = sorted(selected)
    ordered_source = sorted(rows, key=lambda row: str(row["analysis_context_id"]))
    return {
        "schema_version": "oracle-qualification-shortlist-v1",
        "physical_cell_ids": physical_cell_ids,
        "physical_cell_count": len(physical_cell_ids),
        "physical_cell_limit": limit,
        "per_oracle_quota": per_oracle_quota,
        "required_oracle_action_ids": required_oracles,
        "oracle_cell_rankings": oracle_rankings,
        "source_assessment_sha256": canonical_sha256(ordered_source),
        "proposal_fields_read": [],
    }


def select_oracle_worker_plan(
    measurements: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    *,
    logical_cpu_count: int,
    ram_total_gib: float,
) -> dict[str, Any]:
    """Select the smallest reproducible oracle plan inside the 97% band."""

    from .compute_profile import select_cpu_worker_budget

    runtime = dict(protocol.get("runtime", {}))
    candidates = [int(value) for value in runtime.get("candidate_worker_slots", ())]
    if candidates != [42, 48, 52]:
        raise ValueError("oracle worker candidates differ")
    if int(runtime.get("native_threads_per_worker", 0)) != 1:
        raise ValueError("oracle truth workers require one native thread")
    plans = {
        42: {
            "worker_slots": 42,
            "outer_action_units": 3,
            "inner_workers_per_unit": 14,
        },
        48: {
            "worker_slots": 48,
            "outer_action_units": 3,
            "inner_workers_per_unit": 16,
        },
        52: {
            "worker_slots": 52,
            "outer_action_units": 4,
            "inner_workers_per_unit": 13,
        },
    }
    policy = {
        "status": "pilot_pending",
        "cpu": {
            "pilot_worker_slot_candidates": candidates,
            "logical_cpu_reserve": int(runtime["minimum_reserved_logical_cpus"]),
            "native_threads_per_worker": 1,
            "pilot_repeats_per_candidate": 3,
            "selection_metric": "median_completed_replications_per_second",
            "near_optimal_fraction": float(runtime["near_best_fraction"]),
            "maximum_ram_fraction": float(runtime["maximum_ram_fraction"]),
            "result_identity_required": True,
        },
        "gpu": {
            "device": str(runtime["gpu_device"]),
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
        measurements,
        policy,
        logical_cpu_count=int(logical_cpu_count),
        ram_total_gib=float(ram_total_gib),
    )
    return {
        **selected,
        "selected_plan": deepcopy(plans[int(selected["selected_worker_slots"])]),
    }


def _pair_value(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    contexts = sorted(
        (deepcopy(dict(row)) for row in rows),
        key=lambda row: str(row["analysis_context_id"]),
    )
    split_margins = [
        float(value) for row in contexts for value in row["split_oracle_margins"]
    ]
    baseline_successes = [float(row["baseline_success"]) for row in contexts]
    oracle_counts = Counter(str(row["oracle_action_id"]) for row in contexts)
    return {
        "physical_cell_id": str(contexts[0]["physical_cell_id"]),
        "contexts": contexts,
        "context_ids": tuple(str(row["analysis_context_id"]) for row in contexts),
        "oracle_counts": oracle_counts,
        "oracle_key": tuple(sorted(oracle_counts.items())),
        "switch_count": int(
            str(contexts[0]["oracle_action_id"]) != str(contexts[1]["oracle_action_id"])
        ),
        "minimum_split_margin": min(split_margins),
        "minimum_pooled_uplift": min(
            float(row["pooled_oracle_uplift"]) for row in contexts
        ),
        "minimum_saturation_distance": min(
            min(value, 1.0 - value) for value in baseline_successes
        ),
        "process_level": float(contexts[0]["g_process_time_multiplier"]),
        "transport_level": float(contexts[0]["transport_time_multiplier"]),
        "g_buffer_level": int(contexts[0]["g_input_buffer_capacity"]),
    }


def _pair_is_better(
    candidate: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    candidate_score = (
        float(candidate["minimum_split_margin"]),
        float(candidate["minimum_pooled_uplift"]),
        float(candidate["minimum_saturation_distance"]),
    )
    current_score = (
        float(current["minimum_split_margin"]),
        float(current["minimum_pooled_uplift"]),
        float(current["minimum_saturation_distance"]),
    )
    if candidate_score != current_score:
        return candidate_score > current_score
    return tuple(candidate["context_ids"]) < tuple(current["context_ids"])


def _cell_pair_options(
    rows: Sequence[Mapping[str, Any]],
    *,
    minimum_deadline_separation: float,
) -> list[dict[str, Any]]:
    by_oracle_key: dict[tuple[tuple[str, int], ...], dict[str, Any]] = {}
    for left, right in combinations(rows, 2):
        if str(left["physical_cell_id"]) != str(right["physical_cell_id"]):
            raise ValueError("oracle cell pair crosses physical cells")
        if (
            abs(float(left["due_shift_min"]) - float(right["due_shift_min"]))
            < minimum_deadline_separation - 1e-12
        ):
            continue
        for field in (
            "g_process_time_multiplier",
            "transport_time_multiplier",
            "g_input_buffer_capacity",
            "d_output_buffer_capacity",
        ):
            if left[field] != right[field]:
                raise ValueError("oracle physical-cell factors differ inside a pair")
        candidate = _pair_value((left, right))
        key = tuple(candidate["oracle_key"])
        current = by_oracle_key.get(key)
        if current is None or _pair_is_better(candidate, current):
            by_oracle_key[key] = candidate
    return [by_oracle_key[key] for key in sorted(by_oracle_key)]


def _state_is_better(
    candidate: Mapping[str, Any],
    current: Mapping[str, Any],
) -> bool:
    candidate_score = (
        float(candidate["minimum_split_margin"]),
        float(candidate["minimum_pooled_uplift"]),
        float(candidate["minimum_saturation_distance"]),
    )
    current_score = (
        float(current["minimum_split_margin"]),
        float(current["minimum_pooled_uplift"]),
        float(current["minimum_saturation_distance"]),
    )
    if candidate_score != current_score:
        return candidate_score > current_score
    return tuple(candidate["context_ids"]) < tuple(current["context_ids"])


def select_oracle_diverse_contexts(
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    """Select four physical cells by a deterministic method-blind DP."""

    rows = [deepcopy(dict(row)) for row in candidate_rows]
    if not rows:
        raise ValueError("oracle context selection requires candidate rows")
    _reject_method_dependent_selection_fields(rows, path="candidate_rows")
    context_ids = [str(row.get("analysis_context_id", "")) for row in rows]
    if any(not context_id for context_id in context_ids) or len(context_ids) != len(
        set(context_ids)
    ):
        raise ValueError("oracle candidate context IDs must be nonempty and unique")
    required_oracles = tuple(str(value) for value in gate["required_oracle_action_ids"])
    if len(required_oracles) != 3 or len(set(required_oracles)) != 3:
        raise ValueError("oracle selection requires exactly three oracle actions")
    eligible = [row for row in rows if row.get("eligible") is True]
    if any(
        str(row.get("oracle_action_id", "")) not in required_oracles for row in eligible
    ):
        raise ValueError("oracle eligible context has an unexpected oracle action")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        grouped[str(row["physical_cell_id"])].append(row)
    minimum_deadline_separation = float(gate["minimum_deadline_separation_min"])
    pair_options = {
        cell_id: _cell_pair_options(
            sorted(
                cell_rows,
                key=lambda row: str(row["analysis_context_id"]),
            ),
            minimum_deadline_separation=minimum_deadline_separation,
        )
        for cell_id, cell_rows in sorted(grouped.items())
    }
    pair_options = {
        cell_id: options for cell_id, options in pair_options.items() if options
    }
    target_cells = int(gate["physical_cell_count"])
    contexts_per_cell = int(gate["contexts_per_physical_cell"])
    if contexts_per_cell != 2:
        raise ValueError("oracle selector supports two deadlines per physical cell")
    maximum_frequency = int(gate["maximum_oracle_frequency"])
    required_switches = int(gate["minimum_same_trace_oracle_switch_count"])
    initial_counts = tuple((action_id, 0) for action_id in required_oracles)
    initial_key = (0, initial_counts, 0, (), (), ())
    states: dict[tuple[Any, ...], dict[str, Any]] = {
        initial_key: {
            "pairs": [],
            "context_ids": (),
            "minimum_split_margin": math.inf,
            "minimum_pooled_uplift": math.inf,
            "minimum_saturation_distance": math.inf,
        }
    }
    for cell_id in sorted(pair_options):
        next_states = dict(states)
        for key, state in states.items():
            selected_count = int(key[0])
            if selected_count >= target_cells:
                continue
            existing_counts = dict(key[1])
            for pair in pair_options[cell_id]:
                counts = dict(existing_counts)
                for action_id, count in pair["oracle_counts"].items():
                    counts[action_id] += int(count)
                if any(value > maximum_frequency for value in counts.values()):
                    continue
                switch_count = min(
                    required_switches,
                    int(key[2]) + int(pair["switch_count"]),
                )
                process_levels = tuple(sorted({*key[3], float(pair["process_level"])}))
                transport_levels = tuple(
                    sorted({*key[4], float(pair["transport_level"])})
                )
                g_buffer_levels = tuple(sorted({*key[5], int(pair["g_buffer_level"])}))
                new_key = (
                    selected_count + 1,
                    tuple(
                        (action_id, counts[action_id]) for action_id in required_oracles
                    ),
                    switch_count,
                    process_levels,
                    transport_levels,
                    g_buffer_levels,
                )
                new_pairs = [*state["pairs"], pair]
                new_context_ids = tuple(
                    sorted(
                        context_id
                        for selected_pair in new_pairs
                        for context_id in selected_pair["context_ids"]
                    )
                )
                candidate_state = {
                    "pairs": new_pairs,
                    "context_ids": new_context_ids,
                    "minimum_split_margin": min(
                        float(state["minimum_split_margin"]),
                        float(pair["minimum_split_margin"]),
                    ),
                    "minimum_pooled_uplift": min(
                        float(state["minimum_pooled_uplift"]),
                        float(pair["minimum_pooled_uplift"]),
                    ),
                    "minimum_saturation_distance": min(
                        float(state["minimum_saturation_distance"]),
                        float(pair["minimum_saturation_distance"]),
                    ),
                }
                current = next_states.get(new_key)
                if current is None or _state_is_better(candidate_state, current):
                    next_states[new_key] = candidate_state
        states = next_states
    minimum_frequency = int(gate["minimum_oracle_frequency"])
    final_states = []
    for key, state in states.items():
        counts = dict(key[1])
        if int(key[0]) != target_cells:
            continue
        if any(
            value < minimum_frequency or value > maximum_frequency
            for value in counts.values()
        ):
            continue
        if int(key[2]) < required_switches:
            continue
        if len(key[3]) < int(gate["minimum_process_level_count"]):
            continue
        if len(key[4]) < int(gate["minimum_transport_level_count"]):
            continue
        if len(key[5]) < int(gate["minimum_g_input_buffer_level_count"]):
            continue
        factor_spread = len(key[3]) + len(key[4]) + len(key[5])
        final_states.append((key, state, factor_spread))
    if not final_states:
        raise ValueError("no oracle context selection satisfies the diversity gate")
    final_states.sort(
        key=lambda item: (
            -float(item[1]["minimum_split_margin"]),
            -float(item[1]["minimum_pooled_uplift"]),
            -float(item[1]["minimum_saturation_distance"]),
            -int(item[2]),
            tuple(item[1]["context_ids"]),
        )
    )
    final_key, selected_state, factor_spread = final_states[0]
    selected_contexts = sorted(
        (
            deepcopy(dict(row))
            for pair in selected_state["pairs"]
            for row in pair["contexts"]
        ),
        key=lambda row: str(row["analysis_context_id"]),
    )
    selected_ids = {str(row["analysis_context_id"]) for row in selected_contexts}
    rejection_ledger = []
    for row in sorted(rows, key=lambda value: str(value["analysis_context_id"])):
        context_id = str(row["analysis_context_id"])
        if context_id in selected_ids:
            continue
        reasons = list(row.get("rejection_reasons", ()))
        if row.get("eligible") is True:
            reasons.append("not_selected_by_global_lexicographic_objective")
        rejection_ledger.append(
            {
                "analysis_context_id": context_id,
                "eligible": bool(row.get("eligible")),
                "rejection_reasons": reasons,
            }
        )
    counts = dict(final_key[1])
    actual_switches = sum(int(pair["switch_count"]) for pair in selected_state["pairs"])
    return {
        "schema_version": "oracle-context-selection-v1",
        "analysis_context_count": len(selected_contexts),
        "physical_cell_count": len(selected_state["pairs"]),
        "contexts_per_physical_cell": contexts_per_cell,
        "selected_context_ids": [
            str(row["analysis_context_id"]) for row in selected_contexts
        ],
        "selected_contexts": selected_contexts,
        "oracle_action_frequencies": {
            action_id: int(counts[action_id]) for action_id in sorted(counts)
        },
        "same_trace_oracle_switch_count": actual_switches,
        "factor_level_counts": {
            "g_process_time_multiplier": len(final_key[3]),
            "transport_time_multiplier": len(final_key[4]),
            "g_input_buffer_capacity": len(final_key[5]),
        },
        "selection_objective": {
            "minimum_split_margin": float(selected_state["minimum_split_margin"]),
            "minimum_pooled_uplift": float(selected_state["minimum_pooled_uplift"]),
            "minimum_saturation_distance": float(
                selected_state["minimum_saturation_distance"]
            ),
            "factor_spread_score": int(factor_spread),
        },
        "rejection_ledger": rejection_ledger,
        "method_dependent_fields_read": [],
    }


def _require_git_commit(value: Any, *, name: str) -> str:
    commit = str(value).lower()
    if len(commit) != 40 or any(character not in _HEX for character in commit):
        raise ValueError(f"{name} must be a full Git commit")
    return commit


def build_context_freeze(
    protocol: Mapping[str, Any],
    selection: Mapping[str, Any],
    *,
    source_commit: str,
    scout_matrix_sha256: str,
    qualification_matrix_sha256: str,
    frozen_context_configs: Sequence[Mapping[str, Any]] | None = None,
    frozen_physical_cells: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bind the selected contexts before method or confirmation truth opens."""

    if selection.get("schema_version") != "oracle-context-selection-v1":
        raise ValueError("oracle context selection schema differs")
    payload = {
        "schema_version": "oracle-context-freeze-v1",
        "formal_method_truth_opened": False,
        "formal_confirmation_truth_opened": False,
        "source_commit": _require_git_commit(
            source_commit,
            name="oracle context-freeze source commit",
        ),
        "protocol_sha256": canonical_sha256(protocol),
        "scout_matrix_sha256": _require_sha256(
            scout_matrix_sha256,
            name="oracle scout matrix",
        ),
        "qualification_matrix_sha256": _require_sha256(
            qualification_matrix_sha256,
            name="oracle qualification matrix",
        ),
        "selection": deepcopy(dict(selection)),
    }
    if (frozen_context_configs is None) != (frozen_physical_cells is None):
        raise ValueError("oracle frozen context and physical configs must be paired")
    if frozen_context_configs is not None and frozen_physical_cells is not None:
        contexts = sorted(
            (deepcopy(dict(row)) for row in frozen_context_configs),
            key=lambda row: str(row["analysis_context_id"]),
        )
        physical_cells = sorted(
            (deepcopy(dict(row)) for row in frozen_physical_cells),
            key=lambda row: str(row["physical_cell_id"]),
        )
        selected_context_ids = set(selection["selected_context_ids"])
        selected_physical_ids = {
            str(row["physical_cell_id"]) for row in selection["selected_contexts"]
        }
        if {
            str(row.get("analysis_context_id", "")) for row in contexts
        } != selected_context_ids or {
            str(row.get("physical_cell_id", "")) for row in physical_cells
        } != selected_physical_ids:
            raise ValueError("oracle frozen config identities differ from selection")
        for row in contexts:
            if canonical_sha256(row.get("proposal_config")) != _require_sha256(
                row.get("proposal_config_sha256"),
                name="oracle proposal config",
            ):
                raise ValueError("oracle proposal config hash differs")
        for row in physical_cells:
            if canonical_sha256(row.get("config")) != _require_sha256(
                row.get("config_sha256"),
                name="oracle physical config",
            ):
                raise ValueError("oracle physical config hash differs")
        payload["frozen_context_configs"] = contexts
        payload["frozen_physical_cells"] = physical_cells
    payload["context_freeze_identity_sha256"] = canonical_sha256(payload)
    return payload


def validate_context_freeze(
    freeze: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any] | None = None,
    source_commit: str | None = None,
    scout_matrix_sha256: str | None = None,
    qualification_matrix_sha256: str | None = None,
) -> dict[str, Any]:
    """Authenticate a context freeze and its pre-truth information boundary."""

    value = deepcopy(dict(freeze))
    if value.get("schema_version") != "oracle-context-freeze-v1":
        raise ValueError("oracle context freeze schema differs")
    identity = _require_sha256(
        value.pop("context_freeze_identity_sha256", None),
        name="oracle context freeze identity",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("oracle context freeze identity differs")
    if value.get("formal_method_truth_opened") is not False:
        raise ValueError("oracle context freeze must precede formal method truth")
    if value.get("formal_confirmation_truth_opened") is not False:
        raise ValueError("oracle context freeze must precede confirmation truth")
    observed_commit = _require_git_commit(
        value.get("source_commit"),
        name="oracle context-freeze source commit",
    )
    observed_protocol = _require_sha256(
        value.get("protocol_sha256"),
        name="oracle context-freeze protocol",
    )
    observed_scout = _require_sha256(
        value.get("scout_matrix_sha256"),
        name="oracle scout matrix",
    )
    observed_qualification = _require_sha256(
        value.get("qualification_matrix_sha256"),
        name="oracle qualification matrix",
    )
    if protocol is not None and observed_protocol != canonical_sha256(protocol):
        raise ValueError("oracle context-freeze protocol hash differs")
    if source_commit is not None and observed_commit != _require_git_commit(
        source_commit,
        name="expected oracle context-freeze source commit",
    ):
        raise ValueError("oracle context-freeze source commit differs")
    if scout_matrix_sha256 is not None and observed_scout != _require_sha256(
        scout_matrix_sha256,
        name="expected oracle scout matrix",
    ):
        raise ValueError("oracle scout matrix hash differs")
    if (
        qualification_matrix_sha256 is not None
        and observed_qualification
        != _require_sha256(
            qualification_matrix_sha256,
            name="expected oracle qualification matrix",
        )
    ):
        raise ValueError("oracle qualification matrix hash differs")
    selection = dict(value.get("selection", {}))
    if selection.get("schema_version") != "oracle-context-selection-v1":
        raise ValueError("oracle frozen context selection schema differs")
    selected_ids = [str(item) for item in selection.get("selected_context_ids", ())]
    selected_contexts = list(selection.get("selected_contexts", ()))
    if (
        len(selected_ids) != len(set(selected_ids))
        or len(selected_ids) != len(selected_contexts)
        or selected_ids
        != [str(row.get("analysis_context_id")) for row in selected_contexts]
    ):
        raise ValueError("oracle frozen context identities differ")
    expected_count = int(selection.get("analysis_context_count", -1))
    if protocol is not None:
        gate = dict(protocol.get("context_gate", {}))
        expected_count = int(gate["physical_cell_count"]) * int(
            gate["contexts_per_physical_cell"]
        )
    if len(selected_ids) != expected_count:
        raise ValueError("oracle frozen context count differs")
    if selection.get("method_dependent_fields_read") != []:
        raise ValueError("oracle context freeze contains method-dependent selection")
    if protocol is not None:
        try:
            recomputed = select_oracle_diverse_contexts(
                selected_contexts,
                gate=protocol["context_gate"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("oracle frozen selection fails the diversity gate") from exc
        for field in (
            "analysis_context_count",
            "physical_cell_count",
            "contexts_per_physical_cell",
            "selected_context_ids",
            "oracle_action_frequencies",
            "same_trace_oracle_switch_count",
            "factor_level_counts",
        ):
            if selection.get(field) != recomputed.get(field):
                raise ValueError("oracle frozen selection diversity gate differs")
    frozen_contexts = value.get("frozen_context_configs", ())
    frozen_cells = value.get("frozen_physical_cells", ())
    if bool(frozen_contexts) != bool(frozen_cells):
        raise ValueError("oracle frozen context and physical configs differ")
    if frozen_contexts:
        if not isinstance(frozen_contexts, Sequence) or isinstance(
            frozen_contexts,
            (str, bytes),
        ):
            raise TypeError("oracle frozen context configs must be a sequence")
        if not isinstance(frozen_cells, Sequence) or isinstance(
            frozen_cells,
            (str, bytes),
        ):
            raise TypeError("oracle frozen physical cells must be a sequence")
        context_config_rows = [deepcopy(dict(row)) for row in frozen_contexts]
        physical_rows = [deepcopy(dict(row)) for row in frozen_cells]
        if [str(row["analysis_context_id"]) for row in context_config_rows] != sorted(
            selected_ids
        ):
            raise ValueError("oracle frozen proposal config identities differ")
        selected_physical_ids = sorted(
            {str(row["physical_cell_id"]) for row in selected_contexts}
        )
        if [str(row["physical_cell_id"]) for row in physical_rows] != (
            selected_physical_ids
        ):
            raise ValueError("oracle frozen physical config identities differ")
        for row in context_config_rows:
            if str(row.get("physical_cell_id", "")) not in selected_physical_ids:
                raise ValueError("oracle proposal config physical binding differs")
            if canonical_sha256(row.get("proposal_config")) != _require_sha256(
                row.get("proposal_config_sha256"),
                name="oracle frozen proposal config",
            ):
                raise ValueError("oracle proposal config hash differs")
        for row in physical_rows:
            if canonical_sha256(row.get("config")) != _require_sha256(
                row.get("config_sha256"),
                name="oracle frozen physical config",
            ):
                raise ValueError("oracle physical config hash differs")
    return {
        "schema_version": "oracle-context-freeze-audit-v1",
        "valid": True,
        "context_freeze_identity_sha256": identity,
        "analysis_context_count": len(selected_ids),
        "source_commit": observed_commit,
        "scout_matrix_sha256": observed_scout,
        "qualification_matrix_sha256": observed_qualification,
        "frozen_context_config_count": len(frozen_contexts),
        "frozen_physical_cell_count": len(frozen_cells),
    }


def validate_attempt_ledger(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """Validate immutable, consecutive oracle attempts and evidence partitions."""

    value = deepcopy(dict(ledger))
    if value.get("schema_version") != "oracle-attempt-ledger-v1":
        raise ValueError("oracle attempt ledger schema differs")
    ledger_identity = _require_sha256(
        value.pop("ledger_identity_sha256", None),
        name="oracle attempt ledger identity",
    )
    if canonical_sha256(value) != ledger_identity:
        raise ValueError("oracle attempt ledger identity differs")
    attempts = value.get("attempts")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        raise TypeError("oracle attempts must be a sequence")
    if not attempts:
        raise ValueError("oracle attempt ledger must retain at least one attempt")
    previous_identity = None
    identities = set()
    failure_categories = []
    required_source_hashes = {
        "source_commit",
        "protocol_sha256",
        "configuration_sha256",
        "seed_manifest_sha256",
        "result_manifest_sha256",
    }
    for expected_index, raw_attempt in enumerate(attempts, start=1):
        attempt = deepcopy(dict(raw_attempt))
        attempt_identity = _require_sha256(
            attempt.pop("attempt_identity_sha256", None),
            name="oracle attempt identity",
        )
        if canonical_sha256(attempt) != attempt_identity:
            raise ValueError("oracle attempt identity differs")
        if attempt_identity in identities:
            raise ValueError("oracle attempt identities must be unique")
        identities.add(attempt_identity)
        if (
            int(attempt.get("attempt_index", -1)) != expected_index
            or attempt.get("attempt_id") != f"attempt-{expected_index:04d}"
        ):
            raise ValueError("oracle attempt IDs must be consecutive")
        if not str(attempt.get("stage_id", "")):
            raise ValueError("oracle attempt stage ID is required")
        if attempt.get("previous_attempt_identity_sha256") != previous_identity:
            raise ValueError("oracle attempt identity chain differs")
        source_hashes = dict(attempt.get("source_hashes", {}))
        if set(source_hashes) != required_source_hashes:
            raise ValueError("oracle attempt source hashes differ")
        _require_git_commit(
            source_hashes["source_commit"],
            name="oracle attempt source commit",
        )
        for field in sorted(required_source_hashes - {"source_commit"}):
            _require_sha256(source_hashes[field], name=f"oracle attempt {field}")
        partition = attempt.get("evidence_partition")
        if partition not in {"development", "confirmation"}:
            raise ValueError("oracle attempt evidence partition differs")
        confirmation_truth_used = attempt.get("confirmation_truth_used")
        if not isinstance(confirmation_truth_used, bool):
            raise TypeError("oracle confirmation-truth use flag must be boolean")
        if partition == "development" and confirmation_truth_used:
            raise ValueError("oracle development attempt cannot use confirmation truth")
        terminal = attempt.get("terminal")
        if not isinstance(terminal, Mapping):
            raise TypeError("oracle attempt must have exactly one terminal record")
        if set(terminal) != {"status", "failure_category"}:
            raise ValueError("oracle attempt terminal record differs")
        status = terminal.get("status")
        if status not in {"passed", "failed", "invalid"}:
            raise ValueError("oracle attempt terminal status differs")
        failure_category = terminal.get("failure_category")
        if status == "passed":
            if failure_category is not None:
                raise ValueError("passed oracle attempt cannot have a failure category")
        elif not isinstance(failure_category, str) or not failure_category:
            raise ValueError("failed oracle attempt must retain its failure category")
        else:
            failure_categories.append(failure_category)
        previous_identity = attempt_identity
    return {
        "schema_version": "oracle-attempt-ledger-audit-v1",
        "valid": True,
        "ledger_identity_sha256": ledger_identity,
        "attempt_count": len(attempts),
        "failure_categories": failure_categories,
        "terminal_statuses": [str(dict(row["terminal"])["status"]) for row in attempts],
    }


def _oracle_ndcg_at_k(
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


def _evaluate_oracle_method_rows(
    contexts: Sequence[Mapping[str, Any]],
    *,
    method_id: str,
) -> dict[str, Any]:
    rows = []
    signature_hits: dict[str, list[bool]] = defaultdict(list)
    for raw_context in contexts:
        context = deepcopy(dict(raw_context))
        context_id = str(context.get("analysis_context_id", "")).strip()
        oracle_id = str(context.get("oracle_action_id", "")).strip()
        oracle_signature = str(context.get("oracle_signature", "")).strip()
        if not context_id or not oracle_id or not oracle_signature:
            raise ValueError("oracle method context identity is incomplete")
        truth_by_id: dict[str, dict[str, Any]] = {}
        for raw_truth in context.get("truth_rows", ()):
            truth = deepcopy(dict(raw_truth))
            action_id = str(truth.get("action_id", "")).strip()
            delta = float(truth.get("delta_p_hat", math.nan))
            cost = float(truth.get("cost", math.nan))
            signature = str(truth.get("action_signature", "")).strip()
            if (
                not action_id
                or action_id in truth_by_id
                or not math.isfinite(delta)
                or not math.isfinite(cost)
                or cost < 0.0
                or not signature
            ):
                raise ValueError("oracle method truth rows are invalid")
            truth["delta_p_hat"] = delta
            truth["cost"] = cost
            truth["action_signature"] = signature
            truth_by_id[action_id] = truth
        if oracle_id not in truth_by_id or len(truth_by_id) < 2:
            raise ValueError("oracle method truth lacks its declared oracle")
        truth_order = sorted(
            truth_by_id,
            key=lambda action_id: (
                -float(truth_by_id[action_id]["delta_p_hat"]),
                float(truth_by_id[action_id]["cost"]),
                action_id,
            ),
        )
        if truth_order[0] != oracle_id:
            raise ValueError("oracle declared oracle differs from paired truth")
        if truth_by_id[oracle_id]["action_signature"] != oracle_signature:
            raise ValueError("oracle declared oracle signature differs from truth")
        rankings = context.get("rankings")
        if not isinstance(rankings, Mapping):
            raise TypeError("oracle method rankings must be a mapping")
        full_order = [str(value) for value in rankings.get(method_id, ())]
        if (
            not full_order
            or len(full_order) != len(set(full_order))
            or not set(truth_by_id).issubset(full_order)
        ):
            raise ValueError("oracle method ranking must cover truth support")
        order = [action_id for action_id in full_order if action_id in truth_by_id]
        selected_id = order[0]
        selected_signature = str(truth_by_id[selected_id]["action_signature"])
        exact = selected_id == oracle_id
        signature_match = selected_signature == oracle_signature
        top3 = oracle_id in order[:3]
        truth_delta = {
            action_id: float(row["delta_p_hat"])
            for action_id, row in truth_by_id.items()
        }
        regret = float(truth_delta[oracle_id] - truth_delta[selected_id])
        if regret < -1e-12:
            raise ValueError("oracle selected action exceeds the declared oracle")
        regret = max(0.0, regret)
        row = {
            "analysis_context_id": context_id,
            "oracle_action_id": oracle_id,
            "oracle_signature": oracle_signature,
            "method_id": str(method_id),
            "selected_action_id": selected_id,
            "selected_signature": selected_signature,
            "exact_top1_match": exact,
            "signature_match": signature_match,
            "top3_contains_oracle": top3,
            "ndcg_at_5": _oracle_ndcg_at_k(
                order,
                truth_order,
                truth_delta,
                k=5,
            ),
            "selected_action_uplift_regret": regret,
        }
        rows.append(row)
        signature_hits[oracle_signature].append(signature_match)
    signature_recalls = {
        signature: float(np.mean(values))
        for signature, values in sorted(signature_hits.items())
    }
    if len(signature_recalls) != 3:
        raise ValueError("oracle method metrics require three oracle signatures")
    regrets = [float(row["selected_action_uplift_regret"]) for row in rows]
    return {
        "method_id": str(method_id),
        "context_rows": rows,
        "exact_top1_match_count": sum(int(row["exact_top1_match"]) for row in rows),
        "signature_match_count": sum(int(row["signature_match"]) for row in rows),
        "top3_contains_oracle_count": sum(
            int(row["top3_contains_oracle"]) for row in rows
        ),
        "signature_recalls": signature_recalls,
        "macro_signature_recall": float(np.mean(list(signature_recalls.values()))),
        "mean_ndcg_at_5": float(np.mean([row["ndcg_at_5"] for row in rows])),
        "mean_uplift_regret": float(np.mean(regrets)),
        "maximum_uplift_regret": max(regrets),
    }


def evaluate_oracle_method(
    *,
    contexts: Sequence[Mapping[str, Any]],
    primary_method_id: str,
    deterministic_comparator_ids: Sequence[str],
    gate: Mapping[str, Any],
    seeded_random_distribution: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the frozen eight-context primary method and comparators."""

    context_rows = [deepcopy(dict(row)) for row in contexts]
    context_ids = [str(row.get("analysis_context_id", "")) for row in context_rows]
    if len(context_rows) != 8 or len(set(context_ids)) != 8:
        raise ValueError("oracle method evaluation requires eight unique contexts")
    primary_id = str(primary_method_id).strip()
    comparator_ids = [str(value).strip() for value in deterministic_comparator_ids]
    if (
        not primary_id
        or len(comparator_ids) < 2
        or len(comparator_ids) != len(set(comparator_ids))
        or primary_id in comparator_ids
    ):
        raise ValueError("oracle primary and deterministic comparator IDs differ")
    method_ids = [primary_id, *comparator_ids]
    methods = {
        method_id: _evaluate_oracle_method_rows(context_rows, method_id=method_id)
        for method_id in method_ids
    }
    primary = methods[primary_id]
    metric_contract = (
        ("exact_top1_match_count", 1.0),
        ("signature_match_count", 1.0),
        ("top3_contains_oracle_count", 1.0),
        ("mean_ndcg_at_5", 1.0),
        ("mean_uplift_regret", -1.0),
    )
    tolerance = 1e-12
    comparisons = {}
    for comparator_id in comparator_ids:
        comparator = methods[comparator_id]
        outcomes = {}
        for metric_id, direction in metric_contract:
            difference = direction * (
                float(primary[metric_id]) - float(comparator[metric_id])
            )
            if difference > tolerance:
                outcome = "win"
            elif difference < -tolerance:
                outcome = "loss"
            else:
                outcome = "tie"
            outcomes[metric_id] = outcome
        comparisons[comparator_id] = {
            "metric_outcomes": outcomes,
            "win_count": sum(value == "win" for value in outcomes.values()),
            "tie_count": sum(value == "tie" for value in outcomes.values()),
            "loss_count": sum(value == "loss" for value in outcomes.values()),
        }
    random_value = deepcopy(dict(seeded_random_distribution))
    replicate_count = int(random_value.get("replicate_count", 0))
    if replicate_count != int(gate["random_permutation_replicates"]):
        raise ValueError("oracle seeded-random replicate count differs")
    random_ndcg = np.asarray(random_value.get("mean_ndcg_at_5", ()), dtype=float)
    random_regret = np.asarray(
        random_value.get("mean_uplift_regret", ()),
        dtype=float,
    )
    if (
        random_ndcg.shape != (replicate_count,)
        or random_regret.shape != (replicate_count,)
        or not np.all(np.isfinite(random_ndcg))
        or not np.all(np.isfinite(random_regret))
        or np.any(random_regret < 0.0)
    ):
        raise ValueError("oracle seeded-random metric distribution differs")
    random_benchmarks = {
        "mean_ndcg_at_5_95th_percentile": float(np.quantile(random_ndcg, 0.95)),
        "negative_mean_uplift_regret_95th_percentile": float(
            np.quantile(-random_regret, 0.95)
        ),
    }
    comparator_minimum = int(gate["minimum_deterministic_comparator_metric_wins"])
    checks = {
        "minimum_exact_top1_matches": (
            int(primary["exact_top1_match_count"])
            >= int(gate["minimum_exact_top1_matches"])
        ),
        "minimum_signature_matches": (
            int(primary["signature_match_count"])
            >= int(gate["minimum_signature_matches"])
        ),
        "minimum_top3_contains_oracle": (
            int(primary["top3_contains_oracle_count"])
            >= int(gate["minimum_top3_contains_oracle"])
        ),
        "minimum_macro_signature_recall": (
            float(primary["macro_signature_recall"])
            >= float(gate["minimum_macro_signature_recall"])
        ),
        "minimum_mean_ndcg_at_5": (
            float(primary["mean_ndcg_at_5"]) >= float(gate["minimum_mean_ndcg_at_5"])
        ),
        "maximum_mean_uplift_regret": (
            float(primary["mean_uplift_regret"])
            <= float(gate["maximum_mean_uplift_regret"])
        ),
        "maximum_context_uplift_regret": (
            float(primary["maximum_uplift_regret"])
            <= float(gate["maximum_context_uplift_regret"])
        ),
        "beats_seeded_random_ndcg_95th_percentile": (
            float(primary["mean_ndcg_at_5"])
            > random_benchmarks["mean_ndcg_at_5_95th_percentile"] + tolerance
        ),
        "beats_seeded_random_regret_95th_percentile": (
            -float(primary["mean_uplift_regret"])
            > random_benchmarks["negative_mean_uplift_regret_95th_percentile"]
            + tolerance
        ),
        "minimum_deterministic_comparator_metric_wins": all(
            int(row["win_count"]) >= comparator_minimum for row in comparisons.values()
        ),
    }
    return {
        "schema_version": "oracle-method-evaluation-v1",
        "primary_method_id": primary_id,
        **deepcopy(primary),
        "methods": methods,
        "deterministic_comparisons": comparisons,
        "seeded_random_benchmarks": random_benchmarks,
        "gate": {
            "passed": bool(all(checks.values())),
            "status": "pass" if all(checks.values()) else "fail",
            "checks": checks,
            "thresholds": deepcopy(dict(gate)),
        },
    }


def build_seeded_random_oracle_distribution(
    *,
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    seed_root: int,
    replicate_count: int,
) -> dict[str, Any]:
    """Recompute the fixed seeded-random oracle metric distribution."""

    from .budgeted_action_ranking import build_seeded_random_ranking

    context_rows = [deepcopy(dict(row)) for row in contexts]
    action_rows = [deepcopy(dict(row)) for row in actions]
    count = int(replicate_count)
    if count != 1000:
        raise ValueError("oracle seeded-random distribution requires 1000 replicates")
    root = int(seed_root)
    if root < 0:
        raise ValueError("oracle seeded-random root must be nonnegative")
    if len(context_rows) != 8 or len(action_rows) < 2:
        raise ValueError("oracle seeded-random distribution scope differs")
    metric_rows = []
    for replicate in range(count):
        evaluated_contexts = []
        for raw_context in context_rows:
            context = deepcopy(raw_context)
            context_id = str(context.get("analysis_context_id", "")).strip()
            if not context_id:
                raise ValueError("oracle seeded-random context identity is absent")
            context["rankings"] = {
                "seeded_random": build_seeded_random_ranking(
                    action_rows,
                    context_id=context_id,
                    seed=root + replicate,
                )
            }
            evaluated_contexts.append(context)
        metrics = _evaluate_oracle_method_rows(
            evaluated_contexts,
            method_id="seeded_random",
        )
        metric_rows.append(
            {
                "replicate": replicate,
                "seed": root + replicate,
                "mean_ndcg_at_5": float(metrics["mean_ndcg_at_5"]),
                "mean_uplift_regret": float(metrics["mean_uplift_regret"]),
            }
        )
    return {
        "schema_version": "oracle-seeded-random-distribution-v1",
        "replicate_count": count,
        "seed_root": root,
        "mean_ndcg_at_5": [row["mean_ndcg_at_5"] for row in metric_rows],
        "mean_uplift_regret": [row["mean_uplift_regret"] for row in metric_rows],
        "distribution_sha256": canonical_sha256(metric_rows),
    }


def validate_method_iteration_ledger(
    ledger: Mapping[str, Any],
    *,
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate immutable oracle method iterations and one-axis changes."""

    value = deepcopy(dict(ledger))
    if value.get("schema_version") != "oracle-method-iteration-ledger-v1":
        raise ValueError("oracle method iteration ledger schema differs")
    ledger_identity = _require_sha256(
        value.pop("ledger_identity_sha256", None),
        name="oracle method iteration ledger",
    )
    if canonical_sha256(value) != ledger_identity:
        raise ValueError("oracle method iteration ledger identity differs")
    iterations = value.get("iterations")
    if not isinstance(iterations, Sequence) or isinstance(iterations, (str, bytes)):
        raise TypeError("oracle method iterations must be a sequence")
    if not iterations:
        raise ValueError("oracle method iteration ledger must be nonempty")
    previous_identity = None
    previous_proposal = None
    proposal_hashes = set()
    evaluation_hashes = set()
    passed_ids = []
    previous_gate_passed = None
    for expected_index, raw_iteration in enumerate(iterations):
        iteration = deepcopy(dict(raw_iteration))
        identity = _require_sha256(
            iteration.pop("iteration_identity_sha256", None),
            name="oracle method iteration",
        )
        if canonical_sha256(iteration) != identity:
            raise ValueError("oracle method iteration identity differs")
        if (
            int(iteration.get("iteration_index", -1)) != expected_index
            or iteration.get("iteration_id") != f"i{expected_index}"
        ):
            raise ValueError("oracle method iteration IDs must be consecutive")
        if iteration.get("previous_iteration_identity_sha256") != previous_identity:
            raise ValueError("oracle method iteration identity chain differs")
        changed_axes = iteration.get("changed_axes")
        if not isinstance(changed_axes, Sequence) or isinstance(
            changed_axes,
            (str, bytes),
        ):
            raise TypeError("oracle changed method axes must be a sequence")
        axes = [str(value) for value in changed_axes]
        if expected_index == 0:
            if axes or iteration.get("parent_proposal_sha256") is not None:
                raise ValueError("oracle i0 cannot change a method axis")
            if iteration.get("method_id") != "G2_KBE_1":
                raise ValueError("oracle i0 must use raw G2")
        else:
            if len(axes) != 1:
                raise ValueError("oracle iteration must change exactly one method axis")
            if iteration.get("parent_proposal_sha256") != previous_proposal:
                raise ValueError("oracle method parent proposal hash differs")
            if expected_index == 1 and (
                axes != ["ranking_policy"]
                or iteration.get("method_id")
                != "G2_KBE_1_mechanism_stratified_epsilon_cost"
            ):
                raise ValueError("oracle i1 ranking-policy identity differs")
            if previous_gate_passed is False and not dict(
                iteration.get("failure_evidence", {})
            ).get("parent_failed_checks"):
                raise ValueError("oracle method iteration lacks parent failure evidence")
        proposal_sha = _require_sha256(
            iteration.get("proposal_sha256"),
            name="oracle method proposal",
        )
        evaluation_sha = _require_sha256(
            iteration.get("evaluation_sha256"),
            name="oracle method evaluation",
        )
        if proposal_sha in proposal_hashes or evaluation_sha in evaluation_hashes:
            raise ValueError("oracle method proposal hashes must not be overwritten")
        proposal_hashes.add(proposal_sha)
        evaluation_hashes.add(evaluation_sha)
        if iteration.get("confirmation_truth_used") is not False:
            raise ValueError("oracle development iteration cannot use confirmation truth")
        if iteration.get("gate_thresholds") != dict(gate):
            raise ValueError("oracle method gate thresholds differ")
        gate_passed = iteration.get("gate_passed")
        if not isinstance(gate_passed, bool):
            raise TypeError("oracle method gate flag must be boolean")
        failure_evidence = iteration.get("failure_evidence")
        if not isinstance(failure_evidence, Mapping):
            raise TypeError("oracle method failure evidence must be a mapping")
        if not gate_passed and not failure_evidence:
            raise ValueError("oracle failed method iteration requires failure evidence")
        if gate_passed:
            passed_ids.append(str(iteration["iteration_id"]))
        previous_identity = identity
        previous_proposal = proposal_sha
        previous_gate_passed = gate_passed
    if len(passed_ids) > 1 or (
        passed_ids and passed_ids[-1] != f"i{len(iterations) - 1}"
    ):
        raise ValueError("oracle method gate may pass only on the terminal iteration")
    return {
        "schema_version": "oracle-method-iteration-ledger-audit-v1",
        "valid": True,
        "ledger_identity_sha256": ledger_identity,
        "iteration_count": len(iterations),
        "selected_iteration_id": None if not passed_ids else passed_ids[0],
    }


def build_method_freeze(
    protocol: Mapping[str, Any],
    method_iteration_ledger: Mapping[str, Any],
    *,
    source_commit: str,
    context_freeze_file_sha256: str,
    context_freeze_identity_sha256: str,
    selected_iteration_id: str,
    model_and_predictor_sha256: Mapping[str, str],
    development_proposal_sha256: str,
    development_truth_sha256: str,
    development_evaluation_sha256: str,
    confirmation_proposal_seed_manifest_sha256: str,
    confirmation_truth_seed_manifest_sha256: str,
) -> dict[str, Any]:
    """Bind the passing oracle method before confirmation proposals or truth."""

    audit = validate_method_iteration_ledger(
        method_iteration_ledger,
        gate=protocol["method_gate"],
    )
    selected_id = str(selected_iteration_id)
    if audit["selected_iteration_id"] != selected_id:
        raise ValueError("oracle selected method iteration has not passed its gate")
    iterations = [deepcopy(dict(row)) for row in method_iteration_ledger["iterations"]]
    selected = next(row for row in iterations if row["iteration_id"] == selected_id)
    proposal_sha = _require_sha256(
        development_proposal_sha256,
        name="oracle development proposal",
    )
    evaluation_sha = _require_sha256(
        development_evaluation_sha256,
        name="oracle development evaluation",
    )
    if (
        selected["proposal_sha256"] != proposal_sha
        or selected["evaluation_sha256"] != evaluation_sha
    ):
        raise ValueError("oracle selected iteration artifact hashes differ")
    model_hashes = {
        str(key): _require_sha256(value, name=f"oracle model or predictor {key}")
        for key, value in sorted(model_and_predictor_sha256.items())
    }
    if not model_hashes:
        raise ValueError("oracle method freeze requires model and predictor hashes")
    method_id = str(selected["method_id"])
    if method_id == "G2_KBE_1":
        hyperparameters = {"ranking_policy": "raw_G2_KBE_1"}
    elif method_id == "G2_KBE_1_mechanism_stratified_epsilon_cost":
        hyperparameters = {
            "ranking_policy": "mechanism_stratified_epsilon_cost",
            "epsilon_fraction": 0.25,
        }
    else:
        supplied = selected.get("hyperparameters")
        if not isinstance(supplied, Mapping) or not supplied:
            raise ValueError("oracle selected method hyperparameters are absent")
        hyperparameters = deepcopy(dict(supplied))
    payload = {
        "schema_version": "oracle-method-freeze-v1",
        "status": "method_frozen_after_development_before_confirmation",
        "source_commit": _require_git_commit(
            source_commit,
            name="oracle method-freeze source commit",
        ),
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_file_sha256": _require_sha256(
            context_freeze_file_sha256,
            name="oracle context-freeze file",
        ),
        "context_freeze_identity_sha256": _require_sha256(
            context_freeze_identity_sha256,
            name="oracle context-freeze identity",
        ),
        "method_iteration_ledger": deepcopy(dict(method_iteration_ledger)),
        "method_iteration_ledger_identity_sha256": audit["ledger_identity_sha256"],
        "selected_iteration_id": selected_id,
        "method_id": method_id,
        "changed_axes": list(selected["changed_axes"]),
        "hyperparameters": hyperparameters,
        "model_and_predictor_sha256": model_hashes,
        "development_proposal_sha256": proposal_sha,
        "development_truth_sha256": _require_sha256(
            development_truth_sha256,
            name="oracle development truth",
        ),
        "development_evaluation_sha256": evaluation_sha,
        "confirmation_proposal_seed_manifest_sha256": _require_sha256(
            confirmation_proposal_seed_manifest_sha256,
            name="oracle confirmation proposal seeds",
        ),
        "confirmation_truth_seed_manifest_sha256": _require_sha256(
            confirmation_truth_seed_manifest_sha256,
            name="oracle confirmation truth seeds",
        ),
        "gate_thresholds": deepcopy(dict(protocol["method_gate"])),
        "confirmation_fixed_look_count": int(
            protocol["confirmation"]["fixed_look_count"]
        ),
        "confirmation_pairs_per_action_cell": int(
            protocol["sampling"]["confirmation_pairs_per_action_cell"]
        ),
        "confirmation_truth_opened": False,
        "confirmation_post_truth_retuning_allowed": False,
    }
    payload["method_freeze_identity_sha256"] = canonical_sha256(payload)
    return payload


def validate_method_freeze(
    freeze: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any] | None = None,
    source_commit: str | None = None,
    context_freeze_file_sha256: str | None = None,
) -> dict[str, Any]:
    """Authenticate a passing oracle method freeze before confirmation opens."""

    value = deepcopy(dict(freeze))
    if value.get("schema_version") != "oracle-method-freeze-v1":
        raise ValueError("oracle method freeze schema differs")
    identity = _require_sha256(
        value.pop("method_freeze_identity_sha256", None),
        name="oracle method freeze identity",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("oracle method freeze identity differs")
    if (
        value.get("status") != "method_frozen_after_development_before_confirmation"
        or value.get("confirmation_truth_opened") is not False
        or value.get("confirmation_post_truth_retuning_allowed") is not False
    ):
        raise ValueError("oracle method freeze chronology differs")
    observed_source = _require_git_commit(
        value.get("source_commit"),
        name="oracle method-freeze source commit",
    )
    observed_protocol = _require_sha256(
        value.get("protocol_sha256"),
        name="oracle method-freeze protocol",
    )
    observed_context_file = _require_sha256(
        value.get("context_freeze_file_sha256"),
        name="oracle method-freeze context file",
    )
    _require_sha256(
        value.get("context_freeze_identity_sha256"),
        name="oracle method-freeze context identity",
    )
    if protocol is not None:
        if observed_protocol != canonical_sha256(protocol):
            raise ValueError("oracle method-freeze protocol differs")
        ledger_audit = validate_method_iteration_ledger(
            value["method_iteration_ledger"],
            gate=protocol["method_gate"],
        )
        if ledger_audit["ledger_identity_sha256"] != value.get(
            "method_iteration_ledger_identity_sha256"
        ) or ledger_audit["selected_iteration_id"] != value.get(
            "selected_iteration_id"
        ):
            raise ValueError("oracle method-freeze iteration history differs")
        if value.get("gate_thresholds") != dict(protocol["method_gate"]):
            raise ValueError("oracle method-freeze gate thresholds differ")
        if int(value.get("confirmation_fixed_look_count", 0)) != int(
            protocol["confirmation"]["fixed_look_count"]
        ):
            raise ValueError("oracle method-freeze look count differs")
        if int(value.get("confirmation_pairs_per_action_cell", 0)) != int(
            protocol["sampling"]["confirmation_pairs_per_action_cell"]
        ):
            raise ValueError("oracle method-freeze confirmation size differs")
    if source_commit is not None and observed_source != _require_git_commit(
        source_commit,
        name="expected oracle method-freeze source commit",
    ):
        raise ValueError("oracle method-freeze source commit differs")
    if (
        context_freeze_file_sha256 is not None
        and observed_context_file
        != _require_sha256(
            context_freeze_file_sha256,
            name="expected oracle context-freeze file",
        )
    ):
        raise ValueError("oracle method-freeze context file differs")
    for key, digest in dict(value.get("model_and_predictor_sha256", {})).items():
        _require_sha256(digest, name=f"oracle frozen model or predictor {key}")
    for field in (
        "development_proposal_sha256",
        "development_truth_sha256",
        "development_evaluation_sha256",
        "confirmation_proposal_seed_manifest_sha256",
        "confirmation_truth_seed_manifest_sha256",
    ):
        _require_sha256(value.get(field), name=f"oracle method-freeze {field}")
    return {
        "schema_version": "oracle-method-freeze-audit-v1",
        "valid": True,
        "method_freeze_identity_sha256": identity,
        "method_id": str(value["method_id"]),
        "selected_iteration_id": str(value["selected_iteration_id"]),
        "source_commit": observed_source,
    }


def build_confirmation_intervals(
    *,
    contexts: Sequence[Mapping[str, Any]],
    resamples: int,
    family_alpha: float,
    bootstrap_seed: int,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Build the frozen 16 Bonferroni paired-index bootstrap intervals."""

    rows = sorted(
        (deepcopy(dict(row)) for row in contexts),
        key=lambda row: str(row["analysis_context_id"]),
    )
    if len(rows) != 8 or len({row["analysis_context_id"] for row in rows}) != 8:
        raise ValueError("oracle confirmation intervals require eight contexts")
    replicate_count = int(resamples)
    if replicate_count != 20_000:
        raise ValueError("oracle confirmation bootstrap requires exactly 20000 resamples")
    alpha = float(family_alpha)
    if not math.isclose(alpha, 0.05, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("oracle confirmation family alpha must remain 0.05")
    seed = int(bootstrap_seed)
    if seed < 0:
        raise ValueError("oracle confirmation bootstrap seed must be nonnegative")
    chunk = int(batch_size)
    if chunk <= 0:
        raise ValueError("oracle confirmation bootstrap batch size must be positive")
    grouped: dict[str, list[tuple[int, np.ndarray]]] = defaultdict(list)
    contrast_rows = []
    sample_size = None
    for row in rows:
        context_id = str(row.get("analysis_context_id", "")).strip()
        cell_id = str(row.get("physical_cell_id", "")).strip()
        oracle_id = str(row.get("oracle_action_id", "")).strip()
        runner_id = str(row.get("runner_up_action_id", "")).strip()
        if not all((context_id, cell_id, oracle_id, runner_id)):
            raise ValueError("oracle confirmation contrast identity is incomplete")
        for contrast_id, field in (
            ("oracle_vs_baseline", "oracle_minus_baseline"),
            ("oracle_vs_runner_up", "oracle_minus_runner_up"),
        ):
            values = np.asarray(row.get(field), dtype=float).reshape(-1)
            if values.size == 0 or not np.all(np.isfinite(values)):
                raise ValueError("oracle confirmation contrast values are invalid")
            if sample_size is None:
                sample_size = int(values.size)
            elif int(values.size) != sample_size:
                raise ValueError("oracle confirmation contrast pair counts differ")
            column = len(contrast_rows)
            grouped[cell_id].append((column, values))
            contrast_rows.append(
                {
                    "analysis_context_id": context_id,
                    "physical_cell_id": cell_id,
                    "contrast_id": contrast_id,
                    "oracle_action_id": oracle_id,
                    "reference_action_id": (
                        "no_action"
                        if contrast_id == "oracle_vs_baseline"
                        else runner_id
                    ),
                    "point_estimate": float(np.mean(values)),
                }
            )
    if len(grouped) != 4 or any(len(values) != 4 for values in grouped.values()):
        raise ValueError("oracle confirmation requires two contexts per physical cell")
    contrast_count = len(contrast_rows)
    if contrast_count != 16 or sample_size is None:
        raise ValueError("oracle confirmation contrast scope must be exactly 16")
    bootstrap = np.empty((replicate_count, contrast_count), dtype=float)
    rng = np.random.default_rng(seed)
    for start in range(0, replicate_count, chunk):
        stop = min(replicate_count, start + chunk)
        count = stop - start
        for cell_id in sorted(grouped):
            indices = rng.integers(
                0,
                sample_size,
                size=(count, sample_size),
                endpoint=False,
            )
            for column, values in grouped[cell_id]:
                bootstrap[start:stop, column] = values[indices].mean(axis=1)
    adjusted_alpha = alpha / contrast_count
    for column, row in enumerate(contrast_rows):
        row["simultaneous_lower"] = float(
            np.quantile(bootstrap[:, column], adjusted_alpha)
        )
    return {
        "schema_version": "oracle-confirmation-intervals-v1",
        "contrast_count": contrast_count,
        "contexts": len(rows),
        "physical_cell_count": len(grouped),
        "n_pairs_per_contrast": sample_size,
        "resamples": replicate_count,
        "family_alpha": alpha,
        "per_contrast_one_sided_alpha": adjusted_alpha,
        "bootstrap_seed": seed,
        "batch_size": chunk,
        "paired_index_resampling": True,
        "shared_indices_within_physical_cell": True,
        "bonferroni_familywise_adjustment": True,
        "contrasts": contrast_rows,
    }


def evaluate_confirmation_publication_gate(
    *,
    development_selection: Mapping[str, Any],
    confirmation_assessments: Sequence[Mapping[str, Any]],
    method_evaluation: Mapping[str, Any],
    intervals: Mapping[str, Any],
    matrix_contract: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate the conjunctive one-look oracle publication replacement gate."""

    development = deepcopy(dict(development_selection))
    if development.get("schema_version") != "oracle-context-selection-v1":
        raise ValueError("oracle publication gate requires the context selection")
    development_rows = [
        deepcopy(dict(row)) for row in development.get("selected_contexts", ())
    ]
    confirmation_rows = sorted(
        (deepcopy(dict(row)) for row in confirmation_assessments),
        key=lambda row: str(row["analysis_context_id"]),
    )
    if len(development_rows) != 8 or len(confirmation_rows) != 8:
        raise ValueError("oracle publication gate requires eight paired contexts")
    development_by_id = {
        str(row["analysis_context_id"]): row for row in development_rows
    }
    confirmation_by_id = {
        str(row["analysis_context_id"]): row for row in confirmation_rows
    }
    if len(development_by_id) != 8 or len(confirmation_by_id) != 8:
        raise ValueError("oracle publication context IDs must be unique")
    same_contexts = set(development_by_id) == set(confirmation_by_id)
    exact_oracles = same_contexts and all(
        str(confirmation_by_id[context_id]["oracle_action_id"])
        == str(development_by_id[context_id]["oracle_action_id"])
        for context_id in development_by_id
    )
    gate = dict(protocol["context_gate"])
    required_oracles = {str(value) for value in gate["required_oracle_action_ids"]}
    frequencies = Counter(str(row["oracle_action_id"]) for row in confirmation_rows)
    frequency_pass = set(frequencies) == required_oracles and all(
        int(gate["minimum_oracle_frequency"])
        <= int(frequencies[action_id])
        <= int(gate["maximum_oracle_frequency"])
        for action_id in required_oracles
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in confirmation_rows:
        grouped[str(row["physical_cell_id"])].append(row)
    if len(grouped) != 4 or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("oracle confirmation must retain four paired physical cells")
    switch_count = sum(
        int(str(rows[0]["oracle_action_id"]) != str(rows[1]["oracle_action_id"]))
        for rows in grouped.values()
    )
    required_switches = int(development["same_trace_oracle_switch_count"])
    interval_rows = [deepcopy(dict(row)) for row in intervals.get("contrasts", ())]
    interval_scope = (
        int(intervals.get("contrast_count", 0)) == 16
        and len(interval_rows) == 16
        and int(intervals.get("resamples", 0))
        == int(protocol["confirmation"]["bootstrap_resamples"])
    )
    all_lower_positive = interval_scope and all(
        float(row.get("simultaneous_lower", math.nan)) > 0.0 for row in interval_rows
    )
    method_gate = dict(method_evaluation.get("gate", {}))
    matrix = dict(matrix_contract)
    matrix_complete = (
        matrix.get("authenticated") is True
        and matrix.get("complete") is True
        and int(matrix.get("action_count", 0)) == FULL_ACTION_COUNT
        and int(matrix.get("physical_cell_count", 0)) == 4
        and int(matrix.get("n_pairs_per_action_cell", 0))
        == int(protocol["sampling"]["confirmation_pairs_per_action_cell"])
    )
    checks = {
        "same_frozen_contexts": same_contexts,
        "all_development_oracle_ids_replicate": exact_oracles,
        "three_oracle_packages_frequency_2_through_4": frequency_pass,
        "frozen_same_trace_switches_replicate": (switch_count >= required_switches),
        "all_baselines_nonsaturated_005_095": all(
            0.05 <= float(row["baseline_success"]) <= 0.95 for row in confirmation_rows
        ),
        "all_16_simultaneous_lower_bounds_positive": all_lower_positive,
        "every_point_oracle_margin_at_least_002": all(
            float(row["pooled_oracle_margin"]) >= 0.02 for row in confirmation_rows
        ),
        "independent_method_gate_passed": (
            method_gate.get("passed") is True
            and method_gate.get("thresholds") == dict(protocol["method_gate"])
        ),
        "complete_authenticated_action_cell_seed_matrix": matrix_complete,
    }
    passed = bool(all(checks.values()))
    return {
        "schema_version": "oracle-confirmation-publication-gate-v1",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "publication_replacement_authorized": passed,
        "checks": checks,
        "oracle_action_frequencies": {
            key: int(value) for key, value in sorted(frequencies.items())
        },
        "same_trace_oracle_switch_count": switch_count,
        "confirmation_fixed_look_count": int(
            protocol["confirmation"]["fixed_look_count"]
        ),
        "adaptive_sample_size_used": False,
        "post_truth_retuning_used": False,
    }


_oracle_PROPOSAL_FORBIDDEN_FRAGMENTS = (
    "outcome",
    "truth",
    "uplift",
    "success",
    "regret",
    "oracle",
    "paired_delta",
)


def _reject_oracle_proposal_outcomes(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _oracle_PROPOSAL_FORBIDDEN_FRAGMENTS):
                raise ValueError(
                    f"oracle proposal contains outcome-dependent field {path}.{raw_key}"
                )
            _reject_oracle_proposal_outcomes(nested, path=f"{path}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_oracle_proposal_outcomes(nested, path=f"{path}[{index}]")


def _oracle_budget_key(value: float) -> str:
    return format(float(value), ".12g")


def build_oracle_ranking_candidates(
    *,
    context: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    proposal_rows: Sequence[Mapping[str, Any]],
    ranking_protocol: Mapping[str, Any],
    budget_levels: Sequence[float],
    random_seed: int,
    epsilon_fraction: float,
    iteration_id: str,
) -> dict[str, Any]:
    """Build all declared proposal-only oracle ranking candidates."""

    from .budgeted_action_ranking import (
        build_budgeted_proposal_rankings,
        build_seeded_random_ranking,
    )
    from .budgeted_action_ranking_replication import (
        build_mechanism_stratified_budget_rankings,
    )

    proposal_values = [deepcopy(dict(row)) for row in proposal_rows]
    _reject_oracle_proposal_outcomes(proposal_values, path="proposal_rows")
    action_rows = [deepcopy(dict(row)) for row in actions]
    action_by_id = {str(row["action_id"]): row for row in action_rows}
    if len(action_by_id) != FULL_ACTION_COUNT or "no_action" not in action_by_id:
        raise ValueError("oracle proposal ranking requires the full 52-action support")
    context_id = str(context.get("analysis_context_id", "")).strip()
    if not context_id:
        raise ValueError("oracle proposal ranking context identity is required")
    base = build_budgeted_proposal_rankings(
        context=context,
        actions=action_rows,
        proposal_rows=proposal_values,
        protocol=ranking_protocol,
    )
    base["seeded_random"] = build_seeded_random_ranking(
        action_rows,
        context_id=context_id,
        seed=int(random_seed),
    )
    proposal_by_id = {
        str(row["action_id"]): deepcopy(dict(row)) for row in proposal_values
    }
    if set(proposal_by_id) != set(action_by_id):
        raise ValueError("oracle proposal and action support differ")
    ra_scores = {}
    for action_id, row in proposal_by_id.items():
        scores = row.get("proposal_scores")
        if not isinstance(scores, Mapping):
            raise TypeError("oracle proposal scores must be a mapping")
        score = float(scores.get("RA_G2_025", math.nan))
        if not math.isfinite(score):
            raise ValueError("oracle RA-G2 proposal score must be finite")
        ra_scores[action_id] = score
    base["RA_G2_025_fixed_weight_no_retune"] = sorted(
        action_by_id,
        key=lambda action_id: (
            -ra_scores[action_id],
            float(action_by_id[action_id]["cost"]),
            action_id,
        ),
    )
    budgets = [float(value) for value in budget_levels]
    if (
        budgets != sorted(set(budgets))
        or len(budgets) != 5
        or any(not math.isfinite(value) or value < 0.0 for value in budgets)
    ):
        raise ValueError("oracle proposal budgets must be five increasing values")
    epsilon = float(epsilon_fraction)
    if not math.isclose(epsilon, 0.25, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("oracle mechanism-stratified epsilon must remain 0.25")
    mechanism = build_mechanism_stratified_budget_rankings(
        actions=action_rows,
        proposal_rows=proposal_values,
        budget_levels=budgets,
        epsilon_fraction=epsilon,
    )
    method_order = (
        "G2_KBE_1",
        "RA_G2_025_fixed_weight_no_retune",
        "projected_ridge",
        "structural_bottleneck",
        "G2_score_per_cost",
        "seeded_random",
        "G2_KBE_1_mechanism_stratified_epsilon_cost",
    )
    if not set(method_order[:-1]).issubset(base):
        raise ValueError("oracle declared proposal comparator support differs")
    budget_rankings = {}
    for budget in budgets:
        key = _oracle_budget_key(budget)
        admissible = {
            action_id
            for action_id, action in action_by_id.items()
            if float(action["cost"]) <= budget + 1e-12
        }
        methods = {}
        for method_id in method_order[:-1]:
            full_order = list(base[method_id])
            methods[method_id] = [
                *[action_id for action_id in full_order if action_id in admissible],
                *[action_id for action_id in full_order if action_id not in admissible],
            ]
        methods[method_order[-1]] = list(mechanism[key])
        if any(
            len(order) != FULL_ACTION_COUNT or set(order) != set(action_by_id)
            for order in methods.values()
        ):
            raise RuntimeError("oracle budget ranking lost action support")
        budget_rankings[key] = methods
    iteration = str(iteration_id)
    if iteration == "i0":
        primary_method_id = "G2_KBE_1"
    elif iteration == "i1":
        primary_method_id = "G2_KBE_1_mechanism_stratified_epsilon_cost"
    else:
        raise ValueError("oracle ranking iteration must be i0 or i1")
    maximum_key = _oracle_budget_key(max(budgets))
    full_support_rankings = {
        method_id: list(budget_rankings[maximum_key][method_id])
        for method_id in method_order
    }
    return {
        "schema_version": "oracle-diversity-ranking-candidates-v1",
        "analysis_context_id": context_id,
        "iteration_id": iteration,
        "primary_method_id": primary_method_id,
        "epsilon_fraction": epsilon,
        "budget_levels": budgets,
        "full_support_rankings": full_support_rankings,
        "budget_rankings": budget_rankings,
        "truth_outcome_read_count": 0,
        "training_fit_count": 0,
    }


def _odh_ndcg_at_k(proposal_order, truth_order, truth_delta, *, k):
    minimum = min(float(value) for value in truth_delta.values())

    def dcg(order):
        return float(sum(
            (2.0 ** max(float(truth_delta[action_id]) - minimum, 0.0) - 1.0) / math.log2(index + 2.0)
            for index, action_id in enumerate(order[:k])
        ))

    ideal = dcg(truth_order)
    if ideal <= 1e-15:
        return 1.0
    return min(1.0, max(0.0, dcg(proposal_order) / ideal))
