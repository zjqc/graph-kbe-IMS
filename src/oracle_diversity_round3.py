"""Mechanism-level truth semantics for oracle-diversity round3."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from . import oracle_diversity as oracle_round1
from .engineering_action_catalog import canonical_sha256


PROTOCOL_SCHEMA_VERSION = "oracle-diversity-protocol-round3"
PROTOCOL_STATUS = "development_round3_design_approved_before_new_truth"
RESULT_NAMESPACE = "oracle_diversity_round3"
APPROVED_SCIENCE_CONTRACT_SHA256 = (
    "977eec5b4debbe896d0d868379d2ca2f8d49285ab3849221dc9b704916b11723"
)
MECHANISM_FAMILIES = ("machine", "transport", "buffer")
SEED_RANGE_IDS = {
    "context_qualification",
    "context_replication",
    "method_proposal",
    "method_truth",
    "confirmation_proposal",
    "confirmation_truth",
    "bootstrap",
    "seeded_random",
}
_FORBIDDEN_FIELD_FRAGMENTS = (
    "proposal_score",
    "proposal_model",
    "method",
    "model",
    "comparator",
    "predicted",
    "selected_action",
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_file(root: Path, value: Any, *, name: str) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"oracle round3 {name} must stay inside the repository") from exc
    if not path.is_file():
        raise FileNotFoundError(f"oracle round3 {name} is missing: {path}")
    return path


def _require_hash(value: Any, *, name: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"oracle round3 {name} SHA-256 differs")
    return text


def _reject_method_fields(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key)
            if key == "proposal_fields_read":
                if nested != []:
                    raise ValueError("oracle round3 truth read proposal fields")
                continue
            if any(fragment in key.lower() for fragment in _FORBIDDEN_FIELD_FRAGMENTS):
                raise ValueError(f"oracle round3 truth contains method field {path}.{key}")
            _reject_method_fields(nested, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_method_fields(nested, path=f"{path}[{index}]")


def _validate_round3_protocol_invariants(protocol: Mapping[str, Any]) -> None:
    if protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ValueError("oracle round3 protocol schema differs")
    if protocol.get("status") != PROTOCOL_STATUS:
        raise ValueError("oracle round3 protocol status differs")
    if protocol.get("result_namespace") != RESULT_NAMESPACE:
        raise ValueError("oracle round3 result namespace differs")
    roots = dict(protocol.get("result_roots", {}))
    if roots != {
        "run_root": f"artifacts/runs/{RESULT_NAMESPACE}",
        "current_root": f"artifacts/results/current/{RESULT_NAMESPACE}",
    }:
        raise ValueError("oracle round3 result roots differ")
    primary = dict(protocol.get("primary_estimand", {}))
    if primary != {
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
    }:
        raise ValueError("oracle round3 primary estimand differs")
    gate = dict(protocol.get("context_gate", {}))
    expected_gate = {
        "required_family_ids": ["machine", "transport"],
        "optional_family_ids": ["buffer"],
        "context_count": 8,
        "physical_cell_count": 4,
        "contexts_per_physical_cell": 2,
        "minimum_deadline_separation_min": 8.0,
        "minimum_same_trace_practical_action_switch_count": 2,
        "minimum_distinct_practical_reporting_action_count": 3,
        "maximum_practical_reporting_action_frequency": 4,
        "maximum_family_frequency": 4,
        "pooled_baseline_success_min": 0.1,
        "pooled_baseline_success_max": 0.9,
        "split_baseline_success_min": 0.05,
        "split_baseline_success_max": 0.95,
        "pooled_oracle_uplift_min": 0.05,
        "pooled_oracle_margin_min": 0.04,
        "split_oracle_margin_min": 0.02,
        "practical_equivalence_tolerance": 0.02,
        "buffer_monotonicity_required": False,
        "buffer_quota_required": False,
    }
    if gate != expected_gate:
        raise ValueError("oracle round3 context gate differs")
    qualification = dict(protocol.get("qualification", {}))
    if qualification != {
        "stage_a_pairs_per_action_cell": 256,
        "stage_b_pairs_per_action_cell": 512,
        "stage_a_scope": "four_frozen_cells_full18_eight_frozen_deadlines",
        "stage_b_scope": "same_four_cells_full18_same_eight_deadlines",
        "stage_b_requires_stage_a_go": True,
        "replication_requires_family_identity": True,
        "replication_requires_practical_set_overlap": True,
        "replication_requires_raw_exact_identity": False,
        "no_go_policy": "no_gate_change_no_context_change_no_seed_extension_no_manuscript_replacement",
    }:
        raise ValueError("oracle round3 qualification contract differs")
    cells = list(dict(protocol.get("context_development", {})).get("physical_cells", []))
    if len(cells) != 4:
        raise ValueError("oracle round3 requires four frozen physical cells")
    if [len(list(row.get("frozen_contexts", []))) for row in cells] != [2, 2, 2, 2]:
        raise ValueError("oracle round3 requires two frozen contexts per cell")
    plan = dict(dict(protocol.get("runtime", {})).get("truth_worker_plan", {}))
    if plan != {
        "worker_slots": 48,
        "outer_action_units": 12,
        "inner_workers_per_unit": 4,
        "native_threads_per_worker": 1,
    }:
        raise ValueError("oracle round3 truth worker plan differs")
    sampling = dict(protocol.get("sampling", {}))
    roots = {str(key): int(value) for key, value in dict(sampling.get("seed_roots", {})).items()}
    if set(roots) != SEED_RANGE_IDS or list(roots.values()) != [
        202900000000,
        202901000000,
        202902000000,
        202903000000,
        202904000000,
        202905000000,
        202906000000,
        202907000000,
    ]:
        raise ValueError("oracle round3 seed roots differ")
    if int(sampling.get("seed_stride", 0)) != 10000:
        raise ValueError("oracle round3 seed stride differs")
    if dict(protocol.get("method_gate", {})) != {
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
    }:
        raise ValueError("oracle round3 method gate differs")
    if dict(protocol.get("confirmation", {})) != {
        "fixed_look_count": 1,
        "adaptive_sample_size_allowed": False,
        "context_reselection_allowed": False,
        "method_retuning_allowed": False,
        "proposal_unit_count": 8,
        "truth_unit_count": 4,
    }:
        raise ValueError("oracle round3 confirmation contract differs")
    if dict(protocol.get("publication", {})) != {
        "manuscript_replacement_before_confirmation": False,
        "replacement_requires_all_confirmation_gates": True,
        "old_all_ma_values_may_enter_revised_main_body": False,
        "failed_round3_may_enter_main_body": False,
    }:
        raise ValueError("oracle round3 publication policy differs")


def validate_approved_round3_protocol_invariants(
    protocol: Mapping[str, Any],
) -> None:
    """Fail closed on every field that defines the approved science contract."""

    keys = (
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
    observed = canonical_sha256({key: protocol[key] for key in keys})
    if (
        observed != APPROVED_SCIENCE_CONTRACT_SHA256
        or str(protocol.get("approved_science_contract_sha256", ""))
        != APPROVED_SCIENCE_CONTRACT_SHA256
    ):
        raise ValueError("oracle round3 approved science contract differs")
    _validate_round3_protocol_invariants(protocol)


def load_oracle_round3_protocol(path: str | Path, *, repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    protocol_path = _repo_file(root, path, name="protocol")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    validate_approved_round3_protocol_invariants(protocol)
    sources = dict(protocol.get("sources", {}))
    lineage = dict(protocol.get("lineage", {}))
    for path_field, hash_field, name in (
        ("catalog_spec_path", "catalog_spec_file_sha256", "catalog spec"),
        ("graph_protocol_path", "graph_protocol_file_sha256", "graph protocol"),
        ("design_spec_path", "design_spec_file_sha256", "design spec"),
    ):
        source = _repo_file(root, sources.get(path_field), name=name)
        if file_sha256(source) != _require_hash(sources.get(hash_field), name=name):
            raise ValueError(f"oracle round3 {name} source hash differs")
    for path_field, hash_field, name in (
        ("round2_protocol_path", "round2_protocol_file_sha256", "round2 protocol"),
        (
            "development_context_freeze_path",
            "development_context_freeze_file_sha256",
            "development context freeze",
        ),
    ):
        source = _repo_file(root, lineage.get(path_field), name=name)
        if file_sha256(source) != _require_hash(lineage.get(hash_field), name=name):
            raise ValueError(f"oracle round3 {name} lineage hash differs")
    return deepcopy(protocol)


def action_mechanism_family(
    action: Mapping[str, Any], *, family_map: Mapping[str, str]
) -> str:
    signature = oracle_round1.action_resource_signature(action)
    if signature not in family_map:
        raise ValueError(f"oracle round3 unsupported action signature: {signature}")
    family = str(family_map[signature])
    if family not in MECHANISM_FAMILIES:
        raise ValueError("oracle round3 action mechanism family differs")
    return family


def _ordered_action_ids(
    success: Mapping[str, float], actions: Sequence[Mapping[str, Any]]
) -> list[str]:
    action_by_id = {str(row["action_id"]): row for row in actions}
    return sorted(
        success,
        key=lambda action_id: (
            -float(success[action_id]),
            float(action_by_id[action_id].get("cost", 0.0)),
            action_id,
        ),
    )


def _family_summary(
    success: Mapping[str, float],
    *,
    actions: Sequence[Mapping[str, Any]],
    family_map: Mapping[str, str],
) -> tuple[dict[str, float], dict[str, str]]:
    actions_by_family: dict[str, list[Mapping[str, Any]]] = {
        family: [] for family in MECHANISM_FAMILIES
    }
    for action in actions:
        action_id = str(action["action_id"])
        if action_id == "no_action":
            continue
        family = action_mechanism_family(action, family_map=family_map)
        actions_by_family[family].append(action)
    scores: dict[str, float] = {}
    best_ids: dict[str, str] = {}
    for family, rows in actions_by_family.items():
        if not rows:
            raise ValueError(f"oracle round3 action support lacks {family}")
        ordered = _ordered_action_ids(
            {str(row["action_id"]): success[str(row["action_id"])] for row in rows},
            rows,
        )
        best_ids[family] = ordered[0]
        scores[family] = float(success[ordered[0]])
    return scores, best_ids


def _winning_family(scores: Mapping[str, float]) -> str:
    return sorted(MECHANISM_FAMILIES, key=lambda family: (-scores[family], family))[0]


def _componentwise_nonmonotonic_pairs(
    success: Mapping[str, float], actions: Sequence[Mapping[str, Any]]
) -> list[list[str]]:
    rows = [row for row in actions if str(row["action_id"]) != "no_action"]
    pairs: list[list[str]] = []
    for lower in rows:
        lower_id = str(lower["action_id"])
        lower_vector = oracle_round1.resource_vector(lower)
        for upper in rows:
            upper_id = str(upper["action_id"])
            if lower_id >= upper_id:
                continue
            upper_vector = oracle_round1.resource_vector(upper)
            if (
                all(right >= left for left, right in zip(lower_vector, upper_vector, strict=True))
                and any(right > left for left, right in zip(lower_vector, upper_vector, strict=True))
                and float(success[upper_id]) < float(success[lower_id])
            ):
                pairs.append([lower_id, upper_id])
            elif (
                all(left >= right for left, right in zip(lower_vector, upper_vector, strict=True))
                and any(left > right for left, right in zip(lower_vector, upper_vector, strict=True))
                and float(success[lower_id]) < float(success[upper_id])
            ):
                pairs.append([upper_id, lower_id])
    return sorted(pairs)


def assess_round3_context(
    *,
    context: Mapping[str, Any],
    arrays_by_action: Mapping[str, Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    gate: Mapping[str, Any],
    family_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Re-censor one saved physical trace and apply mechanism-level gates."""

    _reject_method_fields(context, path="context")
    action_rows = [deepcopy(dict(row)) for row in actions]
    action_ids = [str(row["action_id"]) for row in action_rows]
    if not action_ids or len(action_ids) != len(set(action_ids)) or "no_action" not in action_ids:
        raise ValueError("oracle round3 action support identity differs")
    if set(arrays_by_action) != set(action_ids):
        raise ValueError("oracle round3 truth arrays differ from action support")
    resolved_family_map = dict(
        family_map
        or {
            "G_machine": "machine",
            "AGV": "transport",
            "AGV+G_input_buffer": "transport",
            "G_input_buffer": "buffer",
            "D_output_buffer": "buffer",
            "G_input_buffer+D_output_buffer": "buffer",
        }
    )
    baseline_seeds = np.asarray(arrays_by_action["no_action"]["seeds"], dtype=np.int64).reshape(-1)
    if baseline_seeds.size < 2 or len(set(baseline_seeds.tolist())) != baseline_seeds.size:
        raise ValueError("oracle round3 seed vector differs")
    due_shift = float(context.get("due_shift_min", math.nan))
    if not math.isfinite(due_shift):
        raise ValueError("oracle round3 deadline differs")
    success_arrays: dict[str, np.ndarray] = {}
    for action_id in action_ids:
        raw = arrays_by_action[action_id]
        seeds = np.asarray(raw["seeds"], dtype=np.int64).reshape(-1)
        lateness = np.asarray(raw["lateness"], dtype=float).reshape(-1)
        if not np.array_equal(seeds, baseline_seeds) or lateness.size != baseline_seeds.size:
            raise ValueError("oracle round3 paired seed vectors differ")
        if not np.all(np.isfinite(lateness)):
            raise ValueError("oracle round3 lateness arrays must be finite")
        success_arrays[action_id] = (lateness <= due_shift).astype(np.uint8)
    pooled_success = {
        action_id: float(values.mean()) for action_id, values in success_arrays.items()
    }
    pooled_family_scores, pooled_family_best = _family_summary(
        pooled_success,
        actions=action_rows,
        family_map=resolved_family_map,
    )
    winning_family = _winning_family(pooled_family_scores)
    other_scores = [
        score for family, score in pooled_family_scores.items() if family != winning_family
    ]
    pooled_margin = pooled_family_scores[winning_family] - max(other_scores)
    baseline_success = pooled_success["no_action"]
    pooled_uplift = pooled_family_scores[winning_family] - baseline_success
    nonnull_success = {
        action_id: score
        for action_id, score in pooled_success.items()
        if action_id != "no_action"
    }
    raw_exact_id = _ordered_action_ids(nonnull_success, action_rows)[0]
    tolerance = float(gate["practical_equivalence_tolerance"])
    raw_best = pooled_success[raw_exact_id]
    action_by_id = {str(row["action_id"]): row for row in action_rows}
    practical_ids = sorted(
        [
            action_id
            for action_id, score in nonnull_success.items()
            if raw_best - score <= tolerance + 1e-12
        ],
        key=lambda action_id: (
            float(action_by_id[action_id].get("cost", 0.0)),
            action_id,
        ),
    )
    split_rows = []
    for parity_name, indices in (
        ("even", np.flatnonzero(baseline_seeds % 2 == 0)),
        ("odd", np.flatnonzero(baseline_seeds % 2 == 1)),
    ):
        if indices.size == 0:
            raise ValueError("oracle round3 split seed partition is empty")
        split_success = {
            action_id: float(values[indices].mean())
            for action_id, values in success_arrays.items()
        }
        family_scores, family_best = _family_summary(
            split_success,
            actions=action_rows,
            family_map=resolved_family_map,
        )
        family = _winning_family(family_scores)
        margin = family_scores[family] - max(
            score for other, score in family_scores.items() if other != family
        )
        split_rows.append(
            {
                "seed_parity": parity_name,
                "baseline_success": split_success["no_action"],
                "oracle_mechanism_family": family,
                "family_best_action_id": family_best[family],
                "family_uplift": family_scores[family] - split_success["no_action"],
                "family_margin": margin,
            }
        )
    reasons = []
    if not (
        float(gate["pooled_baseline_success_min"])
        <= baseline_success
        <= float(gate["pooled_baseline_success_max"])
    ):
        reasons.append("pooled_baseline_saturation")
    if any(
        not (
            float(gate["split_baseline_success_min"])
            <= row["baseline_success"]
            <= float(gate["split_baseline_success_max"])
        )
        for row in split_rows
    ):
        reasons.append("split_baseline_saturation")
    if any(row["oracle_mechanism_family"] != winning_family for row in split_rows):
        reasons.append("split_oracle_family_instability")
    if pooled_uplift < float(gate["pooled_oracle_uplift_min"]):
        reasons.append("pooled_oracle_uplift_below_gate")
    if pooled_margin < float(gate["pooled_oracle_margin_min"]):
        reasons.append("pooled_oracle_margin_below_gate")
    if any(row["family_uplift"] <= 0.0 for row in split_rows):
        reasons.append("split_oracle_uplift_nonpositive")
    if any(
        row["family_margin"] < float(gate["split_oracle_margin_min"])
        for row in split_rows
    ):
        reasons.append("split_oracle_margin_below_gate")
    gate_slacks = [
        baseline_success - float(gate["pooled_baseline_success_min"]),
        float(gate["pooled_baseline_success_max"]) - baseline_success,
        pooled_uplift - float(gate["pooled_oracle_uplift_min"]),
        pooled_margin - float(gate["pooled_oracle_margin_min"]),
    ]
    for row in split_rows:
        gate_slacks.extend(
            [
                row["baseline_success"] - float(gate["split_baseline_success_min"]),
                float(gate["split_baseline_success_max"]) - row["baseline_success"],
                row["family_uplift"],
                row["family_margin"] - float(gate["split_oracle_margin_min"]),
            ]
        )
    seed_hash = hashlib.sha256(baseline_seeds.tobytes()).hexdigest()
    paired_truth_rows = [
        {
            "action_id": action_id,
            "cost": float(action_by_id[action_id].get("cost", 0.0)),
            "n_pairs": int(baseline_seeds.size),
            "success_hat": pooled_success[action_id],
            "delta_p_hat": pooled_success[action_id] - baseline_success,
            "seed_vector_sha256": seed_hash,
        }
        for action_id in action_ids
    ]
    return {
        "schema_version": "oracle-round3-candidate-assessment-v1",
        "analysis_context_id": str(context.get("analysis_context_id", "")),
        "physical_cell_id": str(context.get("physical_cell_id", "")),
        "due_shift_min": due_shift,
        "eligible": not reasons,
        "rejection_reasons": reasons,
        "baseline_success": baseline_success,
        "split_baseline_success": [row["baseline_success"] for row in split_rows],
        "oracle_mechanism_family": winning_family,
        "pooled_family_best_action_id": pooled_family_best[winning_family],
        "pooled_family_scores": pooled_family_scores,
        "pooled_family_uplift": pooled_uplift,
        "pooled_family_margin": pooled_margin,
        "split_oracle_mechanism_families": [
            row["oracle_mechanism_family"] for row in split_rows
        ],
        "split_family_best_action_ids": [
            row["family_best_action_id"] for row in split_rows
        ],
        "split_family_uplifts": [row["family_uplift"] for row in split_rows],
        "split_family_margins": [row["family_margin"] for row in split_rows],
        "raw_exact_oracle_action_id": raw_exact_id,
        "practical_oracle_action_ids": practical_ids,
        "practical_reporting_action_id": practical_ids[0],
        "practical_equivalence_tolerance": tolerance,
        "buffer_monotonicity_required": False,
        "nonmonotonic_action_pairs": _componentwise_nonmonotonic_pairs(
            pooled_success, action_rows
        ),
        "gate_slack_min": min(gate_slacks),
        "paired_truth_rows": paired_truth_rows,
        "seed_vector_sha256": seed_hash,
        "proposal_fields_read": [],
    }


def evaluate_round3_context_set(
    assessments: Sequence[Mapping[str, Any]],
    *,
    gate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rows = [deepcopy(dict(row)) for row in assessments]
    _reject_method_fields(rows, path="assessments")
    resolved = {
        "required_family_ids": ["machine", "transport"],
        "context_count": 8,
        "physical_cell_count": 4,
        "contexts_per_physical_cell": 2,
        "minimum_deadline_separation_min": 8.0,
        "minimum_same_trace_practical_action_switch_count": 2,
        "minimum_distinct_practical_reporting_action_count": 3,
        "maximum_practical_reporting_action_frequency": 4,
        "maximum_family_frequency": 4,
        **dict(gate or {}),
    }
    family_counts = Counter(str(row.get("oracle_mechanism_family", "")) for row in rows)
    action_counts = Counter(
        str(row.get("practical_reporting_action_id", "")) for row in rows
    )
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(str(row.get("physical_cell_id", "")), []).append(row)
    reasons = []
    if len(rows) != int(resolved["context_count"]):
        reasons.append("context_count_differs")
    if len(by_cell) != int(resolved["physical_cell_count"]):
        reasons.append("physical_cell_count_differs")
    if any(
        len(cell_rows) != int(resolved["contexts_per_physical_cell"])
        for cell_rows in by_cell.values()
    ):
        reasons.append("contexts_per_physical_cell_differs")
    if any(row.get("eligible") is not True for row in rows):
        reasons.append("candidate_gate_failure")
    required = [str(value) for value in resolved["required_family_ids"]]
    if any(family_counts[family] < 1 for family in required):
        reasons.append("required_mechanism_family_missing")
    if family_counts and max(family_counts.values()) > int(resolved["maximum_family_frequency"]):
        reasons.append("mechanism_family_frequency_above_gate")
    if len(action_counts) < int(resolved["minimum_distinct_practical_reporting_action_count"]):
        reasons.append("distinct_practical_reporting_action_count_below_gate")
    if action_counts and max(action_counts.values()) > int(
        resolved["maximum_practical_reporting_action_frequency"]
    ):
        reasons.append("practical_reporting_action_frequency_above_gate")
    switch_count = 0
    minimum_separation = math.inf
    for cell_rows in by_cell.values():
        if len(cell_rows) != 2:
            continue
        separation = abs(
            float(cell_rows[0]["due_shift_min"])
            - float(cell_rows[1]["due_shift_min"])
        )
        minimum_separation = min(minimum_separation, separation)
        if separation < float(resolved["minimum_deadline_separation_min"]):
            reasons.append("deadline_separation_below_gate")
        if len(
            {
                str(row["practical_reporting_action_id"])
                for row in cell_rows
            }
        ) > 1:
            switch_count += 1
    if switch_count < int(resolved["minimum_same_trace_practical_action_switch_count"]):
        reasons.append("same_trace_practical_action_switch_count_below_gate")
    return {
        "schema_version": "oracle-round3-context-set-verdict-v1",
        "eligible": not reasons,
        "reasons": sorted(set(reasons)),
        "context_count": len(rows),
        "physical_cell_count": len(by_cell),
        "family_counts": dict(sorted(family_counts.items())),
        "practical_reporting_action_counts": dict(sorted(action_counts.items())),
        "distinct_practical_reporting_action_count": len(action_counts),
        "same_trace_practical_action_switch_count": switch_count,
        "minimum_deadline_separation_min": (
            None if math.isinf(minimum_separation) else minimum_separation
        ),
        "selected_context_ids": sorted(
            str(row.get("analysis_context_id", "")) for row in rows
        ),
        "selected_rows_sha256": canonical_sha256(
            sorted(rows, key=lambda row: str(row.get("analysis_context_id", "")))
        ),
        "buffer_quota_required": False,
    }


def compare_round3_replication(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> dict[str, Any]:
    expected_value = deepcopy(dict(expected))
    observed_value = deepcopy(dict(observed))
    expected_set = {str(value) for value in expected_value.get("practical_oracle_action_ids", [])}
    observed_set = {str(value) for value in observed_value.get("practical_oracle_action_ids", [])}
    intersection = sorted(expected_set & observed_set)
    raw_exact_drift = str(expected_value.get("raw_exact_oracle_action_id", "")) != str(
        observed_value.get("raw_exact_oracle_action_id", "")
    )
    reasons = []
    for field in ("analysis_context_id", "physical_cell_id", "due_shift_min"):
        if observed_value.get(field) != expected_value.get(field):
            reasons.append(f"{field}_drift")
    if observed_value.get("eligible") is not True:
        reasons.append("candidate_gate_failure")
    if observed_value.get("oracle_mechanism_family") != expected_value.get(
        "oracle_mechanism_family"
    ):
        reasons.append("oracle_mechanism_family_drift")
    if not intersection:
        reasons.append("practical_oracle_set_disjoint")
    return {
        "schema_version": "oracle-diversity-round3-context-replication-audit-v1",
        "analysis_context_id": expected_value.get("analysis_context_id"),
        "replicated": not reasons,
        "reasons": sorted(set(reasons)),
        "raw_exact_id_drift": raw_exact_drift,
        "raw_exact_identity_required": False,
        "practical_set_intersection": intersection,
        "mechanism_family_identity_required": True,
    }


def build_round3_seed_registry(protocol: Mapping[str, Any]) -> dict[str, Any]:
    sampling = dict(protocol.get("sampling", {}))
    roots = {str(key): int(value) for key, value in dict(sampling.get("seed_roots", {})).items()}
    stride = int(sampling.get("seed_stride", 0))
    if set(roots) != SEED_RANGE_IDS or stride <= 0:
        raise ValueError("oracle round3 seed registry differs")
    ranges = [
        {
            "range_id": key,
            "start": value,
            "stop": value + 1_000_000,
        }
        for key, value in sorted(roots.items(), key=lambda item: item[1])
    ]
    if any(left["stop"] > right["start"] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("oracle round3 seed ranges overlap")
    return {
        "schema_version": "oracle-round3-seed-registry-v1",
        "seed_stride": stride,
        "ranges": ranges,
        "seed_registry_sha256": canonical_sha256(ranges),
    }
