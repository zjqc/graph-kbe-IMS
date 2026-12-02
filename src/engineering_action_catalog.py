"""Outcome-blind compilation of a finite engineering action catalog.

The compiler turns a declared synthetic engineering envelope into a finite,
canonical action catalog.  It never reads learned scores, paired outcomes, or
economic results.  The resulting completeness claim is therefore relative to
the declared grammar, not to every physically possible plant redesign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise, product
from pathlib import Path
from typing import Any

SPEC_SCHEMA_VERSION = "engineering-action-catalog-contract-v1"
BUDGETED_SPEC_SCHEMA_VERSION = (
    "budgeted-engineering-action-catalog-contract-v1"
)
CATALOG_SCHEMA_VERSION = "engineering-action-catalog-v1"
AUDIT_SCHEMA_VERSION = "engineering-action-catalog-closure-audit-v1"

RESOURCE_FIELDS = (
    "machines_per_stage",
    "agv_count",
    "buffer_in_capacity",
    "buffer_out_capacity",
)
MAPPING_RESOURCE_FIELDS = {
    "machines_per_stage",
    "buffer_in_capacity",
    "buffer_out_capacity",
}
PACKAGE_MODES = {"standalone", "bundle"}
FORBIDDEN_GRAMMAR_KEY_FRAGMENTS = (
    "outcome",
    "success",
    "delta_p",
    "uplift",
    "utility",
    "regret",
    "proposal_score",
    "risk_score",
    "paired_crn",
    "verification_result",
)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def canonical_sha256(payload: Any) -> str:
    data = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _exact_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(numeric) or numeric != float(integer):
        raise ValueError(f"{name} must be an integer")
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


def _finite_float(value: Any, *, name: str, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(numeric) or numeric < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return numeric


def _budget_key(value: float) -> str:
    return format(float(value), ".12g")


def _normalize_resources(resources: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(resources, Mapping):
        raise TypeError("baseline resources must be a mapping")
    normalized: dict[str, Any] = {}
    for field in RESOURCE_FIELDS:
        if field not in resources:
            raise ValueError(f"baseline resources are missing {field}")
        value = resources[field]
        if field in MAPPING_RESOURCE_FIELDS:
            if not isinstance(value, Mapping) or not value:
                raise ValueError(f"{field} must be a nonempty mapping")
            normalized[field] = {
                str(location): _exact_int(
                    capacity,
                    name=f"{field}.{location}",
                    minimum=1,
                )
                for location, capacity in sorted(value.items())
            }
        else:
            normalized[field] = _exact_int(
                value,
                name=field,
                minimum=1,
            )
    return normalized


def canonical_apply(apply: Mapping[str, Any]) -> tuple[tuple[str, str, int], ...]:
    if not isinstance(apply, Mapping):
        raise TypeError("action apply payload must be a mapping")
    unsupported = set(apply) - set(RESOURCE_FIELDS)
    if unsupported:
        raise ValueError(
            "action apply payload contains unsupported resources: "
            + ", ".join(sorted(unsupported))
        )
    rows: list[tuple[str, str, int]] = []
    for field in RESOURCE_FIELDS:
        if field not in apply:
            continue
        value = apply[field]
        if field in MAPPING_RESOURCE_FIELDS:
            if not isinstance(value, Mapping):
                raise ValueError(f"{field} action must be a mapping")
            for location, raw_step in sorted(value.items()):
                step = _exact_int(
                    raw_step,
                    name=f"{field}.{location} increment",
                    minimum=1,
                )
                rows.append((field, str(location), step))
        else:
            step = _exact_int(
                value,
                name=f"{field} increment",
                minimum=1,
            )
            rows.append((field, "", step))
    return tuple(rows)


def _normalize_apply(apply: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for field, location, step in canonical_apply(apply):
        if field in MAPPING_RESOURCE_FIELDS:
            normalized.setdefault(field, {})[location] = step
        else:
            normalized[field] = step
    return normalized


def _package_key(opportunity_id: str, step: int) -> str:
    return f"{opportunity_id}:+{step}"


def _primitive_apply(
    field: str,
    location: str | None,
    step: int,
) -> dict[str, Any]:
    if field in MAPPING_RESOURCE_FIELDS:
        if not location:
            raise ValueError(f"{field} opportunity requires a location")
        return {field: {str(location): int(step)}}
    if location not in (None, ""):
        raise ValueError(f"{field} opportunity must not declare a location")
    return {field: int(step)}


def _action_token(field: str, location: str, step: int) -> str:
    prefix = f"{location.lower()}_" if location else ""
    if field == "machines_per_stage":
        return f"{prefix}machine_plus_{step}"
    if field == "buffer_in_capacity":
        return f"{prefix}input_buffer_plus_{step}"
    if field == "buffer_out_capacity":
        return f"{prefix}output_buffer_plus_{step}"
    if field == "agv_count":
        return f"agv_plus_{step}"
    raise ValueError(f"unsupported resource field {field}")


def _action_identity(apply: Mapping[str, Any]) -> str:
    rows = canonical_apply(apply)
    if not rows:
        return "no_action"
    return "_and_".join(
        _action_token(field, location, step) for field, location, step in rows
    )


def _action_name(apply: Mapping[str, Any]) -> str:
    rows = canonical_apply(apply)
    if not rows:
        return "No resource change"
    labels = []
    for field, location, step in rows:
        if field == "machines_per_stage":
            labels.append(f"{location} machine +{step}")
        elif field == "buffer_in_capacity":
            labels.append(f"{location} input buffer +{step}")
        elif field == "buffer_out_capacity":
            labels.append(f"{location} output buffer +{step}")
        elif field == "agv_count":
            labels.append(f"AGV +{step}")
    return " and ".join(labels)


def _action_cost(
    apply: Mapping[str, Any],
    unit_costs: Mapping[str, Any],
) -> float:
    cost = 0.0
    for field, _location, step in canonical_apply(apply):
        if field not in unit_costs:
            raise ValueError(f"unit cost is missing for {field}")
        unit = float(unit_costs[field])
        if not math.isfinite(unit) or unit < 0.0:
            raise ValueError(f"unit cost for {field} must be nonnegative")
        cost += unit * step
    return float(round(cost, 12))


def _merge_applies(applies: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged_rows: dict[tuple[str, str], int] = {}
    for apply in applies:
        for field, location, step in canonical_apply(apply):
            key = (field, location)
            if key in merged_rows:
                raise ValueError("bundle members must address distinct resource levers")
            merged_rows[key] = step
    merged: dict[str, Any] = {}
    for (field, location), step in sorted(
        merged_rows.items(),
        key=lambda row: RESOURCE_FIELDS.index(row[0][0]),
    ):
        if field in MAPPING_RESOURCE_FIELDS:
            merged.setdefault(field, {})[location] = step
        else:
            merged[field] = step
    return merged


def _load_variant(
    grammar: Mapping[str, Any],
    variant_id: str,
) -> tuple[int, set[str]]:
    variants = grammar.get("variants", {})
    if not isinstance(variants, Mapping) or variant_id not in variants:
        raise ValueError(f"unknown catalog variant {variant_id!r}")
    variant = variants[variant_id]
    if not isinstance(variant, Mapping):
        raise TypeError("catalog variant must be a mapping")
    max_bundle_order = _exact_int(
        variant.get("max_bundle_order", 0),
        name="max_bundle_order",
        minimum=1,
    )
    promoted = variant.get("promote_to_standalone", [])
    if not isinstance(promoted, Sequence) or isinstance(promoted, (str, bytes)):
        raise TypeError("promote_to_standalone must be a sequence")
    promotion_keys: set[str] = set()
    for row in promoted:
        if not isinstance(row, Mapping):
            raise TypeError("promoted package must be a mapping")
        promotion_keys.add(
            _package_key(
                str(row.get("opportunity_id", "")),
                _exact_int(
                    row.get("step"),
                    name="promoted package step",
                    minimum=1,
                ),
            )
        )
    return max_bundle_order, promotion_keys


def _validate_spec(spec: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    if not isinstance(spec, Mapping):
        raise TypeError("catalog spec must be a mapping")
    schema_version = spec.get("schema_version")
    if schema_version not in {SPEC_SCHEMA_VERSION, BUDGETED_SPEC_SCHEMA_VERSION}:
        raise ValueError("engineering catalog spec schema version differs")
    scope = spec.get("scope")
    if not isinstance(scope, Mapping):
        raise TypeError("catalog spec scope must be a mapping")
    required_scope = {
        "outcome_blind": True,
        "global_engineering_feasible_domain_complete": False,
        "evidence_mode": (
            "E0_retrospective_catalog_audit"
            if schema_version == SPEC_SCHEMA_VERSION
            else "catalog_prospective_catalog_preflight"
        ),
    }
    for key, expected in required_scope.items():
        if scope.get(key) != expected:
            raise ValueError(f"catalog scope must declare {key}={expected!r}")
    expected_resources = _normalize_resources(
        spec.get("expected_baseline_resources", {})
    )
    grammar = spec.get("catalog_grammar")
    if not isinstance(grammar, Mapping):
        raise TypeError("catalog_grammar must be a mapping")

    def reject_outcome_fields(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for raw_key, nested in value.items():
                key = str(raw_key).lower()
                if any(fragment in key for fragment in FORBIDDEN_GRAMMAR_KEY_FRAGMENTS):
                    raise ValueError(
                        "catalog grammar contains outcome-dependent field "
                        f"{path}.{raw_key}"
                    )
                reject_outcome_fields(nested, f"{path}.{raw_key}")
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, nested in enumerate(value):
                reject_outcome_fields(nested, f"{path}[{index}]")

    reject_outcome_fields(grammar, "catalog_grammar")
    cost_model = spec.get("cost_model")
    if not isinstance(cost_model, Mapping):
        raise TypeError("cost_model must be a mapping")
    unit_costs = cost_model.get("unit_costs")
    if not isinstance(unit_costs, Mapping):
        raise TypeError("cost_model.unit_costs must be a mapping")
    if set(unit_costs) != set(RESOURCE_FIELDS):
        raise ValueError("unit costs must cover the four resource fields")
    return expected_resources, dict(grammar), dict(unit_costs)


def _load_budgeted_variant(
    grammar: Mapping[str, Any],
    resources: Mapping[str, Any],
    unit_costs: Mapping[str, Any],
    *,
    variant_id: str,
    infinite_sentinel: int,
) -> dict[str, Any] | None:
    variants = grammar.get("budgeted_variants", {})
    if not isinstance(variants, Mapping):
        raise TypeError("budgeted_variants must be a mapping")
    if variant_id not in variants:
        return None
    variant = variants[variant_id]
    if not isinstance(variant, Mapping):
        raise TypeError("budgeted catalog variant must be a mapping")
    generation_mode = str(variant.get("generation_mode", ""))
    if generation_mode != "budgeted_pairwise_compatibility_graph":
        raise ValueError("budgeted catalog generation mode is unsupported")

    maximum_changed = _exact_int(
        variant.get("maximum_changed_opportunities"),
        name="maximum_changed_opportunities",
        minimum=1,
    )
    maximum_cost = _finite_float(
        variant.get("maximum_normalized_cost"),
        name="maximum_normalized_cost",
        minimum=0.0,
    )
    maximum_action_count = _exact_int(
        variant.get("maximum_action_count"),
        name="maximum_action_count",
        minimum=1,
    )
    levels_raw = variant.get("budget_levels", [])
    if not isinstance(levels_raw, Sequence) or isinstance(
        levels_raw, (str, bytes)
    ):
        raise TypeError("budget_levels must be a sequence")
    budget_levels = [
        _finite_float(value, name="budget level", minimum=0.0)
        for value in levels_raw
    ]
    if not budget_levels or any(
        left >= right for left, right in pairwise(budget_levels)
    ):
        raise ValueError("budget levels must be strictly increasing")
    if abs(budget_levels[-1] - maximum_cost) > 1e-12:
        raise ValueError("maximum normalized cost must equal the last budget level")

    opportunities_raw = grammar.get("opportunities", [])
    if not isinstance(opportunities_raw, Sequence) or isinstance(
        opportunities_raw, (str, bytes)
    ):
        raise TypeError("catalog opportunities must be a sequence")
    opportunities: dict[str, dict[str, Any]] = {}
    for raw in opportunities_raw:
        if not isinstance(raw, Mapping):
            raise TypeError("engineering opportunity must be a mapping")
        opportunity_id = str(raw.get("opportunity_id", "")).strip()
        if not opportunity_id or opportunity_id in opportunities:
            raise ValueError("opportunity IDs must be nonempty and unique")
        field = str(raw.get("field", ""))
        if field not in RESOURCE_FIELDS:
            raise ValueError("opportunity resource field is unsupported")
        location_value = raw.get("location")
        location = None if location_value is None else str(location_value)
        max_increment = _exact_int(
            raw.get("max_increment"),
            name=f"{opportunity_id}.max_increment",
            minimum=0,
        )
        basis = str(raw.get("engineering_basis", "")).strip()
        if not basis:
            raise ValueError("every opportunity requires engineering_basis")
        if field in MAPPING_RESOURCE_FIELDS:
            resource_present = bool(location and location in resources[field])
            baseline_capacity = (
                int(resources[field][location]) if resource_present else None
            )
        else:
            resource_present = location in (None, "")
            baseline_capacity = int(resources[field])
        finite_expandable = not (
            field == "buffer_out_capacity"
            and baseline_capacity is not None
            and baseline_capacity >= infinite_sentinel
        )
        opportunities[opportunity_id] = {
            "opportunity_id": opportunity_id,
            "field": field,
            "location": location,
            "max_increment": max_increment,
            "engineering_basis": basis,
            "resource_present": resource_present,
            "finite_expandable": finite_expandable,
        }

    domains_raw = variant.get("opportunity_domains", [])
    if not isinstance(domains_raw, Sequence) or isinstance(
        domains_raw, (str, bytes)
    ):
        raise TypeError("opportunity_domains must be a sequence")
    domains = []
    observed_domain_ids: set[str] = set()
    observed_levers: set[tuple[str, str | None]] = set()
    for raw in domains_raw:
        if not isinstance(raw, Mapping):
            raise TypeError("opportunity domain must be a mapping")
        opportunity_id = str(raw.get("opportunity_id", "")).strip()
        if not opportunity_id or opportunity_id in observed_domain_ids:
            raise ValueError("budgeted opportunity IDs must be nonempty and unique")
        if opportunity_id not in opportunities:
            raise ValueError("budgeted opportunity is not declared by the grammar")
        observed_domain_ids.add(opportunity_id)
        opportunity = opportunities[opportunity_id]
        lever = (str(opportunity["field"]), opportunity["location"])
        if lever in observed_levers:
            raise ValueError("budgeted opportunities must address distinct levers")
        observed_levers.add(lever)
        minimum_increment = _exact_int(
            raw.get("minimum_increment"),
            name=f"{opportunity_id}.minimum_increment",
            minimum=1,
        )
        maximum_increment = _exact_int(
            raw.get("maximum_increment"),
            name=f"{opportunity_id}.maximum_increment",
            minimum=1,
        )
        increment_step = _exact_int(
            raw.get("increment_step"),
            name=f"{opportunity_id}.increment_step",
            minimum=1,
        )
        if minimum_increment > maximum_increment:
            raise ValueError("minimum increment must not exceed maximum increment")
        if maximum_increment > int(opportunity["max_increment"]):
            raise ValueError("opportunity domain exceeds the declared increment envelope")
        if (maximum_increment - minimum_increment) % increment_step != 0:
            raise ValueError("opportunity increment range must end on its step")
        if not opportunity["resource_present"]:
            raise ValueError("budgeted opportunity resource is absent")
        if not opportunity["finite_expandable"]:
            raise ValueError("budgeted opportunity expands an infinite baseline")
        increments = list(
            range(minimum_increment, maximum_increment + 1, increment_step)
        )
        domains.append({**opportunity, "increments": increments})
    if not domains:
        raise ValueError("budgeted catalog requires at least one opportunity domain")
    if maximum_changed > len(domains):
        raise ValueError("maximum changed opportunities exceeds the active domain")

    pairs_raw = variant.get("compatible_opportunity_pairs", [])
    if not isinstance(pairs_raw, Sequence) or isinstance(pairs_raw, (str, bytes)):
        raise TypeError("compatible_opportunity_pairs must be a sequence")
    compatible_pairs: set[frozenset[str]] = set()
    for raw in pairs_raw:
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise TypeError("compatible opportunity pair must be a sequence")
        pair = [str(value) for value in raw]
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("compatible opportunity pair must contain two IDs")
        if any(value not in observed_domain_ids for value in pair):
            raise ValueError("compatible opportunity pair references an inactive ID")
        key = frozenset(pair)
        if key in compatible_pairs:
            raise ValueError("compatible opportunity pairs must be unique")
        compatible_pairs.add(key)

    basis = str(variant.get("engineering_basis", "")).strip()
    claim_boundary = str(variant.get("claim_boundary", "")).strip()
    if not basis or not claim_boundary:
        raise ValueError("budgeted variant requires engineering and claim boundaries")
    for field in RESOURCE_FIELDS:
        _finite_float(
            unit_costs.get(field),
            name=f"unit cost for {field}",
            minimum=0.0,
        )
    return {
        "generation_mode": generation_mode,
        "maximum_changed_opportunities": maximum_changed,
        "maximum_normalized_cost": maximum_cost,
        "budget_levels": budget_levels,
        "maximum_action_count": maximum_action_count,
        "domains": sorted(domains, key=lambda row: row["opportunity_id"]),
        "compatible_pairs": compatible_pairs,
        "engineering_basis": basis,
        "claim_boundary": claim_boundary,
    }


def _build_budgeted_engineering_action_catalog(
    resources: Mapping[str, Any],
    grammar: Mapping[str, Any],
    unit_costs: Mapping[str, Any],
    *,
    variant_id: str,
    infinite_sentinel: int,
) -> dict[str, Any] | None:
    variant = _load_budgeted_variant(
        grammar,
        resources,
        unit_costs,
        variant_id=variant_id,
        infinite_sentinel=infinite_sentinel,
    )
    if variant is None:
        return None
    domains = variant["domains"]
    budget_levels = variant["budget_levels"]
    maximum_cost = float(variant["maximum_normalized_cost"])
    maximum_changed = int(variant["maximum_changed_opportunities"])
    compatible_pairs = variant["compatible_pairs"]
    actions: list[dict[str, Any]] = [
        {
            "action_id": "no_action",
            "name": "No resource change",
            "cost": 0.0,
            "apply": {},
            "action_kind": "no_action",
            "source_rule_ids": ["include_no_action"],
            "engineering_basis": [
                "reference design retained as an ordinary candidate"
            ],
            "constraint_checks_passed": True,
            "changed_opportunity_count": 0,
            "minimum_budget_level": 0.0,
        }
    ]
    rejected: list[dict[str, Any]] = []
    for changed_count in range(1, len(domains) + 1):
        for selected_domains in combinations(domains, changed_count):
            for increments in product(
                *(domain["increments"] for domain in selected_domains)
            ):
                opportunity_ids = [
                    str(domain["opportunity_id"]) for domain in selected_domains
                ]
                applies = [
                    _primitive_apply(
                        str(domain["field"]),
                        domain["location"],
                        int(increment),
                    )
                    for domain, increment in zip(
                        selected_domains, increments, strict=True
                    )
                ]
                apply = _merge_applies(applies)
                action_id = _action_identity(apply)
                cost = _action_cost(apply, unit_costs)
                pairwise_compatible = all(
                    frozenset(pair) in compatible_pairs
                    for pair in combinations(opportunity_ids, 2)
                )
                checks = {
                    "pairwise_compatibility": pairwise_compatible,
                    "maximum_changed_opportunities": (
                        changed_count <= maximum_changed
                    ),
                    "maximum_normalized_cost": cost <= maximum_cost + 1e-12,
                }
                if all(checks.values()):
                    minimum_budget = next(
                        level
                        for level in budget_levels
                        if cost <= float(level) + 1e-12
                    )
                    actions.append(
                        {
                            "action_id": action_id,
                            "name": _action_name(apply),
                            "cost": cost,
                            "apply": apply,
                            "action_kind": (
                                "atomic" if changed_count == 1 else "bundle"
                            ),
                            "source_rule_ids": [variant_id, *opportunity_ids],
                            "engineering_basis": [
                                str(variant["engineering_basis"]),
                                *[
                                    str(domain["engineering_basis"])
                                    for domain in selected_domains
                                ],
                            ],
                            "constraint_checks_passed": True,
                            "changed_opportunity_count": changed_count,
                            "minimum_budget_level": float(minimum_budget),
                        }
                    )
                else:
                    rejected.append(
                        {
                            "candidate_kind": "budgeted_combination_action",
                            "action_id": action_id,
                            "opportunity_ids": opportunity_ids,
                            "cost": cost,
                            "apply": apply,
                            "changed_opportunity_count": changed_count,
                            "constraint_checks": checks,
                            "constraint_checks_passed": False,
                            "rejection_reasons": [
                                name for name, passed in checks.items() if not passed
                            ],
                        }
                    )

    actions.sort(
        key=lambda row: (
            int(row["changed_opportunity_count"]),
            float(row["cost"]),
            str(row["action_id"]),
        )
    )
    observed_actions: set[str] = set()
    observed_applies: set[tuple[tuple[str, str, int], ...]] = set()
    for action in actions:
        action_id = str(action["action_id"])
        apply_key = canonical_apply(action["apply"])
        if action_id in observed_actions or apply_key in observed_applies:
            raise ValueError("generated actions must be unique after canonicalization")
        observed_actions.add(action_id)
        observed_applies.add(apply_key)
    maximum_action_count = int(variant["maximum_action_count"])
    if len(actions) > maximum_action_count:
        raise ValueError(
            f"compiled catalog contains {len(actions)} actions and exceeds "
            f"the declared maximum action count {maximum_action_count}; "
            "automatic truncation is forbidden"
        )

    budget_counts = {
        _budget_key(float(level)): sum(
            float(row["cost"]) <= float(level) + 1e-12 for row in actions
        )
        for level in budget_levels
    }
    resource_projection_sha256 = canonical_sha256(resources)
    normalized_pairs = sorted([sorted(pair) for pair in compatible_pairs])
    grammar_projection = {
        "generation_mode": variant["generation_mode"],
        "infinite_capacity_sentinel": infinite_sentinel,
        "opportunity_domains": [
            {
                "opportunity_id": row["opportunity_id"],
                "field": row["field"],
                "location": row["location"],
                "maximum_increment_envelope": row["max_increment"],
                "increments": row["increments"],
                "engineering_basis": row["engineering_basis"],
            }
            for row in domains
        ],
        "compatible_opportunity_pairs": normalized_pairs,
        "maximum_changed_opportunities": maximum_changed,
        "maximum_normalized_cost": maximum_cost,
        "budget_levels": [float(level) for level in budget_levels],
        "maximum_action_count": maximum_action_count,
        "engineering_basis": variant["engineering_basis"],
        "claim_boundary": variant["claim_boundary"],
        "cost_model": {"unit_costs": dict(unit_costs)},
        "scope": {
            "outcome_blind": True,
            "completeness": (
                "complete_within_declared_budgeted_engineering_grammar_only"
            ),
        },
    }
    grammar_sha256 = canonical_sha256(grammar_projection)
    budget_policy = {
        "maximum_changed_opportunities": maximum_changed,
        "maximum_normalized_cost": maximum_cost,
        "budget_levels": [float(level) for level in budget_levels],
        "maximum_action_count": maximum_action_count,
    }
    catalog_core = {
        "variant_id": variant_id,
        "resource_projection_sha256": resource_projection_sha256,
        "grammar_sha256": grammar_sha256,
        "budget_policy": budget_policy,
        "actions": [
            {
                "action_id": row["action_id"],
                "cost": row["cost"],
                "apply": row["apply"],
            }
            for row in actions
        ],
    }
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "variant_id": variant_id,
        "status": "compiled",
        "generation_mode": variant["generation_mode"],
        "completeness_claim": (
            "complete_within_declared_budgeted_engineering_grammar_only"
        ),
        "claim_boundary": variant["claim_boundary"],
        "global_engineering_feasible_domain_complete": False,
        "real_plant_feasibility_verified": False,
        "outcome_fields_read": [],
        "resource_projection": dict(resources),
        "resource_projection_sha256": resource_projection_sha256,
        "grammar_sha256": grammar_sha256,
        "catalog_sha256": canonical_sha256(catalog_core),
        "max_bundle_order": maximum_changed,
        "promoted_standalone_package_keys": [],
        "budget_policy": budget_policy,
        "budget_level_action_counts": budget_counts,
        "compatible_opportunity_pairs": normalized_pairs,
        "action_ids": [row["action_id"] for row in actions],
        "positive_action_count": len(actions) - 1,
        "actions": actions,
        "rejected_candidates": rejected,
    }


def build_engineering_action_catalog(
    baseline_resources: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    variant_id: str = "nominal",
) -> dict[str, Any]:
    """Compile a finite action catalog from resource-only engineering inputs."""

    expected_resources, grammar, unit_costs = _validate_spec(spec)
    resources = _normalize_resources(baseline_resources)
    if resources != expected_resources:
        raise ValueError("baseline resource identity differs from frozen spec")
    infinite_sentinel = _exact_int(
        grammar.get("infinite_capacity_sentinel", 999999),
        name="infinite_capacity_sentinel",
        minimum=1,
    )
    budgeted = _build_budgeted_engineering_action_catalog(
        resources,
        grammar,
        unit_costs,
        variant_id=variant_id,
        infinite_sentinel=infinite_sentinel,
    )
    if budgeted is not None:
        return budgeted
    max_bundle_order, promoted = _load_variant(grammar, variant_id)
    opportunities = grammar.get("opportunities", [])
    if not isinstance(opportunities, Sequence) or isinstance(
        opportunities, (str, bytes)
    ):
        raise TypeError("catalog opportunities must be a sequence")

    package_rows: dict[str, dict[str, Any]] = {}
    standalone_rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    observed_opportunities: set[str] = set()
    for opportunity in opportunities:
        if not isinstance(opportunity, Mapping):
            raise TypeError("engineering opportunity must be a mapping")
        opportunity_id = str(opportunity.get("opportunity_id", "")).strip()
        if not opportunity_id or opportunity_id in observed_opportunities:
            raise ValueError("opportunity IDs must be nonempty and unique")
        observed_opportunities.add(opportunity_id)
        field = str(opportunity.get("field", ""))
        if field not in RESOURCE_FIELDS:
            raise ValueError("opportunity resource field is unsupported")
        location_value = opportunity.get("location")
        location = None if location_value is None else str(location_value)
        module_size = _exact_int(
            opportunity.get("module_size"),
            name=f"{opportunity_id}.module_size",
            minimum=1,
        )
        max_increment = _exact_int(
            opportunity.get("max_increment"),
            name=f"{opportunity_id}.max_increment",
            minimum=0,
        )
        basis = str(opportunity.get("engineering_basis", "")).strip()
        if not basis:
            raise ValueError("every opportunity requires engineering_basis")
        order = _exact_int(
            opportunity.get("catalog_order", 1000),
            name=f"{opportunity_id}.catalog_order",
            minimum=0,
        )
        if field in MAPPING_RESOURCE_FIELDS:
            resource_present = bool(location and location in resources[field])
            baseline_capacity = (
                int(resources[field][location]) if resource_present else None
            )
        else:
            resource_present = location in (None, "")
            baseline_capacity = int(resources[field])
        packages = opportunity.get("candidate_packages", [])
        if (
            not isinstance(packages, Sequence)
            or isinstance(packages, (str, bytes))
            or not packages
        ):
            raise ValueError("every opportunity requires candidate packages")
        for package in packages:
            if not isinstance(package, Mapping):
                raise TypeError("candidate package must be a mapping")
            step = _exact_int(
                package.get("step"),
                name=f"{opportunity_id}.step",
                minimum=1,
            )
            modes_raw = package.get("modes", [])
            if not isinstance(modes_raw, Sequence) or isinstance(
                modes_raw, (str, bytes)
            ):
                raise TypeError("candidate package modes must be a sequence")
            modes = {str(value) for value in modes_raw}
            if not modes or modes - PACKAGE_MODES:
                raise ValueError("candidate package mode is unsupported")
            key = _package_key(opportunity_id, step)
            if key in package_rows:
                raise ValueError("candidate package identities must be unique")
            checks = {
                "resource_present": resource_present,
                "positive_integer_step": step > 0,
                "module_multiple": step % module_size == 0,
                "within_declared_increment_envelope": step <= max_increment,
                "finite_expandable_baseline": not (
                    field == "buffer_out_capacity"
                    and baseline_capacity is not None
                    and baseline_capacity >= infinite_sentinel
                ),
            }
            feasible = all(checks.values())
            apply = _primitive_apply(field, location, step)
            row = {
                "package_key": key,
                "opportunity_id": opportunity_id,
                "field": field,
                "location": location,
                "step": step,
                "modes": sorted(modes),
                "apply": apply,
                "engineering_basis": basis,
                "constraint_checks": checks,
                "constraint_checks_passed": feasible,
                "catalog_order": order,
            }
            package_rows[key] = row
            standalone = "standalone" in modes or key in promoted
            if feasible and standalone:
                standalone_rows.append(row)
            elif not feasible:
                rejected.append(
                    {
                        **row,
                        "candidate_kind": "resource_package",
                        "rejection_reasons": [
                            name for name, passed in checks.items() if not passed
                        ],
                    }
                )
            elif not standalone:
                rejected.append(
                    {
                        **row,
                        "candidate_kind": "standalone_action",
                        "rejection_reasons": [
                            "standalone_not_permitted_by_package_mode"
                        ],
                    }
                )

    actions: list[dict[str, Any]] = [
        {
            "action_id": "no_action",
            "name": "No resource change",
            "cost": 0.0,
            "apply": {},
            "action_kind": "no_action",
            "source_rule_ids": ["include_no_action"],
            "engineering_basis": ["reference design retained as an ordinary candidate"],
            "constraint_checks_passed": True,
            "catalog_order": 0,
        }
    ]
    for row in standalone_rows:
        apply = _normalize_apply(row["apply"])
        actions.append(
            {
                "action_id": _action_identity(apply),
                "name": _action_name(apply),
                "cost": _action_cost(apply, unit_costs),
                "apply": apply,
                "action_kind": "atomic",
                "source_rule_ids": [row["opportunity_id"]],
                "engineering_basis": [row["engineering_basis"]],
                "constraint_checks_passed": True,
                "catalog_order": row["catalog_order"],
            }
        )

    bundle_rules = grammar.get("bundle_rules", [])
    if not isinstance(bundle_rules, Sequence) or isinstance(bundle_rules, (str, bytes)):
        raise TypeError("bundle_rules must be a sequence")
    observed_bundle_ids: set[str] = set()
    for rule in bundle_rules:
        if not isinstance(rule, Mapping):
            raise TypeError("bundle rule must be a mapping")
        rule_id = str(rule.get("rule_id", "")).strip()
        if not rule_id or rule_id in observed_bundle_ids:
            raise ValueError("bundle rule IDs must be nonempty and unique")
        observed_bundle_ids.add(rule_id)
        members_raw = rule.get("members", [])
        if not isinstance(members_raw, Sequence) or isinstance(
            members_raw, (str, bytes)
        ):
            raise TypeError("bundle members must be a sequence")
        member_keys = []
        for member in members_raw:
            if not isinstance(member, Mapping):
                raise TypeError("bundle member must be a mapping")
            member_keys.append(
                _package_key(
                    str(member.get("opportunity_id", "")),
                    _exact_int(
                        member.get("step"),
                        name=f"{rule_id}.member_step",
                        minimum=1,
                    ),
                )
            )
        compatible = rule.get("compatible") is True
        basis = str(rule.get("engineering_basis", "")).strip()
        if not basis:
            raise ValueError("every bundle rule requires engineering_basis")
        missing_members = [key for key in member_keys if key not in package_rows]
        infeasible_members = [
            key
            for key in member_keys
            if key in package_rows and not package_rows[key]["constraint_checks_passed"]
        ]
        checks = {
            "explicitly_compatible": compatible,
            "bundle_order_allowed": 2 <= len(member_keys) <= max_bundle_order,
            "all_member_packages_declared": not missing_members,
            "all_member_packages_feasible": not infeasible_members,
            "all_members_bundle_eligible": all(
                key in package_rows and "bundle" in package_rows[key]["modes"]
                for key in member_keys
            ),
        }
        if all(checks.values()):
            apply = _merge_applies([package_rows[key]["apply"] for key in member_keys])
            actions.append(
                {
                    "action_id": _action_identity(apply),
                    "name": _action_name(apply),
                    "cost": _action_cost(apply, unit_costs),
                    "apply": apply,
                    "action_kind": "bundle",
                    "source_rule_ids": [
                        rule_id,
                        *[package_rows[key]["opportunity_id"] for key in member_keys],
                    ],
                    "engineering_basis": [
                        basis,
                        *[
                            package_rows[key]["engineering_basis"]
                            for key in member_keys
                        ],
                    ],
                    "constraint_checks_passed": True,
                    "catalog_order": _exact_int(
                        rule.get("catalog_order", 2000),
                        name=f"{rule_id}.catalog_order",
                        minimum=0,
                    ),
                }
            )
        else:
            rejected.append(
                {
                    "candidate_kind": "bundle_action",
                    "rule_id": rule_id,
                    "member_package_keys": member_keys,
                    "engineering_basis": basis,
                    "constraint_checks": checks,
                    "constraint_checks_passed": False,
                    "rejection_reasons": [
                        name for name, passed in checks.items() if not passed
                    ],
                }
            )

    actions.sort(key=lambda row: (int(row["catalog_order"]), row["action_id"]))
    observed_actions: set[str] = set()
    observed_applies: set[tuple[tuple[str, str, int], ...]] = set()
    for action in actions:
        action_id = str(action["action_id"])
        apply_key = canonical_apply(action["apply"])
        if action_id in observed_actions or apply_key in observed_applies:
            raise ValueError("generated actions must be unique after canonicalization")
        observed_actions.add(action_id)
        observed_applies.add(apply_key)
        action.pop("catalog_order", None)

    resource_projection_sha256 = canonical_sha256(resources)
    grammar_projection = {
        "catalog_grammar": grammar,
        "cost_model": spec["cost_model"],
        "scope": {
            "outcome_blind": True,
            "completeness": ("complete_within_declared_engineering_grammar_only"),
        },
    }
    grammar_sha256 = canonical_sha256(grammar_projection)
    catalog_core = {
        "variant_id": variant_id,
        "resource_projection_sha256": resource_projection_sha256,
        "grammar_sha256": grammar_sha256,
        "actions": [
            {
                "action_id": row["action_id"],
                "cost": row["cost"],
                "apply": row["apply"],
            }
            for row in actions
        ],
    }
    return {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "variant_id": variant_id,
        "status": "compiled",
        "completeness_claim": ("complete_within_declared_engineering_grammar_only"),
        "global_engineering_feasible_domain_complete": False,
        "outcome_fields_read": [],
        "resource_projection": resources,
        "resource_projection_sha256": resource_projection_sha256,
        "grammar_sha256": grammar_sha256,
        "catalog_sha256": canonical_sha256(catalog_core),
        "max_bundle_order": max_bundle_order,
        "promoted_standalone_package_keys": sorted(promoted),
        "action_ids": [row["action_id"] for row in actions],
        "positive_action_count": len(actions) - 1,
        "actions": actions,
        "rejected_candidates": rejected,
    }


def audit_evaluated_catalog(
    catalog: Mapping[str, Any],
    evaluated_actions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare the admissible catalog with the historically evaluated set."""

    if not isinstance(catalog, Mapping):
        raise TypeError("catalog must be a mapping")
    admissible_rows = list(catalog.get("actions", []))
    evaluated_rows = []
    observed_ids: set[str] = set()
    for row in evaluated_actions:
        if not isinstance(row, Mapping):
            raise TypeError("evaluated action must be a mapping")
        action_id = str(row.get("action_id", "")).strip()
        if not action_id or action_id in observed_ids:
            raise ValueError("evaluated action IDs must be nonempty and unique")
        observed_ids.add(action_id)
        cost = float(row.get("cost", math.nan))
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("evaluated action cost must be nonnegative")
        evaluated_rows.append(
            {
                "action_id": action_id,
                "cost": cost,
                "apply": _normalize_apply(row.get("apply", {})),
            }
        )
    admissible_by_id = {str(row["action_id"]): row for row in admissible_rows}
    evaluated_by_id = {str(row["action_id"]): row for row in evaluated_rows}
    missing = sorted(set(admissible_by_id) - set(evaluated_by_id))
    outside = sorted(set(evaluated_by_id) - set(admissible_by_id))
    mismatches = []
    for action_id in sorted(set(admissible_by_id) & set(evaluated_by_id)):
        admissible = admissible_by_id[action_id]
        evaluated = evaluated_by_id[action_id]
        apply_equal = canonical_apply(admissible["apply"]) == canonical_apply(
            evaluated["apply"]
        )
        cost_equal = abs(float(admissible["cost"]) - evaluated["cost"]) <= 1e-12
        if not apply_equal or not cost_equal:
            mismatches.append(
                {
                    "action_id": action_id,
                    "apply_equal": apply_equal,
                    "cost_equal": cost_equal,
                }
            )
    all_admissible_evaluated = not missing and not mismatches
    order_equal = [row["action_id"] for row in admissible_rows] == [
        row["action_id"] for row in evaluated_rows
    ]
    identity_equal = all_admissible_evaluated and not outside and order_equal
    return {
        "schema_version": "engineering-action-catalog-evaluation-audit-v1",
        "catalog_identity_equal": identity_equal,
        "catalog_order_equal": order_equal,
        "all_admissible_actions_evaluated": all_admissible_evaluated,
        "missing_from_evaluated": missing,
        "evaluated_outside_admissible": outside,
        "transform_or_cost_mismatches": mismatches,
        "regret_scope": (
            "declared_admissible_catalog"
            if all_admissible_evaluated
            else "evaluated_catalog_only"
        ),
        "omitted_action_regret_term": (
            "zero" if all_admissible_evaluated else "unidentified"
        ),
    }


def build_catalog_closure_audit(
    spec: Mapping[str, Any],
    scoped_freeze: Mapping[str, Any],
    evaluated_actions: Sequence[Mapping[str, Any]],
    *,
    source_commit: str,
) -> dict[str, Any]:
    """Reconstruct the nominal catalog in every frozen scoped_applicability cell."""

    if len(source_commit) != 40 or any(
        char not in "0123456789abcdef" for char in source_commit.lower()
    ):
        raise ValueError("source_commit must be a full Git SHA")
    if not isinstance(scoped_freeze, Mapping):
        raise TypeError("scoped freeze must be a mapping")
    snapshots = scoped_freeze.get("selected_config_snapshots", [])
    if (
        not isinstance(snapshots, Sequence)
        or isinstance(snapshots, (str, bytes))
        or not snapshots
    ):
        raise ValueError("scoped freeze lacks selected config snapshots")
    declared_ids = [str(value) for value in scoped_freeze.get("selected_cell_ids", [])]
    cell_rows = []
    nominal_catalogs = []
    for row in snapshots:
        if not isinstance(row, Mapping):
            raise TypeError("selected config snapshot must be a mapping")
        cell_id = str(row.get("cell_id", "")).strip()
        config = row.get("config")
        if not cell_id or not isinstance(config, Mapping):
            raise ValueError("selected config snapshot is invalid")
        resources = config.get("resources")
        if not isinstance(resources, Mapping):
            raise TypeError("selected config snapshot lacks resources")
        catalog = build_engineering_action_catalog(
            resources,
            spec,
            variant_id="nominal",
        )
        nominal_catalogs.append(catalog)
        cell_rows.append(
            {
                "cell_id": cell_id,
                "resource_projection_sha256": catalog["resource_projection_sha256"],
                "catalog_sha256": catalog["catalog_sha256"],
                "action_ids": catalog["action_ids"],
            }
        )
    cell_ids = [row["cell_id"] for row in cell_rows]
    if declared_ids and cell_ids != declared_ids:
        raise ValueError("selected config snapshot order differs from freeze")
    nominal = nominal_catalogs[0]
    nominal_audit = audit_evaluated_catalog(nominal, evaluated_actions)
    evaluation_binding = spec.get("evaluation_binding", {})
    expected_action_ids = list(evaluation_binding.get("evaluated_action_ids", []))
    actual_action_ids = [str(row["action_id"]) for row in evaluated_actions]
    if expected_action_ids != actual_action_ids:
        raise ValueError("historical evaluation binding differs from spec")
    variants = spec["catalog_grammar"]["variants"]
    sensitivity_rows = []
    for variant_id in variants:
        catalog = build_engineering_action_catalog(
            nominal["resource_projection"],
            spec,
            variant_id=str(variant_id),
        )
        audit = audit_evaluated_catalog(catalog, evaluated_actions)
        sensitivity_rows.append(
            {
                "variant_id": str(variant_id),
                "max_bundle_order": catalog["max_bundle_order"],
                "catalog_size": len(catalog["actions"]),
                "positive_action_count": catalog["positive_action_count"],
                "catalog_sha256": catalog["catalog_sha256"],
                "catalog_identity_equal": audit["catalog_identity_equal"],
                "all_admissible_actions_evaluated": audit[
                    "all_admissible_actions_evaluated"
                ],
                "missing_from_evaluated": audit["missing_from_evaluated"],
                "evaluated_outside_admissible": audit["evaluated_outside_admissible"],
                "regret_scope": audit["regret_scope"],
                "omitted_action_regret_term": audit["omitted_action_regret_term"],
            }
        )
    distinct_resources = len({row["resource_projection_sha256"] for row in cell_rows})
    distinct_catalogs = len({row["catalog_sha256"] for row in cell_rows})
    passed = (
        nominal_audit["catalog_identity_equal"]
        and distinct_resources == 1
        and distinct_catalogs == 1
        and len(cell_rows) == 4
    )
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "status": "catalog_closure_pass" if passed else "catalog_closure_fail",
        "source_commit": source_commit.lower(),
        "evidence_role": (
            "retrospective_logical_reconstruction_not_independent_"
            "prospective_action_set_validation"
        ),
        "claim_boundary": (
            "complete_only_within_the_declared_synthetic_engineering_grammar"
        ),
        "real_plant_feasibility_verified": False,
        "spec_sha256": canonical_sha256(spec),
        "scoped_freeze_sha256": canonical_sha256(scoped_freeze),
        "selected_cell_count": len(cell_rows),
        "selected_cell_ids": cell_ids,
        "distinct_resource_projection_count": distinct_resources,
        "distinct_nominal_catalog_count": distinct_catalogs,
        "cell_catalog_rows": cell_rows,
        "nominal_catalog": nominal,
        "nominal_catalog_audit": nominal_audit,
        "sensitivity_rows": sensitivity_rows,
        "historical_evidence_reuse": {
            "permitted": nominal_audit["catalog_identity_equal"],
            "basis": (
                "canonical action transforms and normalized costs equal the "
                "frozen seven-action production_design support"
            ),
            "new_action_truth_created": False,
        },
        "compute_counts": {
            "new_simulation_count": 0,
            "new_seed_count": 0,
            "new_training_fit_count": 0,
        },
    }


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(repo_root: Path) -> tuple[str, str]:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return head, status


def _stage_summary(result: Mapping[str, Any]) -> str:
    sensitivity = {row["variant_id"]: row for row in result["sensitivity_rows"]}
    nominal = sensitivity["nominal"]
    atomic = sensitivity["atomic_only"]
    half = sensitivity["half_module_standalone"]
    return "\n".join(
        [
            "# Engineering Action Catalog Closure",
            "",
            f"- Status: `{result['status']}`",
            "- Evidence role: retrospective E0 logical reconstruction; no new action truth.",
            "- Completeness: only within the declared synthetic engineering grammar.",
            "- Real-plant feasibility verified: `false`.",
            f"- Frozen cells: {result['selected_cell_count']}.",
            (
                "- Distinct resource projections: "
                f"{result['distinct_resource_projection_count']}."
            ),
            (
                "- Distinct nominal catalogs: "
                f"{result['distinct_nominal_catalog_count']}."
            ),
            (
                f"- Nominal catalog size: {nominal['catalog_size']}; "
                "exact historical identity: "
                f"`{str(nominal['catalog_identity_equal']).lower()}`."
            ),
            f"- Atomic-only catalog size: {atomic['catalog_size']}.",
            (
                "- Half-module-standalone catalog size: "
                f"{half['catalog_size']}; missing evaluated actions: "
                f"`{half['missing_from_evaluated']}`."
            ),
            "- New simulations / seeds / fits: `0 / 0 / 0`.",
            "",
        ]
    )


def write_catalog_closure_evidence(
    *,
    repo_root: Path,
    spec_path: Path,
    scoped_freeze_path: Path,
    output_dir: Path,
    source_commit: str,
) -> dict[str, Any]:
    """Write a deterministic, authenticated E0 evidence bundle."""

    from .production_design_runner import production_design_bridge_actions

    repo_root = repo_root.resolve()
    spec_path = spec_path.resolve()
    scoped_freeze_path = scoped_freeze_path.resolve()
    output_dir = output_dir.resolve()
    head, status = _git_state(repo_root)
    if status:
        raise ValueError("catalog evidence must be generated from a clean wt")
    if head.lower() != source_commit.lower():
        raise ValueError("source commit differs from clean wt HEAD")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("catalog evidence output directory must be empty")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    scoped_freeze = json.loads(scoped_freeze_path.read_text(encoding="utf-8"))
    evaluated = production_design_bridge_actions()
    result = build_catalog_closure_audit(
        spec,
        scoped_freeze,
        evaluated,
        source_commit=source_commit,
    )
    if result["status"] != "catalog_closure_pass":
        raise ValueError("catalog closure audit did not pass")
    output_dir.mkdir(parents=True, exist_ok=False)
    source_lock = {
        "schema_version": "engineering-action-catalog-source-lock-v1",
        "source_commit": source_commit.lower(),
        "sources": [
            {
                "path": spec_path.relative_to(repo_root).as_posix(),
                "sha256": _sha256_path(spec_path),
            },
            {
                "path": scoped_freeze_path.relative_to(repo_root).as_posix(),
                "sha256": _sha256_path(scoped_freeze_path),
            },
        ],
        "historical_action_source": (
            "src.production_design_runner.production_design_bridge_actions"
        ),
    }
    gate = {
        "schema_version": "engineering-action-catalog-gate-v1",
        "status": "pass",
        "checks": {
            "four_frozen_cells": result["selected_cell_count"] == 4,
            "resource_projection_invariant": (
                result["distinct_resource_projection_count"] == 1
            ),
            "catalog_invariant": result["distinct_nominal_catalog_count"] == 1,
            "nominal_exact_historical_identity": result["nominal_catalog_audit"][
                "catalog_identity_equal"
            ],
            "zero_new_compute": all(
                value == 0 for value in result["compute_counts"].values()
            ),
            "real_plant_claim_withheld": not result["real_plant_feasibility_verified"],
        },
    }
    files = {
        "stage_result.json": result,
        "catalog_sensitivity.json": {
            "schema_version": "engineering-action-catalog-sensitivity-v1",
            "rows": result["sensitivity_rows"],
            "interpretation": (
                "outcome-blind grammar sensitivity only; variants do not "
                "create or replace action truth"
            ),
        },
        "source_lock.json": source_lock,
        "gate_result.json": gate,
    }
    for name, payload in files.items():
        (output_dir / name).write_bytes(_json_bytes(payload))
    (output_dir / "stage_summary.md").write_text(
        _stage_summary(result),
        encoding="utf-8",
        newline="\n",
    )
    manifest_rows = []
    for path in sorted(output_dir.iterdir(), key=lambda value: value.name):
        manifest_rows.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256_path(path),
            }
        )
    manifest = {
        "schema_version": "engineering-action-catalog-manifest-v1",
        "files": manifest_rows,
    }
    (output_dir / "sha256_manifest.json").write_bytes(_json_bytes(manifest))
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile and audit the engineering action catalog."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--spec",
        type=Path,
        default=Path("configs/engineering_action_catalog.json"),
    )
    parser.add_argument(
        "--scoped-freeze",
        type=Path,
        default=Path(
            "artifacts/results/current/production_design_law_mapping/"
            "scoped_applicability_verification/scoped_freeze.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/results/current/"
            "action_catalog_closure/catalog_audit"
        ),
    )
    parser.add_argument("--source-commit", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else repo_root / path

    result = write_catalog_closure_evidence(
        repo_root=repo_root,
        spec_path=resolve(args.spec),
        scoped_freeze_path=resolve(args.scoped_freeze),
        output_dir=resolve(args.output_dir),
        source_commit=str(args.source_commit),
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
