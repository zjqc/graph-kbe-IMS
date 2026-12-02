"""Outcome-blind signed resource-graph candidate compilation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

SCHEMA_VERSION = "v15-signed-graph-kbe-transform-v1"
ACTION_ORDER = (
    "no_action",
    "g_machine_plus_1",
    "g_machine_minus_1",
    "agv_plus_1",
    "agv_minus_1",
)
EXPECTED_MODULES = (
    {
        "resource_key": "g_machines",
        "node_id": "terminal_G_machine",
        "resource_family": "machine",
        "grammar_key": "g_machine",
        "workload_units_per_job": 1.0,
    },
    {
        "resource_key": "agv_count",
        "node_id": "shared_AGV",
        "resource_family": "transport",
        "grammar_key": "agv",
        "workload_units_per_job": 3.0,
    },
)
FORBIDDEN_KEY_FRAGMENTS = (
    "outcome",
    "success",
    "delta_p",
    "utility",
    "regret",
    "paired",
    "verification",
)


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return deepcopy(dict(value))


def _finite_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _integer(value: Any, *, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if float(value) != float(result):
        raise ValueError(f"{name} must be an integer")
    return result


def _transform_spec(protocol: Mapping[str, Any]) -> dict[str, Any]:
    scope = _mapping(protocol.get("scope"), name="scope")
    if scope.get("graph_kbe_negative_transform_in_scope") is not True:
        raise ValueError("signed Graph-KBE transform is outside the protocol scope")
    transform = _mapping(
        protocol.get("graph_kbe_negative_transform"),
        name="graph_kbe_negative_transform",
    )
    if transform.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("signed Graph-KBE transform schema differs")
    if transform.get("status") != "frozen_outcome_blind":
        raise ValueError("signed Graph-KBE transform is not frozen outcome-blind")
    if transform.get("score_role") != "proposal_only_not_effect_estimator":
        raise ValueError("signed Graph-KBE score role differs")
    def reject_outcome_fields(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if any(fragment in str(key).lower() for fragment in FORBIDDEN_KEY_FRAGMENTS):
                    raise ValueError(f"signed transform contains outcome field {path}.{key}")
                reject_outcome_fields(nested, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                reject_outcome_fields(nested, f"{path}[{index}]")
    reject_outcome_fields(transform, "graph_kbe_negative_transform")
    modules = transform.get("resource_nodes")
    if list(modules or []) != list(EXPECTED_MODULES):
        raise ValueError("signed Graph-KBE resource modules differ")
    return transform


def validate_signed_graph_protocol(protocol: Mapping[str, Any]) -> None:
    """Validate the signed transform without reading any outcome artifact."""

    transform = _transform_spec(protocol)
    rules = list(transform.get("hard_transform_rules", []))
    required_rules = [
        "integer_bounds",
        "atomic_single_module",
        "zero_wip_idle_decision_epoch",
        "layout_unchanged",
        "control_policy_unchanged",
    ]
    if rules != required_rules:
        raise ValueError("signed Graph-KBE hard transform rules differ")
    for module in EXPECTED_MODULES:
        if _finite_float(
            module["workload_units_per_job"],
            name="workload_units_per_job",
        ) <= 0.0:
            raise ValueError("module workload incidence must be positive")


def _graph_with_hash(graph: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(graph))
    value.pop("canonical_sha256", None)
    value["canonical_sha256"] = canonical_sha256(value)
    return value


def build_resource_graph(
    protocol: Mapping[str, Any], round_spec: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the static resource graph from declared context only."""

    validate_signed_graph_protocol(protocol)
    case = _mapping(protocol.get("case"), name="case")
    baseline = _mapping(round_spec.get("baseline_resources"), name="baseline_resources")
    constraints = _mapping(protocol.get("hard_constraints"), name="hard_constraints")
    demand_counts = _mapping(case.get("demand_counts"), name="case.demand_counts")
    total_jobs = sum(_integer(value, name="demand count") for value in demand_counts.values())
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    for module in EXPECTED_MODULES:
        resource_key = str(module["resource_key"])
        node_id = str(module["node_id"])
        count = _integer(baseline[resource_key], name=f"baseline.{resource_key}")
        workload = float(total_jobs) * float(module["workload_units_per_job"])
        if count <= 0:
            raise ValueError("resource graph capacity must be positive")
        nodes[node_id] = {
            "resource_key": resource_key,
            "resource_family": str(module["resource_family"]),
            "count": count,
            "minimum": _integer(
                constraints[
                    "minimum_g_machines"
                    if resource_key == "g_machines"
                    else "minimum_agv_count"
                ],
                name=f"minimum.{resource_key}",
            ),
            "maximum": _integer(
                constraints[
                    "maximum_g_machines"
                    if resource_key == "g_machines"
                    else "maximum_agv_count"
                ],
                name=f"maximum.{resource_key}",
            ),
            "workload_units": workload,
            "pressure": workload / float(count),
        }
        edges.extend(
            {
                "source": f"demand:{class_name}",
                "target": node_id,
                "weight": float(count_value)
                * float(module["workload_units_per_job"]),
            }
            for class_name, count_value in sorted(demand_counts.items())
        )
    graph = {
        "schema_version": SCHEMA_VERSION,
        "graph_kind": "static_resource_pressure_graph",
        "outcome_blind_inputs": {
            "demand_counts": dict(sorted(demand_counts.items())),
            "baseline_resources": deepcopy(baseline),
            "hard_constraints": deepcopy(constraints),
            "due_shift_min": float(case["due_shift_min"]),
        },
        "resource_counts": deepcopy(baseline),
        "nodes": nodes,
        "edges": edges,
    }
    return _graph_with_hash(graph)


def _bounds_for(resource_key: str, constraints: Mapping[str, Any]) -> tuple[int, int]:
    if resource_key == "g_machines":
        return (
            _integer(constraints["minimum_g_machines"], name="minimum_g_machines"),
            _integer(constraints["maximum_g_machines"], name="maximum_g_machines"),
        )
    if resource_key == "agv_count":
        return (
            _integer(constraints["minimum_agv_count"], name="minimum_agv_count"),
            _integer(constraints["maximum_agv_count"], name="maximum_agv_count"),
        )
    raise ValueError(f"unsupported signed graph resource {resource_key}")


def apply_signed_graph_transform(
    graph: Mapping[str, Any],
    action: Mapping[str, Any],
    constraints: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply one exact signed module to the static graph."""

    value = _mapping(graph, name="resource_graph")
    action_value = _mapping(action, name="action")
    apply = _mapping(action_value.get("apply", {}), name="action.apply")
    nonzero = [
        (str(key), _integer(delta, name=f"action.apply.{key}"))
        for key, delta in apply.items()
        if _integer(delta, name=f"action.apply.{key}") != 0
    ]
    if len(nonzero) > 1 or (nonzero and abs(nonzero[0][1]) != 1):
        raise ValueError("signed graph transform must be one atomic +/-1 edit")
    if nonzero:
        resource_key, delta = nonzero[0]
        if resource_key not in {module["resource_key"] for module in EXPECTED_MODULES}:
            raise ValueError("signed graph transform resource is undeclared")
        lower, upper = _bounds_for(resource_key, constraints)
        current = _integer(value["resource_counts"][resource_key], name="graph count")
        target = current + delta
        if not lower <= target <= upper:
            raise ValueError("signed graph transform violates integer bounds")
        value["resource_counts"][resource_key] = target
        node = next(
            item
            for item in value["nodes"].values()
            if item["resource_key"] == resource_key
        )
        node["count"] = target
        node["pressure"] = float(node["workload_units"]) / float(target)
        transform_kind = "addition" if delta > 0 else "removal"
    else:
        transform_kind = "no_action"
    value["transform"] = {
        "action_id": str(action_value.get("action_id", "")),
        "kind": transform_kind,
        "topology_preserved": True,
        "resource_module_atomic": True,
        "outcome_blind": True,
    }
    return _graph_with_hash(value)


def _pressure(graph: Mapping[str, Any]) -> float:
    nodes = list(_mapping(graph.get("nodes"), name="graph.nodes").values())
    return float(sum(float(node["pressure"]) for node in nodes))


def compile_signed_graph_action_catalog(
    protocol: Mapping[str, Any], round_spec: Mapping[str, Any]
) -> dict[str, Any]:
    """Generate all bounded signed module edits and proposal-only scores."""

    validate_signed_graph_protocol(protocol)
    constraints = _mapping(protocol.get("hard_constraints"), name="hard_constraints")
    grammar = _mapping(protocol.get("action_grammar"), name="action_grammar")
    graph = build_resource_graph(protocol, round_spec)
    actions: list[dict[str, Any]] = []
    action_graphs: dict[str, dict[str, Any]] = {}

    def append_action(
        action_id: str,
        action_type: str,
        resource_family: str,
        apply: Mapping[str, Any],
        net_cost_delta: float,
        grammar_key: str | None,
    ) -> None:
        action = {
            "action_id": action_id,
            "action_type": action_type,
            "resource_family": resource_family,
            "apply": deepcopy(dict(apply)),
            "net_cost_delta": float(net_cost_delta),
        }
        try:
            target_graph = apply_signed_graph_transform(graph, action, constraints)
        except ValueError:
            return
        action_graphs[action_id] = target_graph
        action["target_resources"] = deepcopy(target_graph["resource_counts"])
        action["graph_kbe"] = {
            "transform_schema": SCHEMA_VERSION,
            "transform_valid": True,
            "proposal_only": True,
            "proposal_score_semantics": "baseline_pressure_minus_target_pressure",
            "proposal_score": float(_pressure(graph) - _pressure(target_graph)),
            "baseline_graph_sha256": str(graph["canonical_sha256"]),
            "target_graph_sha256": str(target_graph["canonical_sha256"]),
            "grammar_key": grammar_key,
        }
        actions.append(action)

    append_action("no_action", "noop", "none", {}, 0.0, None)
    for module in EXPECTED_MODULES:
        grammar_key = str(module["grammar_key"])
        family = _mapping(grammar.get(grammar_key), name=f"action_grammar.{grammar_key}")
        step = _integer(family["module_step"], name=f"{grammar_key}.module_step")
        action_prefix = "g_machine" if grammar_key == "g_machine" else "agv"
        resource_key = str(module["resource_key"])
        append_action(
            f"{action_prefix}_plus_{step}",
            "expansion",
            str(module["resource_family"]),
            {resource_key: step},
            float(family["expansion_net_cost"]),
            grammar_key,
        )
        append_action(
            f"{action_prefix}_minus_{step}",
            "contraction",
            str(module["resource_family"]),
            {resource_key: -step},
            float(family["contraction_net_cost"]),
            grammar_key,
        )

    actions.sort(key=lambda row: ACTION_ORDER.index(str(row["action_id"])))
    if [str(row["action_id"]) for row in actions] != [
        action_id for action_id in ACTION_ORDER if action_id in action_graphs
    ]:
        raise RuntimeError("signed graph action order changed")
    ranked = sorted(
        actions,
        key=lambda row: (
            -float(row["graph_kbe"]["proposal_score"]),
            str(row["action_id"]),
        ),
    )
    rank_by_id = {
        str(row["action_id"]): index + 1 for index, row in enumerate(ranked)
    }
    for action in actions:
        action["graph_kbe"]["proposal_rank"] = rank_by_id[str(action["action_id"])]
    screen = {
        "schema_version": SCHEMA_VERSION,
        "status": "signed_graph_catalog_compiled",
        "outcome_blind": True,
        "score_role": "proposal_only_not_effect_estimator",
        "base_graph_sha256": str(graph["canonical_sha256"]),
        "candidate_action_ids": [str(row["action_id"]) for row in actions],
        "negative_candidate_action_ids": [
            str(row["action_id"])
            for row in actions
            if str(row["action_type"]) == "contraction"
        ],
        "all_declared_transforms_valid": all(
            bool(row["graph_kbe"]["transform_valid"]) for row in actions
        ),
        "ranking": [
            {
                "action_id": str(row["action_id"]),
                "action_type": str(row["action_type"]),
                "proposal_score": float(row["graph_kbe"]["proposal_score"]),
                "proposal_rank": int(row["graph_kbe"]["proposal_rank"]),
            }
            for row in ranked
        ],
    }
    screen["screen_sha256"] = canonical_sha256(screen)
    return {"graph": graph, "actions": actions, "screen": screen}


def action_graph_transform_summary(
    catalog: Mapping[str, Any], action_id: str
) -> dict[str, Any]:
    actions = list(catalog.get("actions", []))
    row = next(row for row in actions if str(row["action_id"]) == str(action_id))
    return {
        "action_id": str(row["action_id"]),
        "action_type": str(row["action_type"]),
        "proposal_score": float(row["graph_kbe"]["proposal_score"]),
        "proposal_rank": int(row["graph_kbe"]["proposal_rank"]),
        "target_graph_sha256": str(row["graph_kbe"]["target_graph_sha256"]),
        "transform_valid": bool(row["graph_kbe"]["transform_valid"]),
    }
