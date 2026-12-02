"""设计动作共享工具。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def apply_action(cfg: dict, action: dict) -> dict:
    """将候选设计动作作用到配置上。"""
    cfg2 = deepcopy(cfg)
    res = cfg2["resources"]
    for k, add in action.get("machines_per_stage", {}).items():
        res["machines_per_stage"][k] = int(res["machines_per_stage"][k]) + int(add)
    for k, add in action.get("buffer_in_capacity", {}).items():
        res["buffer_in_capacity"][k] = int(res["buffer_in_capacity"][k]) + int(add)
    for k, add in action.get("buffer_out_capacity", {}).items():
        res["buffer_out_capacity"][k] = int(res["buffer_out_capacity"][k]) + int(add)
    if "agv_count" in action:
        res["agv_count"] = int(res["agv_count"]) + int(action["agv_count"])
    if "release_window_min" in action:
        cfg2["demand"]["release_window_min"] = float(action["release_window_min"])
    return cfg2


def structural_relevance(action: dict, structural_summary: dict) -> float:
    score = 0.0
    stage_load = structural_summary.get("stage_load_ratio", {})
    if "machines_per_stage" in action:
        for s, add in action["machines_per_stage"].items():
            score += float(add) * float(stage_load.get(s, 0.0))
    if "buffer_in_capacity" in action:
        for s, add in action["buffer_in_capacity"].items():
            score += 0.25 * float(add) * float(stage_load.get(s, 0.0))
    if "buffer_out_capacity" in action:
        for s, add in action["buffer_out_capacity"].items():
            score += 0.25 * float(add) * float(stage_load.get(s, 0.0))
    if "agv_count" in action:
        score += float(action["agv_count"]) * float(structural_summary.get("agv_load_ratio", 0.0))
    if "release_window_min" in action:
        score += 0.1
    return float(score)


def action_magnitude(action: dict) -> float:
    total = 0.0
    for key in ("machines_per_stage", "buffer_in_capacity", "buffer_out_capacity"):
        for add in action.get(key, {}).values():
            total += abs(float(add))
    if "agv_count" in action:
        total += abs(float(action.get("agv_count", 0.0)))
    if "release_window_min" in action:
        total += abs(float(action.get("release_window_min", 0.0))) / 10.0
    return float(total)


def is_atomic_action(action: dict) -> bool:
    nonzero = 0
    for key in ("machines_per_stage", "buffer_in_capacity", "buffer_out_capacity"):
        nonzero += sum(1 for v in action.get(key, {}).values() if float(v) != 0.0)
    if float(action.get("agv_count", 0.0)) != 0.0:
        nonzero += 1
    if float(action.get("release_window_min", 0.0)) != 0.0:
        nonzero += 1
    return bool(nonzero == 1)


def _canonical_apply(apply: dict) -> tuple:
    parts: list[tuple] = []
    for key in ("machines_per_stage", "buffer_in_capacity", "buffer_out_capacity"):
        dd = tuple(sorted((str(k), int(v)) for k, v in apply.get(key, {}).items() if int(v) != 0))
        parts.append((key, dd))
    if int(apply.get("agv_count", 0)) != 0:
        parts.append(("agv_count", int(apply["agv_count"])))
    if float(apply.get("release_window_min", 0.0)) != 0.0:
        parts.append(("release_window_min", float(apply["release_window_min"])))
    return tuple(parts)


def canonical_action_key(apply: Mapping[str, Any] | None) -> tuple:
    """Return a stable resource-action key shared by all design layers."""

    return _canonical_apply(dict(apply or {}))


def _stage_cost_map_from_existing(actions: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in actions:
        apply = dict(row.get("apply", {}))
        cost = float(row.get("cost", 0.0))
        dd = apply.get(prefix, {})
        if len(dd) == 1:
            (k, v), = dd.items()
            if int(v) != 0:
                out[str(k)] = cost / abs(float(v))
    return out


def _exact_action_cost_from_existing(apply: dict, actions: list[dict[str, Any]]) -> float | None:
    key = canonical_action_key(apply)
    for row in actions:
        row_apply = dict(row.get("apply", {}))
        if canonical_action_key(row_apply) == key:
            try:
                return float(row.get("cost"))
            except Exception:
                return None
    return None


def _cost_from_action_costs(apply: dict, action_costs: Mapping[str, Any]) -> float:
    machine_default = float(action_costs.get("machine", 1.0))
    bin_default = float(action_costs.get("buffer_in_unit", 0.08))
    bout_default = float(action_costs.get("buffer_out_unit", 0.11))
    agv_default = float(action_costs.get("agv", 0.9))
    release_default = float(action_costs.get("release_window_unit", 0.02))
    machine_by_stage = {str(k): float(v) for k, v in dict(action_costs.get("machine_by_stage", {})).items()}
    bin_by_stage = {str(k): float(v) for k, v in dict(action_costs.get("buffer_in_unit_by_stage", {})).items()}
    bout_by_stage = {str(k): float(v) for k, v in dict(action_costs.get("buffer_out_unit_by_stage", {})).items()}
    cost = 0.0
    for s, add in dict(apply.get("machines_per_stage", {})).items():
        cost += abs(float(add)) * float(machine_by_stage.get(str(s), machine_default))
    for s, add in dict(apply.get("buffer_in_capacity", {})).items():
        cost += abs(float(add)) * float(bin_by_stage.get(str(s), bin_default))
    for s, add in dict(apply.get("buffer_out_capacity", {})).items():
        cost += abs(float(add)) * float(bout_by_stage.get(str(s), bout_default))
    if int(apply.get("agv_count", 0)) != 0:
        cost += abs(float(apply["agv_count"])) * agv_default
    if float(apply.get("release_window_min", 0.0)) != 0.0:
        cost += abs(float(apply["release_window_min"])) * release_default
    return float(round(cost, 4))


def resolve_action_cost(
    apply: Mapping[str, Any] | None,
    cfg: Mapping[str, Any] | None = None,
    *,
    existing_actions: list[dict[str, Any]] | None = None,
) -> float:
    """Resolve the canonical economic cost of a resource action.

    `optimization.action_costs` is the authoritative source when present.  If it
    is absent, exact configured actions and atomic configured actions provide
    backwards-compatible defaults.
    """

    apply_dict = dict(apply or {})
    cfg_dict = dict(cfg or {})
    opt_cfg = dict(cfg_dict.get("optimization", {}))
    action_costs = dict(opt_cfg.get("action_costs", {}))
    if action_costs:
        return _cost_from_action_costs(apply_dict, action_costs)
    actions = list(existing_actions if existing_actions is not None else opt_cfg.get("actions", []))
    exact = _exact_action_cost_from_existing(apply_dict, actions)
    if exact is not None:
        return float(round(exact, 4))
    return _estimate_action_cost(apply_dict, dict(cfg_dict.get("resources", {})), actions)


def _estimate_action_cost(apply: dict, resources: dict, existing_actions: list[dict[str, Any]]) -> float:
    machine_cost = _stage_cost_map_from_existing(existing_actions, "machines_per_stage")
    bin_cost = _stage_cost_map_from_existing(existing_actions, "buffer_in_capacity")
    bout_cost = _stage_cost_map_from_existing(existing_actions, "buffer_out_capacity")
    agv_cost = 0.9
    for row in existing_actions:
        ap = dict(row.get("apply", {}))
        if int(ap.get("agv_count", 0)) != 0:
            agv_cost = float(row.get("cost", 0.9)) / abs(float(ap.get("agv_count", 1)))
            break
    machine_default = 1.0
    bin_default = 0.08
    bout_default = 0.11
    cost = 0.0
    for s, add in apply.get("machines_per_stage", {}).items():
        cost += abs(float(add)) * float(machine_cost.get(str(s), machine_default))
    for s, add in apply.get("buffer_in_capacity", {}).items():
        cost += abs(float(add)) * float(bin_cost.get(str(s), bin_default))
    for s, add in apply.get("buffer_out_capacity", {}).items():
        cost += abs(float(add)) * float(bout_cost.get(str(s), bout_default))
    if int(apply.get("agv_count", 0)) != 0:
        cost += abs(float(apply["agv_count"])) * agv_cost
    if float(apply.get("release_window_min", 0.0)) != 0.0:
        cost += 0.02 * abs(float(apply["release_window_min"]))
    return float(round(cost, 4))


def _action_name_from_apply(apply: dict) -> str:
    parts: list[str] = []
    for s, add in sorted(apply.get("machines_per_stage", {}).items()):
        parts.append(f"{s}列机器 {int(add):+d}")
    for s, add in sorted(apply.get("buffer_in_capacity", {}).items()):
        parts.append(f"{s}输入缓冲 {int(add):+d}")
    for s, add in sorted(apply.get("buffer_out_capacity", {}).items()):
        parts.append(f"{s}输出缓冲 {int(add):+d}")
    if int(apply.get("agv_count", 0)) != 0:
        parts.append(f"AGV {int(apply['agv_count']):+d}")
    if float(apply.get("release_window_min", 0.0)) != 0.0:
        parts.append(f"release_window {float(apply['release_window_min']):+.1f}")
    return " 且 ".join(parts) if parts else "无需扩容（no-op）"


def build_candidate_actions(cfg: dict, structural_summary: dict, *, include_existing: bool = True) -> list[dict[str, Any]]:
    opt_cfg = dict(cfg.get("optimization", {}))
    gen_cfg = dict(opt_cfg.get("action_generation", {}))
    resources = dict(cfg.get("resources", {}))
    existing_actions = list(opt_cfg.get("actions", []))
    stage_order = [str(x.get("stage")) for x in structural_summary.get("stage_ranking", []) if x.get("stage") is not None]
    if not stage_order:
        stage_order = list(resources.get("machines_per_stage", {}).keys())
    top_stage_n = int(gen_cfg.get("top_stage_count", min(3, max(1, len(stage_order)))))
    top_stages = stage_order[:top_stage_n]
    primary_transport = str(structural_summary.get("primary_transport_segment", ""))
    downstream_stage = primary_transport.split("->")[-1] if "->" in primary_transport else None
    machine_step = int(gen_cfg.get("machine_step", 1))
    buffer_in_step = int(gen_cfg.get("buffer_in_step", 4))
    buffer_out_step = int(gen_cfg.get("buffer_out_step", 2))
    agv_step = int(gen_cfg.get("agv_step", 1))
    include_noop = bool(gen_cfg.get("include_noop", True))
    include_combos = bool(gen_cfg.get("include_combos", True))
    max_combo_count = int(gen_cfg.get("max_combo_count", 8))
    actions: list[dict[str, Any]] = []
    seen: set[tuple] = set()

    def _append(apply: dict, *, source: str):
        key = _canonical_apply(apply)
        if key in seen:
            return
        seen.add(key)
        actions.append({"name": _action_name_from_apply(apply), "cost": resolve_action_cost(apply, cfg), "apply": deepcopy(apply), "source": source})

    if include_noop:
        _append({}, source="generated_noop")
    for s in stage_order:
        _append({"machines_per_stage": {s: machine_step}}, source="generated_atomic_machine")
    _append({"agv_count": agv_step}, source="generated_atomic_agv")
    for s in top_stages:
        _append({"buffer_in_capacity": {s: buffer_in_step}}, source="generated_atomic_buffer_in")
        if int(resources.get("buffer_out_capacity", {}).get(s, 0)) < 999999:
            _append({"buffer_out_capacity": {s: buffer_out_step}}, source="generated_atomic_buffer_out")
    if downstream_stage and downstream_stage not in top_stages:
        _append({"buffer_in_capacity": {downstream_stage: buffer_in_step}}, source="generated_atomic_buffer_in_transport")
    if include_combos:
        combo_seeds = []
        if top_stages:
            s0 = top_stages[0]
            combo_seeds.append({"machines_per_stage": {s0: machine_step}, "agv_count": agv_step})
            if int(resources.get("buffer_out_capacity", {}).get(s0, 0)) < 999999:
                combo_seeds.append({"machines_per_stage": {s0: machine_step}, "buffer_out_capacity": {s0: buffer_out_step}})
            if downstream_stage:
                combo_seeds.append({"machines_per_stage": {s0: machine_step}, "buffer_in_capacity": {downstream_stage: buffer_in_step}})
        if len(top_stages) >= 2:
            combo_seeds.append({"machines_per_stage": {top_stages[0]: machine_step, top_stages[1]: machine_step}})
        finite_out = [s for s in top_stages if int(resources.get("buffer_out_capacity", {}).get(s, 0)) < 999999]
        if len(finite_out) >= 2:
            combo_seeds.append({"buffer_out_capacity": {finite_out[0]: buffer_out_step, finite_out[1]: buffer_out_step}})
        if downstream_stage and finite_out:
            combo_seeds.append({"buffer_out_capacity": {finite_out[0]: buffer_out_step}, "buffer_in_capacity": {downstream_stage: buffer_in_step}})
        for apply in combo_seeds[:max_combo_count]:
            _append(apply, source="generated_combo")
    if include_existing:
        for row in existing_actions:
            apply = dict(row.get("apply", {}))
            key = _canonical_apply(apply)
            if key in seen:
                continue
            seen.add(key)
            actions.append({"name": str(row.get("name") or _action_name_from_apply(apply)), "cost": resolve_action_cost(apply, cfg), "apply": deepcopy(apply), "source": "config_existing"})
    actions.sort(key=lambda a: (-structural_relevance(a.get("apply", {}), structural_summary), action_magnitude(a.get("apply", {})), float(a.get("cost", 0.0)), str(a.get("name", ""))))
    return actions
