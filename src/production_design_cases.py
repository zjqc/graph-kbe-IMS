"""Exact coupled cases for the V15 production-design intuition contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any

from .main_micro_island_oracle import (
    ExactCompletionTrace,
    exact_completion_trace,
    exact_nested_replay_outcomes,
    first_event_divergence,
    original_jobs_are_identical,
    replay,
    replay_with_new_resource_disabled,
)


@dataclass(frozen=True)
class _RegimeSpec:
    name: str
    axis: str
    due_shift_min: float = 0.0
    demand_multiplier: float = 1.0
    demand_mix_weights: dict[str, float] | None = None


ANCHOR_IDS = (
    "nominal",
    "due_tight_m8",
    "load_high_110",
    "mix_full_route_heavy",
    "transport_route_extreme",
    "transport_tight_route_extreme",
    "transport_load_route_extreme",
)

_ADDITIONAL_ANCHORS = (
    _RegimeSpec(
        name="transport_route_extreme",
        axis="transport_agv_pressure",
        demand_multiplier=1.15,
        demand_mix_weights={
            "A": 0.35,
            "B": 1.85,
            "C": 0.35,
            "D": 1.85,
            "E": 0.35,
        },
    ),
    _RegimeSpec(
        name="transport_tight_route_extreme",
        axis="transport_agv_pressure_due_tight",
        due_shift_min=-8.0,
        demand_multiplier=1.15,
        demand_mix_weights={
            "A": 0.35,
            "B": 1.85,
            "C": 0.35,
            "D": 1.85,
            "E": 0.35,
        },
    ),
    _RegimeSpec(
        name="transport_load_route_extreme",
        axis="transport_agv_pressure_load_high",
        demand_multiplier=1.25,
        demand_mix_weights={
            "A": 0.30,
            "B": 1.90,
            "C": 0.30,
            "D": 1.90,
            "E": 0.30,
        },
    ),
)


def _default_regimes() -> tuple[_RegimeSpec, ...]:
    return (
        _RegimeSpec("nominal", "base"),
        _RegimeSpec("due_tight_m8", "due_tightness", due_shift_min=-8.0),
        _RegimeSpec(
            "load_high_110",
            "demand_load",
            demand_multiplier=1.10,
        ),
        _RegimeSpec(
            "mix_full_route_heavy",
            "demand_mix",
            demand_mix_weights={
                "A": 0.75,
                "B": 1.25,
                "C": 0.75,
                "D": 1.25,
                "E": 0.75,
            },
        ),
    )


def _scale_counts(
    counts: Mapping[str, Any], multiplier: float
) -> dict[str, int]:
    return {
        str(key): max(1, int(round(float(value) * float(multiplier))))
        for key, value in counts.items()
    }


def _mix_counts_preserve_total(
    counts: Mapping[str, Any],
    weights: Mapping[str, float],
) -> dict[str, int]:
    base = {str(key): max(1, int(value)) for key, value in counts.items()}
    total = int(sum(base.values()))
    if total <= 0:
        raise ValueError("demand counts must have positive total")
    weighted = {
        key: max(0.0, float(base[key]) * float(weights.get(key, 1.0)))
        for key in base
    }
    weight_sum = float(sum(weighted.values()))
    if weight_sum <= 0.0:
        raise ValueError(
            "demand mix weights must leave positive weighted demand"
        )
    raw = {key: total * value / weight_sum for key, value in weighted.items()}
    out = {
        key: max(1, int(math.floor(value))) for key, value in raw.items()
    }
    remainder = total - int(sum(out.values()))
    if remainder > 0:
        order = sorted(
            raw,
            key=lambda key: (
                raw[key] - math.floor(raw[key]),
                raw[key],
            ),
            reverse=True,
        )
        for index in range(remainder):
            out[order[index % len(order)]] += 1
    elif remainder < 0:
        order = sorted(
            raw,
            key=lambda key: (
                raw[key] - math.floor(raw[key]),
                raw[key],
            ),
        )
        for key in order:
            while remainder < 0 and out[key] > 1:
                out[key] -= 1
                remainder += 1
            if remainder == 0:
                break
    if int(sum(out.values())) != total:
        raise RuntimeError("failed to preserve total demand after mix shift")
    return out


def _build_variant_config(
    base_config: Mapping[str, Any],
    spec: _RegimeSpec,
) -> dict[str, Any]:
    out = deepcopy(dict(base_config))
    base_case_id = str(base_config.get("case_id", "case"))
    if abs(float(spec.due_shift_min)) > 1e-12:
        due = out.setdefault("demand", {}).setdefault("due_base_min", {})
        out["demand"]["due_base_min"] = {
            str(key): float(value) + float(spec.due_shift_min)
            for key, value in due.items()
        }
    if abs(float(spec.demand_multiplier) - 1.0) > 1e-12:
        counts = out.setdefault("demand", {}).setdefault("counts", {})
        out["demand"]["counts"] = _scale_counts(
            counts,
            float(spec.demand_multiplier),
        )
    if spec.demand_mix_weights:
        counts = out.setdefault("demand", {}).setdefault("counts", {})
        out["demand"]["counts"] = _mix_counts_preserve_total(
            counts,
            spec.demand_mix_weights,
        )
    out["case_id"] = f"{base_case_id}_{spec.name}_seed0"
    out.setdefault("runtime_report", {})
    out["runtime_report"]["targeted_crn_matrix"] = {
        "regime": spec.name,
        "axis": spec.axis,
        "seed_offset": 0,
        "due_shift_min": float(spec.due_shift_min),
        "demand_multiplier": float(spec.demand_multiplier),
        "demand_mix_weights": dict(spec.demand_mix_weights or {}),
        "demand_counts": dict(out.get("demand", {}).get("counts", {})),
    }
    return out


@dataclass(frozen=True)
class CoupledCasePair:
    pair_id: str
    axis: str
    condition: str
    relation: str
    base_case: dict[str, Any]
    changed_case: dict[str, Any]
    path_ids: tuple[str, ...]


def build_anchor_regimes(
    base_config: Mapping[str, Any],
) -> dict[str, dict]:
    """Return the seven frozen anchor regimes without mutating base_config."""

    if not isinstance(base_config, Mapping):
        raise ValueError("base_config must be a mapping")
    source = deepcopy(dict(base_config))
    specs = [*_default_regimes(), *_ADDITIONAL_ANCHORS]
    anchors = {
        spec.name: _build_variant_config(source, spec)
        for spec in specs
    }
    if tuple(anchors) != ANCHOR_IDS:
        raise RuntimeError("production-design anchor ordering drifted")
    return anchors


def _event_tape(
    job_count: int,
    *,
    use_added_g_machine: bool = False,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for job_id in range(int(job_count)):
        process_t = f"j{job_id}:process:T"
        transport_tm = f"j{job_id}:transport:T-M"
        process_m = f"j{job_id}:process:M"
        transport_mg = f"j{job_id}:transport:M-G"
        process_g = f"j{job_id}:process:G"
        process_shift = 0.05 * (job_id % 3)
        transport_shift = 0.02 * (job_id % 2)
        events.extend(
            [
                {
                    "event_id": process_t,
                    "job_id": job_id,
                    "kind": "process",
                    "stage": "T",
                    "resource_id": "machine:T:0",
                    "duration_min": 1.0 + process_shift,
                },
                {
                    "event_id": transport_tm,
                    "job_id": job_id,
                    "kind": "transport",
                    "segment": "T-M",
                    "resource_id": "agv:0",
                    "predecessor_event_id": process_t,
                    "duration_min": 0.40 + transport_shift,
                },
                {
                    "event_id": process_m,
                    "job_id": job_id,
                    "kind": "process",
                    "stage": "M",
                    "resource_id": "machine:M:0",
                    "predecessor_event_id": transport_tm,
                    "duration_min": 1.10 + process_shift,
                },
                {
                    "event_id": transport_mg,
                    "job_id": job_id,
                    "kind": "transport",
                    "segment": "M-G",
                    "resource_id": "agv:0",
                    "predecessor_event_id": process_m,
                    "duration_min": 0.45 + transport_shift,
                },
                {
                    "event_id": process_g,
                    "job_id": job_id,
                    "kind": "process",
                    "stage": "G",
                    "resource_id": (
                        "machine:G:1"
                        if use_added_g_machine and job_id % 2 == 1
                        else "machine:G:0"
                    ),
                    "predecessor_event_id": transport_mg,
                    "duration_min": 1.20 + process_shift,
                },
            ]
        )
    return events


def _provisional_jobs(job_count: int) -> list[dict[str, Any]]:
    return [
        {
            "job_id": job_id,
            "product": "A",
            "release_time_min": 0.1 * job_id,
            "due_time_min": 1_000.0,
            "original_job": True,
        }
        for job_id in range(int(job_count))
    ]


def micro_case(
    base_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a deterministic ten-job path that supports a 1.10 demand pair."""

    source = dict(base_config or {})
    case = {
        "schema_version": "v15-production-design-exact-replay-v1",
        "case_id": f"{source.get('case_id', 'micro')}_exact_path",
        "path_id": "exact_path_000",
        "policy": {
            "dispatch_rule": "fcfs",
            "transport_dispatch_rule": "oldest_ready_first",
            "reads_due_date": False,
        },
        "resources": {
            "machines_per_stage": {"T": 1, "M": 1, "G": 1},
            "agv_count": 1,
        },
        "jobs": _provisional_jobs(10),
        "event_tapes": {"default": _event_tape(10)},
    }
    provisional = exact_completion_trace(case)
    for job in case["jobs"]:
        job_id = int(job["job_id"])
        job["due_time_min"] = (
            provisional.completion_time_by_job[job_id] + 0.25
        )
    return case


def _due_pair(base: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    easy = deepcopy(dict(base))
    hard = deepcopy(dict(base))
    easy["case_id"] = f"{base['case_id']}_due_easy"
    hard["case_id"] = f"{base['case_id']}_due_hard"
    for job in easy["jobs"]:
        job["due_time_min"] = float(job["due_time_min"]) + 8.0
    for job in hard["jobs"]:
        job["due_time_min"] = float(job["due_time_min"]) - 8.0
    return easy, hard


def coupled_demand_cases(
    *,
    multiplier: float = 1.10,
    base_config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a nested demand pair with unchanged original jobs and events."""

    value = float(multiplier)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError("demand multiplier must be finite and at least one")
    base = micro_case(base_config)
    base_count = len(base["jobs"])
    high_count = _scale_counts({"A": base_count}, value)["A"]
    if high_count <= base_count:
        raise ValueError("demand multiplier did not add an exact micro job")
    high = deepcopy(base)
    high["case_id"] = f"{base['case_id']}_demand_{value:.2f}"
    high["jobs"] = _provisional_jobs(high_count)
    for job in high["jobs"]:
        job_id = int(job["job_id"])
        if job_id < base_count:
            job.update(deepcopy(base["jobs"][job_id]))
        else:
            job["original_job"] = False
            job["due_time_min"] = float(base["jobs"][-1]["due_time_min"])
    high["event_tapes"] = {"default": _event_tape(high_count)}
    return base, high


def _scaled_duration_case(
    base: Mapping[str, Any],
    *,
    kind: str,
    multiplier: float,
) -> dict[str, Any]:
    changed = deepcopy(dict(base))
    changed["case_id"] = (
        f"{base['case_id']}_{kind}_multiplier_{float(multiplier):.2f}"
    )
    for row in changed["event_tapes"]["default"]:
        if str(row["kind"]) == str(kind):
            row["duration_min"] = float(row["duration_min"]) * float(multiplier)
    return changed


def coupled_capacity_cases(
    *,
    stage: str,
    increment: int,
    base_config: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return baseline and optional-capacity cases with an explicit off replay."""

    if str(stage) != "G" or int(increment) != 1:
        raise ValueError("exact optional-capacity case is frozen to G plus one")
    base = micro_case(base_config)
    expanded = deepcopy(base)
    expanded["case_id"] = f"{base['case_id']}_G_plus_1"
    expanded["resources"]["machines_per_stage"]["G"] += 1
    enabled = _event_tape(len(expanded["jobs"]), use_added_g_machine=True)
    expanded["event_tapes"] = {
        "default": deepcopy(enabled),
        "resource_enabled": deepcopy(enabled),
        "resource_disabled": deepcopy(base["event_tapes"]["default"]),
    }
    return base, expanded


def build_coupled_monotonicity_pairs(
    base_config: Mapping[str, Any],
) -> tuple[CoupledCasePair, ...]:
    """Build due, demand, process, transport, and optional-capacity pairs."""

    base = micro_case(base_config)
    due_easy, due_hard = _due_pair(base)
    demand_base, demand_high = coupled_demand_cases(
        multiplier=1.10,
        base_config=base_config,
    )
    process_slow = _scaled_duration_case(
        base,
        kind="process",
        multiplier=1.10,
    )
    transport_slow = _scaled_duration_case(
        base,
        kind="transport",
        multiplier=1.15,
    )
    capacity_base, capacity_expanded = coupled_capacity_cases(
        stage="G",
        increment=1,
        base_config=base_config,
    )
    path_ids = (str(base["path_id"]),)
    return (
        CoupledCasePair(
            pair_id="due_fixed_trace",
            axis="due_shift",
            condition="fixed completion trace and policy does not read deadline",
            relation="hard_success_not_greater_than_easy_success",
            base_case=due_easy,
            changed_case=due_hard,
            path_ids=path_ids,
        ),
        CoupledCasePair(
            pair_id="nested_demand_fixed_original_replay",
            axis="demand_multiplier",
            condition="new jobs are appended and do not change original dispatch",
            relation="high_success_not_greater_and_original_trace_equal",
            base_case=demand_base,
            changed_case=demand_high,
            path_ids=path_ids,
        ),
        CoupledCasePair(
            pair_id="process_slow_fixed_event_order",
            axis="process_time_multiplier",
            condition="same event order with nonnegative process-time scaling",
            relation="changed_completion_not_earlier",
            base_case=base,
            changed_case=process_slow,
            path_ids=path_ids,
        ),
        CoupledCasePair(
            pair_id="transport_slow_fixed_event_order",
            axis="transport_time_multiplier",
            condition="same event order with nonnegative transport-time scaling",
            relation="changed_completion_not_earlier",
            base_case=base,
            changed_case=transport_slow,
            path_ids=path_ids,
        ),
        CoupledCasePair(
            pair_id="optional_capacity_G_plus_1",
            axis="optional_capacity",
            condition="baseline policy replay remains available with resource off",
            relation="disabled_replay_equal_or_enabled_regression_scoped",
            base_case=capacity_base,
            changed_case=capacity_expanded,
            path_ids=path_ids,
        ),
    )


def _trace_summary(trace: ExactCompletionTrace) -> dict[str, Any]:
    return {
        "path_id": trace.path_id,
        "success": trace.success,
        "completion_time_by_job": {
            str(key): value
            for key, value in trace.completion_time_by_job.items()
        },
        "mechanism_trace": deepcopy(trace.mechanism_trace),
    }


def _violation(
    pair: CoupledCasePair,
    *,
    reason: str,
    classification: str,
    base_trace: ExactCompletionTrace,
    changed_trace: ExactCompletionTrace,
) -> dict[str, Any]:
    return {
        "pair_id": pair.pair_id,
        "axis": pair.axis,
        "path_id": base_trace.path_id,
        "reason": reason,
        "classification": classification,
        "first_event_divergence": first_event_divergence(
            base_trace, changed_trace
        ),
        "base_trace": _trace_summary(base_trace),
        "changed_trace": _trace_summary(changed_trace),
    }


def audit_pathwise_intuition(
    pairs: Sequence[CoupledCasePair],
) -> dict[str, Any]:
    """Return violations with path IDs and event-level witnesses."""

    violations: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    pair_results: list[dict[str, Any]] = []
    for pair in pairs:
        if not isinstance(pair, CoupledCasePair):
            raise ValueError("pathwise intuition pairs must be CoupledCasePair")
        base_trace = exact_completion_trace(pair.base_case)
        changed_trace = exact_completion_trace(pair.changed_case)
        row: dict[str, Any] = {
            "pair_id": pair.pair_id,
            "axis": pair.axis,
            "condition": pair.condition,
            "relation": pair.relation,
            "path_ids": list(pair.path_ids),
            "base_success": base_trace.success,
            "changed_success": changed_trace.success,
            "status": "passed",
        }

        if pair.axis == "due_shift":
            same_events = base_trace.event_rows == changed_trace.event_rows
            if not same_events or (
                changed_trace.success and not base_trace.success
            ):
                row["status"] = "blocked_contract_violation"
                violations.append(
                    _violation(
                        pair,
                        reason="due_fixed_trace_monotonicity_failed",
                        classification="simulator_or_coupling_defect",
                        base_trace=base_trace,
                        changed_trace=changed_trace,
                    )
                )
        elif pair.axis == "demand_multiplier":
            identical = original_jobs_are_identical(
                pair.base_case, pair.changed_case
            )
            nested_rows = (
                exact_nested_replay_outcomes(
                    pair.base_case, pair.changed_case
                )
                if identical
                else ()
            )
            valid = bool(nested_rows) and all(
                item.original_completion_equal
                and not (item.high_success and not item.base_success)
                for item in nested_rows
            )
            row["original_jobs_identical"] = identical
            if not valid:
                row["status"] = "blocked_contract_violation"
                violations.append(
                    _violation(
                        pair,
                        reason="nested_demand_replay_failed",
                        classification="simulator_or_coupling_defect",
                        base_trace=base_trace,
                        changed_trace=changed_trace,
                    )
                )
        elif pair.axis in {
            "process_time_multiplier",
            "transport_time_multiplier",
        }:
            completion_monotone = all(
                changed_trace.completion_time_by_job[job_id]
                >= completion - 1e-12
                for job_id, completion in base_trace.completion_time_by_job.items()
            )
            if not completion_monotone or (
                changed_trace.success and not base_trace.success
            ):
                row["status"] = "blocked_contract_violation"
                violations.append(
                    _violation(
                        pair,
                        reason=f"{pair.axis}_fixed_order_monotonicity_failed",
                        classification="simulator_or_coupling_defect",
                        base_trace=base_trace,
                        changed_trace=changed_trace,
                    )
                )
        elif pair.axis == "optional_capacity":
            disabled_matches = (
                replay_with_new_resource_disabled(pair.changed_case)
                == replay(pair.base_case)
            )
            enabled_regression = any(
                changed_trace.completion_time_by_job[job_id]
                > completion + 1e-12
                for job_id, completion in base_trace.completion_time_by_job.items()
            )
            row["resource_disabled_replay_matches_baseline"] = disabled_matches
            row["resource_enabled_completion_regression"] = enabled_regression
            if not disabled_matches:
                disabled_trace = exact_completion_trace(
                    pair.changed_case,
                    resource_mode="resource_disabled",
                )
                row["status"] = "blocked_contract_violation"
                violations.append(
                    _violation(
                        pair,
                        reason="capacity_defect_disabled_replay_changed",
                        classification="capacity_defect",
                        base_trace=base_trace,
                        changed_trace=disabled_trace,
                    )
                )
            elif enabled_regression:
                row["status"] = "scoped_counterexample"
                counterexamples.append(
                    {
                        "pair_id": pair.pair_id,
                        "axis": pair.axis,
                        "path_id": base_trace.path_id,
                        "classification": "policy_response_mechanism",
                        "resource_disabled_replay_matches_baseline": True,
                        "resource_disabled_replay": replay_with_new_resource_disabled(
                            pair.changed_case
                        ),
                        "resource_enabled_replay": replay(pair.changed_case),
                        "first_event_divergence": first_event_divergence(
                            base_trace, changed_trace
                        ),
                        "mechanism_trace": deepcopy(
                            changed_trace.mechanism_trace
                        ),
                    }
                )
        else:
            raise ValueError(f"unsupported intuition axis={pair.axis!r}")
        pair_results.append(row)

    if violations:
        status = "blocked_simulator_or_policy_contract"
    elif counterexamples:
        status = "scoped_counterexample_recorded"
    else:
        status = "passed_intuition_contract"
    return {
        "schema_version": "v15-production-design-pathwise-audit-v1",
        "status": status,
        "pair_results": pair_results,
        "violations": violations,
        "counterexamples": counterexamples,
        "path_ids": sorted(
            {path_id for pair in pairs for path_id in pair.path_ids}
        ),
    }
