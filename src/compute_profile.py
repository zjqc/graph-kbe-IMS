"""Deterministic pre-freeze selection of CPU/GPU runtime profiles."""

from __future__ import annotations

from collections import defaultdict
import math
from statistics import median
from typing import Any, Iterable, Mapping


def _require_fraction(name: str, value: Any, *, include_one: bool) -> float:
    result = float(value)
    upper_ok = result <= 1.0 if include_one else result < 1.0
    if result <= 0.0 or not upper_ok:
        bound = "(0, 1]" if include_one else "(0, 1)"
        raise ValueError(f"{name} must lie in {bound}")
    return result


def validate_performance_policy(
    policy: Mapping[str, Any],
    *,
    logical_cpu_count: int,
    ram_total_gib: float,
) -> dict[str, Any]:
    """Validate the machine-specific policy before any throughput pilot."""

    cpu = dict(policy.get("cpu", {}))
    gpu = dict(policy.get("gpu", {}))
    pilot = dict(policy.get("pilot", {}))
    status = str(policy.get("status", ""))
    allowed_statuses = {
        "pilot_pending",
        "cpu_selected_gpu_pilot_pending",
        "profile_selected_prefreeze",
    }
    if status not in allowed_statuses:
        raise ValueError(f"unsupported performance policy status: {status!r}")
    candidates = [
        int(value) for value in cpu.get("pilot_worker_slot_candidates", [])
    ]
    if not candidates or candidates != sorted(set(candidates)):
        raise ValueError(
            "pilot_worker_slot_candidates must be non-empty, unique, and ascending"
        )
    if any(value <= 0 for value in candidates):
        raise ValueError("worker-slot candidates must be positive")
    logical = int(logical_cpu_count)
    reserve = int(cpu.get("logical_cpu_reserve", 0))
    available = logical - reserve
    if logical <= 0 or reserve < 1 or available < 1:
        raise ValueError("logical CPU count and reserve leave no usable worker capacity")
    if max(candidates) > available:
        raise ValueError(
            "worker-slot candidate exceeds reserved logical CPU capacity"
        )
    if int(cpu.get("native_threads_per_worker", 0)) != 1:
        raise ValueError(
            "multi-process simulation requires one native numerical thread per worker"
        )
    repeats = int(cpu.get("pilot_repeats_per_candidate", 0))
    if repeats < 3:
        raise ValueError("pilot requires at least three measured repeats per candidate")
    near_optimal = _require_fraction(
        "near_optimal_fraction",
        cpu.get("near_optimal_fraction", 0.0),
        include_one=True,
    )
    maximum_ram_fraction = _require_fraction(
        "maximum_ram_fraction",
        cpu.get("maximum_ram_fraction", 0.0),
        include_one=False,
    )
    if not math.isfinite(float(ram_total_gib)) or float(ram_total_gib) <= 0.0:
        raise ValueError("ram_total_gib must be positive")
    if str(cpu.get("selection_metric", "")) != (
        "median_completed_replications_per_second"
    ):
        raise ValueError("unsupported CPU profile selection metric")
    if str(gpu.get("device", "")) != "cuda:0":
        raise ValueError("the audited OA10 GPU device must be cuda:0")
    if not bool(gpu.get("single_training_process", False)):
        raise ValueError("GPU training must use one owning process")
    if not bool(
        gpu.get("phase_separated_from_saturated_cpu_simulation", False)
    ):
        raise ValueError("GPU training must be separated from saturated CPU simulation")
    if str(pilot.get("evidence_partition", "")) != "calibration_only":
        raise ValueError("runtime profile pilots must use calibration-only evidence")
    if not bool(pilot.get("confirmation_outcomes_forbidden", False)):
        raise ValueError("confirmation outcomes must be forbidden for runtime tuning")
    if not bool(pilot.get("fixed_seed_manifest_required", False)):
        raise ValueError("runtime profile pilots require a fixed seed manifest")
    selected_worker_slots: int | None = None
    if status != "pilot_pending":
        selected_worker_slots = int(cpu.get("selected_worker_slots", 0))
        if selected_worker_slots not in candidates:
            raise ValueError("selected_worker_slots must be a declared CPU candidate")
        evidence = dict(cpu.get("selection_evidence", {}))
        if not bool(evidence.get("result_identity_verified", False)):
            raise ValueError("frozen CPU selection requires verified result identity")
        if int(evidence.get("measured_repeats_per_candidate", 0)) != repeats:
            raise ValueError("frozen CPU selection repeat count differs from policy")
        _require_sha256(evidence, "selected_profile_sha256")
    return {
        "status": status,
        "candidate_worker_slots": candidates,
        "maximum_worker_slots": max(candidates),
        "available_worker_slots": available,
        "pilot_repeats_per_candidate": repeats,
        "near_optimal_fraction": near_optimal,
        "maximum_ram_gib": float(ram_total_gib) * maximum_ram_fraction,
        "selected_worker_slots": selected_worker_slots,
    }


def resolve_nested_worker_plan(
    selected_worker_slot_budget: int,
    *,
    outer_units: int,
) -> dict[str, int]:
    """Factor a selected total budget without outer-by-inner oversubscription."""

    budget = int(selected_worker_slot_budget)
    outer = int(outer_units)
    if budget <= 0 or outer <= 0:
        raise ValueError("worker-slot budget and outer_units must be positive")
    if outer > budget:
        raise ValueError("outer_units cannot exceed selected worker-slot budget")
    inner = budget // outer
    slots = outer * inner
    return {
        "selected_worker_slot_budget": budget,
        "outer_units": outer,
        "inner_workers_per_unit": inner,
        "worker_slots": slots,
        "unused_worker_slots": budget - slots,
    }


def _require_sha256(row: Mapping[str, Any], field: str) -> str:
    value = str(row.get(field, "")).lower()
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{field} must be a lowercase-compatible SHA-256 digest")
    return value


def select_cpu_worker_budget(
    measurements: Iterable[Mapping[str, Any]],
    policy: Mapping[str, Any],
    *,
    logical_cpu_count: int,
    ram_total_gib: float,
) -> dict[str, Any]:
    """Choose the smallest reproducible budget within the near-optimal band."""

    validated = validate_performance_policy(
        policy,
        logical_cpu_count=logical_cpu_count,
        ram_total_gib=ram_total_gib,
    )
    candidates = validated["candidate_worker_slots"]
    repeats = int(validated["pilot_repeats_per_candidate"])
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for measurement in measurements:
        worker_slots = int(measurement.get("worker_slots", 0))
        if worker_slots not in candidates:
            raise ValueError(
                f"measurement uses undeclared worker-slot candidate {worker_slots}"
            )
        grouped[worker_slots].append(measurement)

    summaries: dict[str, dict[str, Any]] = {}
    result_hashes: set[str] = set()
    workload_hashes: set[str] = set()
    seed_hashes: set[str] = set()
    completed_counts: set[int] = set()
    for worker_slots in candidates:
        rows = grouped.get(worker_slots, [])
        if len(rows) != repeats:
            raise ValueError(
                f"candidate {worker_slots} requires exactly {repeats} measured repeats"
            )
        repeat_indices = sorted(int(row.get("repeat_index", -1)) for row in rows)
        if repeat_indices != list(range(repeats)):
            raise ValueError(
                f"candidate {worker_slots} repeat_index values must be 0..{repeats - 1}"
            )
        throughputs = []
        peak_ram = 0.0
        eligible = True
        for row in rows:
            completed = int(row.get("completed_replications", 0))
            elapsed = float(row.get("elapsed_seconds", 0.0))
            if completed <= 0 or not math.isfinite(elapsed) or elapsed <= 0.0:
                raise ValueError(
                    "completed_replications must be positive and elapsed_seconds finite positive"
                )
            completed_counts.add(completed)
            throughputs.append(completed / elapsed)
            measured_peak_ram = float(row.get("peak_ram_gib", 0.0))
            if not math.isfinite(measured_peak_ram) or measured_peak_ram < 0.0:
                raise ValueError("peak_ram_gib must be finite and nonnegative")
            peak_ram = max(peak_ram, measured_peak_ram)
            eligible = eligible and int(row.get("worker_failures", 0)) == 0
            eligible = eligible and not bool(row.get("fallback_to_serial", False))
            workload_hashes.add(_require_sha256(row, "workload_sha256"))
            seed_hashes.add(_require_sha256(row, "seed_manifest_sha256"))
            result_hashes.add(_require_sha256(row, "result_sha256"))
        eligible = eligible and peak_ram <= float(validated["maximum_ram_gib"])
        summaries[str(worker_slots)] = {
            "worker_slots": worker_slots,
            "median_throughput": float(median(throughputs)),
            "minimum_throughput": float(min(throughputs)),
            "maximum_throughput": float(max(throughputs)),
            "peak_ram_gib": peak_ram,
            "eligible": bool(eligible),
        }

    if len(completed_counts) != 1:
        raise ValueError("all CPU pilot rows must use the same completed replication count")
    if len(workload_hashes) != 1 or len(seed_hashes) != 1:
        raise ValueError("all CPU pilot rows must share workload and seed manifests")
    result_identity_required = bool(
        dict(policy.get("cpu", {})).get("result_identity_required", False)
    )
    if result_identity_required and len(result_hashes) != 1:
        raise ValueError("CPU pilot result identity differs across worker profiles")
    eligible_summaries = [
        summary for summary in summaries.values() if bool(summary["eligible"])
    ]
    if not eligible_summaries:
        raise ValueError("no CPU worker-slot candidate passed the resource/error guards")
    best = max(
        eligible_summaries,
        key=lambda summary: (
            float(summary["median_throughput"]),
            -int(summary["worker_slots"]),
        ),
    )
    threshold = (
        float(best["median_throughput"])
        * float(validated["near_optimal_fraction"])
    )
    selected = min(
        (
            summary
            for summary in eligible_summaries
            if float(summary["median_throughput"]) >= threshold
        ),
        key=lambda summary: int(summary["worker_slots"]),
    )
    return {
        "selected_worker_slots": int(selected["worker_slots"]),
        "best_median_throughput_worker_slots": int(best["worker_slots"]),
        "best_median_throughput_replications_per_second": float(
            best["median_throughput"]
        ),
        "selection_threshold_replications_per_second": float(threshold),
        "near_optimal_fraction": float(validated["near_optimal_fraction"]),
        "result_identity_verified": bool(
            result_identity_required and len(result_hashes) == 1
        ),
        "workload_sha256": next(iter(workload_hashes)),
        "seed_manifest_sha256": next(iter(seed_hashes)),
        "result_sha256": next(iter(result_hashes)) if len(result_hashes) == 1 else None,
        "candidate_summaries": summaries,
    }
