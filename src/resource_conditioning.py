"""Shared resource-conditioning feature contract for simulation and exact replay."""

from __future__ import annotations

from typing import Any, Mapping


RESOURCE_FEATURE_VARIANTS = (
    "normalized",
    "absolute",
    "static",
    "absolute_static",
    "full",
)
INFINITE_BUFFER_THRESHOLD = 100_000


def _stage_feature_names(stages: list[str], templates: tuple[str, ...]) -> list[str]:
    return [template.format(stage=stage) for stage in stages for template in templates]


def resource_feature_names(params: Any, variant: str) -> list[str]:
    """Return the ordered raw resource columns for one nested R4 variant."""
    variant = str(variant).strip().lower()
    if variant not in RESOURCE_FEATURE_VARIANTS:
        raise ValueError(f"unsupported resource feature variant={variant!r}")
    if variant == "normalized":
        return []
    stages = [str(stage) for stage in params.stages]
    absolute_templates = (
        "abs_qin_count@{stage}",
        "abs_qout_count@{stage}",
        "abs_busy_count@{stage}",
    )
    static_templates = (
        "resource_machine_count@{stage}",
        "resource_qin_capacity@{stage}",
        "resource_qout_capacity@{stage}",
        "resource_qout_infinite@{stage}",
    )
    free_templates = (
        "free_machine_count@{stage}",
        "free_qin_capacity@{stage}",
        "free_qout_capacity@{stage}",
    )
    names: list[str] = []
    if variant in {"absolute", "absolute_static", "full"}:
        names.extend(_stage_feature_names(stages, absolute_templates))
        names.append("abs_agv_busy_count")
    if variant in {"static", "absolute_static", "full"}:
        names.extend(_stage_feature_names(stages, static_templates))
        names.append("resource_agv_count")
    if variant == "full":
        names.extend(_stage_feature_names(stages, free_templates))
        names.append("free_agv_count")
    return names


def resource_snapshot_features(
    params: Any,
    *,
    qin_count: Mapping[str, int | float],
    qout_count: Mapping[str, int | float],
    busy_count: Mapping[str, int | float],
    agv_busy_count: int | float,
) -> dict[str, float]:
    """Build all resource columns with a finite, sentinel-free representation."""
    out: dict[str, float] = {}
    for stage_value in params.stages:
        stage = str(stage_value)
        qin = float(qin_count.get(stage, 0.0))
        qout = float(qout_count.get(stage, 0.0))
        busy = float(busy_count.get(stage, 0.0))
        machines = float(params.stage_cap[stage])
        qin_cap = float(params.buf_in_cap[stage])
        raw_qout_cap = float(params.buf_out_cap[stage])
        qout_infinite = bool(raw_qout_cap >= INFINITE_BUFFER_THRESHOLD)
        qout_cap = 0.0 if qout_infinite else raw_qout_cap
        out.update(
            {
                f"abs_qin_count@{stage}": qin,
                f"abs_qout_count@{stage}": qout,
                f"abs_busy_count@{stage}": busy,
                f"resource_machine_count@{stage}": machines,
                f"resource_qin_capacity@{stage}": qin_cap,
                f"resource_qout_capacity@{stage}": qout_cap,
                f"resource_qout_infinite@{stage}": 1.0 if qout_infinite else 0.0,
                f"free_machine_count@{stage}": max(0.0, machines - busy),
                f"free_qin_capacity@{stage}": max(0.0, qin_cap - qin),
                f"free_qout_capacity@{stage}": 0.0 if qout_infinite else max(0.0, qout_cap - qout),
            }
        )
    agv_capacity = float(params.agv_cap)
    agv_busy = float(agv_busy_count)
    out.update(
        {
            "abs_agv_busy_count": agv_busy,
            "resource_agv_count": agv_capacity,
            "free_agv_count": max(0.0, agv_capacity - agv_busy),
        }
    )
    return out
