"""Pure regime-feature schema construction without accelerator initialization.

CPU simulation workers import this module while constructing path-bank payloads.
Keeping the schema builder separate from :mod:`src.auto_regime` prevents those
workers from importing PyTorch and initializing a second OpenMP runtime.
"""

from __future__ import annotations

from typing import Any


def build_auto_regime_feature_order(
    params: Any,
    cfg_ps: dict[str, Any] | None = None,
) -> list[str]:
    cfg_ps = cfg_ps or {}
    features: list[str] = []
    for stage in params.stages:
        features.append(f"qin_frac@{stage}")
        features.append(f"qin_overflow@{stage}")
        features.append(f"qout_frac@{stage}")
        features.append(f"qout_overflow@{stage}")
        features.append(f"busy_frac@{stage}")
        features.append(f"block_flag@{stage}")
        features.append(f"starve_flag@{stage}")
        features.append(f"rem_proc_work_min@{stage}")
        features.append(f"dyn_stage_load@{stage}")
    for source, destination in params.transport_segments:
        features.append(f"segment_busy@{source}->{destination}")
        features.append(f"rem_transport_work_min@{source}->{destination}")
        features.append(f"dyn_transport_load@{source}->{destination}")
    features.extend(
        [
            "agv_busy_frac",
            "global_wip",
            "due_pressure",
            "due_remaining_demand_frac",
            "due_overdue_demand_frac",
            "due_critical_demand_frac",
            "due_upcoming_demand_frac",
            "due_slack_min_norm",
            "due_slack_mean_norm",
            "due_lateness_pressure",
            "due_remaining_work_pressure",
        ]
    )
    resource_cfg = dict(cfg_ps.get("resource_conditioning", {}) or {})
    if bool(resource_cfg.get("enabled", False)):
        from .resource_conditioning import resource_feature_names

        for feature_name in resource_feature_names(
            params,
            str(resource_cfg.get("variant", "full")),
        ):
            if feature_name not in features:
                features.append(feature_name)
    for feature_name in cfg_ps.get("feature_names_extra", []):
        normalized = str(feature_name)
        if normalized not in features:
            features.append(normalized)
    return features
