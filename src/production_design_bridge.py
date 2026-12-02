"""Frozen-risk proposal bridge for V15 production-design actions.

The bridge evaluates a finite resource action on an aligned bank of exact
action-state closures.  Frozen model responses are proposal scores only.
Observed action uplift, utility, and regret are joined later from paired
common-random-number (CRN) evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
from scipy.stats import kendalltau


BRIDGE_SCHEMA_VERSION = "v15-production-design-risk-action-bridge-v1"
STATE_BANK_SCHEMA_VERSION = "v15-production-design-action-state-bank-v1"
PREDICTOR_IDS = ("projected_ridge", "G2_KBE_1", "RA_G2_025")
DEFAULT_BENEFIT_GRID = (0.5, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0, 30.0, 80.0)
_TOLERANCE = 1e-12


@dataclass(frozen=True)
class ActionResponse:
    """Aligned component responses and their ridge-anchored convex response."""

    ridge: np.ndarray
    graph: np.ndarray
    candidate: np.ndarray
    graph_weight: float


@dataclass(frozen=True)
class FrozenPredictorBundle:
    """Authenticated no-fit predictor surfaces used by the proposal bridge."""

    ridge_predictor: Callable[[Sequence[Any]], Any]
    graph_predictor: Callable[[Sequence[Any]], Any]
    feature_projector: Callable[[Sequence[Any]], Any]
    ridge_feature_mean: np.ndarray
    ridge_feature_scale: np.ndarray
    identities: Mapping[str, str]
    graph_weight: float = 0.25
    ood_max_abs_z_threshold: float = 6.0

    def __post_init__(self) -> None:
        for name in (
            "ridge_predictor",
            "graph_predictor",
            "feature_projector",
        ):
            if not callable(getattr(self, name)):
                raise ValueError(f"{name} must be callable")
        mean = np.asarray(self.ridge_feature_mean, dtype=np.float64).reshape(-1)
        scale = np.asarray(
            self.ridge_feature_scale, dtype=np.float64
        ).reshape(-1)
        if (
            mean.size == 0
            or scale.shape != mean.shape
            or not np.all(np.isfinite(mean))
            or not np.all(np.isfinite(scale))
            or np.any(scale <= 0.0)
        ):
            raise ValueError("ridge feature mean/scale are invalid")
        weight = float(self.graph_weight)
        threshold = float(self.ood_max_abs_z_threshold)
        if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
            raise ValueError("graph_weight must lie in [0, 1]")
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("OOD threshold must be finite and positive")
        identities = {str(key): str(value) for key, value in self.identities.items()}
        if set(identities) != {"projected_ridge", "G2_KBE_1"} or any(
            not value for value in identities.values()
        ):
            raise ValueError(
                "predictor identities must authenticate ridge and G2"
            )
        object.__setattr__(self, "ridge_feature_mean", mean.copy())
        object.__setattr__(self, "ridge_feature_scale", scale.copy())
        object.__setattr__(self, "identities", identities)
        object.__setattr__(self, "graph_weight", weight)
        object.__setattr__(self, "ood_max_abs_z_threshold", threshold)


def build_frozen_predictor_bundle(
    *,
    projected_ridge: Mapping[str, Any],
    graph_models: Sequence[Any],
    identities: Mapping[str, str],
    device: str,
    graph_batch_size: int = 128,
    graph_weight: float = 0.25,
    ood_max_abs_z_threshold: float = 6.0,
) -> FrozenPredictorBundle:
    """Bind authenticated frozen ridge/G2 objects to proposal-only inference."""

    from .full_state_graph_kbe import (
        _projected_graph_feature_names,
        project_full_state_graphs,
    )
    from .full_state_graph_model import batch_full_state_graphs

    if str(projected_ridge.get("schema", "")) != (
        "v15_projected_graph_ridge_v1"
    ):
        raise ValueError("unsupported projected ridge schema")
    expected_feature_names = tuple(_projected_graph_feature_names())
    if tuple(projected_ridge.get("feature_names", ())) != expected_feature_names:
        raise ValueError("projected ridge feature schema changed")
    ridge_model = projected_ridge.get("model")
    if not callable(getattr(ridge_model, "predict", None)):
        raise ValueError("frozen projected ridge model is absent")
    mean = np.asarray(
        getattr(ridge_model, "feature_mean", ()), dtype=np.float64
    ).reshape(-1)
    scale = np.asarray(
        getattr(ridge_model, "feature_scale", ()), dtype=np.float64
    ).reshape(-1)
    if mean.size != len(expected_feature_names) or scale.shape != mean.shape:
        raise ValueError("projected ridge feature normalization changed")

    models = list(graph_models)
    if len(models) != 3 or any(not callable(model) for model in models):
        raise ValueError(
            "G2 proposal predictor requires a frozen three-model ensemble"
        )
    for model in models:
        eval_method = getattr(model, "eval", None)
        if not callable(eval_method):
            raise ValueError("frozen G2 ensemble member has no eval mode")
        eval_method()
    batch_size = int(graph_batch_size)
    if batch_size <= 0:
        raise ValueError("graph_batch_size must be positive")
    device_name = str(device).strip()
    if not device_name:
        raise ValueError("device must be nonempty")

    feature_cache: list[tuple[tuple[Any, ...], np.ndarray]] = []

    def feature_projector(states: Sequence[Any]) -> np.ndarray:
        graphs = tuple(states)
        for index, (cached_graphs, cached_features) in enumerate(feature_cache):
            if len(cached_graphs) == len(graphs) and all(
                cached is observed
                for cached, observed in zip(cached_graphs, graphs, strict=True)
            ):
                feature_cache.append(feature_cache.pop(index))
                return cached_features.copy()
        features, feature_names = project_full_state_graphs(list(graphs))
        if tuple(feature_names) != expected_feature_names:
            raise ValueError("projected ridge feature schema changed")
        projected = np.asarray(features, dtype=np.float64)
        feature_cache.append((graphs, projected.copy()))
        if len(feature_cache) > 3:
            feature_cache.pop(0)
        return projected

    def ridge_predictor(states: Sequence[Any]) -> np.ndarray:
        features = feature_projector(states)
        predictions = np.asarray(
            ridge_model.predict(features), dtype=np.float64
        ).reshape(-1)
        if (
            predictions.size != features.shape[0]
            or not np.all(np.isfinite(predictions))
            or np.any((predictions < 0.0) | (predictions > 1.0))
        ):
            raise ValueError("frozen projected ridge prediction is invalid")
        return predictions

    def graph_predictor(states: Sequence[Any]) -> np.ndarray:
        import torch

        graphs = list(states)
        if not graphs:
            raise ValueError("frozen G2 prediction requires at least one graph")
        grouped_indices: dict[str, list[int]] = {}
        for index, graph in enumerate(graphs):
            context_sha = str(getattr(graph, "context_sha256", ""))
            if not context_sha:
                raise ValueError("action graph has no authenticated context")
            grouped_indices.setdefault(context_sha, []).append(index)
        member_predictions = np.empty(
            (len(models), len(graphs)), dtype=np.float64
        )
        with torch.no_grad():
            for indices in grouped_indices.values():
                for low in range(0, len(indices), batch_size):
                    selected = indices[low : low + batch_size]
                    graph_batch = [graphs[index] for index in selected]
                    batch = batch_full_state_graphs(
                        graph_batch,
                        device=device_name,
                    )
                    time = torch.as_tensor(
                        [
                            float(graph.state_t)
                            for graph in graph_batch
                        ],
                        dtype=torch.float64,
                        device=device_name,
                    )
                    for member_index, model in enumerate(models):
                        values = np.asarray(
                            model(batch, time).detach().cpu().numpy(),
                            dtype=np.float64,
                        ).reshape(-1)
                        if (
                            values.size != len(selected)
                            or not np.all(np.isfinite(values))
                            or np.any((values < 0.0) | (values > 1.0))
                        ):
                            raise ValueError(
                                "frozen G2 ensemble prediction is invalid"
                            )
                        member_predictions[member_index, selected] = values
        predictions = np.mean(
            member_predictions, axis=0, dtype=np.float64
        )
        if not np.all(np.isfinite(predictions)):
            raise FloatingPointError(
                "frozen G2 ensemble mean is nonfinite"
            )
        return predictions

    return FrozenPredictorBundle(
        ridge_predictor=ridge_predictor,
        graph_predictor=graph_predictor,
        feature_projector=feature_projector,
        ridge_feature_mean=mean,
        ridge_feature_scale=scale,
        identities=identities,
        graph_weight=float(graph_weight),
        ood_max_abs_z_threshold=float(ood_max_abs_z_threshold),
    )


def _finite_vector(value: Any, *, name: str, size: int | None = None) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if size is not None and vector.size != int(size):
        raise ValueError(f"{name} size differs from aligned state count")
    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be nonempty and finite")
    return vector


def _finite_matrix(
    value: Any,
    *,
    name: str,
    rows: int,
    columns: int,
) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (int(rows), int(columns)):
        raise ValueError(
            f"{name} must have shape {(int(rows), int(columns))}, "
            f"got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite")
    return matrix


def build_action_response(
    ridge_response: Any,
    graph_response: Any,
    *,
    weight: float = 0.25,
) -> ActionResponse:
    """Return the exact convex component response for one aligned action."""

    ridge = _finite_vector(ridge_response, name="ridge response")
    graph = _finite_vector(
        graph_response,
        name="graph response",
        size=int(ridge.size),
    )
    graph_weight = float(weight)
    if (
        not math.isfinite(graph_weight)
        or graph_weight < 0.0
        or graph_weight > 1.0
    ):
        raise ValueError("convex graph weight must lie in [0, 1]")
    candidate = (
        (1.0 - graph_weight) * ridge + graph_weight * graph
    ).astype(np.float64, copy=False)
    if not np.all(np.isfinite(candidate)):
        raise FloatingPointError("convex action response is nonfinite")
    return ActionResponse(
        ridge=ridge.copy(),
        graph=graph.copy(),
        candidate=candidate.copy(),
        graph_weight=graph_weight,
    )


def _path_balanced_mean(values: np.ndarray, path_ids: Sequence[str]) -> float:
    identifiers = np.asarray([str(value) for value in path_ids], dtype=np.str_)
    vector = _finite_vector(
        values,
        name="path-balanced response",
        size=int(identifiers.size),
    )
    unique = np.unique(identifiers)
    if unique.size == 0:
        raise ValueError("path-balanced response requires at least one path")
    return float(
        np.mean(
            [
                float(np.mean(vector[identifiers == path_id]))
                for path_id in unique
            ],
            dtype=np.float64,
        )
    )


def _path_balanced_values(
    values: np.ndarray,
    path_ids: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    identifiers = np.asarray([str(value) for value in path_ids], dtype=np.str_)
    vector = _finite_vector(
        values,
        name="path-balanced values",
        size=int(identifiers.size),
    )
    unique = sorted(set(identifiers.tolist()))
    return (
        unique,
        np.asarray(
            [
                float(np.mean(vector[identifiers == path_id]))
                for path_id in unique
            ],
            dtype=np.float64,
        ),
    )


def _calibration_coefficients(
    predictions: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[float | None, float | None]:
    if np.unique(outcomes).size < 2:
        return None, None
    clipped = np.clip(predictions, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    beta = np.asarray([0.0, 1.0], dtype=np.float64)
    ridge = 1e-8
    for _ in range(80):
        eta = np.clip(beta[0] + beta[1] * logits, -30.0, 30.0)
        fitted = 1.0 / (1.0 + np.exp(-eta))
        weight = np.clip(fitted * (1.0 - fitted), 1e-8, None)
        residual = outcomes - fitted
        hessian_00 = float(np.sum(weight) + ridge)
        hessian_01 = float(np.sum(weight * logits))
        hessian_11 = float(np.sum(weight * logits * logits) + ridge)
        score_0 = float(np.sum(residual) - ridge * beta[0])
        score_1 = float(
            np.sum(logits * residual) - ridge * beta[1]
        )
        determinant = float(
            hessian_00 * hessian_11 - hessian_01 * hessian_01
        )
        if not math.isfinite(determinant) or abs(determinant) <= 1e-18:
            return None, None
        step = np.asarray(
            [
                (hessian_11 * score_0 - hessian_01 * score_1)
                / determinant,
                (-hessian_01 * score_0 + hessian_00 * score_1)
                / determinant,
            ],
            dtype=np.float64,
        )
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    if not np.all(np.isfinite(beta)):
        return None, None
    return float(beta[0]), float(beta[1])


def _reliability_bins(
    predictions: np.ndarray,
    outcomes: np.ndarray,
) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for index in range(edges.size - 1):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == edges.size - 2:
            mask = (predictions >= low) & (predictions <= high)
        else:
            mask = (predictions >= low) & (predictions < high)
        if not np.any(mask):
            continue
        rows.append(
            {
                "lower": low,
                "upper": high,
                "path_count": int(np.sum(mask)),
                "mean_prediction": float(np.mean(predictions[mask])),
                "observed_success_rate": float(np.mean(outcomes[mask])),
            }
        )
    return rows


def score_baseline_risk_quality(
    state_bank: Mapping[str, Any],
    predictors: FrozenPredictorBundle,
) -> dict[str, Any]:
    """Audit absolute frozen risk predictions on whole-path outcomes."""

    if (
        str(state_bank.get("schema_version", ""))
        != "v15-production-design-baseline-state-bank-v1"
    ):
        raise ValueError("unsupported baseline state-bank schema")
    rows = [dict(row) for row in state_bank.get("rows", ())]
    outcomes_by_path = {
        str(key): int(value)
        for key, value in dict(
            state_bank.get("outcomes_by_path", {})
        ).items()
    }
    if not rows or not outcomes_by_path:
        return {
            "schema_version": "v15-production-design-baseline-risk-audit-v1",
            "status": (
                "baseline_risk_quality_not_identified_from_current_artifact"
            ),
            "reason": "absolute outcomes or baseline states are absent",
            "statistical_unit": "whole_path",
        }
    path_ids = [str(row.get("path_id", "")).strip() for row in rows]
    states = [row.get("baseline_state") for row in rows]
    if (
        any(not path_id for path_id in path_ids)
        or set(path_ids) != set(outcomes_by_path)
        or any(value not in (0, 1) for value in outcomes_by_path.values())
    ):
        raise ValueError("baseline path identities/outcomes are not aligned")
    predictions = {
        "projected_ridge": _finite_vector(
            predictors.ridge_predictor(states),
            name="baseline ridge predictions",
            size=len(states),
        ),
        "G2_KBE_1": _finite_vector(
            predictors.graph_predictor(states),
            name="baseline graph predictions",
            size=len(states),
        ),
    }
    unique_paths = sorted(outcomes_by_path)
    outcomes = np.asarray(
        [outcomes_by_path[path_id] for path_id in unique_paths],
        dtype=np.float64,
    )
    model_rows: dict[str, dict[str, Any]] = {}
    for model_id, state_predictions in predictions.items():
        observed_paths, path_predictions = _path_balanced_values(
            state_predictions,
            path_ids,
        )
        if observed_paths != unique_paths:
            raise ValueError("path-balanced prediction identities changed")
        if np.any((path_predictions < 0.0) | (path_predictions > 1.0)):
            raise ValueError("absolute risk prediction lies outside [0, 1]")
        intercept, slope = _calibration_coefficients(
            path_predictions,
            outcomes,
        )
        model_rows[model_id] = {
            "path_count": len(unique_paths),
            "prediction_range": [
                float(np.min(path_predictions)),
                float(np.max(path_predictions)),
            ],
            "brier_score": float(
                np.mean((path_predictions - outcomes) ** 2)
            ),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
            "calibration_identified": bool(
                intercept is not None and slope is not None
            ),
            "reliability_bins": _reliability_bins(
                path_predictions,
                outcomes,
            ),
            "path_predictions": [
                {
                    "path_id": path_id,
                    "prediction": float(prediction),
                    "success": int(outcome),
                }
                for path_id, prediction, outcome in zip(
                    unique_paths,
                    path_predictions,
                    outcomes,
                    strict=True,
                )
            ],
        }

    features = _finite_matrix(
        predictors.feature_projector(states),
        name="baseline projected features",
        rows=len(states),
        columns=int(predictors.ridge_feature_mean.size),
    )
    observed_scale = np.std(features, axis=0, ddof=0)
    active = observed_scale > 1e-12
    z = (
        (
            features[:, active]
            - predictors.ridge_feature_mean[None, active]
        )
        / predictors.ridge_feature_scale[None, active]
        if np.any(active)
        else np.zeros((len(states), 0), dtype=np.float64)
    )
    return {
        "schema_version": "v15-production-design-baseline-risk-audit-v1",
        "status": "baseline_risk_quality_identified",
        "statistical_unit": "whole_path",
        "path_count": len(unique_paths),
        "state_count": len(states),
        "outcome_prevalence": float(np.mean(outcomes)),
        "models": model_rows,
        "support_distance": {
            "metric": (
                "ridge_training_standardized_feature_distance_"
                "after_current_bank_zero_variance_exclusion"
            ),
            "feature_count": int(features.shape[1]),
            "active_feature_count": int(np.sum(active)),
            "zero_variance_feature_count": int(np.sum(~active)),
            "maximum_absolute_z": (
                float(np.max(np.abs(z))) if z.size else 0.0
            ),
            "rms_z": float(np.sqrt(np.mean(z**2))) if z.size else 0.0,
        },
        "fit_reexecution_count": 0,
        "risk_model_role": "proposal_only",
    }


def _support_diagnostic(
    baseline_states: Sequence[Any],
    action_states: Sequence[Any],
    predictors: FrozenPredictorBundle,
) -> dict[str, Any]:
    row_count = len(baseline_states)
    dimension = int(predictors.ridge_feature_mean.size)
    baseline_features = _finite_matrix(
        predictors.feature_projector(baseline_states),
        name="baseline projected features",
        rows=row_count,
        columns=dimension,
    )
    action_features = _finite_matrix(
        predictors.feature_projector(action_states),
        name="action projected features",
        rows=row_count,
        columns=dimension,
    )
    mean = predictors.ridge_feature_mean[None, :]
    scale = predictors.ridge_feature_scale[None, :]
    baseline_z = (baseline_features - mean) / scale
    action_z = (action_features - mean) / scale
    displacement = (action_features - baseline_features) / scale
    threshold = float(predictors.ood_max_abs_z_threshold)
    baseline_max = float(np.max(np.abs(baseline_z)))
    action_max = float(np.max(np.abs(action_z)))
    return {
        "metric": "ridge_training_standardized_feature_distance",
        "feature_count": dimension,
        "baseline_max_abs_z": baseline_max,
        "action_max_abs_z": action_max,
        "action_rms_z": float(np.sqrt(np.mean(action_z**2))),
        "action_displacement_rms_z": float(
            np.sqrt(np.mean(displacement**2))
        ),
        "threshold": threshold,
        "out_of_distribution": bool(action_max > threshold),
        "interpretation": (
            "support diagnostic only; it is not an uplift estimate or a "
            "causal overlap certificate"
        ),
    }


def _validated_actions(
    actions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    observed: set[str] = set()
    for index, action in enumerate(actions):
        if not isinstance(action, Mapping):
            raise ValueError(f"action {index} must be a mapping")
        action_id = str(action.get("action_id", "")).strip()
        if not action_id or action_id in observed:
            raise ValueError("action IDs must be nonempty and unique")
        cost = float(action.get("cost", 0.0))
        if not math.isfinite(cost) or cost < 0.0:
            raise ValueError("action cost must be finite and nonnegative")
        observed.add(action_id)
        normalized.append({**dict(action), "action_id": action_id, "cost": cost})
    if "no_action" not in observed:
        raise ValueError("finite action support must include no_action")
    return normalized


def _scalar_text(value: Any) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("expected one scalar text value")
    return str(array.reshape(-1)[0])


def _compact_graph_state_from_tape(
    tape: Mapping[str, Any],
    row_index: int,
) -> dict[str, Any]:
    from .full_state_graph_contract import GRAPH_KBE_STATE_SCHEMA

    index = int(row_index)
    offsets = np.asarray(
        tape.get("doob_state_offsets", ()), dtype=np.int64
    ).reshape(-1)
    recorded = np.asarray(
        tape.get("doob_state_recorded_mask", ()), dtype=np.uint8
    ).reshape(-1)
    if (
        index < 0
        or offsets.size <= index + 1
        or recorded.size <= index
        or int(recorded[index]) != 1
    ):
        raise ValueError("compact Graph-KBE action state is unavailable")
    encoding = _scalar_text(tape.get("doob_state_encoding", ""))
    if encoding != GRAPH_KBE_STATE_SCHEMA:
        raise ValueError("action-state tape must use full Graph-KBE state")
    low, high = int(offsets[index]), int(offsets[index + 1])
    fields = []
    for name, dtype in (
        ("job_id", np.int32),
        ("class_idx", np.int16),
        ("stage_pos", np.int16),
        ("loc_kind", np.int8),
        ("stage_idx", np.int16),
        ("aux_idx", np.int16),
        ("slot_idx", np.int16),
        ("phase_left", np.int16),
        ("flag", np.int8),
        ("ready_time", np.float64),
    ):
        values = np.asarray(
            tape.get(f"doob_state_{name}", ()), dtype=dtype
        ).reshape(-1)
        if values.size < high:
            raise ValueError(f"compact Graph-KBE state field {name} is short")
        fields.append(values[low:high].astype(np.float64, copy=False))
    rows = (
        np.column_stack(fields).astype(np.float64, copy=False)
        if high > low
        else np.zeros((0, 10), dtype=np.float64)
    )
    times = np.asarray(
        tape.get("doob_slice_t", ()), dtype=np.float64
    ).reshape(-1)
    if times.size <= index or not math.isfinite(float(times[index])):
        raise ValueError("compact Graph-KBE state time is unavailable")

    def row_vector(name: str, dtype: Any) -> np.ndarray:
        values = np.asarray(tape.get(f"doob_state_{name}", ()), dtype=dtype)
        if values.ndim != 2 or values.shape[0] <= index:
            raise ValueError(f"compact Graph-KBE state {name} is unavailable")
        return values[index].copy()

    absorbing = np.asarray(
        tape.get("doob_state_absorbing_failure", ()), dtype=np.uint8
    ).reshape(-1)
    if absorbing.size <= index:
        raise ValueError(
            "compact Graph-KBE absorbing-failure state is unavailable"
        )
    return {
        "schema_version": GRAPH_KBE_STATE_SCHEMA,
        "t": float(times[index]),
        "rows": rows,
        "n_done": row_vector("n_done", np.uint16),
        "deadline_snapshot": row_vector("deadline_snapshot", np.int32),
        "deadline_processed": row_vector(
            "deadline_processed", np.uint8
        ),
        "absorbing_failure": bool(absorbing[index]),
    }


def _runtime_system_from_compact_state(
    state: Mapping[str, Any],
    params: Any,
) -> Any:
    from .ph_ctmc_sim import AGVState, JobToken, MachineState, PHSystemState

    values = np.asarray(state["rows"], dtype=np.float64).reshape(-1, 10)
    max_job_id = int(np.max(values[:, 0])) if values.size else -1
    jobs: list[Any] = [None] * (max_job_id + 1)
    for raw in values:
        (
            job_id_raw,
            class_index_raw,
            stage_position_raw,
            location_raw,
            _stage_index_raw,
            _aux_index_raw,
            _slot_raw,
            _phase_raw,
            flag_raw,
            ready_raw,
        ) = raw.tolist()
        job_id = int(job_id_raw)
        class_index = int(class_index_raw)
        if job_id < 0 or class_index < 0 or class_index >= int(params.C):
            continue
        subclass = params.subclasses[class_index]
        location = int(location_raw)
        jobs[job_id] = JobToken(
            job_id=job_id,
            class_idx=class_index,
            base_type=str(subclass.base_type),
            route=tuple(str(value) for value in params.routes[subclass.base_type]),
            release_time=float(ready_raw) if location == 0 else 0.0,
            due_min=float(subclass.due_min),
            stage_pos=int(stage_position_raw),
            completed=False,
            released=bool(int(flag_raw)) if location == 0 else True,
        )
    for job_id, job in enumerate(jobs):
        if job is not None:
            continue
        subclass = params.subclasses[0]
        jobs[job_id] = JobToken(
            job_id=job_id,
            class_idx=0,
            base_type=str(subclass.base_type),
            route=tuple(str(value) for value in params.routes[subclass.base_type]),
            release_time=0.0,
            due_min=float(subclass.due_min),
            stage_pos=0,
            completed=True,
            released=True,
        )

    stages = [str(value) for value in params.stages]
    stage_by_index = stages
    stage_queues = {stage: deque() for stage in stages}
    stage_outputs = {stage: deque() for stage in stages}
    machines_by_stage = {
        stage: [
            MachineState(
                stage=stage,
                machine_idx=sum(
                    int(params.stage_cap[earlier])
                    for earlier in stages[:stage_index]
                )
                + local_index,
            )
            for local_index in range(int(params.stage_cap[stage]))
        ]
        for stage_index, stage in enumerate(stages)
    }
    agvs = [AGVState(agv_idx=index) for index in range(int(params.agv_cap))]
    order = sorted(
        range(values.shape[0]),
        key=lambda index: (
            int(values[index, 3]),
            int(values[index, 4]),
            int(values[index, 6]),
            int(values[index, 0]),
        ),
    )
    for index in order:
        (
            job_id_raw,
            class_index_raw,
            _stage_position_raw,
            location_raw,
            stage_index_raw,
            aux_index_raw,
            slot_raw,
            phase_raw,
            flag_raw,
            ready_raw,
        ) = values[index].tolist()
        job_id = int(job_id_raw)
        class_index = int(class_index_raw)
        location = int(location_raw)
        stage_index = int(stage_index_raw)
        aux_index = int(aux_index_raw)
        slot = int(slot_raw)
        if job_id < 0 or job_id >= len(jobs):
            raise ValueError("compact action state has an invalid job ID")
        if location == 0:
            continue
        if stage_index < 0 or stage_index >= len(stage_by_index):
            raise ValueError("compact action state has an invalid stage")
        stage = stage_by_index[stage_index]
        if location == 1:
            stage_queues[stage].append(job_id)
        elif location == 2:
            stage_outputs[stage].append((job_id, float(ready_raw)))
        elif location == 3:
            if slot < 0 or slot >= len(machines_by_stage[stage]):
                raise ValueError(
                    "compact action state machine assignment is invalid"
                )
            machine = machines_by_stage[stage][slot]
            job = jobs[job_id]
            machine.job_id = job_id
            machine.class_idx = class_index
            machine.ph = params.ph_proc[(stage, job.base_type)]
            machine.phases_left = int(phase_raw)
            machine.blocked_complete = bool(int(flag_raw))
        elif location == 4:
            if slot < 0 or slot >= len(agvs):
                raise ValueError(
                    "compact action state AGV assignment is invalid"
                )
            if aux_index < 0 or aux_index >= len(stage_by_index):
                raise ValueError(
                    "compact action state AGV destination is invalid"
                )
            agv = agvs[slot]
            job = jobs[job_id]
            destination = stage_by_index[aux_index]
            agv.job_id = job_id
            agv.class_idx = class_index
            agv.src_stage = stage
            agv.dst_stage = destination
            agv.ph = params.ph_tr[(stage, destination)]
            agv.phases_left = int(phase_raw)
            agv.blocked_unload = bool(int(flag_raw))
        else:
            raise ValueError("compact action state location is unsupported")
    return PHSystemState(
        jobs=jobs,
        stage_queues=stage_queues,
        stage_outputs=stage_outputs,
        machines_by_stage=machines_by_stage,
        agvs=agvs,
        n_done=np.asarray(state["n_done"], dtype=int).copy(),
    )


def _validated_positive_resource_apply(
    action_id: str,
    apply: Mapping[str, Any],
) -> dict[str, Any]:
    value = deepcopy(dict(apply))
    allowed = {
        "machines_per_stage",
        "buffer_in_capacity",
        "buffer_out_capacity",
        "agv_count",
    }
    if set(value) - allowed:
        raise ValueError("action contains an unsupported resource field")
    if action_id == "no_action":
        if value:
            raise ValueError("no_action must have an empty apply payload")
        return value
    if not value:
        raise ValueError("non-no-action requires a positive expansion")
    increments: list[int] = []
    for key in (
        "machines_per_stage",
        "buffer_in_capacity",
        "buffer_out_capacity",
    ):
        mapping = value.get(key, {})
        if not isinstance(mapping, Mapping):
            raise ValueError(f"{key} action payload must be a mapping")
        normalized = {}
        for stage, increment in mapping.items():
            amount = int(increment)
            if isinstance(increment, bool) or float(increment) != float(amount):
                raise ValueError("resource increments must be integers")
            increments.append(amount)
            normalized[str(stage)] = amount
        if mapping:
            value[key] = normalized
    if "agv_count" in value:
        amount = int(value["agv_count"])
        if isinstance(value["agv_count"], bool) or float(
            value["agv_count"]
        ) != float(amount):
            raise ValueError("resource increments must be integers")
        increments.append(amount)
        value["agv_count"] = amount
    if not increments or any(amount <= 0 for amount in increments):
        raise ValueError(
            "PDS3 permits positive expansion only; decommission is excluded"
        )
    return value


def build_baseline_graph_state_bank(
    path_tapes: Any,
    *,
    max_paths: int | None = None,
    max_states_per_path: int | None = None,
) -> dict[str, Any]:
    """Recover authenticated baseline graphs and absolute path outcomes.

    Unlike the action-state builder, this audit path uses the context embedded
    in each historical tape.  It therefore remains valid when the current
    source config has evolved since the immutable PDS3 bank was generated.
    """

    from .path_tape import iter_path_tape_records
    from .full_state_graph_contract import (
        encode_full_state_graph,
        validate_full_state_graph,
    )

    path_limit = None if max_paths is None else int(max_paths)
    state_limit = (
        None if max_states_per_path is None else int(max_states_per_path)
    )
    if path_limit is not None and path_limit <= 0:
        raise ValueError("max_paths must be positive")
    if state_limit is not None and state_limit <= 0:
        raise ValueError("max_states_per_path must be positive")
    rows: list[dict[str, Any]] = []
    outcomes: dict[str, int] = {}
    observed_paths: list[str] = []
    for emitted_path_id, tape in iter_path_tape_records(path_tapes):
        if path_limit is not None and len(observed_paths) >= path_limit:
            break
        if not isinstance(tape, Mapping):
            raise ValueError("path tape must be a mapping")
        path_id = str(int(emitted_path_id))
        if path_id in outcomes:
            raise ValueError("baseline path identifier is duplicated")
        outcome = int(float(tape.get("success", math.nan)))
        if outcome not in (0, 1):
            raise ValueError("historical path tape lacks a binary outcome")
        outcomes[path_id] = outcome
        observed_paths.append(path_id)
        context = json.loads(_scalar_text(tape["doob_graph_context_json"]))
        calendar = json.loads(_scalar_text(tape["doob_path_calendar_json"]))
        recorded = np.flatnonzero(
            np.asarray(
                tape.get("doob_state_recorded_mask", ()),
                dtype=np.uint8,
            ).reshape(-1)
            == 1
        )
        if state_limit is not None:
            recorded = recorded[:state_limit]
        if recorded.size == 0:
            raise ValueError("historical path tape has no retained states")
        for row_index_raw in recorded.tolist():
            row_index = int(row_index_raw)
            compact = _compact_graph_state_from_tape(tape, row_index)
            graph = encode_full_state_graph(
                compact,
                context=context,
                calendar=calendar,
            )
            validate_full_state_graph(graph)
            rows.append(
                {
                    "state_id": f"path_{path_id}_row_{row_index:04d}",
                    "path_id": path_id,
                    "source_row_index": row_index,
                    "baseline_state": graph,
                }
            )
    if not rows:
        raise ValueError("no baseline graph states were recovered")
    identity = {
        "paths": observed_paths,
        "outcomes": outcomes,
        "states": [
            {
                "state_id": row["state_id"],
                "path_id": row["path_id"],
                "canonical_sha256": row[
                    "baseline_state"
                ].canonical_sha256,
            }
            for row in rows
        ],
    }
    return {
        "schema_version": "v15-production-design-baseline-state-bank-v1",
        "identity_sha256": hashlib.sha256(
            json.dumps(
                identity,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "path_count": len(observed_paths),
        "state_count": len(rows),
        "outcomes_by_path": outcomes,
        "rows": rows,
    }


def _finalize_exact_action_graph_state_bank(
    *,
    normalized_actions: Sequence[Mapping[str, Any]],
    action_apply: Mapping[str, Mapping[str, Any]],
    observed_paths: Sequence[str],
    bank_rows: Sequence[Mapping[str, Any]],
    context_hashes: Mapping[str, set[str]],
) -> dict[str, Any]:
    if not bank_rows:
        raise ValueError("no exact action-state rows were constructed")
    identity_payload = {
        "schema_version": STATE_BANK_SCHEMA_VERSION,
        "paths": list(observed_paths),
        "actions": [
            {
                "action_id": str(action["action_id"]),
                "cost": float(action["cost"]),
                "apply": action_apply[str(action["action_id"])],
            }
            for action in normalized_actions
        ],
        "rows": [
            {
                "state_id": row["state_id"],
                "path_id": row["path_id"],
                "source_row_index": row["source_row_index"],
                "baseline_graph_sha256": row[
                    "baseline_state"
                ].canonical_sha256,
                "action_graphs": {
                    action_id: {
                        "canonical_sha256": entry["state"].canonical_sha256,
                        "exact_successor_valid": bool(
                            entry["exact_successor_valid"]
                        ),
                    }
                    for action_id, entry in row["action_states"].items()
                },
            }
            for row in bank_rows
        ],
    }
    identity_sha256 = hashlib.sha256(
        json.dumps(
            identity_payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": STATE_BANK_SCHEMA_VERSION,
        "identity_sha256": identity_sha256,
        "path_count": len(observed_paths),
        "state_count": len(bank_rows),
        "action_ids": [str(action["action_id"]) for action in normalized_actions],
        "action_context_sha256": {
            action_id: sorted(values)
            for action_id, values in context_hashes.items()
        },
        "fit_reexecution_count": 0,
        "rows": list(bank_rows),
    }


def _build_exact_action_graph_path_worker(
    task: tuple[str, Mapping[str, Any], Any, Sequence[Mapping[str, Any]], int | None],
) -> dict[str, Any]:
    path_id, tape, params, actions, state_limit = task
    bank = build_exact_action_graph_state_bank(
        [tape],
        params=params,
        actions=actions,
        max_paths=1,
        max_states_per_path=state_limit,
        worker_slots=1,
    )
    rows = list(bank["rows"])
    for row in rows:
        row["path_id"] = path_id
        row["state_id"] = (
            f"path_{path_id}_row_{int(row['source_row_index']):04d}"
        )
    return {
        "path_id": path_id,
        "rows": rows,
        "action_context_sha256": dict(bank["action_context_sha256"]),
    }


def build_exact_action_graph_state_bank(
    path_tapes: Any,
    *,
    params: Any,
    actions: Sequence[Mapping[str, Any]],
    max_paths: int | None = None,
    max_states_per_path: int | None = None,
    worker_slots: int = 1,
) -> dict[str, Any]:
    """Build aligned exact action-closure graphs from authenticated v4 tapes."""

    from .doob_action_exact import (
        _embed_extra_resources,
        _try_unblock_or_start,
        apply_resource_action_to_params,
    )
    from .path_tape import iter_path_tape_records
    from .ph_ctmc_sim import build_graph_kbe_state
    from .full_state_graph_contract import (
        build_static_graph_context,
        encode_full_state_graph,
        normalize_graph_kbe_state,
        validate_full_state_graph,
    )

    normalized_actions = _validated_actions(actions)
    action_apply = {
        str(action["action_id"]): _validated_positive_resource_apply(
            str(action["action_id"]),
            dict(action.get("apply", {})),
        )
        for action in normalized_actions
    }
    path_limit = None if max_paths is None else int(max_paths)
    state_limit = (
        None if max_states_per_path is None else int(max_states_per_path)
    )
    if path_limit is not None and path_limit <= 0:
        raise ValueError("max_paths must be positive")
    if state_limit is not None and state_limit <= 0:
        raise ValueError("max_states_per_path must be positive")
    workers = int(worker_slots)
    if workers <= 0:
        raise ValueError("worker_slots must be positive")

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        path_records = []
        for emitted_path_id, tape in iter_path_tape_records(path_tapes):
            if path_limit is not None and len(path_records) >= path_limit:
                break
            if not isinstance(tape, Mapping):
                raise ValueError("path tape must be a mapping")
            path_records.append((str(int(emitted_path_id)), tape))
        if not path_records:
            raise ValueError("no exact action-state rows were constructed")
        tasks = [
            (
                path_id,
                tape,
                params,
                normalized_actions,
                state_limit,
            )
            for path_id, tape in path_records
        ]
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=get_context("spawn"),
        ) as executor:
            path_results = list(
                executor.map(
                    _build_exact_action_graph_path_worker,
                    tasks,
                    chunksize=1,
                )
            )
        observed_paths = [path_id for path_id, _ in path_records]
        bank_rows = []
        context_hashes: dict[str, set[str]] = {
            action_id: set() for action_id in action_apply
        }
        for expected_path_id, result in zip(
            observed_paths, path_results, strict=True
        ):
            if str(result["path_id"]) != expected_path_id:
                raise RuntimeError("parallel action-closure path order changed")
            bank_rows.extend(result["rows"])
            for action_id, values in result["action_context_sha256"].items():
                context_hashes[str(action_id)].update(str(value) for value in values)
        return _finalize_exact_action_graph_state_bank(
            normalized_actions=normalized_actions,
            action_apply=action_apply,
            observed_paths=observed_paths,
            bank_rows=bank_rows,
            context_hashes=context_hashes,
        )

    bank_rows: list[dict[str, Any]] = []
    observed_paths: list[str] = []
    context_hashes: dict[str, set[str]] = {
        action_id: set() for action_id in action_apply
    }
    for emitted_path_id, tape in iter_path_tape_records(path_tapes):
        if path_limit is not None and len(observed_paths) >= path_limit:
            break
        path_id = str(int(emitted_path_id))
        observed_paths.append(path_id)
        if not isinstance(tape, Mapping):
            raise ValueError("path tape must be a mapping")
        context = json.loads(_scalar_text(tape["doob_graph_context_json"]))
        calendar = json.loads(_scalar_text(tape["doob_path_calendar_json"]))
        expected_context = build_static_graph_context(
            params, tau_min=float(context["tau_min"])
        )
        if (
            str(context.get("sha256", ""))
            != str(expected_context.get("sha256", ""))
        ):
            raise ValueError(
                "path-tape context differs from supplied baseline params"
            )
        recorded = np.flatnonzero(
            np.asarray(
                tape.get("doob_state_recorded_mask", ()), dtype=np.uint8
            ).reshape(-1)
            == 1
        )
        if state_limit is not None:
            recorded = recorded[:state_limit]
        if recorded.size == 0:
            raise ValueError("path tape has no retained action states")
        action_params = {
            action_id: (
                params
                if not apply
                else apply_resource_action_to_params(params, apply)
            )
            for action_id, apply in action_apply.items()
        }
        action_contexts = {
            action_id: build_static_graph_context(
                candidate_params,
                tau_min=float(context["tau_min"]),
            )
            for action_id, candidate_params in action_params.items()
        }
        for action_id, candidate_context in action_contexts.items():
            context_hashes[action_id].add(str(candidate_context["sha256"]))

        for row_index_raw in recorded.tolist():
            row_index = int(row_index_raw)
            compact_raw = _compact_graph_state_from_tape(tape, row_index)
            compact = normalize_graph_kbe_state(
                compact_raw,
                context=context,
            )
            baseline_graph = encode_full_state_graph(
                compact_raw,
                context=context,
                calendar=calendar,
            )
            validate_full_state_graph(baseline_graph)
            state_id = f"path_{path_id}_row_{row_index:04d}"
            action_states: dict[str, dict[str, Any]] = {}
            for action_id, apply in action_apply.items():
                candidate_params = action_params[action_id]
                candidate_context = action_contexts[action_id]
                try:
                    system = _runtime_system_from_compact_state(
                        compact, params
                    )
                    _embed_extra_resources(
                        candidate_params,
                        system.machines_by_stage,
                        system.agvs,
                    )
                    _try_unblock_or_start(
                        float(compact["t"]),
                        candidate_params,
                        system.stage_queues,
                        system.stage_outputs,
                        system.machines_by_stage,
                        system.agvs,
                        system.jobs,
                    )
                    candidate_state = build_graph_kbe_state(
                        now=float(compact["t"]),
                        params=candidate_params,
                        system=system,
                        deadline_snapshot=np.asarray(
                            compact["deadline_snapshot"], dtype=np.int32
                        ),
                        deadline_processed=np.asarray(
                            compact["deadline_processed"], dtype=np.uint8
                        ),
                        absorbing_failure=bool(
                            compact["absorbing_failure"]
                        ),
                        context=candidate_context,
                    )
                    candidate_graph = encode_full_state_graph(
                        candidate_state,
                        context=candidate_context,
                        calendar=calendar,
                    )
                    validate_full_state_graph(candidate_graph)
                    no_action_identity = (
                        action_id != "no_action"
                        or candidate_graph.canonical_sha256
                        == baseline_graph.canonical_sha256
                    )
                    positive_expansion_only = bool(
                        not apply
                        or (
                            all(
                                amount > 0
                                for mapping in (
                                    apply.get("machines_per_stage", {}),
                                    apply.get("buffer_in_capacity", {}),
                                    apply.get("buffer_out_capacity", {}),
                                )
                                for amount in mapping.values()
                            )
                            and int(apply.get("agv_count", 1)) > 0
                        )
                    )
                    exact_valid = bool(
                        no_action_identity
                        and math.isclose(
                            float(candidate_graph.state_t),
                            float(baseline_graph.state_t),
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        and math.isclose(
                            float(candidate_graph.terminal_t),
                            float(baseline_graph.terminal_t),
                            rel_tol=0.0,
                            abs_tol=1e-12,
                        )
                        and str(candidate_graph.calendar_sha256)
                        == str(baseline_graph.calendar_sha256)
                    )
                    action_states[action_id] = {
                        "state": candidate_graph,
                        "exact_successor_valid": exact_valid,
                        "validation": {
                            "construction_error": None,
                            "no_action_identity_preserved": (
                                no_action_identity
                            ),
                            "state_time_preserved": True,
                            "terminal_time_preserved": True,
                            "original_calendar_preserved": True,
                            "positive_expansion_only": (
                                positive_expansion_only
                            ),
                        },
                    }
                except Exception as error:
                    action_states[action_id] = {
                        "state": baseline_graph,
                        "exact_successor_valid": False,
                        "validation": {
                            "construction_error": (
                                f"{type(error).__name__}: {error}"
                            ),
                            "no_action_identity_preserved": False,
                            "state_time_preserved": False,
                            "terminal_time_preserved": False,
                            "original_calendar_preserved": True,
                            "positive_expansion_only": True,
                        },
                    }
            bank_rows.append(
                {
                    "state_id": state_id,
                    "path_id": path_id,
                    "source_row_index": row_index,
                    "baseline_state": baseline_graph,
                    "action_states": action_states,
                }
            )
    return _finalize_exact_action_graph_state_bank(
        normalized_actions=normalized_actions,
        action_apply=action_apply,
        observed_paths=observed_paths,
        bank_rows=bank_rows,
        context_hashes=context_hashes,
    )


def score_actions_with_frozen_predictors(
    state_bank: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    predictors: FrozenPredictorBundle,
) -> dict[str, Any]:
    """Score exact finite-action state responses; never estimate uplift."""

    if not isinstance(state_bank, Mapping):
        raise ValueError("state_bank must be a mapping")
    if (
        str(state_bank.get("schema_version", ""))
        != STATE_BANK_SCHEMA_VERSION
    ):
        raise ValueError("unsupported action-state bank schema")
    rows = list(state_bank.get("rows", ()))
    if not rows or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("action-state bank rows must be nonempty mappings")
    normalized_actions = _validated_actions(actions)
    baseline_states = [row.get("baseline_state") for row in rows]
    path_ids = [str(row.get("path_id", "")).strip() for row in rows]
    state_ids = [str(row.get("state_id", "")).strip() for row in rows]
    if (
        any(not value for value in path_ids)
        or any(not value for value in state_ids)
        or len(set(state_ids)) != len(state_ids)
    ):
        raise ValueError("state and path identities must be nonempty and aligned")

    row_count = len(rows)
    baseline_ridge = _finite_vector(
        predictors.ridge_predictor(baseline_states),
        name="baseline ridge predictions",
        size=row_count,
    )
    baseline_graph = _finite_vector(
        predictors.graph_predictor(baseline_states),
        name="baseline graph predictions",
        size=row_count,
    )
    action_rows: list[dict[str, Any]] = []
    exact_gate = True
    for action in normalized_actions:
        action_id = str(action["action_id"])
        action_entries = []
        for row in rows:
            by_action = row.get("action_states")
            if not isinstance(by_action, Mapping) or action_id not in by_action:
                raise ValueError(
                    f"action-state support is missing action {action_id!r}"
                )
            entry = by_action[action_id]
            if not isinstance(entry, Mapping) or "state" not in entry:
                raise ValueError(
                    f"action-state entry is invalid for {action_id!r}"
                )
            action_entries.append(entry)
        action_states = [entry["state"] for entry in action_entries]
        exact_valid = all(
            entry.get("exact_successor_valid") is True
            for entry in action_entries
        )
        exact_gate = exact_gate and exact_valid
        action_ridge = _finite_vector(
            predictors.ridge_predictor(action_states),
            name=f"{action_id} ridge predictions",
            size=row_count,
        )
        action_graph = _finite_vector(
            predictors.graph_predictor(action_states),
            name=f"{action_id} graph predictions",
            size=row_count,
        )
        response = build_action_response(
            action_ridge - baseline_ridge,
            action_graph - baseline_graph,
            weight=predictors.graph_weight,
        )
        component_residual = response.candidate - (
            (1.0 - predictors.graph_weight) * response.ridge
            + predictors.graph_weight * response.graph
        )
        component_error = float(np.max(np.abs(component_residual)))
        if component_error > _TOLERANCE:
            raise RuntimeError("ridge-anchored convex response identity changed")
        action_rows.append(
            {
                "action_id": action_id,
                "cost": float(action["cost"]),
                "score_semantics": "proposal_only",
                "score_orientation": "higher_is_better",
                "proposal_scores": {
                    "projected_ridge": _path_balanced_mean(
                        response.ridge, path_ids
                    ),
                    "G2_KBE_1": _path_balanced_mean(
                        response.graph, path_ids
                    ),
                    "RA_G2_025": _path_balanced_mean(
                        response.candidate, path_ids
                    ),
                },
                "convex_graph_weight": float(predictors.graph_weight),
                "convex_component_max_abs_error": component_error,
                "exact_successor_valid": exact_valid,
                "invalid_successor_state_ids": [
                    state_id
                    for state_id, entry in zip(
                        state_ids, action_entries, strict=True
                    )
                    if entry.get("exact_successor_valid") is not True
                ],
                "action_state_support": _support_diagnostic(
                    baseline_states,
                    action_states,
                    predictors,
                ),
                "statistical_unit": "path",
                "path_count": len(set(path_ids)),
                "state_count": row_count,
            }
        )

    no_action = next(
        row for row in action_rows if row["action_id"] == "no_action"
    )
    no_action_identity_valid = all(
        abs(float(value)) <= _TOLERANCE
        for value in no_action["proposal_scores"].values()
    )
    exact_gate = exact_gate and no_action_identity_valid
    selected = {
        predictor_id: sorted(
            action_rows,
            key=lambda row: (
                -float(row["proposal_scores"][predictor_id]),
                0 if row["action_id"] == "no_action" else 1,
                str(row["action_id"]),
            ),
        )[0]["action_id"]
        for predictor_id in PREDICTOR_IDS
    }
    return {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "status": "action_proposals_scored",
        "score_semantics": "proposal_only",
        "decision_authorized": False,
        "decision_block_reason": (
            "final action requires paired CRN simultaneous bounds, cost, "
            "utility, Pareto, and regret certificates"
        ),
        "state_bank_identity_sha256": str(
            state_bank.get("identity_sha256", "")
        ),
        "predictor_identities": {
            **dict(predictors.identities),
            "RA_G2_025": (
                f"0.75*{predictors.identities['projected_ridge']}"
                f"+0.25*{predictors.identities['G2_KBE_1']}"
            ),
        },
        "fit_reexecution_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
        "statistical_unit": "path",
        "path_count": len(set(path_ids)),
        "state_count": row_count,
        "exact_successor_gate_passed": exact_gate,
        "no_action_identity_valid": no_action_identity_valid,
        "selected_proposals": selected,
        "actions": action_rows,
    }


def _validated_join_rows(
    proposal_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    proposals: dict[str, dict[str, Any]] = {}
    for row in proposal_rows:
        action_id = str(row.get("action_id", "")).strip()
        scores = row.get("proposal_scores")
        if (
            not action_id
            or action_id in proposals
            or not isinstance(scores, Mapping)
            or set(scores) != set(PREDICTOR_IDS)
        ):
            raise ValueError("proposal rows have invalid action support")
        normalized_scores = {
            key: float(scores[key]) for key in PREDICTOR_IDS
        }
        if not all(math.isfinite(value) for value in normalized_scores.values()):
            raise ValueError("proposal scores must be finite")
        proposals[action_id] = {
            **dict(row),
            "action_id": action_id,
            "proposal_scores": normalized_scores,
        }

    paired: dict[str, dict[str, Any]] = {}
    for row in paired_rows:
        action_id = str(row.get("action_id", "")).strip()
        source = str(row.get("uplift_source", "")).strip().lower()
        if source != "paired_crn":
            raise ValueError("realized uplift must come from paired CRN")
        delta = float(row.get("delta_p_hat", np.nan))
        cost = float(row.get("cost", np.nan))
        n_pairs = int(row.get("n_pairs", 0))
        if (
            not action_id
            or action_id in paired
            or not math.isfinite(delta)
            or not math.isfinite(cost)
            or cost < 0.0
            or n_pairs <= 0
        ):
            raise ValueError("paired CRN rows are invalid")
        paired[action_id] = {
            **dict(row),
            "action_id": action_id,
            "delta_p_hat": delta,
            "cost": cost,
            "n_pairs": n_pairs,
            "uplift_source": "paired_crn",
        }
    if set(proposals) != set(paired) or "no_action" not in proposals:
        raise ValueError("proposal and paired CRN action support differ")
    for action_id in proposals:
        proposal_cost = float(proposals[action_id].get("cost", np.nan))
        if (
            not math.isfinite(proposal_cost)
            or abs(proposal_cost - paired[action_id]["cost"]) > _TOLERANCE
        ):
            raise ValueError("proposal and paired CRN action costs differ")
    action_ids = sorted(
        proposals,
        key=lambda action_id: (
            0 if action_id == "no_action" else 1,
            action_id,
        ),
    )
    return action_ids, proposals, paired


def _kendall(values: Sequence[float], truth: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    statistic = float(kendalltau(values, truth).statistic)
    return statistic if math.isfinite(statistic) else None


def _predictor_alignment(
    predictor_id: str,
    *,
    action_ids: Sequence[str],
    proposals: Mapping[str, Mapping[str, Any]],
    paired: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    non_noop = [action_id for action_id in action_ids if action_id != "no_action"]
    scores = [
        float(proposals[action_id]["proposal_scores"][predictor_id])
        for action_id in non_noop
    ]
    deltas = [
        float(paired[action_id]["delta_p_hat"]) for action_id in non_noop
    ]
    decisive = [
        index
        for index, delta in enumerate(deltas)
        if abs(delta) > _TOLERANCE
    ]
    sign_accuracy = (
        float(
            np.mean(
                [
                    np.sign(scores[index]) == np.sign(deltas[index])
                    for index in decisive
                ]
            )
        )
        if decisive
        else None
    )
    top_count = min(3, len(non_noop))
    predicted_top = {
        non_noop[index]
        for index in np.argsort(-np.asarray(scores), kind="stable")[:top_count]
    }
    truth_top = {
        non_noop[index]
        for index in np.argsort(-np.asarray(deltas), kind="stable")[:top_count]
    }
    top_recall = (
        float(len(predicted_top & truth_top) / top_count)
        if top_count
        else None
    )
    selected_action = sorted(
        action_ids,
        key=lambda action_id: (
            -float(proposals[action_id]["proposal_scores"][predictor_id]),
            0 if action_id == "no_action" else 1,
            action_id,
        ),
    )[0]
    oracle_by_delta = sorted(
        action_ids,
        key=lambda action_id: (
            -float(paired[action_id]["delta_p_hat"]),
            0 if action_id == "no_action" else 1,
            action_id,
        ),
    )[0]
    selected_delta = float(paired[selected_action]["delta_p_hat"])
    oracle_delta = float(paired[oracle_by_delta]["delta_p_hat"])
    return {
        "predictor_id": predictor_id,
        "action_kendall": _kendall(scores, deltas),
        "decisive_action_sign_accuracy": sign_accuracy,
        "top3_recall": top_recall,
        "selected_action_id": selected_action,
        "selected_proposal_score": float(
            proposals[selected_action]["proposal_scores"][predictor_id]
        ),
        "selected_paired_delta_p": selected_delta,
        "oracle_action_id_by_delta_p": oracle_by_delta,
        "oracle_paired_delta_p": oracle_delta,
        "uplift_regret": max(0.0, oracle_delta - selected_delta),
        "selected_matches_delta_p_oracle": selected_action == oracle_by_delta,
    }


def _utility_grid(
    *,
    selected_action_id: str,
    action_ids: Sequence[str],
    paired: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for benefit in DEFAULT_BENEFIT_GRID:
        utility = {
            action_id: (
                float(benefit) * float(paired[action_id]["delta_p_hat"])
                - float(paired[action_id]["cost"])
            )
            for action_id in action_ids
        }
        oracle_action = sorted(
            action_ids,
            key=lambda action_id: (
                -utility[action_id],
                0 if action_id == "no_action" else 1,
                action_id,
            ),
        )[0]
        selected_utility = float(utility[selected_action_id])
        oracle_utility = float(utility[oracle_action])
        regret = max(0.0, oracle_utility - selected_utility)
        rows.append(
            {
                "benefit_per_success": float(benefit),
                "cost_scale": 1.0,
                "utility_source": (
                    "paired_crn_delta_p_and_frozen_normalized_cost_only"
                ),
                "selected_action_id": selected_action_id,
                "oracle_action_id": oracle_action,
                "selected_utility": selected_utility,
                "oracle_utility": oracle_utility,
                "regret_nonnegative": regret,
                "economic_regret_hat": -regret,
            }
        )
    return rows


def compare_proposal_to_paired_crn(
    proposal_rows: Sequence[Mapping[str, Any]],
    paired_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute proposal alignment while sourcing all realized values from CRN."""

    action_ids, proposals, paired = _validated_join_rows(
        proposal_rows, paired_rows
    )
    metrics = {
        predictor_id: _predictor_alignment(
            predictor_id,
            action_ids=action_ids,
            proposals=proposals,
            paired=paired,
        )
        for predictor_id in PREDICTOR_IDS
    }
    utility_grids = {
        predictor_id: _utility_grid(
            selected_action_id=str(
                metrics[predictor_id]["selected_action_id"]
            ),
            action_ids=action_ids,
            paired=paired,
        )
        for predictor_id in PREDICTOR_IDS
    }
    ridge = metrics["projected_ridge"]
    candidate = metrics["RA_G2_025"]
    candidate_kendall = candidate["action_kendall"]
    candidate_sign = candidate["decisive_action_sign_accuracy"]
    useful = bool(
        candidate_kendall is not None
        and float(candidate_kendall) > 0.0
        and candidate_sign is not None
        and float(candidate_sign) >= 0.5
        and float(candidate["selected_paired_delta_p"]) >= -_TOLERANCE
    )
    ridge_kendall = (
        -math.inf
        if ridge["action_kendall"] is None
        else float(ridge["action_kendall"])
    )
    ridge_top = (
        -math.inf
        if ridge["top3_recall"] is None
        else float(ridge["top3_recall"])
    )
    candidate_top = (
        -math.inf
        if candidate["top3_recall"] is None
        else float(candidate["top3_recall"])
    )
    increment = bool(
        useful
        and float(candidate["selected_paired_delta_p"])
        > float(ridge["selected_paired_delta_p"]) + _TOLERANCE
        and float(candidate_kendall) >= ridge_kendall - _TOLERANCE
        and candidate_top >= ridge_top - _TOLERANCE
    )
    exact_gate = all(
        row.get("exact_successor_valid") is True for row in proposals.values()
    )
    if not exact_gate or not useful:
        status = "bridge_failed"
    elif increment:
        status = "bridge_increment_supported"
    else:
        status = "proposal_useful_no_increment"
    negative_required = status == "bridge_failed"
    oracle_action = str(
        metrics["RA_G2_025"]["oracle_action_id_by_delta_p"]
    )
    joined_action_rows = [
        {
            "action_id": action_id,
            "cost": float(paired[action_id]["cost"]),
            "proposal_scores": dict(
                proposals[action_id]["proposal_scores"]
            ),
            "exact_successor_valid": bool(
                proposals[action_id].get("exact_successor_valid") is True
            ),
            "paired_delta_p": float(
                paired[action_id]["delta_p_hat"]
            ),
            "n_pairs": int(paired[action_id]["n_pairs"]),
            "uplift_source": "paired_crn",
            "seed_vector_hash": str(
                paired[action_id].get("seed_vector_hash", "")
            ),
        }
        for action_id in action_ids
    ]
    return {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "status": status,
        "score_semantics": "proposal_only",
        "uplift_source": "paired_crn_only",
        "utility_source": (
            "paired_crn_delta_p_and_frozen_normalized_cost_only"
        ),
        "decision_authorized": False,
        "missing_final_certificates": [
            "simultaneous_confidence_bound",
            "robust_pareto_frontier",
            "final_utility_lcb",
            "final_regret_certificate",
        ],
        "action_support": action_ids,
        "paired_path_counts": {
            action_id: int(paired[action_id]["n_pairs"])
            for action_id in action_ids
        },
        "joined_action_rows": joined_action_rows,
        "exact_successor_gate_passed": exact_gate,
        "oracle_action_id_by_delta_p": oracle_action,
        "predictor_metrics": metrics,
        "utility_regret_grid": utility_grids,
        "classification_rule": {
            "increment": (
                "RA selected paired delta-p strictly exceeds ridge while "
                "Kendall and top-3 recall do not worsen"
            ),
            "useful_no_increment": (
                "RA has positive Kendall, at least 0.5 decisive sign accuracy, "
                "and nonnegative selected paired delta-p without increment"
            ),
            "failed": (
                "exact successor invalid or RA lacks positive paired-truth "
                "alignment"
            ),
        },
        "negative_result_closure_required": negative_required,
        "next_stage": (
            "PDS6_root_cause_iteration"
            if negative_required
            else "PDS4_sensitivity_boundary_map"
        ),
        "fit_reexecution_count": 0,
        "historical_qualify_d1_started": False,
        "g5_reopened": False,
        "g5b_contrast_read": False,
        "oa10_opened": False,
    }
