"""Models and path-balanced statistics for direct strict T0 value learning."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import t as student_t

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F

from .main_strict_state import (
    STRICT_STATE_DATASET_SCHEMA,
    _strict_feature_names,
)


def _configure_deterministic_torch() -> dict[str, Any]:
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "deterministic_algorithms_enabled": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "cublas_workspace_config": str(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
        ),
        "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
        "cuda_matmul_tf32_allowed": bool(
            torch.backends.cuda.matmul.allow_tf32
        ),
        "cudnn_tf32_allowed": bool(torch.backends.cudnn.allow_tf32),
    }


def equal_path_weights(cluster_ids: Any) -> np.ndarray:
    """Return row weights with mean one and equal total mass per path."""

    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    unique, counts = np.unique(clusters, return_counts=True)
    if unique.size == 0:
        raise ValueError("path-balanced weights require at least one cluster")
    target_mass = float(clusters.size) / float(unique.size)
    count_by_cluster = dict(zip(unique.tolist(), counts.tolist()))
    return np.asarray(
        [target_mass / float(count_by_cluster[str(cluster)]) for cluster in clusters],
        dtype=np.float64,
    )


def _weighted_mean_scale(
    features: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    total = float(np.sum(weights))
    mean = np.sum(weights[:, None] * features, axis=0) / total
    variance = np.sum(weights[:, None] * (features - mean) ** 2, axis=0) / total
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale = np.where(scale < 1e-12, 1.0, scale)
    return mean.astype(np.float64), scale.astype(np.float64)


@dataclass(frozen=True)
class RidgeProbabilityModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    ridge_penalty: float
    intercept_penalized: bool = False

    def __post_init__(self) -> None:
        mean = np.asarray(self.feature_mean, dtype=np.float64).reshape(-1)
        scale = np.asarray(self.feature_scale, dtype=np.float64).reshape(-1)
        coefficients = np.asarray(self.coefficients, dtype=np.float64).reshape(-1)
        if mean.size == 0 or scale.shape != mean.shape:
            raise ValueError("ridge feature mean/scale are invalid")
        if coefficients.size != mean.size + 1:
            raise ValueError("ridge coefficient dimension is invalid")
        if not (
            np.all(np.isfinite(mean))
            and np.all(np.isfinite(scale))
            and np.all(np.isfinite(coefficients))
            and np.all(scale > 0.0)
        ):
            raise ValueError("ridge payload contains nonfinite or zero scales")
        penalty = float(self.ridge_penalty)
        if not math.isfinite(penalty) or penalty <= 0.0:
            raise ValueError("ridge_penalty must be finite and positive")
        if bool(self.intercept_penalized):
            raise ValueError("strict T0 ridge intercept must remain unpenalized")
        object.__setattr__(self, "feature_mean", mean)
        object.__setattr__(self, "feature_scale", scale)
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "ridge_penalty", penalty)

    def predict(self, features: Any) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.feature_mean.size:
            raise ValueError("ridge prediction features have the wrong dimension")
        if not np.all(np.isfinite(values)):
            raise ValueError("ridge prediction features must be finite")
        standardized = (values - self.feature_mean) / self.feature_scale
        if not np.all(np.isfinite(standardized)):
            raise FloatingPointError(
                "ridge standardized prediction features are nonfinite"
            )
        # This module also owns the PyTorch candidate.  On the audited Windows
        # environment, NumPy/MKL BLAS after PyTorch loads a second libiomp DLL
        # and aborts the process.  Keep combined-process ridge linear algebra
        # on the already loaded PyTorch runtime; the estimator is unchanged.
        values_tensor = torch.as_tensor(
            standardized, dtype=torch.float64, device="cpu"
        )
        coefficient_tensor = torch.as_tensor(
            self.coefficients, dtype=torch.float64, device="cpu"
        )
        prediction = (
            coefficient_tensor[0]
            + torch.matmul(values_tensor, coefficient_tensor[1:])
        ).detach().cpu().numpy()
        if not np.all(np.isfinite(prediction)):
            raise FloatingPointError("ridge raw prediction is nonfinite")
        clipped = np.clip(prediction, 0.0, 1.0)
        if not np.all(np.isfinite(clipped)) or np.any(
            (clipped < 0.0) | (clipped > 1.0)
        ):
            raise FloatingPointError("ridge clipped prediction is invalid")
        return clipped

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": "main_ridge_probability_v1",
            "feature_mean": self.feature_mean.tolist(),
            "feature_scale": self.feature_scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "ridge_penalty": float(self.ridge_penalty),
            "intercept_penalized": bool(self.intercept_penalized),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RidgeProbabilityModel":
        if str(payload.get("schema_version", "")) != "main_ridge_probability_v1":
            raise ValueError("unsupported ridge probability payload schema")
        return cls(
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
            coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
            ridge_penalty=float(payload["ridge_penalty"]),
            intercept_penalized=bool(payload["intercept_penalized"]),
        )


def fit_path_balanced_ridge(
    features: Any,
    outcomes: Any,
    cluster_ids: Any,
    *,
    ridge_penalty: float,
) -> RidgeProbabilityModel:
    values = np.asarray(features, dtype=np.float64)
    targets = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    if values.ndim != 2 or values.shape[0] != targets.size:
        raise ValueError("ridge features and outcomes are misaligned")
    if clusters.size != targets.size:
        raise ValueError("ridge cluster IDs and outcomes are misaligned")
    if values.shape[1] == 0 or targets.size == 0:
        raise ValueError("ridge training data must be nonempty")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(targets)):
        raise ValueError("ridge training data must be finite")
    if np.any((targets < 0.0) | (targets > 1.0)):
        raise ValueError("ridge outcomes must lie in [0, 1]")
    penalty_value = float(ridge_penalty)
    if not math.isfinite(penalty_value) or penalty_value <= 0.0:
        raise ValueError("ridge_penalty must be finite and positive")
    weights = equal_path_weights(clusters)
    mean, scale = _weighted_mean_scale(values, weights)
    standardized = (values - mean) / scale
    design = np.column_stack([np.ones(values.shape[0]), standardized])
    square_root_weight = np.sqrt(weights)
    weighted_design = design * square_root_weight[:, None]
    weighted_targets = targets * square_root_weight
    penalty = np.eye(design.shape[1], dtype=np.float64) * penalty_value
    penalty[0, 0] = 0.0
    weighted_design_tensor = torch.as_tensor(
        weighted_design, dtype=torch.float64, device="cpu"
    )
    weighted_targets_tensor = torch.as_tensor(
        weighted_targets, dtype=torch.float64, device="cpu"
    )
    penalty_tensor = torch.as_tensor(
        penalty, dtype=torch.float64, device="cpu"
    )
    system = (
        torch.matmul(weighted_design_tensor.T, weighted_design_tensor)
        + penalty_tensor
    )
    rhs = torch.matmul(weighted_design_tensor.T, weighted_targets_tensor)
    try:
        coefficients = torch.linalg.solve(system, rhs)
    except RuntimeError:
        coefficients = torch.matmul(torch.linalg.pinv(system), rhs)
    return RidgeProbabilityModel(
        feature_mean=mean,
        feature_scale=scale,
        coefficients=coefficients.detach().cpu().numpy(),
        ridge_penalty=penalty_value,
        intercept_penalized=False,
    )


def whole_path_folds(
    cluster_ids: Any,
    *,
    n_folds: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, int]]:
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    folds = int(n_folds)
    if folds < 2:
        raise ValueError("n_folds must be at least two")
    unique = np.unique(clusters)
    if unique.size < folds:
        raise ValueError("fewer independent paths than cross-fit folds")
    shuffled = unique.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    fold_by_cluster = {
        str(cluster): int(index % folds)
        for index, cluster in enumerate(shuffled.tolist())
    }
    row_folds = np.asarray(
        [fold_by_cluster[str(cluster)] for cluster in clusters],
        dtype=np.int16,
    )
    return row_folds, fold_by_cluster


def deepsets_final_epoch_count(
    fold_best_epochs: Sequence[Any],
    *,
    minimum_epochs: int = 20,
    maximum_epochs: int = 120,
    expected_folds: int = 5,
) -> int:
    """Apply the frozen one-based median rule to zero-based best epochs."""

    minimum = int(minimum_epochs)
    maximum = int(maximum_epochs)
    expected = int(expected_folds)
    if expected <= 0 or len(fold_best_epochs) != expected:
        raise ValueError(f"DeepSets final epoch rule requires exactly {expected} folds")
    if minimum <= 0 or maximum < minimum:
        raise ValueError("DeepSets final epoch bounds are invalid")
    epochs: list[int] = []
    for raw_value in fold_best_epochs:
        if isinstance(raw_value, (bool, np.bool_)):
            raise ValueError("DeepSets best epochs must be nonnegative integers")
        value = int(raw_value)
        if value < 0 or float(raw_value) != float(value):
            raise ValueError("DeepSets best epochs must be nonnegative integers")
        epochs.append(value + 1)
    selected = int(math.ceil(float(median(epochs))))
    return int(min(maximum, max(minimum, selected)))


def _normalized_path_weights(cluster_ids: np.ndarray) -> np.ndarray:
    weights = equal_path_weights(cluster_ids)
    return weights / float(np.sum(weights))


def path_balanced_binary_metrics(
    outcomes: Any,
    predictions: Any,
    cluster_ids: Any,
    *,
    reference_probability: Any,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    targets = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    prediction = np.clip(
        np.asarray(predictions, dtype=np.float64).reshape(-1), 1e-7, 1.0 - 1e-7
    )
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    if targets.size == 0 or prediction.size != targets.size or clusters.size != targets.size:
        raise ValueError("metric outcomes, predictions, and paths are misaligned")
    if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(prediction)):
        raise ValueError("metric inputs must be finite")
    weights = _normalized_path_weights(clusters)
    brier = float(np.sum(weights * (targets - prediction) ** 2))
    calibration_gap = float(np.sum(weights * (prediction - targets)))
    log_loss = float(
        -np.sum(
            weights
            * (
                targets * np.log(prediction)
                + (1.0 - targets) * np.log(1.0 - prediction)
            )
        )
    )
    raw_reference = np.asarray(reference_probability, dtype=np.float64)
    if raw_reference.ndim == 0:
        scalar_reference = float(raw_reference.reshape(()).item())
        if not math.isfinite(scalar_reference):
            raise ValueError("metric reference probability must be finite")
        reference = np.full(
            targets.size,
            np.clip(scalar_reference, 1e-7, 1.0 - 1e-7),
            dtype=np.float64,
        )
        reported_reference: float | None = float(reference[0])
        reference_mode = "scalar_training_climatology"
    else:
        reference = raw_reference.reshape(-1)
        if reference.size != targets.size or not np.all(np.isfinite(reference)):
            raise ValueError("metric reference predictions are row-misaligned")
        reference = np.clip(reference, 1e-7, 1.0 - 1e-7)
        reported_reference = None
        reference_mode = "row_aligned_cross_fitted"
    reference_brier = float(np.sum(weights * (targets - reference) ** 2))
    skill = None if reference_brier <= 1e-15 else float(1.0 - brier / reference_brier)
    bins = max(2, int(calibration_bins))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (prediction >= edges[index]) & (prediction <= edges[index + 1])
        else:
            mask = (prediction >= edges[index]) & (prediction < edges[index + 1])
        if not np.any(mask):
            continue
        bin_weight = float(np.sum(weights[mask]))
        mean_prediction = float(np.sum(weights[mask] * prediction[mask]) / bin_weight)
        mean_target = float(np.sum(weights[mask] * targets[mask]) / bin_weight)
        ece += bin_weight * abs(mean_prediction - mean_target)
    return {
        "n_rows": int(targets.size),
        "n_independent_path_clusters": int(np.unique(clusters).size),
        "brier": brier,
        "ece": float(ece),
        "calibration_gap": calibration_gap,
        "absolute_calibration_gap": abs(calibration_gap),
        "log_loss": log_loss,
        "reference_probability": reported_reference,
        "reference_mode": reference_mode,
        "reference_brier": reference_brier,
        "brier_skill_vs_reference": skill,
        "predictive_checkpoint_metric": float(
            brier + 0.5 * ece + 0.5 * abs(calibration_gap)
        ),
    }


def paired_path_mean_interval(
    contributions: Any,
    cluster_ids: Any,
    *,
    confidence_level: float,
) -> dict[str, Any]:
    values = np.asarray(contributions, dtype=np.float64).reshape(-1)
    clusters = np.asarray(cluster_ids, dtype=np.str_).reshape(-1)
    if values.size == 0 or clusters.size != values.size:
        raise ValueError("paired contributions and paths are misaligned")
    confidence = float(confidence_level)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    unique = np.unique(clusters)
    if unique.size <= 1:
        raise ValueError("paired interval requires at least two independent paths")
    path_means = np.asarray(
        [float(np.mean(values[clusters == cluster])) for cluster in unique],
        dtype=np.float64,
    )
    estimate = float(np.mean(path_means))
    standard_error = float(np.std(path_means, ddof=1) / math.sqrt(unique.size))
    alpha = 1.0 - confidence
    critical = float(student_t.ppf(1.0 - alpha / 2.0, df=unique.size - 1))
    return {
        "estimate": estimate,
        "cluster_standard_error": standard_error,
        "ci_lower": float(estimate - critical * standard_error),
        "ci_upper": float(estimate + critical * standard_error),
        "confidence_level": confidence,
        "n_independent_path_clusters": int(unique.size),
        "cluster_contribution": "mean_paired_brier_difference_within_path",
    }


def projected_ridge_design(dataset: Mapping[str, Any]) -> np.ndarray:
    times = np.asarray(dataset["times"], dtype=np.float64).reshape(-1, 1)
    projected = np.asarray(dataset["projected_features"], dtype=np.float64)
    if projected.ndim != 2 or projected.shape[0] != times.shape[0]:
        raise ValueError("projected strict-state design is misaligned")
    return np.column_stack([times, projected]).astype(np.float64)


def strict_ridge_design(dataset: Mapping[str, Any]) -> np.ndarray:
    projected = projected_ridge_design(dataset)
    strict = np.asarray(dataset["strict_features"], dtype=np.float64)
    if strict.ndim != 2 or strict.shape[0] != projected.shape[0]:
        raise ValueError("strict ridge design is misaligned")
    return np.column_stack([projected, strict]).astype(np.float64)


@dataclass(frozen=True)
class StrictStateRawBatch:
    job_features: np.ndarray
    job_mask: np.ndarray
    global_features: np.ndarray
    job_feature_names: tuple[str, ...]
    global_feature_names: tuple[str, ...]


@dataclass(frozen=True)
class StrictStateBatch:
    job_features: np.ndarray
    job_mask: np.ndarray
    global_features: np.ndarray


@dataclass(frozen=True)
class StrictStateNormalizer:
    job_mean: np.ndarray
    job_scale: np.ndarray
    global_mean: np.ndarray
    global_scale: np.ndarray
    job_feature_names: tuple[str, ...]
    global_feature_names: tuple[str, ...]
    maximum_job_count: int
    subclass_dimension: int
    projected_dimension: int

    def __post_init__(self) -> None:
        job_mean = np.asarray(self.job_mean, dtype=np.float64).reshape(-1)
        job_scale = np.asarray(self.job_scale, dtype=np.float64).reshape(-1)
        global_mean = np.asarray(self.global_mean, dtype=np.float64).reshape(-1)
        global_scale = np.asarray(self.global_scale, dtype=np.float64).reshape(-1)
        if job_mean.shape != job_scale.shape or global_mean.shape != global_scale.shape:
            raise ValueError("strict-state normalizer mean/scale shapes disagree")
        maximum_jobs = int(self.maximum_job_count)
        subclasses = int(self.subclass_dimension)
        projected = int(self.projected_dimension)
        if maximum_jobs <= 0 or subclasses <= 0 or projected <= 0:
            raise ValueError("strict-state normalizer schema dimensions are invalid")
        expected_global_dimension = projected + 3 * subclasses + 2
        if job_mean.size != len(_JOB_FEATURE_NAMES):
            raise ValueError("strict-state normalizer job dimension is invalid")
        if global_mean.size != expected_global_dimension:
            raise ValueError("strict-state normalizer global dimension is invalid")
        if job_mean.size != len(self.job_feature_names) or global_mean.size != len(
            self.global_feature_names
        ):
            raise ValueError("strict-state normalizer feature names disagree")
        if not (
            np.all(np.isfinite(job_mean))
            and np.all(np.isfinite(job_scale))
            and np.all(np.isfinite(global_mean))
            and np.all(np.isfinite(global_scale))
            and np.all(job_scale > 0.0)
            and np.all(global_scale > 0.0)
        ):
            raise ValueError("strict-state normalizer contains invalid values")
        object.__setattr__(self, "job_mean", job_mean)
        object.__setattr__(self, "job_scale", job_scale)
        object.__setattr__(self, "global_mean", global_mean)
        object.__setattr__(self, "global_scale", global_scale)
        object.__setattr__(self, "maximum_job_count", maximum_jobs)
        object.__setattr__(self, "subclass_dimension", subclasses)
        object.__setattr__(self, "projected_dimension", projected)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": "main_strict_state_normalizer_v1",
            "job_mean": self.job_mean.tolist(),
            "job_scale": self.job_scale.tolist(),
            "global_mean": self.global_mean.tolist(),
            "global_scale": self.global_scale.tolist(),
            "job_feature_names": list(self.job_feature_names),
            "global_feature_names": list(self.global_feature_names),
            "maximum_job_count": int(self.maximum_job_count),
            "subclass_dimension": int(self.subclass_dimension),
            "projected_dimension": int(self.projected_dimension),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "StrictStateNormalizer":
        if str(payload.get("schema_version", "")) != "main_strict_state_normalizer_v1":
            raise ValueError("unsupported strict-state normalizer schema")
        return cls(
            job_mean=np.asarray(payload["job_mean"], dtype=np.float64),
            job_scale=np.asarray(payload["job_scale"], dtype=np.float64),
            global_mean=np.asarray(payload["global_mean"], dtype=np.float64),
            global_scale=np.asarray(payload["global_scale"], dtype=np.float64),
            job_feature_names=tuple(str(value) for value in payload["job_feature_names"]),
            global_feature_names=tuple(
                str(value) for value in payload["global_feature_names"]
            ),
            maximum_job_count=int(payload["maximum_job_count"]),
            subclass_dimension=int(payload["subclass_dimension"]),
            projected_dimension=int(payload["projected_dimension"]),
        )


_JOB_FEATURE_NAMES = (
    "job_id_normalized",
    "class_idx",
    "stage_pos",
    "stage_idx_value",
    "stage_idx_recorded",
    "aux_idx_value",
    "aux_idx_recorded",
    "slot_idx_value",
    "slot_idx_recorded",
    "phase_left_value",
    "phase_left_recorded",
    "flag",
    "ready_time_relative",
    "ready_time_recorded",
    "loc_unreleased",
    "loc_input_queue",
    "loc_output_buffer",
    "loc_machine",
    "loc_agv",
)


def _strict_layout(
    dataset: Mapping[str, Any],
) -> tuple[int, int, int, tuple[str, ...]]:
    if str(dataset.get("schema", "")) != STRICT_STATE_DATASET_SCHEMA:
        raise ValueError("unsupported strict-state dataset schema")
    maximum_jobs = int(dataset["maximum_job_id_plus_one"])
    subclasses = int(dataset["subclass_dimension"])
    projected = np.asarray(dataset["projected_features"])
    strict = np.asarray(dataset["strict_features"])
    if maximum_jobs <= 0 or subclasses <= 0 or projected.ndim != 2 or strict.ndim != 2:
        raise ValueError("strict-state tensor layout is invalid")
    expected_width = maximum_jobs * 10 + 3 * subclasses + 1
    if strict.shape[1] != expected_width or strict.shape[0] != projected.shape[0]:
        raise ValueError("strict-state flat feature dimension is invalid")
    projected_names = tuple(str(value) for value in dataset.get("feature_names", []))
    if len(projected_names) != projected.shape[1] or len(set(projected_names)) != len(
        projected_names
    ):
        raise ValueError("projected strict-state feature order is invalid")
    expected_strict_names = tuple(_strict_feature_names(maximum_jobs, subclasses))
    observed_strict_names = tuple(
        str(value) for value in dataset.get("strict_feature_names", [])
    )
    if observed_strict_names != expected_strict_names:
        raise ValueError("strict feature order disagrees with the canonical schema")
    return maximum_jobs, subclasses, int(projected.shape[1]), projected_names


def build_strict_state_raw_features(
    dataset: Mapping[str, Any],
    row_indices: Any,
) -> StrictStateRawBatch:
    maximum_jobs, subclasses, _, projected_names = _strict_layout(
        dataset
    )
    indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    row_count = int(np.asarray(dataset["strict_features"]).shape[0])
    if indices.size == 0 or np.any(indices < 0) or np.any(indices >= row_count):
        raise ValueError("strict-state tensor row indices are invalid")
    strict = np.asarray(dataset["strict_features"], dtype=np.float64)[indices]
    projected = np.asarray(dataset["projected_features"], dtype=np.float64)[indices]
    times = np.asarray(dataset["times"], dtype=np.float64).reshape(-1)[indices]
    terminals = np.asarray(dataset["terminal_times"], dtype=np.float64).reshape(-1)[
        indices
    ]
    if np.any(terminals <= 0.0) or np.any(times < 0.0) or np.any(times >= terminals):
        raise ValueError("strict-state time/terminal values are invalid")
    job_block = strict[:, : maximum_jobs * 10].reshape(-1, maximum_jobs, 10)
    present = job_block[:, :, 0] > 0.5
    loc_kind = np.rint(job_block[:, :, 3]).astype(np.int64)
    if np.any((loc_kind[present] < 0) | (loc_kind[present] > 4)):
        raise ValueError("strict-state location kind lies outside 0..4")
    shape = present.shape
    job_ids = np.broadcast_to(np.arange(maximum_jobs, dtype=np.float64), shape)
    job_id_denominator = float(max(1, maximum_jobs - 1))
    stage_idx_recorded = present & (job_block[:, :, 4] >= 0.0)
    aux_idx_recorded = present & (job_block[:, :, 5] >= 0.0)
    slot_idx_recorded = present & np.isin(loc_kind, [1, 2, 3, 4])
    phase_recorded = present & np.isin(loc_kind, [3, 4])
    ready_recorded = present & np.isin(loc_kind, [0, 2])
    ready_relative = np.where(
        ready_recorded,
        (job_block[:, :, 9] - times[:, None]) / terminals[:, None],
        0.0,
    )
    location_one_hot = np.stack(
        [(present & (loc_kind == value)).astype(np.float64) for value in range(5)],
        axis=2,
    )
    job_features = np.concatenate(
        [
            (job_ids / job_id_denominator)[:, :, None],
            job_block[:, :, 1:3],
            np.where(stage_idx_recorded, job_block[:, :, 4], 0.0)[:, :, None],
            stage_idx_recorded.astype(np.float64)[:, :, None],
            np.where(aux_idx_recorded, job_block[:, :, 5], 0.0)[:, :, None],
            aux_idx_recorded.astype(np.float64)[:, :, None],
            np.where(slot_idx_recorded, job_block[:, :, 6], 0.0)[:, :, None],
            slot_idx_recorded.astype(np.float64)[:, :, None],
            np.where(phase_recorded, job_block[:, :, 7], 0.0)[:, :, None],
            phase_recorded.astype(np.float64)[:, :, None],
            job_block[:, :, 8:9],
            ready_relative[:, :, None],
            ready_recorded.astype(np.float64)[:, :, None],
            location_one_hot,
        ],
        axis=2,
    ).astype(np.float64)
    global_start = maximum_jobs * 10
    n_done = strict[:, global_start : global_start + subclasses]
    snapshots = strict[
        :, global_start + subclasses : global_start + 2 * subclasses
    ]
    processed = strict[
        :, global_start + 2 * subclasses : global_start + 3 * subclasses
    ]
    absorbing = strict[:, -1:].astype(np.float64)
    snapshot_values = np.where(processed > 0.5, snapshots, 0.0)
    global_features = np.column_stack(
        [
            times / terminals,
            projected,
            n_done,
            snapshot_values,
            processed,
            absorbing,
        ]
    ).astype(np.float64)
    global_names = (
        "time_fraction",
        *(f"projected::{name}" for name in projected_names),
        *(f"n_done_{index}" for index in range(subclasses)),
        *(f"deadline_snapshot_value_{index}" for index in range(subclasses)),
        *(f"deadline_processed_{index}" for index in range(subclasses)),
        "absorbing_failure",
    )
    if job_features.shape[2] != len(_JOB_FEATURE_NAMES) or global_features.shape[
        1
    ] != len(global_names):
        raise RuntimeError("strict-state tensor feature names are misaligned")
    if not np.all(np.isfinite(job_features)) or not np.all(
        np.isfinite(global_features)
    ):
        raise ValueError("strict-state tensor features must be finite")
    return StrictStateRawBatch(
        job_features=job_features,
        job_mask=present.astype(np.bool_),
        global_features=global_features,
        job_feature_names=_JOB_FEATURE_NAMES,
        global_feature_names=tuple(global_names),
    )


def fit_strict_state_normalizer(
    dataset: Mapping[str, Any],
    row_indices: Any,
) -> StrictStateNormalizer:
    indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    raw = build_strict_state_raw_features(dataset, indices)
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)[indices]
    row_weights = equal_path_weights(clusters)
    present_count = np.maximum(1, np.sum(raw.job_mask, axis=1)).astype(np.float64)
    job_weights = np.repeat(
        (row_weights / present_count)[:, None],
        raw.job_mask.shape[1],
        axis=1,
    )
    selected = raw.job_mask.reshape(-1)
    flattened_jobs = raw.job_features.reshape(-1, raw.job_features.shape[2])
    flattened_weights = job_weights.reshape(-1)
    job_mean, job_scale = _weighted_mean_scale(
        flattened_jobs[selected], flattened_weights[selected]
    )
    global_mean, global_scale = _weighted_mean_scale(
        raw.global_features,
        row_weights,
    )
    maximum_jobs, subclasses, projected_dimension, _ = _strict_layout(dataset)
    return StrictStateNormalizer(
        job_mean=job_mean,
        job_scale=job_scale,
        global_mean=global_mean,
        global_scale=global_scale,
        job_feature_names=raw.job_feature_names,
        global_feature_names=raw.global_feature_names,
        maximum_job_count=maximum_jobs,
        subclass_dimension=subclasses,
        projected_dimension=projected_dimension,
    )


def tensorize_strict_state(
    dataset: Mapping[str, Any],
    row_indices: Any,
    normalizer: StrictStateNormalizer,
) -> StrictStateBatch:
    indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    raw = build_strict_state_raw_features(dataset, indices)
    maximum_jobs, subclasses, projected_dimension, _ = _strict_layout(dataset)
    if (
        maximum_jobs != normalizer.maximum_job_count
        or subclasses != normalizer.subclass_dimension
        or projected_dimension != normalizer.projected_dimension
        or raw.job_feature_names != normalizer.job_feature_names
        or raw.global_feature_names != normalizer.global_feature_names
    ):
        raise ValueError("strict-state normalizer is incompatible with dataset")
    jobs = (raw.job_features - normalizer.job_mean) / normalizer.job_scale
    jobs = np.where(raw.job_mask[:, :, None], jobs, 0.0)
    global_features = (
        raw.global_features - normalizer.global_mean
    ) / normalizer.global_scale
    return StrictStateBatch(
        job_features=jobs.astype(np.float32),
        job_mask=raw.job_mask.copy(),
        global_features=global_features.astype(np.float32),
    )


class StrictT0DeepSets(nn.Module):
    def __init__(self, job_dim: int, global_dim: int, hidden_dim: int = 64):
        super().__init__()
        hidden = int(hidden_dim)
        if int(job_dim) <= 0 or int(global_dim) <= 0 or hidden <= 0:
            raise ValueError("DeepSets dimensions must be positive")
        self.job_dim = int(job_dim)
        self.global_dim = int(global_dim)
        self.hidden_dim = hidden
        self.job_encoder = nn.Sequential(
            nn.Linear(self.job_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Linear(3 * hidden + self.global_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, job_features, job_mask, global_features):
        if job_features.ndim != 3 or job_features.shape[2] != self.job_dim:
            raise ValueError("DeepSets job tensor has the wrong shape")
        if job_mask.shape != job_features.shape[:2]:
            raise ValueError("DeepSets job mask has the wrong shape")
        if global_features.ndim != 2 or global_features.shape != (
            job_features.shape[0],
            self.global_dim,
        ):
            raise ValueError("DeepSets global tensor has the wrong shape")
        encoded = self.job_encoder(job_features)
        mask = job_mask.unsqueeze(-1)
        masked = encoded * mask
        count = mask.sum(dim=1).clamp_min(1).to(encoded.dtype)
        pooled_sum = masked.sum(dim=1)
        pooled_mean = pooled_sum / count
        pooled_max = encoded.masked_fill(~mask, float("-inf")).amax(dim=1)
        pooled_max = torch.where(
            torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max)
        )
        logits = self.context(
            torch.cat(
                [pooled_sum, pooled_mean, pooled_max, global_features], dim=1
            )
        )
        return torch.sigmoid(logits.squeeze(-1))


def _predict_deepsets(
    model: StrictT0DeepSets,
    batch: StrictStateBatch,
    *,
    device: str,
    row_indices: np.ndarray,
) -> np.ndarray:
    index = torch.as_tensor(row_indices, dtype=torch.long, device=device)
    jobs = torch.as_tensor(batch.job_features, dtype=torch.float32, device=device)
    mask = torch.as_tensor(batch.job_mask, dtype=torch.bool, device=device)
    global_features = torch.as_tensor(
        batch.global_features, dtype=torch.float32, device=device
    )
    model.eval()
    with torch.no_grad():
        return model(jobs[index], mask[index], global_features[index]).cpu().numpy()


def predict_deepsets_batched(
    model: StrictT0DeepSets,
    dataset: Mapping[str, Any],
    normalizer: StrictStateNormalizer,
    *,
    device: str,
    batch_size: int = 4096,
) -> np.ndarray:
    """Apply one frozen DeepSets model without fitting or checkpoint selection."""

    requested_device = str(device)
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    size = int(batch_size)
    if size <= 0:
        raise ValueError("DeepSets prediction batch_size must be positive")
    row_count = int(np.asarray(dataset["outcomes"]).reshape(-1).size)
    rows = np.arange(row_count, dtype=np.int64)
    batch = tensorize_strict_state(dataset, rows, normalizer)
    predictions = np.empty(row_count, dtype=np.float64)
    model.to(requested_device)
    model.eval()
    with torch.no_grad():
        for start in range(0, row_count, size):
            stop = min(row_count, start + size)
            jobs = torch.as_tensor(
                batch.job_features[start:stop],
                dtype=torch.float32,
                device=requested_device,
            )
            mask = torch.as_tensor(
                batch.job_mask[start:stop],
                dtype=torch.bool,
                device=requested_device,
            )
            global_features = torch.as_tensor(
                batch.global_features[start:stop],
                dtype=torch.float32,
                device=requested_device,
            )
            predictions[start:stop] = (
                model(jobs, mask, global_features).detach().cpu().numpy()
            )
    model.to("cpu")
    if not np.all(np.isfinite(predictions)):
        raise RuntimeError("DeepSets produced nonfinite frozen predictions")
    return predictions


def fit_deepsets_full(
    dataset: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Fit the selected DeepSets once for an exact frozen epoch count."""

    targets = np.asarray(dataset["outcomes"], dtype=np.float64).reshape(-1)
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)
    if targets.size == 0 or clusters.size != targets.size:
        raise ValueError("DeepSets full-fit targets and paths are misaligned")
    if np.unique(targets).size < 2:
        raise ValueError("DeepSets full fit requires both endpoint outcomes")
    requested_device = str(device)
    determinism = _configure_deterministic_torch()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    epochs = int(config.get("epochs", 0))
    batch_size = int(config.get("batch_size", 512))
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("DeepSets full-fit epochs and batch_size must be positive")
    rows = np.arange(targets.size, dtype=np.int64)
    normalizer = fit_strict_state_normalizer(dataset, rows)
    batch = tensorize_strict_state(dataset, rows, normalizer)
    torch.manual_seed(int(seed))
    if requested_device.startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    model = StrictT0DeepSets(
        job_dim=batch.job_features.shape[2],
        global_dim=batch.global_features.shape[1],
        hidden_dim=int(config.get("hidden_dim", 64)),
    ).to(requested_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.001)),
        weight_decay=float(config.get("weight_decay", 0.0001)),
    )
    jobs = torch.as_tensor(
        batch.job_features, dtype=torch.float32, device=requested_device
    )
    masks = torch.as_tensor(
        batch.job_mask, dtype=torch.bool, device=requested_device
    )
    global_features = torch.as_tensor(
        batch.global_features, dtype=torch.float32, device=requested_device
    )
    target_tensor = torch.as_tensor(
        targets, dtype=torch.float32, device=requested_device
    )
    path_weights = equal_path_weights(clusters).astype(np.float32)
    weight_tensor = torch.as_tensor(
        path_weights, dtype=torch.float32, device=requested_device
    )
    reference_probability = float(
        np.sum(path_weights * targets) / np.sum(path_weights)
    )
    rng = np.random.default_rng(int(seed) + 901)
    history_tail: list[dict[str, Any]] = []
    for epoch in range(epochs):
        model.train()
        shuffled = rows.copy()
        rng.shuffle(shuffled)
        loss_sum = 0.0
        weight_sum = 0.0
        for start in range(0, shuffled.size, batch_size):
            selected = shuffled[start : start + batch_size]
            index = torch.as_tensor(
                selected, dtype=torch.long, device=requested_device
            )
            prediction = model(
                jobs[index], masks[index], global_features[index]
            )
            raw_loss = F.binary_cross_entropy(
                prediction, target_tensor[index], reduction="none"
            )
            weights = weight_tensor[index]
            loss = torch.sum(weights * raw_loss) / torch.clamp(
                torch.sum(weights), min=1e-12
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_weight = float(torch.sum(weights).detach().cpu())
            loss_sum += float(loss.detach().cpu()) * batch_weight
            weight_sum += batch_weight
        history_tail.append(
            {
                "epoch": int(epoch),
                "train_loss": float(loss_sum / max(weight_sum, 1e-12)),
            }
        )
    training_prediction = _predict_deepsets(
        model,
        batch,
        device=requested_device,
        row_indices=rows,
    )
    training_metrics = path_balanced_binary_metrics(
        targets,
        training_prediction,
        clusters,
        reference_probability=reference_probability,
        calibration_bins=int(config.get("calibration_bins", 10)),
    )
    state_dict = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    model.to("cpu")
    return {
        "model": model,
        "model_state_dict": state_dict,
        "normalizer": normalizer,
        "epochs_ran": epochs,
        "validation_based_stopping": False,
        "training_row_count": int(targets.size),
        "training_path_count": int(np.unique(clusters).size),
        "training_metrics": training_metrics,
        "training_predictions": training_prediction.astype(np.float64),
        "reference_probability": reference_probability,
        "history_tail": history_tail[-10:],
        "job_dim": int(batch.job_features.shape[2]),
        "global_dim": int(batch.global_features.shape[1]),
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "determinism": determinism,
    }


def fit_deepsets_fold(
    dataset: Mapping[str, Any],
    *,
    train_mask: Any,
    validation_mask: Any,
    config: Mapping[str, Any],
    device: str,
    seed: int,
) -> dict[str, Any]:
    targets = np.asarray(dataset["outcomes"], dtype=np.float64).reshape(-1)
    clusters = np.asarray(dataset["cluster_ids"], dtype=np.str_).reshape(-1)
    train = np.asarray(train_mask, dtype=bool).reshape(-1)
    validation = np.asarray(validation_mask, dtype=bool).reshape(-1)
    if not (
        train.size == targets.size
        and validation.size == targets.size
        and clusters.size == targets.size
    ):
        raise ValueError("DeepSets targets, paths, and split masks are misaligned")
    if np.any(train & validation) or not np.any(train) or not np.any(validation):
        raise ValueError("DeepSets requires disjoint nonempty train/validation rows")
    if set(clusters[train]).intersection(set(clusters[validation])):
        raise ValueError("DeepSets train/validation paths overlap")
    if np.unique(targets[train]).size < 2:
        raise ValueError("DeepSets training rows require both endpoint outcomes")
    requested_device = str(device)
    determinism = _configure_deterministic_torch()
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    row_indices = np.arange(targets.size, dtype=np.int64)
    train_indices = row_indices[train]
    validation_indices = row_indices[validation]
    normalizer = fit_strict_state_normalizer(dataset, train_indices)
    batch = tensorize_strict_state(dataset, row_indices, normalizer)
    torch.manual_seed(int(seed))
    if requested_device.startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    model = StrictT0DeepSets(
        job_dim=batch.job_features.shape[2],
        global_dim=batch.global_features.shape[1],
        hidden_dim=int(config.get("hidden_dim", 64)),
    ).to(requested_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 0.001)),
        weight_decay=float(config.get("weight_decay", 0.0001)),
    )
    jobs = torch.as_tensor(
        batch.job_features, dtype=torch.float32, device=requested_device
    )
    masks = torch.as_tensor(batch.job_mask, dtype=torch.bool, device=requested_device)
    globals_tensor = torch.as_tensor(
        batch.global_features, dtype=torch.float32, device=requested_device
    )
    target_tensor = torch.as_tensor(
        targets, dtype=torch.float32, device=requested_device
    )
    train_path_weights = equal_path_weights(clusters[train])
    weight_lookup = np.zeros(targets.size, dtype=np.float32)
    weight_lookup[train_indices] = train_path_weights.astype(np.float32)
    weight_tensor = torch.as_tensor(
        weight_lookup, dtype=torch.float32, device=requested_device
    )
    reference_probability = float(
        np.sum(train_path_weights * targets[train]) / np.sum(train_path_weights)
    )
    epochs = max(1, int(config.get("epochs", 120)))
    minimum_epochs = min(epochs, max(1, int(config.get("min_epochs", 20))))
    patience = max(1, int(config.get("patience", 20)))
    batch_size = max(1, int(config.get("batch_size", 512)))
    calibration_bins = max(2, int(config.get("calibration_bins", 10)))
    rng = np.random.default_rng(int(seed) + 901)
    best_metric = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history_tail: list[dict[str, Any]] = []
    for epoch in range(epochs):
        model.train()
        shuffled = train_indices.copy()
        rng.shuffle(shuffled)
        train_loss_sum = 0.0
        train_weight_sum = 0.0
        for start in range(0, shuffled.size, batch_size):
            selected = shuffled[start : start + batch_size]
            index = torch.as_tensor(
                selected, dtype=torch.long, device=requested_device
            )
            prediction = model(jobs[index], masks[index], globals_tensor[index])
            raw_loss = F.binary_cross_entropy(
                prediction, target_tensor[index], reduction="none"
            )
            weights = weight_tensor[index]
            loss = torch.sum(weights * raw_loss) / torch.clamp(
                torch.sum(weights), min=1e-12
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_weight = float(torch.sum(weights).detach().cpu())
            train_loss_sum += float(loss.detach().cpu()) * batch_weight
            train_weight_sum += batch_weight
        validation_prediction = _predict_deepsets(
            model,
            batch,
            device=requested_device,
            row_indices=validation_indices,
        )
        metrics = path_balanced_binary_metrics(
            targets[validation],
            validation_prediction,
            clusters[validation],
            reference_probability=reference_probability,
            calibration_bins=calibration_bins,
        )
        selection_metric = float(metrics["predictive_checkpoint_metric"])
        history_tail.append(
            {
                "epoch": int(epoch),
                "train_loss": float(
                    train_loss_sum / max(train_weight_sum, 1e-12)
                ),
                "validation_selection_metric": selection_metric,
            }
        )
        if epoch + 1 >= minimum_epochs:
            if selection_metric < best_metric - 1e-12:
                best_metric = selection_metric
                best_epoch = int(epoch)
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    if best_state is None:
        best_epoch = int(len(history_tail) - 1)
        best_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
    model.load_state_dict(best_state)
    validation_prediction = _predict_deepsets(
        model,
        batch,
        device=requested_device,
        row_indices=validation_indices,
    )
    validation_metrics = path_balanced_binary_metrics(
        targets[validation],
        validation_prediction,
        clusters[validation],
        reference_probability=reference_probability,
        calibration_bins=calibration_bins,
    )
    model.to("cpu")
    return {
        "model": model,
        "model_state_dict": best_state,
        "normalizer": normalizer,
        "best_epoch": best_epoch,
        "epochs_ran": int(len(history_tail)),
        "best_selection_metric": float(
            validation_metrics["predictive_checkpoint_metric"]
        ),
        "validation_metrics": validation_metrics,
        "validation_predictions": validation_prediction.astype(np.float64),
        "validation_indices": validation_indices,
        "reference_probability": reference_probability,
        "history_tail": history_tail[-10:],
        "job_dim": int(batch.job_features.shape[2]),
        "global_dim": int(batch.global_features.shape[1]),
        "hidden_dim": int(config.get("hidden_dim", 64)),
        "determinism": determinism,
    }
