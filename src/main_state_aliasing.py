"""T0 projection-aliasing estimands, cross-fitting, and conservative claim gate."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import t as student_t

from .doob_tape import DOOB_COMPACT_STATE_SCHEMA
from .path_tape import iter_path_tape_records


DEFAULT_PROJECTION_ALIASING_POLICY: dict[str, Any] = {
    "estimand": "cross_fitted_high_resolution_minus_projected_brier_risk",
    "maximum_practical_brier_excess": 0.0025,
    "root_mean_square_committor_gap_equivalent": 0.05,
    "confidence_level": 0.95,
    "minimum_independent_clusters": 12,
    "cross_fit_folds": 5,
    "ridge_penalty": 0.001,
    "minimum_high_resolution_brier_skill": 0.05,
    "diagnostic_replication_waves": [128, 512, 1600],
    "diagnostic_wave_stopping_rule": (
        "stop_at_first_wave_with_identifiable_high_resolution_adequacy; "
        "otherwise_final_unidentifiable_after_1600"
    ),
    "lumpability_proof_required_for_exact_claim": True,
    "lumpability_proof_artifact_sha256_required": True,
    "uses_confirmation_outcomes": False,
    "unidentifiable_action": "short_trajectory_semigroup",
}


_COMPACT_ROW_FIELDS = (
    "job_id",
    "class_idx",
    "stage_pos",
    "loc_kind",
    "stage_idx",
    "aux_idx",
    "slot_idx",
    "phase_left",
    "flag",
    "ready_time",
)


def _terminal_interface_time(tape: Mapping[str, Any]) -> float | None:
    times = np.asarray(tape.get("doob_interface_t", []), dtype=np.float64).reshape(-1)
    metadata = np.asarray(
        tape.get("doob_interface_mapping_metadata", []),
        dtype=np.str_,
    ).reshape(-1)
    if times.size != metadata.size:
        raise ValueError("T0 interface time/metadata lengths differ")
    terminal_times = []
    for index, raw in enumerate(metadata.tolist()):
        try:
            value = json.loads(str(raw) or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("invalid T0 interface metadata JSON") from exc
        if bool(value.get("terminal_interface", False)):
            terminal_times.append(float(times[index]))
    if len(terminal_times) > 1:
        raise ValueError("path tape contains multiple terminal interfaces")
    return terminal_times[0] if terminal_times else None


def _stable_row_choice(
    candidates: np.ndarray,
    *,
    limit: int,
    seed: int,
    cluster_id: str,
) -> np.ndarray:
    if candidates.size <= limit:
        return np.sort(candidates)
    digest = hashlib.sha256(f"{int(seed)}:{cluster_id}".encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(local_seed)
    return np.sort(rng.choice(candidates, size=limit, replace=False))


def extract_high_resolution_aliasing_rows(
    path_tapes: Any,
    *,
    max_rows_per_path: int = 2,
    seed: int = 20260710,
) -> dict[str, Any]:
    """Materialize nested projected/full-state rows from strict v3 T0 tapes."""

    row_limit = int(max_rows_per_path)
    if row_limit <= 0:
        raise ValueError("max_rows_per_path must be positive")
    selected: list[dict[str, Any]] = []
    projected_names: list[str] | None = None
    state_dimension: int | None = None
    maximum_job_id = -1
    path_count = 0
    for path_index, tape in iter_path_tape_records(path_tapes):
        feature_names = [str(value) for value in tape.get("feature_names", [])]
        if not feature_names:
            raise ValueError("path tape has no projected feature names")
        if projected_names is None:
            projected_names = ["t", *feature_names]
        elif projected_names != ["t", *feature_names]:
            raise ValueError("projected feature order changed across path tapes")
        projected = np.asarray(
            tape.get("slice_features", np.zeros((0, len(feature_names)))),
            dtype=np.float64,
        ).reshape(-1, len(feature_names))
        slice_count = int(projected.shape[0])
        times = np.asarray(
            tape.get("doob_slice_t", np.zeros(slice_count)),
            dtype=np.float64,
        ).reshape(-1)
        state_mask = np.asarray(
            tape.get("doob_state_recorded_mask", np.zeros(slice_count)),
            dtype=np.uint8,
        ).reshape(-1)
        recorded_mask = np.asarray(
            tape.get("doob_recorded_mask", np.zeros(slice_count)),
            dtype=np.uint8,
        ).reshape(-1)
        offsets = np.asarray(
            tape.get("doob_state_offsets", np.zeros(slice_count + 1)),
            dtype=np.int64,
        ).reshape(-1)
        if (
            times.size != slice_count
            or state_mask.size != slice_count
            or recorded_mask.size != slice_count
            or offsets.size != slice_count + 1
        ):
            raise ValueError("T0 state/slice arrays are not aligned")
        terminal_time = _terminal_interface_time(tape)
        candidate_mask = (state_mask == 1) & (recorded_mask == 1)
        if terminal_time is not None:
            candidate_mask &= times < float(terminal_time) - 1e-7
        candidates = np.where(candidate_mask)[0]
        if candidates.size == 0:
            continue
        encoding = str(
            np.asarray(tape.get("doob_state_encoding", "")).reshape(()).item()
        )
        if encoding != DOOB_COMPACT_STATE_SCHEMA:
            raise ValueError(
                "aliasing extraction requires full compact_markov_v2_t0 state tapes"
            )
        design_id = str(tape.get("resource_design_id", ""))
        source_path_id = int(tape.get("split_group_id", path_index))
        cluster_id = (
            f"{design_id}:{source_path_id}" if design_id else str(source_path_id)
        )
        chosen = _stable_row_choice(
            candidates,
            limit=row_limit,
            seed=int(seed),
            cluster_id=cluster_id,
        )
        n_done = np.asarray(tape.get("doob_state_n_done"), dtype=np.float64)
        deadline_snapshot = np.asarray(
            tape.get("doob_state_deadline_snapshot"),
            dtype=np.float64,
        )
        deadline_processed = np.asarray(
            tape.get("doob_state_deadline_processed"),
            dtype=np.float64,
        )
        absorbing = np.asarray(
            tape.get("doob_state_absorbing_failure"),
            dtype=np.uint8,
        ).reshape(-1)
        if n_done.ndim != 2 or n_done.shape[0] != slice_count:
            raise ValueError("T0 n_done rows are missing or misaligned")
        dimension = int(n_done.shape[1])
        if state_dimension is None:
            state_dimension = dimension
        elif state_dimension != dimension:
            raise ValueError("T0 subclass dimension changed across path tapes")
        if (
            deadline_snapshot.shape != n_done.shape
            or deadline_processed.shape != n_done.shape
            or absorbing.size != slice_count
        ):
            raise ValueError("T0 deadline-history rows are missing or misaligned")
        compact_columns = []
        for field in _COMPACT_ROW_FIELDS:
            key = f"doob_state_{field}"
            values = np.asarray(tape.get(key, []))
            compact_columns.append(values)
        total_state_rows = int(offsets[-1])
        if any(column.size != total_state_rows for column in compact_columns):
            raise ValueError("T0 compact-state row columns are not aligned")
        for source_row in chosen.tolist():
            low, high = int(offsets[source_row]), int(offsets[source_row + 1])
            rows = np.column_stack(
                [np.asarray(column[low:high], dtype=np.float64) for column in compact_columns]
            ).reshape(-1, len(_COMPACT_ROW_FIELDS))
            if rows.size:
                job_ids = rows[:, 0].astype(np.int64)
                if np.any(job_ids < 0):
                    raise ValueError("T0 compact state contains a negative job_id")
                maximum_job_id = max(maximum_job_id, int(np.max(job_ids)))
            selected.append(
                {
                    "projected": np.concatenate(
                        [[float(times[source_row])], projected[source_row]]
                    ),
                    "rows": rows,
                    "n_done": n_done[source_row].copy(),
                    "deadline_snapshot": deadline_snapshot[source_row].copy(),
                    "deadline_processed": deadline_processed[source_row].copy(),
                    "absorbing_failure": float(absorbing[source_row]),
                    "outcome": float(bool(tape.get("success", 0.0))),
                    "cluster_id": cluster_id,
                    "source_path_id": source_path_id,
                    "source_row_index": int(source_row),
                }
            )
        path_count += 1
    if not selected or projected_names is None or state_dimension is None:
        raise ValueError("no strict T0 stochastic state rows were available for aliasing")

    maximum_job_count = maximum_job_id + 1
    high_resolution_names = []
    job_fields = ("present", *_COMPACT_ROW_FIELDS[1:])
    for job_id in range(maximum_job_count):
        high_resolution_names.extend(
            f"job_{job_id}_{field}" for field in job_fields
        )
    high_resolution_names.extend(
        f"n_done_{index}" for index in range(state_dimension)
    )
    high_resolution_names.extend(
        f"deadline_snapshot_{index}" for index in range(state_dimension)
    )
    high_resolution_names.extend(
        f"deadline_processed_{index}" for index in range(state_dimension)
    )
    high_resolution_names.append("absorbing_failure")
    high_resolution_rows = []
    for record in selected:
        job_block = np.zeros((maximum_job_count, len(job_fields)), dtype=np.float64)
        for row in record["rows"]:
            job_id = int(row[0])
            job_block[job_id, 0] = 1.0
            job_block[job_id, 1:] = row[1:]
        high_resolution_rows.append(
            np.concatenate(
                [
                    job_block.reshape(-1),
                    record["n_done"],
                    record["deadline_snapshot"],
                    record["deadline_processed"],
                    [record["absorbing_failure"]],
                ]
            )
        )
    return {
        "projected_features": np.vstack(
            [record["projected"] for record in selected]
        ).astype(np.float64),
        "projected_feature_names": list(projected_names),
        "high_resolution_features": np.vstack(high_resolution_rows).astype(
            np.float64
        ),
        "high_resolution_feature_names": high_resolution_names,
        "outcomes": np.asarray(
            [record["outcome"] for record in selected],
            dtype=np.float64,
        ),
        "cluster_ids": np.asarray(
            [record["cluster_id"] for record in selected],
            dtype=np.str_,
        ),
        "source_path_ids": np.asarray(
            [record["source_path_id"] for record in selected],
            dtype=np.int64,
        ),
        "source_row_indices": np.asarray(
            [record["source_row_index"] for record in selected],
            dtype=np.int64,
        ),
        "n_rows": int(len(selected)),
        "n_paths_with_rows": int(path_count),
        "maximum_job_id_plus_one": int(maximum_job_count),
        "subclass_dimension": int(state_dimension),
        "state_schema": DOOB_COMPACT_STATE_SCHEMA,
        "row_sampling_seed": int(seed),
        "max_rows_per_path": int(row_limit),
    }


def hash_aliasing_dataset(dataset: Mapping[str, Any]) -> str:
    """Return a byte-level identity for the ordered aliasing rows."""

    digest = hashlib.sha256()
    for field in (
        "projected_features",
        "high_resolution_features",
        "outcomes",
        "cluster_ids",
        "source_path_ids",
        "source_row_indices",
    ):
        array = np.ascontiguousarray(np.asarray(dataset[field]))
        digest.update(field.encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        if array.dtype.kind in {"U", "S", "O"}:
            for value in array.reshape(-1).tolist():
                encoded = str(value).encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "little"))
                digest.update(encoded)
        else:
            digest.update(array.tobytes())
    for field in ("projected_feature_names", "high_resolution_feature_names"):
        for value in dataset[field]:
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


def _as_probability_vector(values: Sequence[float], *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(f"{name} must lie in [0, 1]")
    return array


def _as_feature_matrix(values: Any, *, rows: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != rows or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional row matrix")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def grouped_projection_aliasing(
    full_state_values: Sequence[float],
    projected_cell_ids: Sequence[Any],
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate E[(h-E[h|Phi])^2] when full-state values are known exactly."""

    values = _as_probability_vector(full_state_values, name="full_state_values")
    cells = np.asarray([str(value) for value in projected_cell_ids], dtype=np.str_)
    if cells.size != values.size:
        raise ValueError("projected_cell_ids must match full_state_values")
    if weights is None:
        normalized_weights = np.full(values.size, 1.0 / values.size, dtype=np.float64)
    else:
        normalized_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if normalized_weights.size != values.size:
            raise ValueError("weights must match full_state_values")
        if not np.all(np.isfinite(normalized_weights)) or np.any(
            normalized_weights < 0.0
        ):
            raise ValueError("weights must be finite and nonnegative")
        total = float(np.sum(normalized_weights))
        if total <= 0.0:
            raise ValueError("weights must have positive total mass")
        normalized_weights = normalized_weights / total

    support = normalized_weights > 0.0
    values = values[support]
    cells = cells[support]
    normalized_weights = normalized_weights[support]

    projected_values = np.zeros(values.size, dtype=np.float64)
    cell_means: dict[str, float] = {}
    aliased_cells = 0
    for cell in np.unique(cells).tolist():
        mask = cells == cell
        mass = float(np.sum(normalized_weights[mask]))
        mean = float(np.sum(normalized_weights[mask] * values[mask]) / mass)
        projected_values[mask] = mean
        cell_means[str(cell)] = mean
        if float(np.max(values[mask]) - np.min(values[mask])) > 1e-12:
            aliased_cells += 1
    excess = float(np.sum(normalized_weights * (values - projected_values) ** 2))
    return {
        "estimand": "exact_grouped_E_full_h_minus_projected_h_squared",
        "aliasing_brier_excess": excess,
        "root_mean_square_committor_gap": float(math.sqrt(max(0.0, excess))),
        "projected_cell_count": int(len(cell_means)),
        "aliased_projected_cell_count": int(aliased_cells),
        "projected_cell_values": cell_means,
        "exact_full_state_values_used": True,
    }


def _ridge_probability_prediction(
    train_features: np.ndarray,
    train_outcomes: np.ndarray,
    test_features: np.ndarray,
    *,
    ridge_penalty: float,
) -> np.ndarray:
    mean = np.mean(train_features, axis=0)
    scale = np.std(train_features, axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    train = (train_features - mean) / scale
    test = (test_features - mean) / scale
    train_design = np.column_stack([np.ones(train.shape[0]), train])
    test_design = np.column_stack([np.ones(test.shape[0]), test])
    penalty = np.eye(train_design.shape[1], dtype=np.float64) * float(ridge_penalty)
    penalty[0, 0] = 0.0
    system = train_design.T @ train_design + penalty
    rhs = train_design.T @ train_outcomes
    try:
        coefficients = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.pinv(system) @ rhs
    return np.clip(test_design @ coefficients, 0.0, 1.0)


def _cluster_robust_mean_interval(
    contributions: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    confidence_level: float,
) -> tuple[float, float, float, float]:
    estimate = float(np.mean(contributions))
    unique_clusters = np.unique(cluster_ids)
    cluster_sums = np.asarray(
        [
            float(np.sum(contributions[cluster_ids == cluster] - estimate))
            for cluster in unique_clusters
        ],
        dtype=np.float64,
    )
    cluster_count = int(unique_clusters.size)
    if cluster_count <= 1:
        return estimate, math.nan, math.nan, math.nan
    variance = (
        cluster_count
        / (cluster_count - 1.0)
        * float(np.sum(cluster_sums**2))
        / float(contributions.size**2)
    )
    standard_error = float(math.sqrt(max(0.0, variance)))
    alpha = 1.0 - float(confidence_level)
    critical = float(student_t.ppf(1.0 - alpha / 2.0, df=cluster_count - 1))
    lower = max(-1.0, estimate - critical * standard_error)
    upper = min(1.0, estimate + critical * standard_error)
    return estimate, standard_error, float(lower), float(upper)


def _unidentifiable(reason: str, *, rows: int, clusters: int) -> dict[str, Any]:
    return {
        "estimand": "cross_fitted_high_resolution_minus_projected_brier_risk",
        "identifiable": False,
        "unidentifiable_reason": str(reason),
        "n_rows": int(rows),
        "n_independent_clusters": int(clusters),
        "exact_lumpability_proved": False,
        "diagnostic_scope": (
            "empirical model-class comparison; not a proof of Markov sufficiency"
        ),
    }


def cross_fitted_brier_aliasing(
    outcomes: Sequence[float],
    projected_features: Any,
    high_resolution_features: Any,
    cluster_ids: Sequence[Any],
    *,
    n_folds: int = 5,
    seed: int = 20260710,
    ridge_penalty: float = 0.001,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Compare nested projected/high-resolution predictors on held-out clusters."""

    y = _as_probability_vector(outcomes, name="outcomes")
    projected = _as_feature_matrix(
        projected_features,
        rows=y.size,
        name="projected_features",
    )
    high_resolution_extra = _as_feature_matrix(
        high_resolution_features,
        rows=y.size,
        name="high_resolution_features",
    )
    clusters = np.asarray([str(value) for value in cluster_ids], dtype=np.str_)
    if clusters.size != y.size:
        raise ValueError("cluster_ids must match outcomes")
    folds = int(n_folds)
    if folds < 2:
        raise ValueError("n_folds must be at least two")
    if not math.isfinite(float(ridge_penalty)) or float(ridge_penalty) <= 0.0:
        raise ValueError("ridge_penalty must be finite and positive")
    confidence = float(confidence_level)
    if not math.isfinite(confidence) or confidence <= 0.0 or confidence >= 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    unique_clusters = np.unique(clusters)
    if unique_clusters.size < folds:
        return _unidentifiable(
            "fewer independent clusters than cross-fit folds",
            rows=y.size,
            clusters=unique_clusters.size,
        )
    if float(np.max(y) - np.min(y)) <= 1e-12:
        return _unidentifiable(
            "continuation outcomes are saturated",
            rows=y.size,
            clusters=unique_clusters.size,
        )

    rng = np.random.default_rng(int(seed))
    shuffled_clusters = unique_clusters.copy()
    rng.shuffle(shuffled_clusters)
    fold_by_cluster = {
        str(cluster): int(index % folds)
        for index, cluster in enumerate(shuffled_clusters.tolist())
    }
    row_fold = np.asarray(
        [fold_by_cluster[str(cluster)] for cluster in clusters.tolist()],
        dtype=np.int16,
    )
    projected_prediction = np.full(y.size, np.nan, dtype=np.float64)
    high_resolution_prediction = np.full(y.size, np.nan, dtype=np.float64)
    climatology_prediction = np.full(y.size, np.nan, dtype=np.float64)
    high_resolution_design = np.column_stack([projected, high_resolution_extra])
    for fold in range(folds):
        test_mask = row_fold == fold
        train_mask = ~test_mask
        if not np.any(test_mask) or not np.any(train_mask):
            return _unidentifiable(
                "cross-fit fold has no train or test rows",
                rows=y.size,
                clusters=unique_clusters.size,
            )
        projected_prediction[test_mask] = _ridge_probability_prediction(
            projected[train_mask],
            y[train_mask],
            projected[test_mask],
            ridge_penalty=float(ridge_penalty),
        )
        high_resolution_prediction[test_mask] = _ridge_probability_prediction(
            high_resolution_design[train_mask],
            y[train_mask],
            high_resolution_design[test_mask],
            ridge_penalty=float(ridge_penalty),
        )
        climatology_prediction[test_mask] = float(np.mean(y[train_mask]))
    if not (
        np.all(np.isfinite(projected_prediction))
        and np.all(np.isfinite(high_resolution_prediction))
        and np.all(np.isfinite(climatology_prediction))
    ):
        return _unidentifiable(
            "cross-fit predictions are incomplete or nonfinite",
            rows=y.size,
            clusters=unique_clusters.size,
        )

    projected_loss = (y - projected_prediction) ** 2
    high_resolution_loss = (y - high_resolution_prediction) ** 2
    climatology_loss = (y - climatology_prediction) ** 2
    paired_improvement = projected_loss - high_resolution_loss
    estimate, standard_error, lower, upper = _cluster_robust_mean_interval(
        paired_improvement,
        clusters,
        confidence_level=confidence,
    )
    projected_brier = float(np.mean(projected_loss))
    high_resolution_brier = float(np.mean(high_resolution_loss))
    climatology_brier = float(np.mean(climatology_loss))
    if climatology_brier <= 1e-15:
        return _unidentifiable(
            "cross-fitted climatology risk is zero",
            rows=y.size,
            clusters=unique_clusters.size,
        )
    return {
        "estimand": "cross_fitted_high_resolution_minus_projected_brier_risk",
        "identifiable": True,
        "n_rows": int(y.size),
        "n_independent_clusters": int(unique_clusters.size),
        "n_folds": folds,
        "fold_by_cluster": fold_by_cluster,
        "projected_feature_dimension": int(projected.shape[1]),
        "high_resolution_extra_dimension": int(high_resolution_extra.shape[1]),
        "projected_brier": projected_brier,
        "high_resolution_brier": high_resolution_brier,
        "cross_fitted_climatology_brier": climatology_brier,
        "projected_brier_skill": float(1.0 - projected_brier / climatology_brier),
        "high_resolution_brier_skill": float(
            1.0 - high_resolution_brier / climatology_brier
        ),
        "brier_risk_difference": estimate,
        "nonnegative_aliasing_proxy": float(max(0.0, estimate)),
        "root_nonnegative_aliasing_proxy": float(math.sqrt(max(0.0, estimate))),
        "brier_risk_difference_cluster_standard_error": standard_error,
        "brier_risk_difference_ci_lower": lower,
        "brier_risk_difference_ci_upper": upper,
        "confidence_level": confidence,
        "mean_squared_prediction_gap": float(
            np.mean((projected_prediction - high_resolution_prediction) ** 2)
        ),
        "ridge_penalty": float(ridge_penalty),
        "exact_lumpability_proved": False,
        "diagnostic_scope": (
            "cross-fitted nested model-class Brier comparison; it approaches the "
            "T0-T3 aliasing estimand only when the high-resolution predictor is adequate"
        ),
    }


def evaluate_projection_aliasing_gate(
    diagnostic: Mapping[str, Any] | None,
    policy: Mapping[str, Any] | None = None,
    *,
    lumpability_proved: bool = False,
    lumpability_proof_sha256: str | None = None,
) -> dict[str, Any]:
    """Resolve empirical/practical and exact mathematical claim permissions."""

    resolved = {**DEFAULT_PROJECTION_ALIASING_POLICY, **dict(policy or {})}
    tolerance = float(resolved["maximum_practical_brier_excess"])
    minimum_clusters = int(resolved["minimum_independent_clusters"])
    minimum_skill = float(resolved["minimum_high_resolution_brier_skill"])
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError("maximum_practical_brier_excess must be finite and nonnegative")
    base = {
        "maximum_practical_brier_excess": tolerance,
        "root_mean_square_committor_gap_equivalent": float(
            resolved["root_mean_square_committor_gap_equivalent"]
        ),
        "minimum_independent_clusters": minimum_clusters,
        "minimum_high_resolution_brier_skill": minimum_skill,
        "empirical_result_can_prove_lumpability": False,
    }

    def blocked(status: str, reason: str) -> dict[str, Any]:
        return {
            **base,
            "status": status,
            "reason": reason,
            "approximate_projected_claim_allowed": False,
            "exact_projected_kbe_allowed": False,
            "recommended_learner": str(resolved["unidentifiable_action"]),
        }

    if bool(lumpability_proved):
        proof_hash = str(lumpability_proof_sha256 or "").lower()
        if len(proof_hash) != 64 or any(
            char not in "0123456789abcdef" for char in proof_hash
        ):
            return blocked(
                "blocked_unidentifiable",
                "lumpability_proved requires a frozen proof-artifact SHA-256",
            )
        return {
            **base,
            "status": "passed_exact_lumpability_proved",
            "reason": "an external mathematical lumpability/interface proof was supplied",
            "lumpability_proof_sha256": proof_hash,
            "approximate_projected_claim_allowed": True,
            "exact_projected_kbe_allowed": True,
            "recommended_learner": "projected_h_with_verified_lumped_operator",
        }

    if not diagnostic or not bool(diagnostic.get("identifiable", False)):
        reason = "aliasing diagnostic is missing or unidentifiable"
        if diagnostic and diagnostic.get("unidentifiable_reason"):
            reason = str(diagnostic["unidentifiable_reason"])
        return blocked("blocked_unidentifiable", reason)
    if str(diagnostic.get("estimand", "")) != str(resolved["estimand"]):
        return blocked(
            "blocked_unidentifiable",
            "aliasing diagnostic estimand does not match the preregistered estimand",
        )
    diagnostic_confidence = float(diagnostic.get("confidence_level", math.nan))
    required_confidence = float(resolved["confidence_level"])
    if (
        not math.isfinite(diagnostic_confidence)
        or diagnostic_confidence + 1e-12 < required_confidence
    ):
        return blocked(
            "blocked_unidentifiable",
            "aliasing diagnostic confidence is below the preregistered level",
        )
    if int(diagnostic.get("n_independent_clusters", 0)) < minimum_clusters:
        return blocked(
            "blocked_unidentifiable",
            "too few independent clusters for the preregistered gate",
        )
    skill = float(diagnostic.get("high_resolution_brier_skill", math.nan))
    if not math.isfinite(skill) or skill < minimum_skill:
        return blocked(
            "blocked_unidentifiable",
            "high-resolution continuation predictor failed the adequacy gate",
        )
    lower = float(diagnostic.get("brier_risk_difference_ci_lower", math.nan))
    upper = float(diagnostic.get("brier_risk_difference_ci_upper", math.nan))
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        return blocked(
            "blocked_unidentifiable",
            "aliasing confidence interval is absent, nonfinite, or reversed",
        )
    if lower > tolerance:
        return blocked(
            "blocked_aliasing_detected",
            "the confidence interval lies above the practical aliasing tolerance",
        )
    if upper > tolerance:
        return blocked(
            "blocked_aliasing_not_ruled_out",
            "the confidence interval does not rule out practically material aliasing",
        )
    return {
        **base,
        "status": "passed_empirical_practical_sufficiency",
        "reason": (
            "the empirical upper confidence bound is within the practical tolerance; "
            "this is not an exact lumpability proof"
        ),
        "approximate_projected_claim_allowed": True,
        "exact_projected_kbe_allowed": False,
        "recommended_learner": "projected_h_with_aliasing_limitation",
    }
