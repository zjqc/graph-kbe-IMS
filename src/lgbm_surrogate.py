"""
LightGBM surrogate for Doob potential scoring.
Drop-in replacement for GNN-based V_theta scoring in doob_action_exact.py.

Usage:
    from src.lgbm_surrogate import LGBMSurrogateEvaluator
    evaluator = LGBMSurrogateEvaluator.from_artifact_dir("experiments/results/X1_stacking")
    score = evaluator.score_state(feature_vec)   # returns V(x) scalar
    delta = evaluator.compute_generator_delta(features_before, features_after, rate, dt)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_JOBLIB_AVAILABLE = False
try:
    import joblib
    _JOBLIB_AVAILABLE = True
except ImportError:
    pass


class LGBMSurrogateEvaluator:
    def __init__(
        self,
        lgbm_model,
        mlp_model,
        mlp_norm: dict,
        meta_weights: dict,
        isotonic,
        feat_names: list[str],
        mode: str = "path",
    ):
        self._lgbm = lgbm_model
        self._mlp = mlp_model
        self._mu = np.asarray(mlp_norm["mu"], dtype=np.float32) if mlp_model is not None else None
        self._sd = np.asarray(mlp_norm["sd"], dtype=np.float32) if mlp_model is not None else None
        self._w_lgbm = float(meta_weights.get("w_lgbm", 1.0))
        self._w_mlp = float(meta_weights.get("w_mlp", 0.0))
        self._iso = isotonic
        self._feat_names = feat_names
        self._mode = mode

    @property
    def feature_names(self) -> list[str]:
        return list(self._feat_names)

    @property
    def mode(self) -> str:
        return str(self._mode)

    @classmethod
    def from_artifact_dir(cls, artifact_dir: str) -> "LGBMSurrogateEvaluator":
        if not _JOBLIB_AVAILABLE:
            raise RuntimeError("joblib required: pip install joblib")
        d = Path(artifact_dir)
        for candidate in ("lgbm_slice_auc.pkl", "lgbm_slice_model.pkl", "lgbm_base.pkl", "lgbm_model.pkl"):
            if (d / candidate).exists():
                lgbm = joblib.load(d / candidate)
                break
        else:
            raise FileNotFoundError(f"No LightGBM model found in {d}")
        mlp = None
        mlp_norm = {"mu": np.zeros(1), "sd": np.ones(1)}
        meta_weights = {"w_lgbm": 1.0, "w_mlp": 0.0}
        if (d / "mlp_base.pt").exists():
            mlp = joblib.load(d / "mlp_base.pt")
            mlp_norm = joblib.load(d / "mlp_norm.pkl")
            meta_weights = joblib.load(d / "meta_weights.pkl")
        iso = joblib.load(d / "isotonic.pkl") if (d / "isotonic.pkl").exists() else joblib.load(d / "isotonic_calibrator.pkl")
        feat_names = joblib.load(d / "feature_names.pkl")
        mode = joblib.load(d / "mode.pkl") if (d / "mode.pkl").exists() else "path"
        return cls(lgbm, mlp, mlp_norm, meta_weights, iso, feat_names, mode)

    def predict_raw(self, X: Any) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        if hasattr(self._lgbm, 'predict_proba'):
            lgbm_pred = self._lgbm.predict_proba(X)[:, 1]
        else:
            lgbm_pred = self._lgbm.predict(X)
        if self._mlp is not None and self._w_mlp > 0:
            import torch
            Xn = (torch.from_numpy(X_arr) - torch.from_numpy(self._mu)) / torch.from_numpy(self._sd)
            with torch.no_grad():
                mlp_pred = self._mlp(Xn).squeeze().numpy()
            return self._w_lgbm * lgbm_pred + self._w_mlp * mlp_pred
        return lgbm_pred

    def predict_calibrated(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        return self._iso.predict(raw)

    def score_path_features(self, path_feature_dict: dict[str, float]) -> float:
        x = np.array([[path_feature_dict.get(f, 0.0) for f in self._feat_names]], dtype=np.float32)
        return float(self.predict_calibrated(x)[0])

    def score_feature_matrix(self, X: np.ndarray) -> np.ndarray:
        return self.predict_calibrated(X)

    def score_path_frame(self, path_frame: Any) -> np.ndarray:
        feature_frame = path_frame.reindex(columns=self._feat_names, fill_value=0.0).astype(np.float32)
        return self.predict_calibrated(feature_frame)

    def score_slice_frame(self, slice_frame: Any) -> np.ndarray:
        feature_frame = slice_frame.copy()
        rename = {f"x_{name}": name for name in self._feat_names if f"x_{name}" in feature_frame.columns}
        feature_frame = feature_frame.rename(columns=rename)
        feature_frame = feature_frame.reindex(columns=self._feat_names, fill_value=0.0).astype(np.float32)
        return self.predict_calibrated(feature_frame)

    @classmethod
    def build_path_feature_vector(cls, path_slice_features: np.ndarray, feat_names: list[str]) -> dict[str, float]:
        from experiments.scripts.feature_engineering import build_path_features
        import pandas as pd
        row_dicts = []
        for i, row in enumerate(path_slice_features):
            d = {"path_id": 0, "slice_t": float(i), "dt": 1.0,
                 "shortfall": 0.0, "success": 1.0, "lateness": 0.0}
            for j, fn in enumerate(feat_names):
                d[f"x_{fn}"] = float(row[j])
            row_dicts.append(d)
        df = pd.DataFrame(row_dicts)
        path_df = build_path_features(df)
        out_feat_names = [c for c in path_df.columns
                         if c not in ("path_id", "shortfall", "success", "lateness", "n_slices", "horizon")]
        return {k: float(path_df[k].iloc[0]) for k in out_feat_names if k in path_df.columns}


def _as_list(path_tapes: Any) -> list[Any]:
    if path_tapes is None:
        return []
    if isinstance(path_tapes, (list, tuple)):
        return list(path_tapes)
    return [path_tapes]


def path_tapes_to_slice_frame(path_tapes: Any, *, max_paths: int = 0, max_slices: int = 0):
    """Convert recorded path tapes into the parquet-like slice feature frame.

    The experiment artifacts were trained on columns named `x_<feature>`.  Main
    case path tapes store the same physical feature names in compact arrays, so
    this adapter gives the surrogate a stable input format without requiring a
    parquet export in the main pipeline.
    """

    import pandas as pd

    from .path_tape import iter_path_tape_records

    rows: list[dict[str, float]] = []
    try:
        records = iter_path_tape_records(path_tapes)
    except TypeError:
        records = enumerate(_as_list(path_tapes))
    used_paths = 0
    for pid, tape in records:
        if max_paths > 0 and used_paths >= max_paths:
            break
        if not isinstance(tape, dict):
            continue
        if "slice_features" in tape:
            names = [str(x) for x in tape.get("feature_names", [])]
            X = np.asarray(tape.get("slice_features", []), dtype=np.float32)
            if X.ndim != 2 or not names:
                continue
            n = min(int(X.shape[0]), len(tape.get("slice_t", [0.0] * int(X.shape[0]))))
            t = list(tape.get("slice_t", range(n)))
            dt = list(tape.get("slice_dt", tape.get("dt", [1.0] * n)))
            shortfall = float(tape.get("shortfall", 0.0))
            success = float(tape.get("success", 1.0))
            lateness = float(tape.get("lateness", 0.0))
            for i in range(n):
                row: dict[str, float] = {
                    "path_id": float(pid),
                    "slice_id": float(i),
                    "slice_t": float(t[i]) if i < len(t) else float(i),
                    "dt": float(dt[i]) if i < len(dt) else 1.0,
                    "shortfall": shortfall,
                    "success": success,
                    "lateness": lateness,
                    "n_enabled": float(tape.get("n_enabled", 0.0)),
                    "enabled_rate_mean": float(tape.get("enabled_rate_mean", 0.0)),
                    "enabled_rate_max": float(tape.get("enabled_rate_max", 0.0)),
                    "realized_rate": float(tape.get("realized_rate", 0.0)),
                }
                for j, name in enumerate(names[: X.shape[1]]):
                    row[f"x_{name}"] = float(X[i, j])
                rows.append(row)
                if max_slices > 0 and len(rows) >= max_slices:
                    break
            used_paths += 1
            if max_slices > 0 and len(rows) >= max_slices:
                break
            continue
        feat_keys = [str(k) for k in tape.keys() if str(k).startswith("x_")]
        if not feat_keys:
            continue
        n = max(len(tape.get(feat_keys[0], [])), 0)
        for i in range(n):
            row = {
                "path_id": float(pid),
                "slice_id": float(i),
                "slice_t": float(tape.get("slice_t", [i] * n)[i]) if i < len(tape.get("slice_t", [])) else float(i),
                "dt": float(tape.get("dt", tape.get("slice_dt", [1.0] * n))[i]) if i < len(tape.get("dt", tape.get("slice_dt", []))) else 1.0,
                "shortfall": float(tape.get("shortfall", 0.0)),
                "success": float(tape.get("success", 1.0)),
                "lateness": float(tape.get("lateness", 0.0)),
                "n_enabled": float(tape.get("n_enabled", 0.0)),
                "enabled_rate_mean": float(tape.get("enabled_rate_mean", 0.0)),
                "enabled_rate_max": float(tape.get("enabled_rate_max", 0.0)),
                "realized_rate": float(tape.get("realized_rate", 0.0)),
            }
            for k in feat_keys:
                vals = tape.get(k, [])
                row[k] = float(vals[i]) if i < len(vals) else 0.0
            rows.append(row)
            if max_slices > 0 and len(rows) >= max_slices:
                break
        used_paths += 1
        if max_slices > 0 and len(rows) >= max_slices:
            break
    return pd.DataFrame(rows)


def _cap_scale(base: float, add: float) -> float:
    base = max(float(base), 1.0)
    add = max(float(add), 0.0)
    return float(base / (base + add)) if add > 0.0 else 1.0


def _scale_columns(frame: Any, columns: list[str], factor: float) -> None:
    for col in columns:
        if col in frame.columns:
            frame[col] = np.clip(frame[col].astype(float) * float(factor), 0.0, None)


def apply_capacity_action_perturbation(slice_frame: Any, apply: dict[str, Any], cfg: dict[str, Any]):
    """Apply a conservative feature-level approximation of a capacity action."""

    out = slice_frame.copy()
    resources = dict(cfg.get("resources", {}) or {})
    machines = dict(resources.get("machines_per_stage", {}) or {})
    bin_cap = dict(resources.get("buffer_in_capacity", {}) or {})
    bout_cap = dict(resources.get("buffer_out_capacity", {}) or {})
    agv_count = float(resources.get("agv_count", 1) or 1)

    for stage, add in dict(apply.get("machines_per_stage", {}) or {}).items():
        factor = _cap_scale(float(machines.get(str(stage), 1)), float(add))
        _scale_columns(
            out,
            [
                f"x_dyn_stage_load@{stage}",
                f"x_busy_frac@{stage}",
                f"x_rem_proc_work_min@{stage}",
                f"x_block_flag@{stage}",
                f"x_starve_flag@{stage}",
            ],
            factor,
        )
    for stage, add in dict(apply.get("buffer_in_capacity", {}) or {}).items():
        factor = _cap_scale(float(bin_cap.get(str(stage), 1)), float(add))
        _scale_columns(
            out,
            [
                f"x_qin_frac@{stage}",
                f"x_qin_overflow@{stage}",
                f"x_starve_flag@{stage}",
                f"x_block_flag@{stage}",
            ],
            factor,
        )
    for stage, add in dict(apply.get("buffer_out_capacity", {}) or {}).items():
        factor = _cap_scale(float(bout_cap.get(str(stage), 1)), float(add))
        _scale_columns(
            out,
            [
                f"x_qout_frac@{stage}",
                f"x_qout_overflow@{stage}",
                f"x_block_flag@{stage}",
            ],
            factor,
        )
    if int(apply.get("agv_count", 0) or 0) > 0:
        factor = _cap_scale(agv_count, float(apply.get("agv_count", 0)))
        agv_cols = [c for c in out.columns if c.startswith("x_dyn_transport_load@") or c.startswith("x_segment_busy@")]
        agv_cols.extend(["x_agv_busy_frac"])
        _scale_columns(out, agv_cols, factor)
    return out


def _score_frame(evaluator: Any, slice_frame: Any) -> np.ndarray:
    mode = str(getattr(evaluator, "mode", "path"))
    if mode == "slice":
        return np.asarray(evaluator.score_slice_frame(slice_frame), dtype=float)
    from experiments.scripts.feature_engineering import build_path_features

    path_frame = build_path_features(slice_frame)
    if hasattr(evaluator, "score_path_frame"):
        return np.asarray(evaluator.score_path_frame(path_frame), dtype=float)
    names = list(getattr(evaluator, "feature_names", []))
    X = path_frame.reindex(columns=names, fill_value=0.0).values.astype(np.float32)
    return np.asarray(evaluator.predict_calibrated(X), dtype=float)


def score_lgbm_action_risk_reductions(
    path_tapes: Any,
    cfg: dict[str, Any],
    actions: list[dict[str, Any]],
    *,
    evaluator: Any | None = None,
    artifact_dir: str | None = None,
) -> dict[str, Any]:
    """Score candidate actions by surrogate-predicted risk reduction."""

    from .design_utils import canonical_action_key, resolve_action_cost

    surrogate_cfg = dict(cfg.get("lgbm_surrogate", {}) or {})
    if evaluator is None:
        artifact_dir = artifact_dir or str(surrogate_cfg.get("artifact_dir", "experiments/results/X1_lgbm_10k"))
        p = Path(artifact_dir)
        if not p.exists():
            p = Path(__file__).resolve().parents[1] / artifact_dir
        evaluator = LGBMSurrogateEvaluator.from_artifact_dir(str(p))
        artifact_dir = str(p)

    max_paths = int(surrogate_cfg.get("max_score_paths", 0) or 0)
    max_slices = int(surrogate_cfg.get("max_score_slices", 0) or 0)
    frame = path_tapes_to_slice_frame(path_tapes, max_paths=max_paths, max_slices=max_slices)
    if frame.empty:
        return {"available": False, "reason": "empty_or_unusable_path_tapes", "action_scores": {}}

    baseline_scores = _score_frame(evaluator, frame)
    baseline_mean = float(np.mean(baseline_scores)) if baseline_scores.size else 0.0
    out: dict[str, Any] = {
        "available": True,
        "model": "lgbm_surrogate",
        "mode": str(getattr(evaluator, "mode", "path")),
        "artifact_dir": artifact_dir,
        "baseline_risk_mean": baseline_mean,
        "baseline_risk_p95": float(np.quantile(baseline_scores, 0.95)) if baseline_scores.size else 0.0,
        "n_slices": int(len(frame)),
        "n_paths": int(frame["path_id"].nunique()) if "path_id" in frame.columns else 0,
        "score_path_cap": max_paths,
        "score_slice_cap": max_slices,
        "action_scores": {},
    }
    for action in actions:
        apply = dict(action.get("apply", {}) or {})
        if not apply:
            action_mean = baseline_mean
            reduction = 0.0
        else:
            perturbed = apply_capacity_action_perturbation(frame, apply, cfg)
            action_scores = _score_frame(evaluator, perturbed)
            action_mean = float(np.mean(action_scores)) if action_scores.size else baseline_mean
            reduction = float(baseline_mean - action_mean)
        cost = float(action.get("cost", resolve_action_cost(apply, cfg)))
        score = float(max(0.0, reduction))
        key = str(canonical_action_key(apply))
        out["action_scores"][key] = {
            "name": str(action.get("name", key)),
            "apply": apply,
            "cost": cost,
            "risk_baseline_mean": baseline_mean,
            "risk_action_mean": action_mean,
            "risk_reduction_mean": reduction,
            "score": score,
            "score_per_cost": float(score / (cost + 1e-9)),
        }
    return out
