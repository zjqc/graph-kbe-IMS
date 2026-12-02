"""自动工况发现与 GPU/CPU 加速工具。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import heapq
import math
import time

import numpy as np

from .case_3x4_delta5 import DBNParams
from .gpu_accel import select_compute_device, torch
from .regime_features import build_auto_regime_feature_order


@dataclass
class RegimeDiscoveryResult:
    feature_names: list[str]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    medoid_indices: np.ndarray
    medoid_centers_std: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    objective: float
    chosen_k: int
    score_table: list[dict[str, float]]
    regime_names: list[str]
    device: str
    timing: dict[str, float]
    diagnostics: dict[str, Any]


@dataclass
class CandidatePartition:
    feature_names: list[str]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    medoid_centers_std: np.ndarray
    regime_names: list[str]
    objective: float
    norm_objective: float
    k: int
    seed: int
    diagnostics: dict[str, Any]


def assign_regime_from_features(features: np.ndarray, mean: np.ndarray, std: np.ndarray, centers_std: np.ndarray) -> int:
    x = np.asarray(features, dtype=float)
    x_std = (x - mean) / std
    d2 = np.sum((centers_std - x_std[None, :]) ** 2, axis=1)
    return int(np.argmin(d2))


def align_features_to_partition(
    features: np.ndarray,
    feature_names: list[str],
    partition: CandidatePartition,
    *,
    structural_summary: dict[str, Any] | None = None,
    failure_geometry_cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    x = np.asarray(features, dtype=float).reshape(-1)
    src_names = [str(name) for name in feature_names]
    if x.size != len(src_names):
        raise ValueError(
            f"feature vector length {x.size} does not match feature_names length {len(src_names)}"
        )
    target_names = list(partition.feature_names)
    if x.size == len(target_names) and src_names == target_names:
        return x

    src_idx = {name: i for i, name in enumerate(src_names)}
    fg_values: dict[str, float] = {}
    missing_names = [name for name in target_names if name not in src_idx]
    if missing_names and structural_summary and any(name.startswith("fg_") for name in missing_names):
        from .failure_geometry import derive_failure_geometry_vector

        fg_values = derive_failure_geometry_vector(
            x,
            src_names,
            structural_summary,
            failure_geometry_cfg,
        )

    aligned = np.zeros(len(target_names), dtype=float)
    unresolved = []
    for i, name in enumerate(target_names):
        j = src_idx.get(name)
        if j is not None:
            aligned[i] = x[j]
            continue
        v = fg_values.get(name)
        if v is not None:
            aligned[i] = float(v)
            continue
        unresolved.append(name)
    if unresolved:
        preview = ", ".join(unresolved[:5])
        suffix = " ..." if len(unresolved) > 5 else ""
        raise ValueError(
            f"cannot align regime features to partition; missing features: {preview}{suffix}"
        )
    return aligned


def assign_regime_from_named_features(
    features: np.ndarray,
    feature_names: list[str],
    partition: CandidatePartition,
    *,
    structural_summary: dict[str, Any] | None = None,
    failure_geometry_cfg: dict[str, Any] | None = None,
) -> int:
    x_aligned = align_features_to_partition(
        features,
        feature_names,
        partition,
        structural_summary=structural_summary,
        failure_geometry_cfg=failure_geometry_cfg,
    )
    return assign_regime_from_features(
        x_aligned,
        partition.feature_mean,
        partition.feature_std,
        partition.medoid_centers_std,
    )


def build_partition_assign_fn(partition: CandidatePartition):
    def _assign(features: np.ndarray) -> int:
        return assign_regime_from_features(features, partition.feature_mean, partition.feature_std, partition.medoid_centers_std)
    return _assign


def discover_regime_candidates(
    X: np.ndarray,
    w: np.ndarray,
    feature_names: list[str],
    *,
    k_min: int,
    k_max: int,
    max_points: int,
    seed: int,
    compute_device: str = "auto",
    max_iter: int = 20,
    restarts_per_k: int = 1,
    verbose: bool = True,
) -> tuple[list[CandidatePartition], dict[str, Any]]:
    """生成候选分块，而不在此处决定最优 K。

    旧版 auto-regime 直接用 distortion + penalty 选 k；
    第一阶段改造中，这里仅负责基于状态几何产生候选分块，
    真正的优选由 pathspace gap-selection 在路径库上完成。
    """
    if X.size == 0:
        raise ValueError("自动工况候选生成失败：状态样本为空。")
    rng = np.random.default_rng(int(seed))
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    # 先用全量 state bank 计算加权均值/方差，再对子样本做候选生成。
    # 否则标准化本身会随着 3600 个子样本波动，导致相同 k 下不同初始化/不同运行的
    # objective 和最终 medoid 额外抖动，并把这种抖动带到后续全路径 slice 的 regime 指派中。
    mu, sd = _weighted_mean_std(X, w)
    X_sub, w_sub, idx = _subsample_weighted(X, w, max_points=max_points, rng=rng)
    X_std = (X_sub - mu[None, :]) / sd[None, :]
    device = select_compute_device(compute_device)
    candidates: list[CandidatePartition] = []
    score_table: list[dict[str, float]] = []
    if verbose:
        print(f"[AutoRegime] candidate generation snapshots total={X.shape[0]} used={X_sub.shape[0]} device={device}")
    for k in range(int(k_min), int(k_max) + 1):
        best = None
        for r in range(max(1, int(restarts_per_k))):
            restart_seed = int(seed + 1009 * k + 37 * r)
            medoids, labels, obj, diagnostics = _weighted_kmedoids(
                X_std, w_sub, k,
                seed=restart_seed,
                device=device,
                max_iter=max_iter,
                verbose=verbose,
            )
            norm_obj = obj / max(float(np.sum(w_sub)), 1e-12)
            cand = CandidatePartition(
                feature_names=list(feature_names),
                feature_mean=mu.copy(),
                feature_std=sd.copy(),
                medoid_centers_std=X_std[medoids].copy(),
                regime_names=[f"regime_{i+1}" for i in range(k)],
                objective=float(obj),
                norm_objective=float(norm_obj),
                k=int(k),
                seed=restart_seed,
                diagnostics={
                    "subsample_size": int(X_sub.shape[0]),
                    "total_snapshot_count": int(X.shape[0]),
                    "labels": labels,
                    "medoid_indices_subsample": medoids,
                    "medoid_indices_original": idx[medoids],
                    **diagnostics,
                },
            )
            if best is None or cand.objective < best.objective:
                best = cand
        assert best is not None
        score_table.append({"k": float(best.k), "objective": float(best.objective), "norm_objective": float(best.norm_objective)})
        candidates.append(best)
    return candidates, {"device": device, "score_table": score_table, "subsample_size": int(X_sub.shape[0]), "total_snapshot_count": int(X.shape[0])}


def _weighted_mean_std(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(w, dtype=float)
    w = np.maximum(w, 1e-12)
    w = w / w.sum()
    mu = np.sum(X * w[:, None], axis=0)
    var = np.sum(((X - mu[None, :]) ** 2) * w[:, None], axis=0)
    sd = np.sqrt(np.maximum(var, 1e-12))
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def _subsample_weighted(X: np.ndarray, w: np.ndarray, max_points: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = X.shape[0]
    if n <= max_points:
        idx = np.arange(n, dtype=int)
        return X, w, idx
    probs = np.maximum(w, 1e-12)
    probs = probs / probs.sum()
    idx = rng.choice(n, size=int(max_points), replace=False, p=probs)
    idx.sort()
    return X[idx], w[idx], idx


def _pairwise_sqdist_torch(X: np.ndarray, device: str) -> np.ndarray:
    if torch is None:
        Y = X[:, None, :] - X[None, :, :]
        return np.sum(Y * Y, axis=2)
    xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    dist = torch.cdist(xt, xt, p=2) ** 2
    return dist.detach().cpu().numpy()


def _weighted_kmedoids_gpu(
    X_std: np.ndarray,
    w: np.ndarray,
    k: int,
    *,
    seed: int,
    device: str,
    max_iter: int,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    assert torch is not None
    rng = np.random.default_rng(int(seed))
    n = X_std.shape[0]
    device_t = torch.device(device)
    xt = torch.as_tensor(X_std, dtype=torch.float32, device=device_t)
    wt = torch.as_tensor(np.asarray(w, dtype=float), dtype=torch.float32, device=device_t)
    D = torch.cdist(xt, xt, p=2) ** 2
    medoids = torch.empty(k, dtype=torch.long, device=device_t)
    probs = np.maximum(w, 1e-12) / np.maximum(np.sum(w), 1e-12)
    chosen: set[int] = set()
    first = int(rng.choice(n, p=probs))
    medoids[0] = first
    chosen.add(first)
    min_dist = D[:, medoids[0]].clone()
    arange_n = torch.arange(n, device=device_t)
    last_obj: float | None = None
    history: list[float] = []
    for j in range(1, k):
        score = torch.clamp(min_dist, min=1e-12) * torch.clamp(wt, min=1e-12)
        if chosen:
            score[torch.as_tensor(sorted(chosen), dtype=torch.long, device=device_t)] = 0.0
        score_sum = torch.clamp(score.sum(), min=1e-12)
        score = score / score_sum
        nxt = int(rng.choice(n, p=score.detach().cpu().numpy()))
        if nxt in chosen:
            # 数值退化时，退回到当前最远且未被选中的样本
            residual = torch.minimum(min_dist, torch.full_like(min_dist, float('inf')))
            if chosen:
                residual[torch.as_tensor(sorted(chosen), dtype=torch.long, device=device_t)] = -1.0
            nxt = int(torch.argmax(residual).item())
        medoids[j] = nxt
        chosen.add(nxt)
        min_dist = torch.minimum(min_dist, D[:, medoids[j]])
    for it in range(max_iter):
        dist_to_med = D[:, medoids]
        labels = torch.argmin(dist_to_med, dim=1)
        obj = float(torch.sum(wt * dist_to_med[arange_n, labels]).item())
        history.append(obj)
        if verbose:
            print(f"[AutoRegime] k={k:02d} iter={it+1:02d}/{max_iter:02d} objective={obj:.6f}")
        if last_obj is not None and abs(last_obj - obj) <= 1e-8 * max(1.0, abs(last_obj)):
            break
        last_obj = obj
        changed = False
        for m in range(k):
            members = torch.nonzero(labels == m, as_tuple=False).flatten()
            if members.numel() == 0:
                residual = torch.min(D[:, medoids], dim=1).values
                score = residual * torch.clamp(wt, min=1e-12)
                score[medoids] = -1.0
                repl = int(torch.argmax(score).item())
                if repl != int(medoids[m].item()):
                    medoids[m] = repl
                    changed = True
                continue
            subD = D.index_select(0, members).index_select(1, members)
            costs = torch.matmul(subD.transpose(0, 1), wt.index_select(0, members))
            best_local = int(members[int(torch.argmin(costs).item())].item())
            if best_local != int(medoids[m].item()):
                medoids[m] = best_local
                changed = True
        if not changed and it >= 1:
            dist_to_med = D[:, medoids]
            labels = torch.argmin(dist_to_med, dim=1)
            obj = float(torch.sum(wt * dist_to_med[arange_n, labels]).item())
            history.append(obj)
            break
    dist_to_med = D[:, medoids]
    labels = torch.argmin(dist_to_med, dim=1)
    obj = float(torch.sum(wt * dist_to_med[arange_n, labels]).item())
    labels_np = labels.detach().cpu().numpy()
    diagnostics = {
        "history": [float(v) for v in history],
        "cluster_weight": [float(np.sum(w[labels_np == m])) for m in range(k)],
        "cluster_size": [int(np.sum(labels_np == m)) for m in range(k)],
    }
    return medoids.detach().cpu().numpy(), labels_np, obj, diagnostics


def _weighted_kmedoids_cpu(
    X_std: np.ndarray,
    w: np.ndarray,
    k: int,
    *,
    seed: int,
    device: str,
    max_iter: int,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    rng = np.random.default_rng(int(seed))
    n = X_std.shape[0]
    D = _pairwise_sqdist_torch(X_std, device=device)
    medoids = np.empty(k, dtype=int)
    probs = np.maximum(w, 1e-12) / np.maximum(np.sum(w), 1e-12)
    chosen: set[int] = set()
    medoids[0] = int(rng.choice(n, p=probs))
    chosen.add(int(medoids[0]))
    min_dist = D[:, medoids[0]].copy()
    for j in range(1, k):
        score = np.maximum(min_dist, 1e-12) * np.maximum(w, 1e-12)
        if chosen:
            score[np.array(sorted(chosen), dtype=int)] = 0.0
        score_sum = float(score.sum())
        if score_sum <= 0.0:
            residual = min_dist.copy()
            residual[np.array(sorted(chosen), dtype=int)] = -1.0
            nxt = int(np.argmax(residual))
        else:
            score = score / score_sum
            nxt = int(rng.choice(n, p=score))
            if nxt in chosen:
                residual = min_dist.copy()
                residual[np.array(sorted(chosen), dtype=int)] = -1.0
                nxt = int(np.argmax(residual))
        medoids[j] = nxt
        chosen.add(nxt)
        min_dist = np.minimum(min_dist, D[:, medoids[j]])
    last_obj: float | None = None
    history: list[float] = []
    for it in range(max_iter):
        dist_to_med = D[:, medoids]
        labels = np.argmin(dist_to_med, axis=1)
        obj = float(np.sum(w * dist_to_med[np.arange(n), labels]))
        history.append(obj)
        if verbose:
            print(f"[AutoRegime] k={k:02d} iter={it+1:02d}/{max_iter:02d} objective={obj:.6f}")
        if last_obj is not None and abs(last_obj - obj) <= 1e-8 * max(1.0, abs(last_obj)):
            break
        last_obj = obj
        changed = False
        for m in range(k):
            members = np.where(labels == m)[0]
            if members.size == 0:
                residual = np.min(D[:, medoids], axis=1)
                score = residual * np.maximum(w, 1e-12)
                score[medoids] = -1.0
                repl = int(np.argmax(score))
                if repl != medoids[m]:
                    medoids[m] = repl
                    changed = True
                continue
            subD = D[np.ix_(members, members)]
            costs = subD.T @ w[members]
            best_local = int(members[int(np.argmin(costs))])
            if best_local != medoids[m]:
                medoids[m] = best_local
                changed = True
        if not changed and it >= 1:
            dist_to_med = D[:, medoids]
            labels = np.argmin(dist_to_med, axis=1)
            obj = float(np.sum(w * dist_to_med[np.arange(n), labels]))
            history.append(obj)
            break
    dist_to_med = D[:, medoids]
    labels = np.argmin(dist_to_med, axis=1)
    obj = float(np.sum(w * dist_to_med[np.arange(n), labels]))
    diagnostics = {
        "history": [float(v) for v in history],
        "cluster_weight": [float(np.sum(w[labels == m])) for m in range(k)],
        "cluster_size": [int(np.sum(labels == m)) for m in range(k)],
    }
    return medoids, labels, obj, diagnostics


def _weighted_kmedoids(X_std: np.ndarray, w: np.ndarray, k: int, *, seed: int, device: str, max_iter: int, verbose: bool = True) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    if torch is not None and str(device).startswith("cuda"):
        return _weighted_kmedoids_gpu(X_std, w, k, seed=seed, device=device, max_iter=max_iter, verbose=verbose)
    return _weighted_kmedoids_cpu(X_std, w, k, seed=seed, device=device, max_iter=max_iter, verbose=verbose)


def _score_regime_count(X_std: np.ndarray, w: np.ndarray, *, k_min: int, k_max: int, penalty: float, seed: int, device: str, max_iter: int, verbose: bool = True) -> tuple[int, dict[int, Any]]:
    table: dict[int, Any] = {}
    best_k = k_min
    best_score = math.inf
    for k in range(k_min, k_max + 1):
        medoids, labels, obj, diagnostics = _weighted_kmedoids(X_std, w, k, seed=seed + 101 * k, device=device, max_iter=max_iter, verbose=verbose)
        norm_obj = obj / max(float(np.sum(w)), 1e-12)
        score = norm_obj + penalty * k
        table[k] = {"medoids": medoids, "labels": labels, "objective": obj, "norm_objective": norm_obj, "score": score, "diagnostics": diagnostics}
        if verbose:
            print(f"[AutoRegime] k={k:02d} norm_obj={norm_obj:.6f} score={score:.6f}")
        if score < best_score:
            best_score = score
            best_k = k
    return best_k, table


def discover_regimes(X: np.ndarray, w: np.ndarray, feature_names: list[str], *, k_min: int, k_max: int, penalty: float, max_points: int, seed: int, compute_device: str = "auto", max_iter: int = 20, verbose: bool = True) -> RegimeDiscoveryResult:
    t0 = time.perf_counter()
    if X.size == 0:
        raise ValueError("自动工况发现失败：状态样本为空。")
    rng = np.random.default_rng(int(seed))
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    mu, sd = _weighted_mean_std(X, w)
    X_sub, w_sub, idx = _subsample_weighted(X, w, max_points=max_points, rng=rng)
    if verbose:
        print(f"[AutoRegime] snapshots total={X.shape[0]} used={X_sub.shape[0]} max_points={max_points}")
    X_std = (X_sub - mu[None, :]) / sd[None, :]
    device = select_compute_device(compute_device)
    if verbose:
        print(f"[AutoRegime] clustering device={device} (torch={'on' if torch is not None else 'off'})")
    t1 = time.perf_counter()
    best_k, table = _score_regime_count(X_std, w_sub, k_min=k_min, k_max=k_max, penalty=penalty, seed=seed, device=device, max_iter=max_iter, verbose=verbose)
    chosen = table[best_k]
    medoids = np.asarray(chosen["medoids"], dtype=int)
    labels = np.asarray(chosen["labels"], dtype=int)
    medoid_centers_std = X_std[medoids].copy()
    regime_names = [f"regime_{i+1}" for i in range(best_k)]
    score_table = [{"k": float(k), "objective": float(v["objective"]), "norm_objective": float(v["norm_objective"]), "score": float(v["score"])} for k, v in sorted(table.items())]
    summaries: dict[str, list[dict[str, float | str]]] = {}
    global_mean = np.average(X_sub, axis=0, weights=w_sub)
    for m in range(best_k):
        members = labels == m
        if not np.any(members):
            summaries[regime_names[m]] = []
            continue
        local_mean = np.average(X_sub[members], axis=0, weights=w_sub[members])
        diff = (local_mean - global_mean) / np.maximum(sd, 1e-9)
        order = np.argsort(-np.abs(diff))[: min(8, len(feature_names))]
        summaries[regime_names[m]] = [{"feature": feature_names[j], "z_shift": float(diff[j]), "local_mean": float(local_mean[j]), "global_mean": float(global_mean[j])} for j in order]
    t2 = time.perf_counter()
    return RegimeDiscoveryResult(feature_names=list(feature_names), feature_mean=mu, feature_std=sd, medoid_indices=idx[medoids], medoid_centers_std=medoid_centers_std, labels=labels, weights=w_sub, objective=float(chosen["objective"]), chosen_k=int(best_k), score_table=score_table, regime_names=regime_names, device=device, timing={"prepare_sec": float(t1 - t0), "cluster_sec": float(t2 - t1), "total_sec": float(t2 - t0)}, diagnostics={"subsample_size": int(X_sub.shape[0]), "total_snapshot_count": int(X.shape[0]), "selection_table": score_table, "chosen": {"k": int(best_k), **chosen["diagnostics"]}, "regime_summaries": summaries})


def assign_regime_from_snapshot(snapshot: dict[str, float], feature_names: list[str], mean: np.ndarray, std: np.ndarray, centers_std: np.ndarray) -> int:
    x = np.asarray([float(snapshot.get(f, 0.0)) for f in feature_names], dtype=float)
    return assign_regime_from_features(x, mean, std, centers_std)
