"""并行 Monte Carlo 运行器与进度显示工具。

本模块统一负责三个问题：
1. 判断哪些仿真任务可以并行；
2. 用多进程充分调用 CPU（Central Processing Unit，中央处理器）核心；
3. 在运行中持续打印已完成数量、耗时、吞吐率与 ETA（Estimated Time of Arrival，预计剩余时间）。

当前项目中最自然的并行粒度是“独立轨迹重复”：
- 主仿真 n_rep 次；
- 路径空间样本库 n_rep_bank 次；
- 外层资源动作评估 n_rep_eval 次。

这些重复之间彼此独立，因此几乎是最标准、最安全的 embarrassingly parallel（可直接并行）
任务。相比之下，单条轨迹内部的事件队列推进是串行依赖的，不宜再拆。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
import math
import os
import time
from typing import Any
import numpy as np

from .dbn_model import simulate_one
from .path_tape import write_path_tape_shard


@dataclass
class BatchResult:
    succ: np.ndarray
    shortfall: np.ndarray
    lateness: np.ndarray
    util_stage: np.ndarray
    util_agv: np.ndarray
    block_sum: np.ndarray
    avg_W: np.ndarray
    path_features: np.ndarray | None
    path_feature_order: list[str] | None
    kernel_counts: np.ndarray | None
    kernel_exposures: np.ndarray | None
    kernel_context_names: list[str] | None
    kernel_group_names: list[str] | None
    state_features: np.ndarray | None
    state_weights: np.ndarray | None
    state_feature_order: list[str] | None
    path_tapes: list[dict[str, Any]] | None


def _format_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _resolve_n_jobs(n_jobs: int, execution_cfg: dict[str, Any]) -> int:
    if n_jobs == 0:
        resolved = 1
    elif n_jobs < 0:
        resolved = max(1, (os.cpu_count() or 1))
    else:
        resolved = max(1, n_jobs)

    if os.name == "nt" and n_jobs < 0:
        win_cap = max(1, int(execution_cfg.get("windows_max_workers", 4)))
        resolved = min(resolved, win_cap)
    return resolved


def _pathspace_payload_profile(pathspace_spec: dict[str, Any] | None) -> dict[str, Any]:
    spec = dict(pathspace_spec or {})
    mode = str(spec.get("mode", "")).strip().lower()
    has_state_bank = mode == "regime_discovery_state_bank"
    has_path_tapes = bool(spec.get("record_path_tapes", False)) or mode == "raw_path_tape_bank"
    if has_path_tapes:
        label = "path_tapes"
    elif has_state_bank:
        label = "state_bank"
    else:
        label = "standard"
    return {
        "mode": mode,
        "has_state_bank": has_state_bank,
        "has_path_tapes": has_path_tapes,
        "label": label,
    }




def _init_path_tape_store(execution_cfg: dict[str, Any], pathspace_spec: dict[str, Any] | None) -> dict[str, Any] | None:
    record_tapes = bool((pathspace_spec or {}).get("record_path_tapes", False))
    enabled = bool(execution_cfg.get("offload_path_tapes_to_disk", record_tapes)) and record_tapes
    if not enabled:
        return None
    root = str(execution_cfg.get("path_tape_temp_dir", os.path.join(os.getcwd(), "_path_tape_cache")))
    run_dir = os.path.join(root, f"run_{int(time.time())}_{os.getpid()}")
    os.makedirs(run_dir, exist_ok=True)
    return {"storage": "npz_shards", "dir": run_dir, "shards": [], "n_paths": 0}


def _append_path_tape_shard(store: dict[str, Any], tapes: list[dict[str, Any]], shard_idx: int) -> None:
    if not tapes:
        return
    shard_path = os.path.join(store["dir"], f"path_tape_shard_{int(shard_idx):05d}.npz")
    meta = write_path_tape_shard(tapes, shard_path)
    meta["shard_index"] = int(shard_idx)
    store["shards"].append(meta)
    store["n_paths"] = int(store.get("n_paths", 0)) + int(meta.get("n_paths", 0))

def _apply_payload_safeguards(
    n_jobs: int,
    chunk_size: int,
    n_rep: int,
    execution_cfg: dict[str, Any],
    pathspace_spec: dict[str, Any] | None,
) -> tuple[int, int, int, str | None]:
    profile = _pathspace_payload_profile(pathspace_spec)
    max_pending_chunks = max(1, min(int(n_rep), int(execution_cfg.get("max_pending_chunks", max(1, n_jobs * 2)))))
    if profile["label"] == "standard":
        return n_jobs, chunk_size, max_pending_chunks, None

    if profile["has_path_tapes"]:
        default_workers = 4 if os.name == "nt" else min(max(1, n_jobs), 8)
        default_chunk = 1 if os.name == "nt" else min(max(1, chunk_size), 4)
        default_inflight = 8 if os.name == "nt" else 24
        max_workers = max(1, int(execution_cfg.get("path_tape_max_workers", default_workers)))
        guarded_chunk = max(1, int(execution_cfg.get("path_tape_chunk_size", default_chunk)))
        max_inflight_rep = max(1, int(execution_cfg.get("path_tape_max_inflight_rep", default_inflight)))
        note_label = "path_tape payload"
    else:
        default_workers = 8 if os.name == "nt" else min(max(1, n_jobs), 16)
        default_chunk = 8 if os.name == "nt" else min(max(1, chunk_size), 16)
        default_inflight = 64 if os.name == "nt" else 128
        max_workers = max(1, int(execution_cfg.get("state_bank_max_workers", default_workers)))
        guarded_chunk = max(1, int(execution_cfg.get("state_bank_chunk_size", default_chunk)))
        max_inflight_rep = max(1, int(execution_cfg.get("state_bank_max_inflight_rep", default_inflight)))
        note_label = "state-bank payload"

    guarded_chunk = min(max(1, chunk_size), guarded_chunk, max(1, int(n_rep)), max_inflight_rep)
    guarded_jobs = min(max(1, n_jobs), max_workers, max(1, max_inflight_rep // guarded_chunk))
    max_pending_chunks = max(1, min(int(n_rep), int(execution_cfg.get("max_pending_chunks", max(guarded_jobs, guarded_jobs * 2)))))

    if guarded_jobs == n_jobs and guarded_chunk == chunk_size:
        return guarded_jobs, guarded_chunk, max_pending_chunks, None

    note = (
        f"large {note_label} detected; throttling to n_jobs={guarded_jobs}, "
        f"chunk_size={guarded_chunk}, max_pending_chunks={max_pending_chunks}"
    )
    return guarded_jobs, guarded_chunk, max_pending_chunks, note


def _worker_chunk(
    params,
    tau_min: float,
    seeds: list[int],
    feature_spec: dict[str, Any] | None,
    pathspace_spec: dict[str, Any] | None,
) -> BatchResult:
    succ = []
    shortfall = []
    lateness = []
    util_stage = []
    util_agv = []
    block_sum = []
    avg_W = []
    feat_rows = []
    feat_order = None
    kernel_counts_rows = []
    kernel_exposures_rows = []
    kernel_context_names = None
    kernel_group_names = None
    state_feature_rows = []
    state_weight_rows = []
    state_feature_order = None
    path_tapes = []

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        r = simulate_one(params, rng, tau_min=tau_min, feature_spec=feature_spec, pathspace_spec=pathspace_spec)
        succ.append(1 if r["success"] else 0)
        shortfall.append(int(r["shortfall"]))
        lateness.append(float(r["L_hat_min"]))
        util_stage.append(np.asarray(r["util_stage"], dtype=float))
        util_agv.append(float(r["util_agv"]))
        block_sum.append(np.asarray(r["block_sum"], dtype=float))
        avg_W.append(np.asarray(r["avg_W"], dtype=float))
        if feature_spec is not None and r.get("path_features") is not None:
            feat_order = list(r["path_feature_order"])
            feat_rows.append(np.asarray([float(r["path_features"][k]) for k in feat_order], dtype=float))
        if pathspace_spec is not None and r.get("pathspace_local_kernel") is not None:
            lk = r["pathspace_local_kernel"]
            kernel_context_names = list(lk["context_names"])
            kernel_group_names = list(lk["group_names"])
            kernel_counts_rows.append(np.asarray(lk["counts"], dtype=float))
            kernel_exposures_rows.append(np.asarray(lk["exposures"], dtype=float))
        if pathspace_spec is not None and r.get("pathspace_state_features") is not None:
            state_feature_rows.append(np.asarray(r["pathspace_state_features"], dtype=np.float32))
            state_weight_rows.append(np.asarray(r["pathspace_state_weights"], dtype=np.float32))
            state_feature_order = list(r.get("pathspace_state_feature_order") or [])
        if pathspace_spec is not None and r.get("pathspace_path_tape") is not None:
            path_tapes.append(r["pathspace_path_tape"])

    return BatchResult(
        succ=np.asarray(succ, dtype=int),
        shortfall=np.asarray(shortfall, dtype=int),
        lateness=np.asarray(lateness, dtype=float),
        util_stage=np.vstack(util_stage) if util_stage else np.zeros((0, len(params.stages)), dtype=float),
        util_agv=np.asarray(util_agv, dtype=float),
        block_sum=np.vstack(block_sum) if block_sum else np.zeros((0, len(params.stages)), dtype=float),
        avg_W=np.vstack(avg_W) if avg_W else np.zeros((0, len(params.stages)), dtype=float),
        path_features=None if feature_spec is None or not feat_rows else np.vstack(feat_rows),
        path_feature_order=feat_order,
        kernel_counts=None if pathspace_spec is None or not kernel_counts_rows else np.stack(kernel_counts_rows, axis=0),
        kernel_exposures=None if pathspace_spec is None or not kernel_exposures_rows else np.stack(kernel_exposures_rows, axis=0),
        kernel_context_names=kernel_context_names,
        kernel_group_names=kernel_group_names,
        state_features=None if pathspace_spec is None or not state_feature_rows else np.vstack(state_feature_rows),
        state_weights=None if pathspace_spec is None or not state_weight_rows else np.concatenate(state_weight_rows),
        state_feature_order=state_feature_order,
        path_tapes=None if pathspace_spec is None or not path_tapes else path_tapes,
    )


def run_simulation_batch(
    params,
    tau_min: float,
    n_rep: int,
    base_seed: int,
    feature_spec: dict[str, Any] | None = None,
    pathspace_spec: dict[str, Any] | None = None,
    execution_cfg: dict[str, Any] | None = None,
    section_name: str = "Monte Carlo",
) -> dict[str, Any]:
    """并行执行多次独立轨迹仿真，并返回聚合结果。"""
    execution_cfg = execution_cfg or {}
    n_jobs = _resolve_n_jobs(int(execution_cfg.get("n_jobs", -1)), execution_cfg)
    chunk_size = max(1, int(execution_cfg.get("chunk_size", 32)))
    show_progress = bool(execution_cfg.get("show_progress", True))
    log_every_sec = float(execution_cfg.get("log_every_sec", 5.0))
    fallback_to_serial = bool(execution_cfg.get("fallback_to_serial", True))
    n_jobs, chunk_size, max_pending_chunks, payload_note = _apply_payload_safeguards(
        n_jobs=n_jobs,
        chunk_size=chunk_size,
        n_rep=int(n_rep),
        execution_cfg=execution_cfg,
        pathspace_spec=pathspace_spec,
    )

    seeds = [int(base_seed) + i for i in range(int(n_rep))]
    chunks = [seeds[i:i + chunk_size] for i in range(0, len(seeds), chunk_size)]

    started = time.perf_counter()
    last_log = started
    done_rep = 0
    succ_parts = []
    short_parts = []
    lateness_parts = []
    util_stage_parts = []
    util_agv_parts = []
    block_parts = []
    avgW_parts = []
    feat_parts = []
    feat_order = None
    kernel_count_parts = []
    kernel_exposure_parts = []
    kernel_context_names = None
    kernel_group_names = None
    state_feature_parts = []
    state_weight_parts = []
    state_feature_order = None
    path_tape_parts = []
    path_tape_store = _init_path_tape_store(execution_cfg, pathspace_spec)
    path_tape_shard_idx = 0

    def maybe_log(force: bool = False) -> None:
        nonlocal last_log
        now = time.perf_counter()
        if not show_progress:
            return
        if not force and (now - last_log) < log_every_sec:
            return
        elapsed = now - started
        rate = done_rep / elapsed if elapsed > 1e-9 else 0.0
        eta = (n_rep - done_rep) / rate if rate > 1e-9 else float("inf")
        print(
            f"[{section_name}] completed {done_rep}/{n_rep} "
            f"({100.0 * done_rep / max(1, n_rep):5.1f}%) | "
            f"elapsed {_format_seconds(elapsed)} | "
            f"throughput {rate:8.2f} rep/s | ETA {_format_seconds(eta) if math.isfinite(eta) else '--:--'}"
        )
        last_log = now

    if payload_note is not None and show_progress:
        print(f"[{section_name}] {payload_note}")

    if n_jobs == 1 or len(chunks) == 1:
        for ch in chunks:
            br = _worker_chunk(params, tau_min, ch, feature_spec, pathspace_spec)
            succ_parts.append(br.succ)
            short_parts.append(br.shortfall)
            lateness_parts.append(br.lateness)
            util_stage_parts.append(br.util_stage)
            util_agv_parts.append(br.util_agv)
            block_parts.append(br.block_sum)
            avgW_parts.append(br.avg_W)
            if br.path_features is not None:
                feat_parts.append(br.path_features)
                feat_order = br.path_feature_order
            if br.kernel_counts is not None:
                kernel_count_parts.append(br.kernel_counts)
                kernel_exposure_parts.append(br.kernel_exposures)
                kernel_context_names = br.kernel_context_names
                kernel_group_names = br.kernel_group_names
            if br.state_features is not None:
                state_feature_parts.append(br.state_features)
                state_weight_parts.append(br.state_weights)
                state_feature_order = br.state_feature_order
            if br.path_tapes is not None:
                if path_tape_store is not None:
                    _append_path_tape_shard(path_tape_store, br.path_tapes, path_tape_shard_idx)
                    path_tape_shard_idx += 1
                else:
                    path_tape_parts.extend(br.path_tapes)
            done_rep += len(ch)
            maybe_log()
    else:
        pool_error: Exception | None = None
        try:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                active_futures: dict[Any, int] = {}
                chunk_iter = iter(enumerate(chunks))
                completed_by_chunk: dict[int, BatchResult] = {}

                def submit_next() -> bool:
                    try:
                        chunk_idx, ch = next(chunk_iter)
                    except StopIteration:
                        return False
                    fut = ex.submit(_worker_chunk, params, tau_min, ch, feature_spec, pathspace_spec)
                    active_futures[fut] = int(chunk_idx)
                    return True

                for _ in range(min(len(chunks), max_pending_chunks)):
                    if not submit_next():
                        break

                while active_futures:
                    for fut in as_completed(list(active_futures.keys())):
                        chunk_idx = active_futures.pop(fut)
                        while len(active_futures) < max_pending_chunks and submit_next():
                            pass
                        br = fut.result()
                        if br.path_tapes is not None:
                            if path_tape_store is not None:
                                _append_path_tape_shard(path_tape_store, br.path_tapes, chunk_idx)
                                br.path_tapes = None
                        completed_by_chunk[int(chunk_idx)] = br
                        done_rep += len(br.succ)
                        maybe_log()
                        break
                for chunk_idx in range(len(chunks)):
                    br = completed_by_chunk[chunk_idx]
                    succ_parts.append(br.succ)
                    short_parts.append(br.shortfall)
                    lateness_parts.append(br.lateness)
                    util_stage_parts.append(br.util_stage)
                    util_agv_parts.append(br.util_agv)
                    block_parts.append(br.block_sum)
                    avgW_parts.append(br.avg_W)
                    if br.path_features is not None:
                        feat_parts.append(br.path_features)
                        feat_order = br.path_feature_order
                    if br.kernel_counts is not None:
                        kernel_count_parts.append(br.kernel_counts)
                        kernel_exposure_parts.append(br.kernel_exposures)
                        kernel_context_names = br.kernel_context_names
                        kernel_group_names = br.kernel_group_names
                    if br.state_features is not None:
                        state_feature_parts.append(br.state_features)
                        state_weight_parts.append(br.state_weights)
                        state_feature_order = br.state_feature_order
                    if br.path_tapes is not None:
                        path_tape_parts.extend(br.path_tapes)
        except (BrokenProcessPool, MemoryError, OSError, ImportError) as exc:
            pool_error = exc

        if pool_error is not None:
            if not fallback_to_serial:
                raise pool_error
            print(
                f"[{section_name}] process pool failed ({type(pool_error).__name__}): {pool_error}. "
                "Falling back to serial execution."
            )
            started = time.perf_counter()
            last_log = started
            done_rep = 0
            succ_parts.clear()
            short_parts.clear()
            lateness_parts.clear()
            util_stage_parts.clear()
            util_agv_parts.clear()
            block_parts.clear()
            avgW_parts.clear()
            feat_parts.clear()
            kernel_count_parts.clear()
            kernel_exposure_parts.clear()
            state_feature_parts.clear()
            state_weight_parts.clear()
            feat_order = None
            kernel_context_names = None
            kernel_group_names = None
            state_feature_order = None
            path_tape_shard_idx = 0
            for ch in chunks:
                br = _worker_chunk(params, tau_min, ch, feature_spec, pathspace_spec)
                succ_parts.append(br.succ)
                short_parts.append(br.shortfall)
                lateness_parts.append(br.lateness)
                util_stage_parts.append(br.util_stage)
                util_agv_parts.append(br.util_agv)
                block_parts.append(br.block_sum)
                avgW_parts.append(br.avg_W)
                if br.path_features is not None:
                    feat_parts.append(br.path_features)
                    feat_order = br.path_feature_order
                if br.kernel_counts is not None:
                    kernel_count_parts.append(br.kernel_counts)
                    kernel_exposure_parts.append(br.kernel_exposures)
                    kernel_context_names = br.kernel_context_names
                    kernel_group_names = br.kernel_group_names
                if br.state_features is not None:
                    state_feature_parts.append(br.state_features)
                    state_weight_parts.append(br.state_weights)
                    state_feature_order = br.state_feature_order
                if br.path_tapes is not None:
                    if path_tape_store is not None:
                        _append_path_tape_shard(path_tape_store, br.path_tapes, path_tape_shard_idx)
                        path_tape_shard_idx += 1
                    else:
                        path_tape_parts.extend(br.path_tapes)
                done_rep += len(ch)
                maybe_log()

    maybe_log(force=True)
    ended = time.perf_counter()

    succ = (np.concatenate(succ_parts).astype(np.uint8, copy=False) if succ_parts else np.zeros(0, dtype=np.uint8))
    shortfall = (np.concatenate(short_parts).astype(np.float32, copy=False) if short_parts else np.zeros(0, dtype=np.float32))
    lateness = (np.concatenate(lateness_parts).astype(np.float32, copy=False) if lateness_parts else np.zeros(0, dtype=np.float32))
    util_stage = (np.vstack(util_stage_parts).astype(np.float32, copy=False) if util_stage_parts else np.zeros((0, len(params.stages)), dtype=np.float32))
    util_agv = (np.concatenate(util_agv_parts).astype(np.float32, copy=False) if util_agv_parts else np.zeros(0, dtype=np.float32))
    block_sum = (np.vstack(block_parts).astype(np.float32, copy=False) if block_parts else np.zeros((0, len(params.stages)), dtype=np.float32))
    avg_W = (np.vstack(avgW_parts).astype(np.float32, copy=False) if avgW_parts else np.zeros((0, len(params.stages)), dtype=np.float32))
    path_features = np.vstack(feat_parts).astype(np.float16, copy=False) if feat_parts else None
    kernel_counts = np.concatenate(kernel_count_parts, axis=0).astype(np.float32, copy=False) if kernel_count_parts else None
    kernel_exposures = np.concatenate(kernel_exposure_parts, axis=0).astype(np.float32, copy=False) if kernel_exposure_parts else None
    state_features = np.vstack(state_feature_parts).astype(np.float32, copy=False) if state_feature_parts else None
    state_weights = np.concatenate(state_weight_parts).astype(np.float32, copy=False) if state_weight_parts else None
    path_tapes = path_tape_store if path_tape_store is not None else (list(path_tape_parts) if path_tape_parts else None)

    return {
        "succ": succ,
        "seeds": np.asarray(seeds, dtype=np.int64),
        "shortfall": shortfall,
        "lateness": lateness,
        "util_stage": util_stage,
        "util_agv": util_agv,
        "block_sum": block_sum,
        "avg_W": avg_W,
        "path_features": path_features,
        "path_feature_order": feat_order,
        "kernel_counts": kernel_counts,
        "kernel_exposures": kernel_exposures,
        "kernel_context_names": kernel_context_names,
        "kernel_group_names": kernel_group_names,
        "pathspace_state_features": state_features,
        "pathspace_state_weights": state_weights,
        "pathspace_state_feature_order": state_feature_order,
        "pathspace_path_tapes": path_tapes,
        "timing": {
            "section": section_name,
            "n_jobs": n_jobs,
            "chunk_size": chunk_size,
            "max_pending_chunks": max_pending_chunks,
            "elapsed_sec": float(ended - started),
            "rep_per_sec": float(n_rep / max(ended - started, 1e-9)),
            "payload_guard": payload_note,
            "path_tape_storage": None if path_tape_store is None else "npz_shards",
            "path_tape_dir": None if path_tape_store is None else path_tape_store.get("dir"),
        },
    }
