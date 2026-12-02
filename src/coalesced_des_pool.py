"""One-pool DES scheduler that fills the gpu-host CPU budget.

Independent labeled jobs share a single ProcessPoolExecutor. Scientific
seeds and configs are unchanged; only the submit order is coalesced.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

for _native_thread_variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_native_thread_variable] = "1"

import numpy as np

AUDITED_HOST = {
    "hostname": "<HOST>",
    "model": "User Precision 7960 Tower",
    "cpu_name": "Intel(R) Xeon(R) w7-3465X",
    "cpu_physical_cores": 28,
    "cpu_logical": 56,
    "ram_total_gib": 127.25,
    "default_reserved_logical_cpus": 8,
    "default_worker_budget": 48,
    "native_threads_per_worker": 1,
}


def plan_cpu_budget(
    logical_cpus: int | None = None,
    *,
    reserved: int | None = None,
    require_audited_host: bool = False,
) -> dict[str, Any]:
    logical = int(os.cpu_count() or 0) if logical_cpus is None else int(logical_cpus)
    if logical < 8:
        raise ValueError("host has too few logical CPUs for a process-parallel DES run")
    if require_audited_host and logical != int(AUDITED_HOST["cpu_logical"]):
        raise ValueError(
            f"bound 48-worker profile requires {AUDITED_HOST['cpu_logical']} "
            f"logical CPUs; host has {logical}"
        )
    if reserved is None:
        reserved_value = 8 if logical >= 56 else max(4, logical // 7)
    else:
        reserved_value = max(4, int(reserved))
    if reserved_value >= logical:
        raise ValueError("CPU reserve leaves no worker slots")
    budget = logical - reserved_value
    return {
        "logical_cpus": logical,
        "reserved_logical_cpus": reserved_value,
        "worker_budget": budget,
        "native_threads_per_worker": 1,
        "matches_audited_default": (
            logical == int(AUDITED_HOST["cpu_logical"])
            and reserved_value == int(AUDITED_HOST["default_reserved_logical_cpus"])
            and budget == int(AUDITED_HOST["default_worker_budget"])
        ),
    }


def assert_product_within_budget(outer_workers: int, inner_workers: int, worker_budget: int) -> None:
    product = int(outer_workers) * int(inner_workers)
    if product > int(worker_budget):
        raise ValueError(
            f"nested oversubscription: {outer_workers}*{inner_workers}={product} "
            f"> worker_budget {worker_budget}"
        )


@dataclass(frozen=True)
class LabeledJob:
    job_id: str
    params: Any
    seeds: tuple[int, ...]


def _pool_worker(
    job_id: str,
    params: Any,
    tau_min: float,
    seeds: list[int],
    chunk_index: int,
) -> tuple[str, int, Any]:
    from src.parallel_runner import _worker_chunk

    result = _worker_chunk(params, float(tau_min), list(seeds), None, None)
    return str(job_id), int(chunk_index), result


def run_labeled_des_jobs(
    jobs: list[LabeledJob],
    *,
    worker_budget: int,
    chunk_size: int = 16,
    tau_min: float = 0.0,
    section_name: str = "coalesced_des",
    show_progress: bool = True,
    log_every_sec: float = 15.0,
) -> dict[str, dict[str, np.ndarray]]:
    if not jobs:
        raise ValueError("no DES jobs")
    budget = max(1, int(worker_budget))
    width = max(1, int(chunk_size))
    chunks: list[tuple[str, Any, list[int], int]] = []
    expected_counts: dict[str, int] = {}
    for job in jobs:
        seeds = [int(seed) for seed in job.seeds]
        if not seeds:
            raise ValueError(f"job {job.job_id} has no seeds")
        if job.job_id in expected_counts:
            raise ValueError(f"duplicate job_id: {job.job_id}")
        expected_counts[job.job_id] = len(seeds)
        for chunk_index, offset in enumerate(range(0, len(seeds), width)):
            chunks.append(
                (job.job_id, job.params, seeds[offset : offset + width], chunk_index)
            )

    completed: dict[str, dict[int, Any]] = {job.job_id: {} for job in jobs}
    started = time.perf_counter()
    last_log = started
    done = 0
    with ProcessPoolExecutor(max_workers=budget) as pool:
        futures = [
            pool.submit(_pool_worker, job_id, params, tau_min, seed_chunk, chunk_index)
            for job_id, params, seed_chunk, chunk_index in chunks
        ]
        total = len(futures)
        for fut in as_completed(futures):
            job_id, chunk_index, batch = fut.result()
            completed[job_id][int(chunk_index)] = batch
            done += 1
            now = time.perf_counter()
            if show_progress and (done == total or now - last_log >= float(log_every_sec)):
                elapsed = now - started
                rate = done / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{section_name}] chunks {done}/{total} "
                    f"workers={budget} elapsed={elapsed:.1f}s "
                    f"chunk/s={rate:.2f}",
                    flush=True,
                )
                last_log = now

    grouped: dict[str, dict[str, np.ndarray]] = {}
    for job in jobs:
        ordered = [completed[job.job_id][index] for index in range(len(completed[job.job_id]))]
        success = np.concatenate([np.asarray(item.succ, dtype=np.uint8) for item in ordered])
        lateness = np.concatenate([np.asarray(item.lateness, dtype=float) for item in ordered])
        shortfall = np.concatenate([np.asarray(item.shortfall, dtype=float) for item in ordered])
        util_stage = np.vstack([np.asarray(item.util_stage, dtype=float) for item in ordered])
        util_agv = np.concatenate([np.asarray(item.util_agv, dtype=float) for item in ordered])
        if int(success.size) != expected_counts[job.job_id]:
            raise RuntimeError(f"seed concatenation drifted for {job.job_id}")
        grouped[job.job_id] = {
            "success": success,
            "lateness": lateness,
            "shortfall": shortfall,
            "util_stage": util_stage,
            "util_agv": util_agv,
            "seeds": np.asarray(job.seeds, dtype=np.int64),
        }
    return grouped
