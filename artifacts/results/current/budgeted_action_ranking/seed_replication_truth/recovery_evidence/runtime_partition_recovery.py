"""Resume replication post-processing without changing the frozen simulation identity.

The original 98ecb040 run completed all 208 atomic action-cell units but the
runtime-row validator did not yet admit the new metadata-only partition label.
This recovery adds that label to the in-memory runtime whitelist only; action
generation, seeds, simulation, ranking, metrics, thresholds, and cache identity
remain those of the clean frozen HEAD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from copy import deepcopy
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--replication-freeze", required=True)
    parser.add_argument("--proposal", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial-attempt-launcher-log", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    from src import budgeted_action_ranking as ranking

    recovery_partition = "independent_seed_replication"
    if recovery_partition in ranking.PARTITION_IDS:
        raise RuntimeError("recovery compatibility layer is unexpectedly redundant")
    ranking.PARTITION_IDS = (*ranking.PARTITION_IDS, recovery_partition)

    from src.budgeted_action_ranking_replication_runner import (
        _write_json_atomic,
        run_replication_truth_stage,
    )

    launcher_path = Path(args.initial_attempt_launcher_log)
    launcher_rows = {}
    for line in launcher_path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            launcher_rows[key] = value
    if launcher_rows.get("EXIT_CODE") != "1":
        raise ValueError("initial attempt must retain the metadata-validation failure")
    initial_wall_seconds = float(launcher_rows["ELAPSED_SECONDS"])
    if initial_wall_seconds <= 0.0:
        raise ValueError("initial attempt wall time must be positive")

    recovery_started = time.perf_counter()
    truth = run_replication_truth_stage(
        repo_root=repo_root,
        replication_freeze_path=args.replication_freeze,
        proposal_path=args.proposal,
        runtime_root=args.runtime_root,
        tracked_output_path=args.output,
    )
    recovery_wall_seconds = time.perf_counter() - recovery_started
    cache_validation_wall_seconds = float(truth["truth_parallel_wall_seconds"])
    matrix_rows = truth["matrix_action_results"]
    resumed_count = sum(bool(row.get("resumed")) for row in matrix_rows)
    if len(matrix_rows) != 208 or resumed_count != 208:
        raise RuntimeError("recovery must reuse all 208 authenticated action-cell units")
    truth["truth_parallel_wall_seconds"] = initial_wall_seconds
    paired_runtime_rows = [
        row for row in truth["runtime_rows"] if row.get("stage_id") == "paired_truth"
    ]
    if len(paired_runtime_rows) != 1:
        raise RuntimeError("recovery requires exactly one paired-truth runtime row")
    paired_runtime_rows[0]["wall_seconds"] = initial_wall_seconds
    truth["runtime_recovery_audit"] = {
        "initial_attempt_started_utc": launcher_rows["STARTED_UTC"],
        "initial_attempt_finished_utc": launcher_rows["FINISHED_UTC"],
        "initial_attempt_end_to_end_wall_seconds": initial_wall_seconds,
        "initial_attempt_exit_code": 1,
        "initial_attempt_failure": "runtime partition ID is unsupported",
        "initial_attempt_launcher_log_sha256": hashlib.sha256(
            launcher_path.read_bytes()
        ).hexdigest(),
        "recovery_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "recovery_scope": "runtime_partition_metadata_whitelist_only",
        "recovery_cache_validation_wall_seconds": cache_validation_wall_seconds,
        "recovery_end_to_end_wall_seconds": recovery_wall_seconds,
        "resumed_action_cell_count": resumed_count,
        "simulation_action_cell_rerun_count": 0,
        "simulation_path_rerun_count": 0,
        "ranking_or_metric_change_count": 0,
        "seed_or_sample_size_change_count": 0,
        "gate_or_threshold_change_count": 0,
        "truth_parallel_wall_source": (
            "held_initial_attempt_elapsed_until_post_matrix_metadata_validation_failure"
        ),
    }
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_root / output_path
    _write_json_atomic(output_path, deepcopy(truth))
    print(
        json.dumps(
            {
                "status": truth["status"],
                "gate": truth["gate"],
                "truth_parallel_wall_seconds": truth["truth_parallel_wall_seconds"],
                "matrix_scientific_result_sha256": truth[
                    "matrix_scientific_result_sha256"
                ],
                "recovery_scope": "runtime_partition_metadata_whitelist_only",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
