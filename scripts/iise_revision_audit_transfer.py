"""Independently verify the transfer experiment and generate paper-ready CSVs."""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta

from scripts.iise_revision_transfer import file_hash, load_json, metrics, write_json


def clopper_pearson(count, n, tail):
    lower = 0.0 if count == 0 else float(beta.ppf(tail, count, n - count + 1))
    upper = 1.0 if count == n else float(beta.ppf(1 - tail, count + 1, n - count))
    return lower, upper


def simultaneous_difference_intervals(vectors, alpha):
    pairs = list(combinations(vectors, 2))
    # Each pair contributes two binomial discordance probabilities and each
    # interval spends its error budget on two tails.
    tail = alpha / (4 * len(pairs))
    intervals = {(key, key): (0.0, 0.0) for key in vectors}
    for left, right in pairs:
        a, b = vectors[left], vectors[right]
        n = len(a)
        pos = clopper_pearson(int(np.count_nonzero(a & ~b)), n, tail)
        neg = clopper_pearson(int(np.count_nonzero(b & ~a)), n, tail)
        intervals[left, right] = (pos[0] - neg[1], pos[1] - neg[0])
        intervals[right, left] = (-intervals[left, right][1], -intervals[left, right][0])
    return intervals


def verify(root, design, output, *, smoke=False, proposal_root=None):
    proposal_dir = (proposal_root or root) / ("smoke_proposals" if smoke else "proposals")
    truth_dir = root / ("smoke_truth" if smoke else "truth")
    freeze_path = proposal_dir / "proposal_freeze.json"
    freeze = load_json(freeze_path)
    config = load_json(design)
    binding = load_json(truth_dir / "truth_binding.json")
    truth = load_json(truth_dir / "transfer_summary.json")
    if binding["proposal_freeze_sha256"] != file_hash(freeze_path) or binding["design_sha256"] != file_hash(design):
        raise ValueError("Proposal or experimental design changed after truth was opened")
    actions = {row["action_id"]: row for row in config["actions"]}
    cells = {row["cell_id"]: row for row in freeze["cells"]}
    n, reps = (8, 1) if smoke else (config["pairs_per_replication"], config["replications"])
    expected_rows = {(cell, rep) for cell in cells for rep in range(reps)}
    if {(row["cell_id"], row["replication"]) for row in truth["rows"]} != expected_rows or len(truth["rows"]) != len(expected_rows):
        raise ValueError("Transfer replication result set changed")
    if truth["completed_simulations"] != len(expected_rows) * len(actions) * n:
        raise ValueError("Transfer simulation count changed")
    rankings, action_results, intervals = [], [], []
    all_names = set()
    for row in truth["rows"]:
        cell, rep = row["cell_id"], row["replication"]
        proposal = cells[cell]
        observed_ids = [action["action_id"] for action in row["actions"]]
        if len(observed_ids) != len(actions) or set(observed_ids) != set(actions):
            raise ValueError(f"Action result coverage changed in {cell}/{rep}")
        window = config["throughput_window_min"]
        expected_seeds = np.arange(row["truth_base_seed"], row["truth_base_seed"] + n)
        truth_vectors = {}
        production = {}
        for action in row["actions"]:
            key = action["action_id"]
            path = truth_dir / "raw" / f"{cell}__r{rep}__{key}.npz"
            if path.name != action["raw_file"] or file_hash(path) != action["raw_sha256"]:
                raise ValueError(f"Unverified raw path vector for {cell}/{rep}/{key}")
            all_names.add(path.name)
            with np.load(path, allow_pickle=False) as z:
                completions = z["completion_times"]
                if completions.shape != (n, proposal["demand"]) or not np.array_equal(z["seeds"], expected_seeds):
                    raise ValueError(f"Raw CRN path alignment changed for {cell}/{rep}/{key}")
                count = np.count_nonzero(np.isfinite(completions) & (completions <= window), axis=1)
                if not np.array_equal(count, z["completed_in_window"]) or z["success"].shape != (n,):
                    raise ValueError("Completion window counts or success-vector shape changed")
                truth_vectors[key] = z["success"].astype(bool)
                production[key] = count
        baseline = truth_vectors["no_action"].astype(float)
        reported = {action["action_id"]: action for action in row["actions"]}
        uplift = {}
        for key, vector in truth_vectors.items():
            delta = vector - baseline
            uplift[key] = float(delta.mean())
            observed = reported[key]
            if not all(math.isclose(value, observed[name], rel_tol=0.0, abs_tol=1e-12) for name, value in (
                ("success", vector.mean()), ("uplift", uplift[key]), ("paired_se", delta.std(ddof=1) / math.sqrt(n)),
                ("completion_count_mean", production[key].mean()),
            )):
                raise ValueError(f"Summary does not recompute for {cell}/{rep}/{key}")
        simultaneous = simultaneous_difference_intervals(truth_vectors, alpha=0.05)
        for (left, right), bounds in simultaneous.items():
            intervals.append(dict(cell=cell, replication=rep + 1, left=left, right=right, lower=bounds[0], upper=bounds[1]))
        for key, values in reported.items():
            lo, hi = simultaneous[key, "no_action"]
            action_results.append(dict(cell=cell, replication=rep + 1, **values, uplift_lcb=lo, uplift_ucb=hi))
        for method, order in proposal["rankings"].items():
            recomputed = metrics(order, uplift, k=config["shortlist_size"], tolerance=config["near_optimal_tolerance"])
            if recomputed != row["rankings"][method]:
                raise ValueError(f"Ranking metrics do not recompute for {cell}/{rep}/{method}")
            upper_by_action = {key: max(simultaneous[other, key][1] for other in actions) for key in order}
            rankings.append(dict(cell=cell, replication=rep + 1, method=method,
                                 scorable_fraction=row["scorable_fraction"], baseline_success=row["baseline_success"],
                                 best_observed_uplift=row["best_observed_uplift"], **recomputed,
                                 top_1_regret_ucb=upper_by_action[order[0]] if order else None,
                                 shortlist_regret_ucb=min((upper_by_action[key] for key in order[:config["shortlist_size"]]), default=None)))
    if {path.name for path in (truth_dir / "raw").glob("*.npz")} != all_names:
        raise ValueError("Unexpected raw transfer evidence files")
    output.mkdir(parents=True)
    for name, table in (("rankings", rankings), ("des_actions", action_results), ("simultaneous_intervals", intervals)):
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    write_json(output / "audit.json", {
        "passed": True, "mode": "smoke" if smoke else "formal", "raw_vectors_verified": len(all_names),
        "completed_simulations_verified": len(all_names) * n, "proposal_freeze_sha256": file_hash(freeze_path),
        "truth_summary_sha256": file_hash(truth_dir / "transfer_summary.json"), "pairs_per_replication": n,
        "simultaneous_interval_family": "all pairwise action differences within each scenario and replication",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--proposal-run", type=Path)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify(args.run, args.design, args.output, smoke=args.smoke, proposal_root=args.proposal_run)
