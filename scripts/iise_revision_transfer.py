"""Frozen Graph-KBE transfer evaluation with independent paired DES."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def split_grinding(reference, products, *, secondary_column):
    result = deepcopy(reference)
    result["stages"] = ["T", "M", "D", "G", "G2"]
    result["layout"]["stage_columns"] = dict(T=0, M=1, D=2, G=3, G2=secondary_column)
    resources = result["resources"]
    for name in ("machines_per_stage", "buffer_in_capacity"):
        capacity = resources[name]["G"]
        if capacity < 2:
            raise ValueError("Grinding requires enough capacity for two nonempty islands")
        resources[name]["G2"] = capacity // 2
        resources[name]["G"] -= resources[name]["G2"]
    resources["buffer_out_capacity"]["G2"] = resources["buffer_out_capacity"]["G"]
    routes = result["products"]["routes"]
    if not set(products) < set(routes) or not products:
        raise ValueError("Grinding split requires two nonempty product groups")
    for product in products:
        if routes[product][-1] != "G":
            raise ValueError("The split requires a terminal grinding operation")
        routes[product][-1] = "G2"
        processing = result["products"]["proc_time_normal_min"][product]
        processing["G2"] = processing.pop("G")
    return result


def build_release_ladder(reference, ladder):
    base_counts = reference["demand"]["counts"]
    base_total = sum(base_counts.values())
    cycle = ladder["extra_order_cycle"]
    totals = ladder["totals"]
    if len(cycle) != len(base_counts) or set(cycle) != set(base_counts):
        raise ValueError("Release ladder requires one fixed position per product")
    if not totals or totals != list(range(base_total, totals[-1] + 1)):
        raise ValueError("Release ladder must cover consecutive totals from the reference")
    configurations = {}
    for total in totals:
        rounds, remainder = divmod(total - base_total, len(cycle))
        config = deepcopy(reference)
        config["demand"]["counts"] = {
            product: base_counts[product] + rounds + (index < remainder)
            for index, product in enumerate(cycle)
        }
        configurations[f"release_{total:02d}"] = config
    return configurations


def build_transfer_configurations(reference, design):
    from configs.small_case_common import build_small_case

    capacity = deepcopy(reference)
    capacity["resources"]["machines_per_stage"] = design["capacity_shift"]["machines_per_stage"]
    capacity["resources"]["agv_count"] = design["capacity_shift"]["agv_count"]
    capacity["resources"]["buffer_in_capacity"]["G"] = design["capacity_shift"]["g_input_capacity"]
    load = deepcopy(reference)
    load["demand"]["counts"] = {
        product: count + design["additional_release_jobs_per_product"]
        for product, count in reference["demand"]["counts"].items()
    }
    return {
        "machine_reference": reference,
        "transport_reference": build_small_case("mini_transport_agv", profile="validation", replicate=0),
        "far_capacity": capacity,
        "high_release": load,
        "split_grinding_adjacent": split_grinding(reference, design["split_grinding_products"][0], secondary_column=3),
        "split_grinding_separate": split_grinding(reference, design["split_grinding_products"][1], secondary_column=4),
    }


def build_cells(design):
    from configs.small_case_common import build_small_case
    from src.case_3x4_delta5 import build_case_from_config
    from src.full_state_graph_contract import canonical_sha256

    reference = build_small_case("mini_terminal_g", profile="validation", replicate=0)
    if "release_ladder" in design:
        configurations = build_release_ladder(reference, design["release_ladder"])
    else:
        configurations = build_transfer_configurations(reference, design)
    cells = []
    for cell_id, config in configurations.items():
        params = build_case_from_config(config)
        cells.append({"cell_id": cell_id, "config": config, "reference_config_sha256": canonical_sha256(config),
                      "transport_edges": [list(edge) for edge in params.transport_segments],
                      "demand": sum(config["demand"]["counts"].values())})
    return cells


def structural_ranking(config, actions):
    from src.case_3x4_delta5 import build_case_from_config

    params = build_case_from_config(config)
    workload = defaultdict(float)
    for product, route in params.routes.items():
        count = config["demand"]["counts"][product]
        for stage in route:
            workload[stage] += count * params.proc_stats[stage, product][0]
        for edge in zip(route, route[1:]):
            workload["AGV"] += count * params.tr_stats[edge][0]
    capacities = {**params.stage_cap, "AGV": params.agv_cap}
    baseline = {name: work / capacities[name] for name, work in workload.items()}
    scores = {}
    for row in actions:
        action = row["apply"]
        increments = {**action.get("machines_per_stage", {}), "AGV": action.get("agv_count", 0)}
        modified = {name: work / (capacities[name] + increments.get(name, 0)) for name, work in workload.items()}
        scores[row["action_id"]] = [max(baseline.values()) - max(modified.values()),
                                     sum(baseline.values()) - sum(modified.values())]
    return scores


def rank_scores(scores, actions):
    return sorted(scores, key=lambda key: (-scores[key], actions[key]["cost"], key))


def proposals(args, design, output):
    from src.full_state_graph_bank_runner import generate_graph_kbe_bank, resolve_git_identity
    from src.full_state_graph_contract import canonical_sha256
    from src.production_design_bridge import build_exact_action_graph_state_bank, score_actions_with_frozen_predictors
    from src.production_design_runner import _build_params_from_frozen_config, _load_graph_bank_path_tapes, _load_pds3_frozen_predictors

    root = Path.cwd()
    commit = resolve_git_identity(root, require_clean=True)["source_commit"]
    bundle, audit = _load_pds3_frozen_predictors(development_model_dir=args.published,
                                                graph_protocol_path=args.protocol, device=args.device)
    actions = {row["action_id"]: row for row in design["actions"]}
    if len(actions) != len(design["actions"]) or "no_action" not in actions:
        raise ValueError("Fixed transfer action catalog is incomplete")
    cells = build_cells(design)
    if args.smoke:
        cells = [cells[0], cells[-2], cells[-1]]
    count = 2 if args.smoke else design["proposal_paths"]
    receipts = []
    for index, cell in enumerate(cells):
        cell_id, config = cell["cell_id"], deepcopy(cell["config"])
        config["case_id"] = cell_id
        bank_dir = output / "banks" / cell_id
        base_seed = design["proposal_seed_root"] + index * design["seed_stride"] + (100000 if args.smoke else 0)
        start = time.perf_counter()
        print(f"{cell_id}: sampling {count} proposal paths", flush=True)
        generated = generate_graph_kbe_bank(
            repo_root=root, output_dir=bank_dir, case_id=cell_id, replicate=0, n_rep=count,
            base_seed=base_seed, worker_slots=min(args.workers, count), target_fractions=(0.2, 0.5, 0.8),
            block_length=4, phase="iise_revision_transfer", evidence_partition="proposal_before_independent_truth",
            config_override=config,
        )
        bank_seconds = time.perf_counter() - start
        params = _build_params_from_frozen_config(config, source_commit=commit)
        state_bank = build_exact_action_graph_state_bank(
            _load_graph_bank_path_tapes(bank_dir), params=params, actions=list(actions.values()),
            max_paths=count, max_states_per_path=12, worker_slots=min(args.workers, count),
        )
        scored = score_actions_with_frozen_predictors(state_bank, list(actions.values()), bundle)
        if not scored["no_action_identity_valid"] or scored["path_count"] != count or scored["state_count"] != 12 * count:
            raise ValueError(f"Proposal bank alignment failed for {cell_id}")
        eligible = [row for row in scored["actions"] if row["exact_successor_valid"]]
        if (args.smoke or "release_ladder" in design) and len(eligible) != len(actions):
            raise ValueError(f"Exact action closure failed for {cell_id}")
        scores = {method: {row["action_id"]: row["proposal_scores"][method] for row in eligible}
                  for method in ("G2_KBE_1", "projected_ridge", "RA_G2_025")}
        rankings = {method: rank_scores(values, actions) for method, values in scores.items()}
        structural = structural_ranking(config, list(actions.values()))
        rankings["structural"] = sorted(structural, key=lambda key: (-structural[key][0], -structural[key][1], actions[key]["cost"], key))
        receipt = {**cell, "config": config, "config_sha256": canonical_sha256(config),
                   "proposal_base_seed": base_seed, "bank_manifest_sha256": file_hash(bank_dir / "sha256_manifest.json"),
                   "bank_metadata": generated["metadata"], "bank_seconds": bank_seconds,
                   "closure_and_scoring_seconds": time.perf_counter() - start - bank_seconds,
                   "proposal": scored, "structural_scores": structural, "rankings": rankings,
                   "scorable_fraction": len(eligible) / len(actions)}
        write_json(output / f"{cell_id}.json", receipt)
        receipts.append(receipt)
        print(f"{cell_id}: scored {len(eligible)}/{len(actions)} actions", flush=True)
    write_json(output / "proposal_freeze.json", {"design_sha256": file_hash(args.design), "source_commit": commit,
               "actions": list(actions.values()), "predictor_audit": audit, "proposal_paths": count,
               "truth_opened": False, "cells": receipts})


def simulate_chunk(params, seeds, completion_window):
    from src.ph_ctmc_sim import simulate_one_ph_ctmc

    outcomes = []
    for seed in seeds:
        raw = simulate_one_ph_ctmc(params, np.random.default_rng(seed), tau_min=0.0,
                                   record_job_completion_times=True)
        completions = np.asarray(raw["job_completion_times_min"], dtype=np.float64)
        outcomes.append((bool(raw["success"]), int(raw["shortfall"]), float(raw["L_hat_min"]),
                         int(np.count_nonzero(np.isfinite(completions) & (completions <= completion_window))),
                         raw["util_stage"], float(raw["util_agv"]), raw["block_sum"], raw["avg_W"], completions))
    return outcomes


def metrics(order, truth, *, k, tolerance):
    from src.oracle_diversity import _odh_ndcg_at_k

    ideal = sorted(truth, key=lambda key: (-truth[key], key))
    best = truth[ideal[0]]
    regret = best - truth[order[0]] if order else None
    shortlist_regret = best - max(truth[key] for key in order[:k]) if order else None
    return {"top_action": order[0] if order else None, "top_1_regret": regret,
            "top_1_near_optimal": regret is not None and regret <= tolerance,
            "shortlist_regret": shortlist_regret, "shortlist_near_optimal": shortlist_regret is not None and shortlist_regret <= tolerance,
            "ndcg_at_k": _odh_ndcg_at_k(order, ideal, truth, k=k) if order else None}


def truth(args, design, output):
    from src.case_3x4_delta5 import build_case_from_config
    from src.design_utils import apply_action
    from src.budgeted_action_ranking import build_seeded_random_ranking
    from src.full_state_graph_contract import canonical_sha256

    freeze = load_json(args.freeze)
    if freeze["design_sha256"] != file_hash(args.design) or freeze["truth_opened"] or freeze["actions"] != design["actions"]:
        raise ValueError("Truth requires the frozen outcome-independent proposals")
    count = 8 if args.smoke else design["pairs_per_replication"]
    reps = 1 if args.smoke else design["replications"]
    stride = design["seed_stride"]
    if count > stride or (not args.smoke and freeze["proposal_paths"] != design["proposal_paths"]):
        raise ValueError("Paired workload differs from the design")
    truth_root = design["truth_seed_root"] + (100000 if args.smoke else 0)
    if max(cell["proposal_base_seed"] + freeze["proposal_paths"] for cell in freeze["cells"]) > truth_root:
        raise ValueError("Proposal and truth seeds overlap")
    write_json(output / "truth_binding.json", {"proposal_freeze_sha256": file_hash(args.freeze),
               "pairs_per_replication": count, "replications": reps, "workers": args.workers,
               "throughput_window_min": design["throughput_window_min"], "design_sha256": file_hash(args.design)})
    raw_root = output / "raw"
    raw_root.mkdir()
    fields = ("success", "shortfall", "lateness", "completed_in_window", "util_stage", "util_agv", "block_sum", "avg_queue", "completion_times")
    per_action = {}
    start_time = time.perf_counter()
    chunk_size = 16
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        pending_counts = defaultdict(int)
        buffers = defaultdict(dict)
        for i, cell in enumerate(freeze["cells"]):
            if canonical_sha256(cell["config"]) != cell["config_sha256"]:
                raise ValueError(f"Transfer config hash changed: {cell['cell_id']}")
            for rep in range(reps):
                seed = truth_root + stride * (i * reps + rep)
                for action in freeze["actions"]:
                    params = build_case_from_config(apply_action(cell["config"], action["apply"]))
                    key = (cell["cell_id"], rep, action["action_id"])
                    for start in range(0, count, chunk_size):
                        seeds = range(seed + start, seed + min(start + chunk_size, count))
                        future = pool.submit(simulate_chunk, params, seeds, design["throughput_window_min"])
                        futures[future] = (key, start, seeds, params.stages)
                        pending_counts[key] += 1
        for future in as_completed(futures):
            key, start, seeds, stages = futures.pop(future)
            result = future.result()
            if len(result) != len(seeds):
                raise RuntimeError(f"Paired DES returned an incomplete chunk: {key}")
            buffers[key][start] = (list(seeds), result)
            pending_counts[key] -= 1
            if pending_counts[key]:
                continue
            chunks = buffers.pop(key)
            ordered = [chunks[i] for i in range(0, count, chunk_size)]
            seed_vector = np.concatenate([row[0] for row in ordered])
            if not np.array_equal(seed_vector, np.arange(seed_vector[0], seed_vector[0] + count)):
                raise RuntimeError(f"Paired DES seeds changed: {key}")
            rows = [row for _, batch in ordered for row in batch]
            values = {name: np.asarray(value) for name, value in zip(fields, zip(*rows), strict=True)}
            folded_name = f"{key[0]}__r{key[1]}__{key[2]}.npz"
            path = raw_root / folded_name
            np.savez_compressed(path, **values, seeds=seed_vector, stage_names=np.asarray(stages))
            per_action[key] = (path, values["success"].astype(float), values["completed_in_window"], seed_vector)
            print(f"Finished {key} ({len(per_action)} action/replication cells)", flush=True)
    summary = []
    for cell in freeze["cells"]:
        for rep in range(reps):
            cell_id = cell["cell_id"]
            _, baseline, _, seeds = per_action[cell_id, rep, "no_action"]
            uplift = {}
            rows = []
            for action in freeze["actions"]:
                action_id = action["action_id"]
                path, success, throughput, action_seeds = per_action[cell_id, rep, action_id]
                if not np.array_equal(seeds, action_seeds):
                    raise ValueError("CRN pairing differs within a transfer cell")
                delta = success - baseline
                uplift[action_id] = float(delta.mean())
                rows.append({"action_id": action_id, "sample_size": count, "success": float(success.mean()),
                             "uplift": uplift[action_id], "paired_se": float(delta.std(ddof=1) / math.sqrt(count)),
                             "completion_count_mean": float(throughput.mean()), "raw_sha256": file_hash(path), "raw_file": path.name})
            options = {"k": design["shortlist_size"], "tolerance": design["near_optimal_tolerance"]}
            rankings = {method: metrics(rank, uplift, **options) for method, rank in cell["rankings"].items()}
            random_rows = []
            for i in range(design["random_rankings"]):
                order = build_seeded_random_ranking(freeze["actions"], context_id=cell_id, seed=design["random_seed"] + i)
                random_rows.append(metrics(order, uplift, **options))
            write_json(output / f"random__{cell_id}__r{rep}.json", {"rows": random_rows})
            summary.append({"cell_id": cell_id, "replication": rep, "truth_base_seed": int(seeds[0]),
                            "baseline_success": float(baseline.mean()), "scorable_fraction": cell["scorable_fraction"],
                            "best_observed_uplift": max(uplift.values()), "actions": rows, "rankings": rankings,
                            "random": {key: np.quantile([row[key] for row in random_rows], [0.05, 0.5, 0.95]).tolist()
                                       for key in ("ndcg_at_k", "top_1_regret", "shortlist_regret")}})
    write_json(output / "transfer_summary.json", {"pairs": count, "replications": reps,
               "completed_simulations": sum(len(row[1]) for row in per_action.values()),
               "elapsed_seconds": time.perf_counter() - start_time, "rows": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["proposals", "truth"])
    for name in ("design", "protocol", "output", "published", "freeze"):
        parser.add_argument(f"--{name}", type=Path, required=name in {"design", "output"})
    parser.add_argument("--workers", type=int, default=54)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 61:
        parser.error("Windows process pool must contain 1 through 61 workers")
    design = load_json(args.design)
    args.output.mkdir(parents=True)
    if args.phase == "proposals":
        proposals(args, design, args.output)
    else:
        truth(args, design, args.output)


if __name__ == "__main__":
    main()
