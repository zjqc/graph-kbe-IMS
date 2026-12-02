"""Audit the additional IISE comparisons using frozen DES outcomes."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t

from scripts.iise_revision_audit_transfer import simultaneous_difference_intervals
from scripts.iise_revision_publication import close, require
from scripts.iise_revision_transfer import file_hash, load_json, metrics, rank_scores, structural_ranking, write_json


def csv_table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def authenticated_json(path, sha):
    require(file_hash(path) == sha, f"Unexpected source hash: {path}")
    return load_json(path)


def load_transfer(args, design):
    proposal_path = args.proposal_run / "proposals" / "proposal_freeze.json"
    summary_path = args.des_run / "truth" / "transfer_summary.json"
    proposal = authenticated_json(proposal_path, design["transfer_proposal_sha256"])
    summary = authenticated_json(summary_path, design["transfer_truth_sha256"])
    audit = authenticated_json(args.des_run / "audit" / "audit.json", design["transfer_audit_sha256"])
    transfer = load_json(args.transfer_design)
    require(not proposal["truth_opened"] and proposal["design_sha256"] == file_hash(args.transfer_design)
            and proposal["actions"] == transfer["actions"] and audit["passed"]
            and audit["proposal_freeze_sha256"] == file_hash(proposal_path)
            and audit["truth_summary_sha256"] == file_hash(summary_path), "Transfer certification differs")
    cells = {row["cell_id"]: row for row in proposal["cells"]}
    actions = {row["action_id"]: row for row in proposal["actions"]}
    n = transfer["pairs_per_replication"]
    require(len(cells) == 6 and len(actions) == 9 and n == summary["pairs"], "Formal transfer dimensions differ")
    require(len(summary["rows"]) == len(cells) * transfer["replications"]
            and len({(r["cell_id"], r["replication"]) for r in summary["rows"]}) == len(summary["rows"]),
            "Transfer evaluation batch is missing or duplicated")
    batches = []
    for row in summary["rows"]:
        cell, rep = row["cell_id"], row["replication"]
        expected_seed = transfer["truth_seed_root"] + transfer["seed_stride"] * (
            list(cells).index(cell) * transfer["replications"] + rep
        )
        require(expected_seed == row["truth_base_seed"], "Archived CRN seed range differs")
        seeds = np.arange(expected_seed, expected_seed + n)
        success, counts = {}, {}
        for archived in row["actions"]:
            key = archived["action_id"]
            path = args.des_run / "truth" / "raw" / archived["raw_file"]
            require(path.name == f"{cell}__r{rep}__{key}.npz" and file_hash(path) == archived["raw_sha256"],
                    f"Raw DES archive differs: {path}")
            with np.load(path, allow_pickle=False) as raw:
                completion = raw["completion_times"]
                require(completion.shape == (n, cells[cell]["demand"]) and np.array_equal(raw["seeds"], seeds),
                        f"Unexpected pairing or completion shape: {path}")
                counts[key] = np.count_nonzero(np.isfinite(completion) & (completion <= transfer["throughput_window_min"]), axis=1)
                require(np.array_equal(counts[key], raw["completed_in_window"]) and raw["success"].shape == (n,),
                        f"Throughput or success vector changed: {path}")
                success[key] = raw["success"].astype(bool)
            close(counts[key].mean(), archived["completion_count_mean"], "Archived throughput mean differs")
            close(success[key].mean(), archived["success"], "Archived success mean differs")
        require(set(success) == set(actions) and len(row["actions"]) == len(actions), "Transfer action support differs")
        uplift = {key: float((vector.astype(float) - success["no_action"]).mean()) for key, vector in success.items()}
        for method, ranking in cells[cell]["rankings"].items():
            require(metrics(ranking, uplift, k=transfer["shortlist_size"], tolerance=transfer["near_optimal_tolerance"])
                    == row["rankings"][method], f"Published comparator changed for {cell}/{rep}/{method}")
        batches.append((cell, rep + 1, uplift, simultaneous_difference_intervals(success, 0.05), counts))
    return transfer, summary, cells, actions, batches


def e2_evaluate(output, design, transfer, cells, actions, batches):
    from src.budgeted_action_ranking import build_seeded_random_ranking

    e2 = design["e2"]
    unit_actions = {key for key, row in actions.items() if row["cost"] <= e2["budget"]}
    require(unit_actions == {"no_action", "g_machine_plus_1", "m_machine_plus_1", "agv_plus_1",
                            "g_input_buffer_plus_2", "d_output_buffer_plus_2"}, "Unit-budget action support differs")
    cost_penalty = e2["kappa"] / e2["beta"]
    rows = []
    random_orders = {
        cell: [build_seeded_random_ranking(list(actions.values()), context_id=cell, seed=transfer["random_seed"] + i)
               for i in range(transfer["random_rankings"])]
        for cell in cells
    }
    for cell, batch, uplift, bounds, _counts in batches:
        unit_truth = {action: uplift[action] for action in actions if action in unit_actions}
        economic = {key: uplift[key] - cost_penalty * actions[key]["cost"] for key in actions}
        economic_best = rank_scores(economic, actions)[0]
        rankings = [(method, "", order) for method, order in cells[cell]["rankings"].items()]
        rankings += [("random", i, order) for i, order in enumerate(random_orders[cell], start=1)]
        for method, draw, order in rankings:
            require(len(order) == len(actions) and set(order) == set(actions), "Incomplete transfer comparator ranking")
            unit_order = [key for key in order if key in unit_actions]
            result = metrics(unit_order, unit_truth, k=e2["shortlist_size"], tolerance=transfer["near_optimal_tolerance"])
            selected = order[0]
            cost_upper = max(bounds[key, selected][1] - cost_penalty * (actions[key]["cost"] - actions[selected]["cost"])
                             for key in actions)
            cost_regret = economic[economic_best] - economic[selected]
            require(0 <= cost_regret <= cost_upper + 1e-12, "Cost-adjusted regret falls outside its upper bound")
            rows.append(dict(cell=cell, batch=batch, method=method, random_draw=draw, **result,
                             shortlist_contains_best=result["shortlist_regret"] == 0.0,
                             full_catalog_top_action=selected, cost_adjusted_best_action=economic_best,
                             cost_adjusted_regret=cost_regret, cost_adjusted_regret_ucb=cost_upper))
    fields = ("top_1_near_optimal", "top_1_regret", "shortlist_contains_best", "ndcg_at_k",
              "cost_adjusted_regret", "cost_adjusted_regret_ucb")
    overview = []
    for method in [*next(iter(cells.values()))["rankings"], "random"]:
        selected = [row for row in rows if row["method"] == method]
        overview.append(dict(method=method, scenario_batches=len(batches), evaluated_rankings=len(selected),
                             **{key: mean(row[key] for row in selected) for key in fields},
                             max_cost_adjusted_regret_ucb=max(row["cost_adjusted_regret_ucb"] for row in selected)))
    csv_table(output / "e2_by_batch.csv", rows)
    csv_table(output / "e2_summary.csv", overview)


def e3_evaluate(args, output):
    from src.full_state_graph_contract import canonical_sha256
    from src.oracle_diversity_round5 import _evaluate_round5_method_rows, load_oracle_round5_protocol
    from src.oracle_diversity_round5_runner import build_round5_fixed_contexts, compile_round5_primary_action_support

    design = load_json(args.sensitivity_design)
    proposals = authenticated_json(args.case1 / "proposal" / "proposal_artifact.json", design["case1_proposals_sha256"])
    truth = authenticated_json(args.case1 / "analysis" / "assessments.json", design["case1_truth_sha256"])
    root = Path.cwd()
    protocol = load_oracle_round5_protocol(args.case_protocol, repo_root=root)
    actions = compile_round5_primary_action_support(protocol, repo_root=root)["primary_actions"]
    require(len(actions) == 18 and {row["action_id"] for row in actions} == set(proposals["primary_action_ids"])
            and all(row["cost"] <= 1 for row in actions), "Experiment 1 action catalog differs")
    contexts = build_round5_fixed_contexts(protocol, repo_root=root)
    original = {row["analysis_context_id"]: row for row in proposals["contexts"]}
    assessments = {row["analysis_context_id"]: row for row in truth["assessments"]}
    require(len(contexts) == 8 and set(original) == set(assessments), "Experiment 1 context coverage differs")
    rows, ranks = [], []
    cost = {row["action_id"]: row["cost"] for row in actions}
    for context in contexts:
        key = context["analysis_context_id"]
        config = context["proposal_config"]
        require(canonical_sha256(config) == original[key]["proposal_config_sha256"], f"Experiment 1 config differs: {key}")
        scores = structural_ranking(config, actions)
        order = sorted(scores, key=lambda action: (-scores[action][0], -scores[action][1], cost[action], action))
        published = original[key]["ranking_candidates"]["budget_rankings"]["1"]["G2_KBE_1"]
        rankings = {"static_workload": order, "G2_KBE_1": published}
        rows.append({**assessments[key], "rankings": rankings})
        ranks.extend(dict(context=key, rank=i, action=action, cost=cost[action], max_load_reduction=scores[action][0],
                          summed_load_reduction=scores[action][1]) for i, action in enumerate(order, start=1))
    # The original tab:7 uses the family-restricted practical oracle set and the
    # same deterministic raw oracle tie-break as the publication evaluator.
    family_map = protocol["primary_estimand"]["frozen_signature_family_map"]
    result = [_evaluate_round5_method_rows(rows, actions=actions, method_id=method, family_map=family_map)
              for method in ("static_workload", "G2_KBE_1")]
    anchor = result[1]
    require(tuple(anchor[key] for key in ("mechanism_family_match_count", "practical_top1_match_count",
                                         "raw_exact_top1_match_count", "top3_practical_coverage_count")) == (8, 8, 4, 8),
            "Experiment 1 published tab:7 counts did not reproduce")
    detail = [{**row, "practical_oracle_action_ids": "|".join(row["practical_oracle_action_ids"])}
              for method in result for row in method["context_rows"]]
    csv_table(output / "e3_by_context.csv", detail)
    csv_table(output / "e3_rankings.csv", ranks)
    csv_table(output / "e3_summary.csv", [{key: value for key, value in row.items() if key not in {"context_rows", "family_recalls"}}
                                          | {"machine_recall": row["family_recalls"]["machine"],
                                             "transport_recall": row["family_recalls"]["transport"]} for row in result])


def e4_evaluate(output, design, batches):
    result, pooled = [], {}
    alpha = design["e4"]["alpha"]
    for cell, batch, _uplift, _bounds, counts in batches:
        if cell != "high_release":
            continue
        for key, vector in counts.items():
            pooled.setdefault(key, []).append(vector)
        result.extend(throughput_intervals(counts, batch, alpha))
    require(len(result) == 18 and all(len(v) == 2 for v in pooled.values()), "Missing high-release paired replication")
    result.extend(throughput_intervals({key: np.concatenate(v) for key, v in pooled.items()}, "pooled", alpha))
    csv_table(output / "e4_throughput.csv", result)


def throughput_intervals(counts, batch, alpha):
    baseline = counts["no_action"]
    n = len(baseline)
    critical = t.ppf(1 - alpha / 2, n - 1)
    simultaneous = t.ppf(1 - alpha / (2 * (len(counts) - 1)), n - 1)
    rows = []
    for key, vector in counts.items():
        delta = vector - baseline
        estimate = float(delta.mean())
        se = delta.std(ddof=1) / math.sqrt(n)
        rows.append(dict(batch=batch, action=key, pairs=n, baseline_mean=baseline.mean(), action_mean=vector.mean(),
                         paired_mean=estimate, paired_se=se, lower_95=estimate - critical * se,
                         upper_95=estimate + critical * se, simultaneous_lower_95=estimate - simultaneous * se,
                         simultaneous_upper_95=estimate + simultaneous * se))
    return rows


def e5_evaluate(args, output, design, transfer, summary, cells):
    environments = [load_json(run / "logs" / "environment.json") for run in (args.proposal_run, args.des_run)]
    hardware = ("host", "logical_cpus", "physical_cpus", "ram_bytes", "python", "gpu", "cuda", "torch", "threads")
    require(all(environments[0][key] == environments[1][key] for key in hardware), "Archived hardware/runtime differs")
    truth_cmd = load_json(args.des_run / "logs" / "truth.command.json")
    truth_workers = int(truth_cmd["arguments"][truth_cmd["arguments"].index("--workers") + 1])
    require(truth_workers == design["e5"]["des_workers"] and all(cell["bank_metadata"]["worker_slots"] == design["e5"]["proposal_workers"]
                for cell in cells.values()), "Transfer timing worker budgets differ")
    for run, step in ((args.proposal_run, "proposals"), (args.des_run, "truth")):
        require((run / "logs" / f"{step}.exit_code.txt").read_text().strip() == "0", f"Unsuccessful timed step: {step}")
    timing = [dict(cell=key, actions=len(transfer["actions"]), proposal_paths=transfer["proposal_paths"],
                   bank_seconds=cell["bank_seconds"], closure_and_scoring_seconds=cell["closure_and_scoring_seconds"],
                   total_screen_seconds=cell["bank_seconds"] + cell["closure_and_scoring_seconds"])
              for key, cell in cells.items()]
    csv_table(output / "e5_screening_wall_time.csv", timing)
    elapsed = summary["elapsed_seconds"]
    screen = sum(row["total_screen_seconds"] for row in timing)
    score = sum(row["closure_and_scoring_seconds"] for row in timing)
    reps = transfer["replications"]
    csv_table(output / "e5_wall_time_summary.csv", [dict(
        host=environments[0]["host"], gpu=environments[0]["gpu"], scenarios=len(cells),
        actions_per_scenario=len(transfer["actions"]), proposal_workers=design["e5"]["proposal_workers"], des_workers=truth_workers,
        des_pairs_per_action_batch=transfer["pairs_per_replication"], des_batches_per_scenario=reps,
        des_measured_total_seconds=elapsed, des_seconds_per_scenario_batch_amortized=elapsed / len(summary["rows"]),
        des_seconds_per_six_scenarios_one_batch_amortized=elapsed / reps, screening_bank_total_seconds=screen - score,
        screening_closure_and_scoring_total_seconds=score, screening_including_bank_total_seconds=screen,
        amortized_des_over_screening_ratio=elapsed / reps / screen, action_wall_times_available=False,
    )])


def e1_evaluate(output, args, design, cells, actions, batches):
    paths = dict(value.split("=", 1) for value in args.refit_root)
    e1 = design["e1"]
    expected_cells = set(e1["development_base_seeds"])
    require(set(paths) == expected_cells and len(paths) == len(args.refit_root), "Missing or duplicated E1 refit root")
    results, training, freezes = [], [], {}
    for cell, folder in paths.items():
        root = Path(folder)
        require((root.parent / "logs" / "refit.exit_code.txt").read_text().strip() == "0", f"Refit step unsuccessful: {cell}")
        freeze_path = root / "refit_freeze.json"
        freeze = load_json(freeze_path)
        freezes[cell] = file_hash(freeze_path)
        require(freeze["cell"] == cell and not freeze["truth_opened"]
                and freeze["transfer_proposal_sha256"] == design["transfer_proposal_sha256"]
                and freeze["design_sha256"] == file_hash(args.design), f"Refit freeze identity differs: {cell}")
        development = authenticated_json(root / "development.json", freeze["development_sha256"])
        anchor = authenticated_json(root / "frozen_anchor.json", freeze["frozen_anchor_sha256"])
        require(anchor["ranking"] == cells[cell]["rankings"]["G2_KBE_1"], f"Frozen ranking differs: {cell}")
        seeds = load_json(args.sensitivity_design)["model_seeds"]
        require(development["seed_range"] == [e1["development_base_seeds"][cell],
                e1["development_base_seeds"][cell] + max(e1["path_counts"]) - 1], f"Development seeds differ: {cell}")
        require(development["config_sha256"] == cells[cell]["config_sha256"], f"Development config differs: {cell}")
        subsets = [set(development["subsets"][str(n)]["path_ids"]) for n in e1["path_counts"]]
        require([len(ids) for ids in subsets] == e1["path_counts"] and subsets[0] < subsets[-1], "E1 whole paths are not nested")
        arms = {f"{mode}_{n}" for mode in e1["epochs"] for n in e1["path_counts"]}
        require(set(freeze["runs"]) == arms, "Missing refit arm")
        orders = {"frozen": anchor["ranking"]}
        for arm, row in freeze["runs"].items():
            n, mode = row["path_count"], row["mode"]
            require(arm == f"{mode}_{n}" and [fit["seed"] for fit in row["fits"]] == seeds, "Refit design identity differs")
            score_path = root / f"{arm}.npz"
            require(file_hash(score_path) == row["path_scores_sha256"], "Refit score checksum differs")
            with np.load(score_path, allow_pickle=False) as data:
                response = data["path_responses"]
                require(data["action_ids"].tolist() == list(actions) and data["model_seeds"].tolist() == seeds
                        and response.shape == (len(actions), len(seeds), cells[cell]["bank_metadata"]["path_count"])
                        and np.all(np.isfinite(response)) and np.all(response[list(actions).index("no_action")] == 0),
                        "Path-level scores are incomplete or invalid")
            scores = dict(zip(actions, response.mean(axis=(1, 2)), strict=True))
            for key, score in scores.items():
                close(score, row["scores"][key], "Refit mean score does not recompute")
            order = rank_scores(scores, actions)
            require(order == row["ranking"], "Refit ranking changed after freeze")
            orders[arm] = order
            for fit in row["fits"]:
                member = root / f"{arm}_{fit['seed']}"
                require(fit == load_json(member / "complete.json") and fit["epochs"] == e1["epochs"][mode]
                        and fit["dataset_sha256"] == development["dataset_sha256"]
                        and file_hash(member / "weights.pt") == fit["weights_sha256"], "Refit member provenance differs")
                training.append(dict(cell=cell, arm=arm, path_count=n, development_paths_generated=max(e1["path_counts"]),
                                     development_positive_paths=development["subsets"][str(n)]["positive_paths"],
                                     bank_seconds=development["bank_seconds"], materialization_seconds=development["materialization_seconds"],
                                     closure_seconds=freeze["closure_seconds"], scoring_seconds=row["scoring_seconds"], **fit))
        for batch_cell, batch, truth, bounds, _ in batches:
            if batch_cell != cell:
                continue
            upper = {a: max(bounds[b, a][1] for b in actions) for a in actions}
            for name, ranking in orders.items():
                outcome = metrics(ranking, truth, k=5, tolerance=0.02)
                results.append(dict(cell=cell, batch=batch, arm=name, **outcome,
                                    shortlist_contains_best=outcome["shortlist_regret"] == 0,
                                    shortlist_regret_ucb=min(upper[a] for a in ranking[:5])))
    csv_table(output / "e1_by_batch.csv", results)
    csv_table(output / "e1_training_time.csv", training)
    fields = ("top_1_near_optimal", "top_1_regret", "shortlist_contains_best", "ndcg_at_k", "shortlist_regret_ucb")
    csv_table(output / "e1_summary.csv", [
        dict(arm=arm, batches=len(rows), **{key: mean(row[key] for row in rows) for key in fields},
             max_shortlist_regret_ucb=max(row["shortlist_regret_ucb"] for row in rows))
        for arm in sorted({row["arm"] for row in results})
        for rows in [[row for row in results if row["arm"] == arm]]
    ])
    return freezes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("e1", "e2-e5"))
    for name in ("design", "transfer-design", "sensitivity-design", "proposal-run", "des-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--case1", type=Path)
    parser.add_argument("--case-protocol", type=Path)
    parser.add_argument("--refit-root", action="append")
    args = parser.parse_args()
    design = load_json(args.design)
    if args.phase == "e1":
        require(args.refit_root and all((Path(value.split("=", 1)[1]) / "refit_freeze.json").is_file()
                                       for value in args.refit_root), "Wait for all E1 ranking freezes before opening evaluation truth")
    args.output.mkdir(parents=True)
    transfer, summary, cells, actions, batches = load_transfer(args, design)
    if args.phase == "e1":
        freezes = e1_evaluate(args.output, args, design, cells, actions, batches)
    else:
        e2_evaluate(args.output, design, transfer, cells, actions, batches)
        e3_evaluate(args, args.output)
        e4_evaluate(args.output, design, batches)
        e5_evaluate(args, args.output, design, transfer, summary, cells)
        freezes = {}
    write_json(args.output / "audit.json", {
        "passed": True, "design_sha256": file_hash(args.design), "phase": args.phase,
        "proposal_sha256": design["transfer_proposal_sha256"], "paired_truth_sha256": design["transfer_truth_sha256"],
        "reference_des_trajectories_reused": summary["completed_simulations"], "additional_action_des_trajectories": 0,
        "refit_ranking_freeze_sha256": freezes,
        "outputs": {path.name: file_hash(path) for path in sorted(args.output.glob("*.csv"))},
    })


if __name__ == "__main__":
    main()
