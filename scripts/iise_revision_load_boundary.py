"""Audit the release-pressure ladder and locate certified changes in service and ranking."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.iise_revision_audit_transfer import clopper_pearson, simultaneous_difference_intervals
from scripts.iise_revision_followup import csv_table, require, throughput_intervals
from scripts.iise_revision_transfer import build_cells, file_hash, load_json, metrics, write_json


def validate_design(design, reference_path):
    require(file_hash(reference_path) == design["reference_transfer_sha256"], "Reference transfer design hash differs")
    original = load_json(reference_path)
    for key in ("actions", "shortlist_size", "near_optimal_tolerance", "throughput_window_min", "proposal_paths"):
        require(design[key] == original[key], f"Release-ladder design changed the reference {key}")
    cells = build_cells(design)
    endpoints = {cell["cell_id"]: cell for cell in build_cells(original)}
    for new, key in ((cells[0], "machine_reference"), (cells[-1], "high_release")):
        require(new["config"] == endpoints[key]["config"], f"Release-ladder endpoint differs from {key}")
    require(design["replications"] == 2 and design["pairs_per_replication"] <= design["seed_stride"],
            "Expected independent paired batches on disjoint seed blocks")
    ladder = design["release_ladder"]
    require(abs(ladder["service_family_alpha"] + ladder["paired_success_family_alpha"] - 0.05) <= 1e-12,
            "Joint service and ranking bands must spend 0.05 total error")
    return cells


def regret_bounds(shortlist, actions, intervals):
    lower = max(min(intervals[alt, selected][0] for selected in shortlist) for alt in actions)
    upper = min(max(intervals[alt, selected][1] for alt in actions) for selected in shortlist)
    return max(0.0, lower), min(1.0, upper)


def classify_service(bounds, floor):
    lower, upper = bounds
    if lower >= floor:
        return "meets"
    if upper < floor:
        return "below"
    return "unresolved"


def bracket(rows, field):
    meets = [r["release_total"] for r in rows if r[field] == "meets"]
    below = [r["release_total"] for r in rows if r[field] == "below"]
    if meets and below and max(meets) < min(below):
        return [max(meets), min(below)]
    return None


def pool_vectors(root, freeze, truth, design):
    actions = [row["action_id"] for row in design["actions"]]
    n, reps, stride = (design[name] for name in ("pairs_per_replication", "replications", "seed_stride"))
    rows = {(row["cell_id"], row["replication"]): row for row in truth["rows"]}
    require(len(rows) == len(truth["rows"]) == len(freeze["cells"]) * reps, "Invalid truth grid")
    for i, cell in enumerate(freeze["cells"]):
        name = cell["cell_id"]
        successes, completion = defaultdict(list), defaultdict(list)
        for rep in range(reps):
            row = rows[name, rep]
            seed = design["truth_seed_root"] + stride * (i * reps + rep)
            require(row["truth_base_seed"] == seed, f"Unplanned paired seeds for {name}/{rep}")
            for action in row["actions"]:
                key = action["action_id"]
                path = root / "truth/raw" / f"{name}__r{rep}__{key}.npz"
                require(file_hash(path) == action["raw_sha256"], f"Raw evidence changed: {path.name}")
                with np.load(path, allow_pickle=False) as raw:
                    require(np.array_equal(raw["seeds"], np.arange(seed, seed + n)), "Paired seed vector changed")
                    successes[key].append(raw["success"].astype(bool))
                    completion[key].append(raw["completed_in_window"])
        require(set(successes) == set(actions) and all(len(successes[key]) == reps for key in actions),
                "Cannot pool unmatched action batches")
        yield cell, {key: np.concatenate(successes[key]) for key in actions}, {
            key: np.concatenate(completion[key]) for key in actions
        }


def evaluate(run, design_path, reference_path, output):
    design = load_json(design_path)
    expected = validate_design(design, reference_path)
    freeze_path, truth_path = run / "proposals/proposal_freeze.json", run / "truth/transfer_summary.json"
    audit_path = run / "transfer_audit/audit.json"
    freeze, truth, audit = (load_json(path) for path in (freeze_path, truth_path, audit_path))
    require(audit["passed"] and audit["mode"] == "formal"
            and audit["proposal_freeze_sha256"] == file_hash(freeze_path)
            and audit["truth_summary_sha256"] == file_hash(truth_path)
            and freeze["design_sha256"] == file_hash(design_path) and not freeze["truth_opened"]
            and freeze["actions"] == design["actions"], "Full paired-DES audit is not bound to this experiment")
    require(len(freeze["cells"]) == len(expected), "Incomplete pressure ladder")
    for i, (cell, original) in enumerate(zip(freeze["cells"], expected, strict=True)):
        name = original["cell_id"]
        configuration = deepcopy(original["config"])
        configuration["case_id"] = name
        require(cell["cell_id"] == name and cell["config"] == configuration
                and cell["proposal_base_seed"] == design["proposal_seed_root"] + i * design["seed_stride"],
                f"Frozen release-ladder input differs: {name}")
    ladder = design["release_ladder"]
    n = truth["pairs"] * truth["replications"]
    levels = len(expected)
    require(truth["pairs"] == design["pairs_per_replication"] and truth["replications"] == design["replications"]
            and audit["completed_simulations_verified"] == n * levels * len(design["actions"]),
            "Unexpected sample size in the full DES audit")
    floor = ladder["service_reference"]
    tolerance = design["near_optimal_tolerance"]
    absolute_tail = ladder["service_family_alpha"] / (2 * levels * len(design["actions"]))
    load_rows, method_rows, action_rows, count_rows = [], [], [], []
    for cell, success, completion in pool_vectors(run, freeze, truth, design):
        total = cell["demand"]
        estimates = {key: float(y.mean()) for key, y in success.items()}
        uplift = {key: estimate - estimates["no_action"] for key, estimate in estimates.items()}
        bounds = {key: clopper_pearson(int(y.sum()), n, absolute_tail) for key, y in success.items()}
        best_bounds = tuple(max(b[i] for b in bounds.values()) for i in (0, 1))
        intervals = simultaneous_difference_intervals(success, ladder["paired_success_family_alpha"] / levels)
        spread_lower = max(pair[0] for pair in intervals.values())
        spread_upper = min(max(pair[1] for pair in intervals.values()), best_bounds[1])
        best = max(estimates.values())
        completion_means = {key: float(y.mean()) for key, y in completion.items()}
        throughput_order = sorted(success, key=lambda key: (-completion_means[key], key))
        throughput_top3 = [key for key in throughput_order if completion_means[key] >= completion_means[throughput_order[2]]]
        load_rows.append({
            "release_total": total, "demand_counts": "/".join(str(cell["config"]["demand"]["counts"][key]) for key in
                                                              ladder["extra_order_cycle"]),
            "baseline_p": estimates["no_action"], "baseline_p_lcb": bounds["no_action"][0],
            "baseline_p_ucb": bounds["no_action"][1], "baseline_service": classify_service(bounds["no_action"], floor),
            "catalog_best_p": best, "catalog_best_p_lcb": best_bounds[0], "catalog_best_p_ucb": best_bounds[1],
            "catalog_service": classify_service(best_bounds, floor),
            "catalog_spread": best - min(estimates.values()), "catalog_spread_lcb": spread_lower,
            "catalog_spread_ucb": spread_upper,
            "distinguishability": "within_tolerance" if spread_upper <= tolerance else
                                  "separated" if spread_lower > tolerance else "unresolved",
            "baseline_completion_mean": completion_means["no_action"], "best_completion_mean": max(completion_means.values()),
            "best_completion_action": throughput_order[0],
        })
        for key, prob in estimates.items():
            action_rows.append({"release_total": total, "action_id": key, "paired_paths": n,
                                "success_probability": prob, "success_lcb": bounds[key][0], "success_ucb": bounds[key][1]})
        for method, order in cell["rankings"].items():
            require(len(order) == len(success) and set(order) == set(success), f"Unscorable action at {total}/{method}")
            k = design["shortlist_size"]
            shortlist = order[:k]
            lower, upper = regret_bounds(shortlist, success, intervals)
            upper = min(upper, spread_upper)
            method_rows.append({
                "release_total": total, "method": method, **metrics(order, uplift, k=k, tolerance=tolerance),
                "shortlist_regret_lcb": lower, "shortlist_regret_ucb": upper,
                "shortlist_decision": "certified" if upper <= tolerance else "fails" if lower > tolerance else "unresolved",
                "throughput_top3_retained": len(set(shortlist).intersection(throughput_top3)),
                "throughput_top3_count_including_ties": len(throughput_top3),
                "throughput_regret": max(completion_means.values()) - max(completion_means[key] for key in shortlist),
                "shortlist": "|".join(shortlist),
            })
        count_rows.extend({"release_total": total, **row}
                          for row in throughput_intervals(completion, "pooled", ladder["throughput_family_alpha"] / levels))
    output.mkdir(parents=True)
    tables = {"load_grid.csv": load_rows, "success_by_action.csv": action_rows,
              "screening_by_load.csv": method_rows, "throughput_by_action.csv": count_rows}
    for name, rows in tables.items():
        csv_table(output / name, rows)
    summary = {
        "passed": True, "design_sha256": file_hash(design_path), "transfer_audit_sha256": file_hash(audit_path),
        "release_totals": ladder["totals"], "service_reference": floor, "screening_tolerance": tolerance,
        "paired_paths_per_action_per_load": n, "completed_simulations_verified": audit["completed_simulations_verified"],
        "baseline_service_bracket": bracket(load_rows, "baseline_service"),
        "catalog_service_bracket": bracket(load_rows, "catalog_service"),
        "confidence_method": "Joint exact 95% bands across all loads and actions; separate approximate 95% throughput family",
        "outputs": {name: file_hash(output / name) for name in tables},
    }
    write_json(output / "boundary_summary.json", summary)
    render_report(output, summary, load_rows, method_rows, count_rows)


def render_report(output, summary, load_rows, method_rows, count_rows):
    lines = ["# IISE 高释放负荷边界", "",
             f'全目录完成 {summary["completed_simulations_verified"]:,} 条动作级 DES 轨迹。'
             "每档池化两批独立种子，同一负荷的动作使用配对输入。", ""]
    for label, key in (("基准配置", "baseline_service_bracket"), ("九动作目录", "catalog_service_bracket")):
        crossing = summary[key]
        if crossing:
            lines.append(f'- {label}在 {crossing[0]} 件得到达标证书，在 {crossing[1]} 件得到低于服务线的证书。')
        else:
            lines.append(f"- {label}的服务区间按各负荷单独列示，本次未形成单一括区。")
    lines += ["", "服务参照为 0.95。括区针对所测订单构造序列。", "",
              "| 释放件数 | 基准按期概率 | 目录最优按期概率及联合区间 | 目录服务 | 目录概率极差上界 | 冻结 Graph-KBE 前五 regret 上界 | 240 分钟最高平均完工数 |",
              "| ---: | ---: | --- | --- | ---: | ---: | ---: |"]
    graph_rows = {r["release_total"]: r for r in method_rows if r["method"] == "G2_KBE_1"}
    labels = {"meets": "达标", "below": "低于服务线", "unresolved": "待判定"}
    for row in load_rows:
        ladder_result = graph_rows[row["release_total"]]
        lines.append(f'| {row["release_total"]} | {row["baseline_p"]:.4f} | '
                     f'{row["catalog_best_p"]:.4f} [{row["catalog_best_p_lcb"]:.4f}, {row["catalog_best_p_ucb"]:.4f}] | '
                     f'{labels[row["catalog_service"]]} | {row["catalog_spread_ucb"]:.4f} | '
                     f'{ladder_result["shortlist_regret_ucb"]:.4f} | {row["best_completion_mean"]:.2f} |')
    weak = [str(row["release_total"]) for row in load_rows if row["distinguishability"] == "within_tolerance"]
    if weak:
        lines += ["", "联合置信上界支持目录内所有按期成功率差均不超过 0.02 的档位为 " + "、".join(weak) + " 件。"]
    separated = [row["release_total"] for row in load_rows if row["distinguishability"] == "separated"]
    if separated:
        partition = {"certified": [], "fails": [], "unresolved": []}
        for total in separated:
            partition[graph_rows[total]["shortlist_decision"]].append(str(total))
        lines += ["", "在目录差异确定超过 0.02 的负荷上，Graph-KBE 前五短名单的判定如下。", ""]
        for decision, label in (("certified", "确定在 0.02 以内"), ("fails", "确定超过 0.02"),
                                ("unresolved", "区间仍跨越 0.02")):
            if partition[decision]:
                lines.append(f'- {label}的档位为 {"、".join(partition[decision])} 件。')
    high_total = load_rows[-1]["release_total"]
    high = next(row for row in count_rows if row["release_total"] == high_total
                and row["action"] == "g_machine_plus_1_and_agv_plus_1")
    lines += ["", f'{high_total} 件档位的 G +1、AGV +1 联合动作在 240 分钟内平均多完成 '
              f'{high["paired_mean"]:.2f} 件，跨负荷和动作的近似 95% 同时区间为 '
              f'[{high["simultaneous_lower_95"]:.2f}, {high["simultaneous_upper_95"]:.2f}] 件。']
    lines += ["", "合稿时用服务括区回答可交付性，用目录极差及短名单 regret 分别解释有区分度的负荷和区分度消失的负荷。"
              "240 分钟完工量及其配对区间提供补充的产出证据。", "",
              "[服务和边界](load_grid.csv) · [各动作成功率](success_by_action.csv) · [逐负荷筛选](screening_by_load.csv) · "
              "[吞吐配对区间](throughput_by_action.csv) · [验收与哈希](boundary_summary.json)", ""]
    (output / "load_boundary_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "design", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.run, args.design, args.reference, args.output)


if __name__ == "__main__":
    main()
