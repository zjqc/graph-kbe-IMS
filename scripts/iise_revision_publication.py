"""Verify IISE return bundles and generate TeX rows for the revision."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.iise_revision_transfer import file_hash, load_json, metrics, write_json

RUNS = {
    "proposal": ("iise-20261125-xfer-c6c72177", -1),
    "des": ("iise-20261125-des-3ace99", 0),
    "sensitivity": ("iise-20261125-sensgate-b27a44", 0),
    "anchor": ("iise-20261125-case1g-6c8de5", 0),
    "fit400": ("iise-20261125-fit400-41294c", 0),
    "fit800": ("iise-20261125-fit800-4a8a61", 0),
}
CELL_NAMES = {
    "machine_reference": "Machine reference",
    "transport_reference": "Transport reference",
    "far_capacity": "Large capacity shift",
    "high_release": "Higher release load",
    "split_grinding_adjacent": "Adjacent grinding split",
    "split_grinding_separate": "Separate grinding split",
}
METHOD_NAMES = {
    "G2_KBE_1": "Graph-KBE",
    "structural": "Structural workload",
    "RA_G2_025": "Ridge-anchored Graph-KBE",
    "projected_ridge": "Projected ridge",
    "random": "Random screening",
}
ACTION_LABELS = {
    "m_machine_plus_1": "$\\mathrm{M}+1$",
    "g_machine_plus_2": "$\\mathrm{G}+2$",
    "g_machine_plus_1_and_agv_plus_1": "$\\mathrm{G}+1,\\ \\mathrm{AGV}+1$",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right, message):
    require(math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12), message)


def verify_archive(base, tag):
    name, exit_code = RUNS[tag]
    archive = base / name / "collected"
    manifest_file = archive / "archive_manifest.json"
    manifest = load_json(manifest_file)
    evidence = archive / "evidence"
    expected = manifest["files"]
    observed = {p.relative_to(evidence).as_posix(): p for p in evidence.rglob("*") if p.is_file()}
    require(set(observed) == set(expected), f"{name}: files do not match the archive manifest")
    require(manifest["hostname"] == "DESKTOP-UFHC5RJ", f"{name}: unexpected host")
    require(manifest["run_exit_code"] == exit_code, f"{name}: unexpected exit code")
    require(file_hash(archive / "evidence.zip") == manifest["archive_sha256"], f"{name}: zip hash differs")
    for label, path in observed.items():
        require(file_hash(path) == expected[label], f"{name}: changed output {label}")
    return evidence, {"run": name, "verified_files": len(expected), "archive_sha256": manifest["archive_sha256"],
                      "manifest_sha256": file_hash(manifest_file), "exit_code": exit_code}


def check_transfer(evidence, proposal, config_file):
    audit = load_json(evidence / "audit" / "audit.json")
    design = load_json(config_file)
    summary_path = evidence / "truth" / "transfer_summary.json"
    freeze_path = proposal / "proposals" / "proposal_freeze.json"
    freeze = load_json(freeze_path)
    truth = load_json(summary_path)
    binding = load_json(evidence / "truth" / "truth_binding.json")
    cells = {row["cell_id"]: row for row in freeze["cells"]}
    actions = {row["action_id"] for row in design["actions"]}
    require(audit["passed"] and audit["mode"] == "formal" and not freeze["truth_opened"], "Transfer audit did not pass")
    require(file_hash(freeze_path) == audit["proposal_freeze_sha256"] == binding["proposal_freeze_sha256"],
            "Transfer proposal binding differs")
    require(file_hash(summary_path) == audit["truth_summary_sha256"], "Transfer summary binding differs")
    require(file_hash(config_file) == freeze["design_sha256"] == binding["design_sha256"], "Transfer design binding differs")
    require(set(cells) == set(CELL_NAMES) and all(cell["scorable_fraction"] == 1 for cell in cells.values()),
            "Unexpected transfer scenario or scoring coverage")
    ranking_table = read_csv(evidence / "audit" / "rankings.csv")
    reported = {(x["cell"], int(x["replication"]) - 1, x["method"]): x for x in ranking_table}
    expected_reps = {(cell, rep) for cell in cells for rep in range(design["replications"])}
    require(len(ranking_table) == len(reported) == len(expected_reps) * 4, "Unexpected transfer ranking coverage")
    require({(row["cell_id"], row["replication"]) for row in truth["rows"]} == expected_reps
            and len(truth["rows"]) == len(expected_reps), "Unexpected transfer truth coverage")
    all_rankings = {key: [] for key in METHOD_NAMES}
    detail = []
    counts = {}
    vector_count = 0
    for row in truth["rows"]:
        cell, rep = row["cell_id"], int(row["replication"])
        vectors, completed = {}, {}
        require({x["action_id"] for x in row["actions"]} == actions, f"{cell}: action set differs")
        for action in row["actions"]:
            key = action["action_id"]
            path = evidence / "truth" / "raw" / action["raw_file"]
            require(file_hash(path) == action["raw_sha256"], f"{cell}: path hash differs")
            with np.load(path, allow_pickle=False) as z:
                vector = z["success"]
                seeds = np.arange(row["truth_base_seed"], row["truth_base_seed"] + design["pairs_per_replication"])
                require(np.array_equal(z["seeds"], seeds) and vector.shape == seeds.shape
                        and np.isin(vector, (0, 1)).all(), f"{cell}: CRN alignment differs")
                times = z["completion_times"]
                n_done = np.count_nonzero(times <= design["throughput_window_min"], axis=1)
                require(times.shape == (len(seeds), cells[cell]["demand"])
                        and np.array_equal(n_done, z["completed_in_window"]), f"{cell}: throughput does not recompute")
                vectors[key] = vector.astype(float)
                completed[key] = float(n_done.mean())
            close(completed[key], action["completion_count_mean"], f"{cell}: mean throughput differs")
            close(vectors[key].mean(), action["success"], f"{cell}: reliability differs")
            vector_count += 1
        baseline = vectors["no_action"]
        uplift = {key: float((value - baseline).mean()) for key, value in vectors.items()}
        close(baseline.mean(), row["baseline_success"], f"{cell}: baseline differs")
        for key, order in cells[cell]["rankings"].items():
            values = metrics(order, uplift, k=design["shortlist_size"], tolerance=design["near_optimal_tolerance"])
            audit_row = reported[cell, rep, key]
            for metric in ("ndcg_at_k", "top_1_regret", "shortlist_regret"):
                close(values[metric], row["rankings"][key][metric], f"{cell}/{rep}/{key}: {metric} differs")
                close(values[metric], audit_row[metric], f"{cell}/{rep}/{key}: ranking audit differs")
            for metric in ("top_action", "top_1_near_optimal", "shortlist_near_optimal"):
                require(values[metric] == row["rankings"][key][metric]
                        and str(values[metric]) == audit_row[metric], f"{cell}/{rep}/{key}: {metric} differs")
            all_rankings[key].append(values)
        detail.append({"cell": cell, "replication": rep + 1, "baseline": float(baseline.mean()),
                       "best": max(float(v.mean()) for v in vectors.values()),
                       "top_action": row["rankings"]["G2_KBE_1"]["top_action"],
                       "top1_regret": row["rankings"]["G2_KBE_1"]["top_1_regret"],
                       "shortlist_ucb": float(reported[cell, rep, "G2_KBE_1"]["shortlist_regret_ucb"])})
        counts[cell, rep] = completed
        random = load_json(evidence / "truth" / f"random__{cell}__r{rep}.json")["rows"]
        require(len(random) == design["random_rankings"], f"{cell}: random comparator count differs")
        all_rankings["random"].extend(random)
    sample_size = design["pairs_per_replication"]
    require(vector_count == audit["raw_vectors_verified"]
            and vector_count * sample_size == audit["completed_simulations_verified"] == truth["completed_simulations"],
            "Transfer audit totals differ")
    return detail, all_rankings, counts, audit


def check_sensitivity(evidence, anchor, fit_roots, design_path):
    design = load_json(design_path)
    audit = load_json(evidence / "audit" / "audit.json")
    validation = evidence / "validation"
    screening = evidence / "case1_sensitivity"
    summary_path = validation / "validation_summary.json"
    screen_path = screening / "case1_sensitivity_summary.json"
    original = load_json(anchor / "case1_anchor" / "proposal_freeze.json")
    require(not original["truth_read"] and all(row["historical_scores_reproduced"] for row in original["rows"]),
            "Original screening scores did not reproduce")
    require(audit["passed"] and file_hash(summary_path) == audit["validation_summary_sha256"]
            and file_hash(screen_path) == audit["screen_summary_sha256"], "Sensitivity audit binding differs")
    require(audit["frozen_truth_sha256"] == design["case1_truth_sha256"], "Case 1 reference hash differs")
    subset_paths = [fit / "fits" / "whole_path_subsets.json" for fit in fit_roots]
    subset_maps = [load_json(path) for path in subset_paths]
    require(subset_maps[0] == subset_maps[1], "Training workers have different subsets")
    counts = design["path_counts"]
    ids = subset_maps[0][str(counts[-1])]["path_ids"]
    require(ids == list(range(counts[-1])), "Development path identifiers differ")
    permutation = np.random.default_rng(design["subset_seed"]).permutation(ids)
    for count in counts:
        require(subset_maps[0][str(count)]["path_ids"] == sorted(permutation[:count].tolist()),
                f"{count}: path IDs differ from frozen nested sample")
    fit_receipts = {}
    for count, subset_path in zip(counts[:-1], subset_paths, strict=True):
        fit_receipts[count] = []
        for seed in design["model_seeds"]:
            receipt = load_json(subset_path.parent / f"n{count}_seed{seed}" / "complete.json")
            require(receipt["path_count"] == count and receipt["seed"] == seed
                    and receipt["epochs"] == design["epochs"]
                    and receipt["subset_receipt_sha256"] == file_hash(subset_path),
                    f"{count}/{seed}: training receipt differs")
            fit_receipts[count].append(receipt)
    size_rows = read_csv(evidence / "audit" / "sensitivity_summary.csv")
    require([int(row["training_paths"]) for row in size_rows] == counts, "Unexpected training sizes")
    screen = load_json(screen_path)
    summary = load_json(summary_path)
    with np.load(validation / "validation_predictions.npz", allow_pickle=False) as raw:
        weights = np.bincount(raw["path_ids"])
        require(len(weights) == audit["validation_paths"] == design["validation_paths"]
                and np.all(weights == design["validation_rows_per_path"]),
                "Independent validation coverage differs")
        y = raw["outcomes"]
        for row in size_rows:
            group = row["checkpoint_group"]
            losses = np.bincount(raw["path_ids"], weights=(raw[group] - y) ** 2) / weights
            close(losses.mean(), row["ensemble_brier"], "Brier loss differs")
            close(losses.mean(), summary["brier"][group], "Brier summary differs")
            seed_losses, seed_ndcgs = [], []
            for seed in design["model_seeds"]:
                member = f"{group}_seed{seed}"
                seed_loss = np.mean(np.bincount(raw["path_ids"], weights=(raw[member] - y) ** 2) / weights)
                close(seed_loss, summary["brier"][member], f"{member}: Brier loss differs")
                seed_losses.append(seed_loss)
                seed_ndcgs.append(mean(context["rows"][member]["ndcg_at_k"] for context in screen["per_context"]))
            for label, values in (("brier", seed_losses), ("ndcg", seed_ndcgs)):
                close(min(values), row[f"single_seed_{label}_min"], f"{group}: {label} minimum differs")
                close(max(values), row[f"single_seed_{label}_max"], f"{group}: {label} maximum differs")
            if group != summary["full_control"]:
                interval = summary["paired_whole_path_bootstrap_difference_vs_full"][group]["interval_95"]
                for endpoint, number in zip(("lower", "upper"), interval, strict=True):
                    close(number, row[f"brier_delta_ci_{endpoint}"], f"{group}: interval differs")
            for key in ("ndcg_at_k", "top_1_regret", "top_1_near_optimal", "shortlist_regret"):
                scores = [context["rows"][group][key] for context in screen["per_context"]]
                require(len(scores) == audit["screening_contexts"], "Sensitivity context coverage differs")
                close(mean(scores), row[key], f"Case 1 summary differs on {key}")
    return size_rows, fit_receipts, audit


def macro(name, value):
    return f"\\newcommand{{\\IISE{name}}}{{{value}}}"


def row(values):
    return " & ".join(map(str, values)) + r" \\"


def render(size_rows, fit_receipts, transfer_rows, rankings, counts):
    out = ["% Generated by scripts/iise_revision_publication.py from verified archives."]
    sens_rows = []
    for record in size_rows:
        lo, hi = (float(record[f"brier_delta_ci_{end}"]) for end in ("lower", "upper"))
        interval = f"[{lo:.5f}, {hi:.5f}]" if lo or hi else "Reference"
        sens_rows.append(row([record["training_paths"], f'{float(record["ensemble_brier"]):.5f}', interval,
                              f'{float(record["ndcg_at_k"]):.3f}', f'{float(record["top_1_regret"]):.3f}',
                              f'{round(float(record["top_1_near_optimal"]) * 8)}/8']))
    out.extend([r"\newcommand{\IISESensitivityRows}{%", *sens_rows, "}"])
    seed_rows = []
    for record in size_rows:
        size = int(record["training_paths"])
        receipts = fit_receipts.get(size, [])
        minutes = [receipt["elapsed_seconds"] / 60 for receipt in receipts]
        elapsed = f"{min(minutes):.0f}--{max(minutes):.0f}" if minutes else r"\textemdash"
        brier = f'{float(record["single_seed_brier_min"]):.5f}--{float(record["single_seed_brier_max"]):.5f}'
        ndcg = f'{float(record["single_seed_ndcg_min"]):.3f}--{float(record["single_seed_ndcg_max"]):.3f}'
        seed_rows.append(row([size, brier, ndcg, elapsed]))
    out.extend([r"\newcommand{\IISESensitivitySeedRows}{%", *seed_rows, "}"])
    main_rows = []
    for key, title in CELL_NAMES.items():
        subset = [x for x in transfer_rows if x["cell"] == key]
        main_rows.append(row([title, f'{mean(x["baseline"] for x in subset):.3f}',
                              f'{mean(x["best"] for x in subset):.3f}',
                              f'{mean(x["top1_regret"] for x in subset):.3f}',
                              f'{max(x["shortlist_ucb"] for x in subset):.3f}']))
    out.extend([r"\newcommand{\IISETransferRows}{%", *main_rows, "}"])
    method_rows = []
    for key, title in METHOD_NAMES.items():
        values = rankings[key]
        method_rows.append(row([title, f'{mean(x["ndcg_at_k"] for x in values):.3f}',
                                f'{mean(x["top_1_regret"] for x in values):.3f}',
                                f'{100 * mean(x["top_1_near_optimal"] for x in values):.1f}',
                                f'{100 * mean(x["shortlist_regret"] == 0 for x in values):.1f}']))
    out.extend([r"\newcommand{\IISETransferMethodRows}{%", *method_rows, "}"])
    rep_rows = [
        row([CELL_NAMES[x["cell"]], x["replication"], ACTION_LABELS[x["top_action"]],
             f'{x["baseline"]:.3f}', f'{x["best"]:.3f}', f'{x["top1_regret"]:.3f}', f'{x["shortlist_ucb"]:.3f}'])
        for x in transfer_rows
    ]
    out.extend([r"\newcommand{\IISETransferRepRows}{%", *rep_rows, "}"])
    graph = rankings["G2_KBE_1"]
    for key, value in {
        "GraphNearCount": sum(x["top_1_near_optimal"] for x in graph),
        "GraphShortlistCount": sum(x["shortlist_regret"] == 0 for x in graph),
        "StaticNearCount": sum(x["top_1_near_optimal"] for x in rankings["structural"]),
        "TransferCount": len(transfer_rows),
        "GraphNdCg": f'{mean(x["ndcg_at_k"] for x in graph):.3f}',
        "StaticNdCg": f'{mean(x["ndcg_at_k"] for x in rankings["structural"]):.3f}',
        "HighReleaseBase": f'{mean(counts["high_release", i]["no_action"] for i in range(2)):.1f}',
        "HighReleaseBundle": f'{mean(counts["high_release", i]["g_machine_plus_1_and_agv_plus_1"] for i in range(2)):.1f}',
        "HighReleaseBest": f'{max(x["best"] for x in transfer_rows if x["cell"] == "high_release"):.3f}',
    }.items():
        out.append(macro(key, value))
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots, checks = {}, {}
    for key in RUNS:
        roots[key], checks[key] = verify_archive(args.run_root, key)
    transfer, rankings, counts, audit = check_transfer(roots["des"], roots["proposal"],
                                                       Path("configs/iise_revision_transfer.json"))
    sensitivity, fit_receipts, sens_audit = check_sensitivity(
        roots["sensitivity"], roots["anchor"], [roots["fit400"], roots["fit800"]],
        Path("configs/iise_revision_sensitivity.json"),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    tex = args.output / "iise_revision_evidence.tex"
    tex.write_text(render(sensitivity, fit_receipts, transfer, rankings, counts), encoding="utf-8", newline="\n")
    write_json(args.output / "publication_verification.json", {
        "passed": True, "verified_archives": checks, "transfer_audit": audit, "sensitivity_audit": sens_audit,
        "generated_tex_sha256": file_hash(tex),
    })


if __name__ == "__main__":
    main()
