"""Verify the independent path losses and assemble the IISE sensitivity table."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from scripts.iise_revision_sensitivity import authenticate, load_json, sha256, write_json
from scripts.iise_revision_transfer import metrics


def reconcile_subsets(subset_maps, counts):
    merged = {}
    expected = {str(count) for count in counts}
    for subset_map in subset_maps:
        if not subset_map or not set(subset_map).issubset(expected):
            raise ValueError("Sensitivity workers recorded an unexpected path count")
        for count, receipt in subset_map.items():
            if count in merged and receipt != merged[count]:
                raise ValueError(f"Sensitivity workers disagree on the {count}-path subset")
            merged[count] = receipt
    if set(merged) != expected:
        raise ValueError("One or more frozen path counts are missing from the fit receipts")

    previous = {}
    for count in counts:
        receipt = merged[str(count)]
        ids = receipt["path_ids"]
        source_ids = receipt["source_path_ids"]
        aligned = dict(zip(ids, source_ids, strict=True))
        if (ids != sorted(aligned) or len(aligned) != count or len(set(source_ids)) != count
                or not previous.items() < aligned.items() or not 0 < receipt["positive_paths"] < count):
            raise ValueError("Sensitivity subsets must preserve nested complete paths and their source IDs")
        previous = aligned
    return merged


def verify_reference(args, design, table):
    if "reference_design_sha256" not in design:
        return None
    authenticate(args.reference_design, design["reference_design_sha256"])
    reference = load_json(args.reference_design)
    if set(design) - {"reference_design_sha256", "reference_summary_sha256"} != set(reference):
        raise ValueError("Expanded design adds settings outside the sample-size grid")
    if any(reference[key] != design[key] for key in reference if key != "path_counts"):
        raise ValueError("Expanded design changes settings other than the sample-size grid")
    if not set(reference["path_counts"]) < set(design["path_counts"]):
        raise ValueError("Expanded design must retain the original sample sizes")
    authenticate(args.reference_summary, design["reference_summary_sha256"])
    with args.reference_summary.open(newline="", encoding="utf-8") as handle:
        original_rows = list(csv.DictReader(handle))
    if [int(row["training_paths"]) for row in original_rows] != reference["path_counts"]:
        raise ValueError("Reference sensitivity table does not match the original size grid")
    rows = {row["training_paths"]: row for row in table}
    maximum_delta = 0.0
    for original in original_rows:
        count = int(original["training_paths"])
        expanded = rows[count]
        for key, old in original.items():
            new = expanded[key]
            if isinstance(new, float):
                delta = abs(new - float(old))
                maximum_delta = max(maximum_delta, delta)
                matches = math.isfinite(delta) and delta <= 1e-8
            else:
                matches = str(new) == old
            if not matches:
                raise ValueError(f"Expanded validation does not reproduce original {count}-path {key}")
    return {"path_counts": reference["path_counts"], "summary_sha256": sha256(args.reference_summary),
            "maximum_absolute_delta": maximum_delta}


def verify(args):
    design = load_json(args.design)
    validation = load_json(args.validation / "validation_summary.json")
    screen = load_json(args.screen / "case1_sensitivity_summary.json")
    freeze = load_json(args.screen / "proposal_freeze.json")
    authenticate(args.truth, design["case1_truth_sha256"])
    truth = {row["analysis_context_id"]: row for row in load_json(args.truth)["assessments"]}
    subset_paths = [root / "whole_path_subsets.json" for root in args.fits]
    reconcile_subsets([load_json(path) for path in subset_paths], design["path_counts"])

    with np.load(args.validation / "validation_predictions.npz", allow_pickle=False) as raw:
        outcomes, paths = raw["outcomes"], raw["path_ids"]
        count_by_path = np.bincount(paths)
        if len(count_by_path) != design["validation_paths"] or not np.all(count_by_path == design["validation_rows_per_path"]):
            raise ValueError("Validation path or row count changed")
        for name, reported in validation["brier"].items():
            loss = np.bincount(paths, weights=(raw[name] - outcomes) ** 2) / count_by_path
            if not math.isclose(float(np.mean(loss)), reported, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Reported Brier loss is not reproducible: {name}")
    if len(freeze["rows"]) != 8 or screen["source_truth_sha256"] != sha256(args.truth):
        raise ValueError("Screening comparison is not bound to the original Case 1 truth")
    for frozen, observed in zip(freeze["rows"], screen["per_context"], strict=True):
        context = frozen["case_id"]
        if context != observed["case_id"]:
            raise ValueError("Screening output context order changed")
        uplift = {row["action_id"]: row["delta_p_hat"] for row in truth[context]["paired_truth_rows"]}
        for model_id, order in frozen["rankings"].items():
            if set(order) != set(uplift) or len(order) != len(uplift):
                raise ValueError(f"Screening action support differs in {context}")
            reproduced = metrics(order, uplift, k=5, tolerance=0.02)
            if reproduced != observed["rows"][model_id]:
                raise ValueError(f"Screening metric does not recompute in {context}/{model_id}")

    table = []
    for size in design["path_counts"]:
        name = validation["full_control"] if size == design["path_counts"][-1] else f"n{size}"
        labels = [f"{name}_seed{seed}" for seed in design["model_seeds"]]
        brier_seeds = [validation["brier"][label] for label in labels]
        ndcg_seeds = [screen["per_model"][label]["ndcg_at_k"] for label in labels]
        contrast = validation["paired_whole_path_bootstrap_difference_vs_full"].get(name)
        table.append({"training_paths": size, "checkpoint_group": name, "seeds": len(labels),
                      "epochs": design["epochs"], "ensemble_brier": validation["brier"][name],
                      "single_seed_brier_min": min(brier_seeds), "single_seed_brier_max": max(brier_seeds),
                      "single_seed_ndcg_min": min(ndcg_seeds), "single_seed_ndcg_max": max(ndcg_seeds),
                      "brier_delta_vs_full": contrast["estimate"] if contrast else 0.0,
                      "brier_delta_ci_lower": contrast["interval_95"][0] if contrast else 0.0,
                      "brier_delta_ci_upper": contrast["interval_95"][1] if contrast else 0.0,
                      **screen["per_model"][name]})
    reference = verify_reference(args, design, table)
    args.output.mkdir(parents=True)
    with (args.output / "sensitivity_summary.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    audit = {
        "passed": True, "validation_summary_sha256": sha256(args.validation / "validation_summary.json"),
        "screen_summary_sha256": sha256(args.screen / "case1_sensitivity_summary.json"),
        "validation_paths": len(count_by_path), "screening_contexts": len(freeze["rows"]),
        "archived_screen_score_max_delta": max(row["published_max_abs_score_delta"] for row in freeze["rows"]),
        "frozen_truth_sha256": sha256(args.truth),
    }
    if reference is not None:
        audit.update(design_sha256=sha256(args.design), path_counts=design["path_counts"], reference=reference,
                     fit_subset_receipt_sha256={str(path): sha256(path) for path in subset_paths},
                     expanded_summary_sha256=sha256(args.output / "sensitivity_summary.csv"))
    write_json(args.output / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "validation", "screen", "truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fits", type=Path, action="append", required=True)
    parser.add_argument("--reference-design", type=Path)
    parser.add_argument("--reference-summary", type=Path)
    verify(parser.parse_args())
