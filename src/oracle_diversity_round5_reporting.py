"""Outcome-passive publication reporting for oracle-diversity round5.

The module reads authenticated compact artifacts, materializes canonical plot
data, and renders publication figures. It deliberately has no truth-generation
entry point, so fonts and colors can be revised from ``reporting_summary.json``
without reopening proposal scoring or paired simulation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .engineering_action_catalog import canonical_sha256

REPORTING_SCHEMA_VERSION = "oracle-round5-reporting-summary-v1"
FIGURE_IDS = (
    "context_oracle_diversity",
    "method_comparison",
)
FIGURE_FORMATS = ("png", "pdf")

_DEFAULT_COLORS = {
    "machine": "#2B6CB0",
    "transport": "#DD6B20",
    "neutral": "#A0AEC0",
    "light": "#E2E8F0",
    "dark": "#1A202C",
}
_COLORBLIND_COLORS = {
    "machine": "#0072B2",
    "transport": "#E69F00",
    "neutral": "#999999",
    "light": "#E6E6E6",
    "dark": "#222222",
}
_METHOD_LABELS = {
    "G2_KBE_1": "Graph-KBE",
    "RA_G2_025_fixed_weight_no_retune": "RA fixed",
    "projected_ridge": "Projected ridge",
    "structural_bottleneck": "Structural",
    "G2_score_per_cost": "G2 / cost",
    "seeded_random": "Seeded random",
    "G2_KBE_1_mechanism_stratified_epsilon_cost": "G2 mech.+cost",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"oracle round5 reporting source must be a JSON object: {path}")
    return deepcopy(dict(value))


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _load_identified(path: Path, *, identity_field: str) -> dict[str, Any]:
    value = _read_json(path)
    observed = _require_sha256(
        value.pop(identity_field, None),
        name=f"oracle round5 reporting {identity_field}",
    )
    if canonical_sha256(value) != observed:
        raise ValueError(f"oracle round5 reporting artifact identity differs: {path}")
    value[identity_field] = observed
    return value


def _reporting_input_paths(paths: Mapping[str, Path]) -> dict[str, Path]:
    return {
        "context_freeze": Path(paths["context_freeze"]),
        "method_freeze": Path(paths["method_freeze"]),
        "confirmation_proposal": Path(paths["confirmation_proposal_result"])
        / "proposal_artifact.json",
        "confirmation_truth_summary": Path(paths["confirmation_truth_result"])
        / "matrix_summary.json",
        "confirmation_assessments": Path(paths["confirmation_analysis_result"])
        / "assessments.json",
        "confirmation_method_evaluation": Path(paths["confirmation_analysis_result"])
        / "method_evaluation.json",
        "descriptive_intervals": Path(paths["confirmation_analysis_result"])
        / "descriptive_intervals.json",
        "publication_gate": Path(paths["confirmation_analysis_result"])
        / "publication_gate.json",
        "confirmation_analysis": Path(paths["confirmation_analysis_result"])
        / "confirmation_analysis.json",
    }


def load_round5_reporting_artifacts(
    *, protocol: Mapping[str, Any], paths: Mapping[str, Path]
) -> dict[str, Any]:
    """Authenticate the compact round5 publication chain without raw arrays."""

    input_paths = _reporting_input_paths(paths)
    missing = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing oracle round5 reporting inputs: {missing}")
    identity_fields = {
        "context_freeze": "context_freeze_sha256",
        "method_freeze": "method_freeze_sha256",
        "confirmation_proposal": "proposal_artifact_sha256",
        "confirmation_truth_summary": "matrix_summary_sha256",
        "confirmation_assessments": "confirmation_assessments_sha256",
        "confirmation_method_evaluation": ("confirmation_method_evaluation_sha256"),
        "descriptive_intervals": "descriptive_intervals_sha256",
        "publication_gate": "publication_gate_sha256",
        "confirmation_analysis": "confirmation_analysis_sha256",
    }
    artifacts = {
        key: _load_identified(path, identity_field=identity_fields[key])
        for key, path in input_paths.items()
    }
    protocol_sha = canonical_sha256(protocol)
    context = artifacts["context_freeze"]
    method = artifacts["method_freeze"]
    proposal = artifacts["confirmation_proposal"]
    matrix = artifacts["confirmation_truth_summary"]
    assessments = artifacts["confirmation_assessments"]
    evaluation = artifacts["confirmation_method_evaluation"]
    intervals = artifacts["descriptive_intervals"]
    gate = artifacts["publication_gate"]
    analysis = artifacts["confirmation_analysis"]
    context_rows = [deepcopy(dict(row)) for row in context.get("selected_contexts", ())]
    family_counts = Counter(
        str(row.get("oracle_mechanism_family", "")) for row in context_rows
    )
    random_distribution = dict(evaluation.get("seeded_random_distribution", {}))
    random_metrics = dict(random_distribution.get("metrics", {}))
    expected_random_fields = {
        "mechanism_family_match_count",
        "practical_top1_match_count",
        "top3_practical_coverage_count",
        "mean_ndcg_at_5",
        "mean_uplift_regret",
    }
    if (
        context.get("status") != "frozen_round5_mechanism_diverse_contexts"
        or context.get("protocol_sha256") != protocol_sha
        or context.get("truth_oracle_semantics")
        != "winning_mechanism_family_with_practical_action_set"
        or context.get("buffer_monotonicity_claimed") is not False
        or len(context_rows) != 8
        or family_counts != Counter({"machine": 4, "transport": 4})
        or method.get("status") != "method_frozen_before_confirmation"
        or method.get("protocol_sha256") != protocol_sha
        or method.get("context_freeze_sha256") != context.get("context_freeze_sha256")
        or method.get("method_id") != "G2_KBE_1"
        or proposal.get("status")
        != "confirmation_proposals_frozen_before_confirmation_truth"
        or proposal.get("partition_id") != "confirmation"
        or proposal.get("protocol_sha256") != protocol_sha
        or proposal.get("context_freeze_sha256") != context.get("context_freeze_sha256")
        or proposal.get("method_freeze_sha256") != method.get("method_freeze_sha256")
        or matrix.get("status") != "complete"
        or matrix.get("protocol_sha256") != protocol_sha
        or matrix.get("partition_id") != "confirmation"
        or matrix.get("stage_id") != "confirmation_truth_look1"
        or int(matrix.get("fixed_look_count", 0)) != 1
        or int(matrix.get("action_count", 0)) != 18
        or int(matrix.get("physical_cell_count", 0)) != 4
        or int(matrix.get("n_pairs_per_action_cell", 0)) != 1024
        or len(assessments.get("assessments", ())) != 8
        or dict(assessments.get("replication", {})).get("replicated") is not True
        or int(assessments.get("additional_truth_simulation_count", -1)) != 0
        or evaluation.get("passed") is not True
        or evaluation.get("method_id") != "G2_KBE_1"
        or evaluation.get("method_freeze_sha256") != method.get("method_freeze_sha256")
        or evaluation.get("proposal_artifact_sha256")
        != proposal.get("proposal_artifact_sha256")
        or int(evaluation.get("additional_truth_simulation_count", -1)) != 0
        or dict(evaluation.get("evaluation", {})).get("primary_method_id") != "G2_KBE_1"
        or dict(dict(evaluation.get("evaluation", {})).get("gate", {})).get("passed")
        is not True
        or int(random_distribution.get("replicate_count", 0)) != 1000
        or random_distribution.get("descriptive_only_not_a_gate") is not True
        or set(random_metrics) != expected_random_fields
        or any(len(values) != 1000 for values in random_metrics.values())
        or int(intervals.get("resamples", 0)) != 20_000
        or intervals.get("descriptive_only_not_a_publication_gate") is not True
        or len(intervals.get("contrasts", ())) != 16
        or gate.get("status") != "pass"
        or gate.get("passed") is not True
        or gate.get("publication_replacement_authorized") is not True
        or gate.get("old_all_ma_values_may_enter_revised_main_body") is not False
        or gate.get("failed_round3_may_enter_main_body") is not False
        or gate.get("failed_round4_may_enter_main_body") is not False
        or int(gate.get("fixed_look_count", 0)) != 1
        or gate.get("adaptive_sample_size_used") is not False
        or gate.get("context_reselection_used") is not False
        or gate.get("method_retuning_used") is not False
        or analysis.get("status") != "confirmation_pass"
        or analysis.get("protocol_sha256") != protocol_sha
        or analysis.get("publication_replacement_authorized") is not True
        or int(analysis.get("additional_truth_simulation_count", -1)) != 0
    ):
        raise ValueError("oracle round5 reporting artifact chain differs")
    cross_bindings = {
        "context_freeze_sha256": context["context_freeze_sha256"],
        "method_freeze_sha256": method["method_freeze_sha256"],
        "proposal_artifact_sha256": proposal["proposal_artifact_sha256"],
        "matrix_summary_sha256": matrix["matrix_summary_sha256"],
        "confirmation_assessments_sha256": assessments[
            "confirmation_assessments_sha256"
        ],
        "confirmation_method_evaluation_sha256": evaluation[
            "confirmation_method_evaluation_sha256"
        ],
        "descriptive_intervals_sha256": intervals["descriptive_intervals_sha256"],
        "publication_gate_sha256": gate["publication_gate_sha256"],
    }
    if any(analysis.get(key) != value for key, value in cross_bindings.items()):
        raise ValueError("oracle round5 reporting analysis binding differs")
    artifacts["source_file_sha256_by_key"] = {
        key: _sha256(path) for key, path in input_paths.items()
    }
    artifacts["source_path_by_key"] = {
        key: str(path.resolve()) for key, path in input_paths.items()
    }
    return artifacts


def _method_plot_rows(evaluation_artifact: Mapping[str, Any]) -> list[dict[str, Any]]:
    evaluation = dict(evaluation_artifact["evaluation"])
    primary_id = str(evaluation["primary_method_id"])
    methods = dict(evaluation.get("methods", {}))
    rows = []
    for method_id in sorted(methods, key=lambda value: (value != primary_id, value)):
        method = dict(methods[method_id])
        rows.append(
            {
                "method_id": str(method_id),
                "method_label": _METHOD_LABELS.get(str(method_id), str(method_id)),
                "is_primary": method_id == primary_id,
                "mechanism_family_match_count": int(
                    method["mechanism_family_match_count"]
                ),
                "practical_top1_match_count": int(method["practical_top1_match_count"]),
                "raw_exact_top1_match_count": int(method["raw_exact_top1_match_count"]),
                "top3_practical_coverage_count": int(
                    method["top3_practical_coverage_count"]
                ),
                "macro_family_recall": float(method["macro_family_recall"]),
                "mean_ndcg_at_5": float(method["mean_ndcg_at_5"]),
                "mean_uplift_regret": float(method["mean_uplift_regret"]),
                "maximum_uplift_regret": float(method["maximum_uplift_regret"]),
            }
        )
    if len(rows) < 2 or sum(int(row["is_primary"]) for row in rows) != 1:
        raise ValueError("oracle round5 reporting method support differs")
    return rows


def build_round5_reporting_summary(
    artifacts: Mapping[str, Any], *, protocol: Mapping[str, Any]
) -> dict[str, Any]:
    """Materialize stable plot-data rows from authenticated saved artifacts."""

    confirmation_assessments = dict(artifacts["confirmation_assessments"])
    context_rows = []
    family_index = {"machine": 0, "transport": 0}
    for source in sorted(
        confirmation_assessments["assessments"],
        key=lambda row: (
            str(row["oracle_mechanism_family"]),
            str(row["analysis_context_id"]),
        ),
    ):
        row = deepcopy(dict(source))
        family = str(row["oracle_mechanism_family"])
        family_index[family] += 1
        baseline = float(row["baseline_success"])
        uplift = float(row["pooled_family_uplift"])
        oracle_success = baseline + uplift
        if not (0.0 <= baseline <= 1.0 and 0.0 <= oracle_success <= 1.0):
            raise ValueError("oracle round5 reporting context probability differs")
        context_rows.append(
            {
                "analysis_context_id": str(row["analysis_context_id"]),
                "plot_label": f"{family.title()} {family_index[family]}",
                "oracle_mechanism_family": family,
                "baseline_success": baseline,
                "oracle_success": oracle_success,
                "pooled_family_uplift": uplift,
                "pooled_family_margin": float(row["pooled_family_margin"]),
                "practical_reporting_action_id": str(
                    row["practical_reporting_action_id"]
                ),
                "raw_exact_oracle_action_id": str(row["raw_exact_oracle_action_id"]),
                "practical_oracle_action_ids": [
                    str(value) for value in row["practical_oracle_action_ids"]
                ],
                "nonmonotonic_buffer_pair_count": len(
                    row.get("nonmonotonic_action_pairs", ())
                ),
            }
        )
    method_rows = _method_plot_rows(artifacts["confirmation_method_evaluation"])
    random_metrics = dict(
        dict(artifacts["confirmation_method_evaluation"]["seeded_random_distribution"])[
            "metrics"
        ]
    )
    random_quantiles = []
    for metric_id in sorted(random_metrics):
        values = np.asarray(random_metrics[metric_id], dtype=float)
        if values.size != 1000 or not np.all(np.isfinite(values)):
            raise ValueError("oracle round5 reporting random distribution differs")
        random_quantiles.append(
            {
                "metric_id": metric_id,
                "q05": float(np.quantile(values, 0.05)),
                "median": float(np.quantile(values, 0.50)),
                "q95": float(np.quantile(values, 0.95)),
            }
        )
    payload = {
        "schema_version": REPORTING_SCHEMA_VERSION,
        "status": "publication_ready",
        "protocol_sha256": canonical_sha256(protocol),
        "scientific_input_file_sha256_by_key": deepcopy(
            dict(artifacts["source_file_sha256_by_key"])
        ),
        "context_plot_rows": context_rows,
        "method_plot_rows": method_rows,
        "seeded_random_quantiles": random_quantiles,
        "descriptive_interval_rows": deepcopy(
            list(artifacts["descriptive_intervals"]["contrasts"])
        ),
        "publication_gate": deepcopy(dict(artifacts["publication_gate"])),
        "bounded_claim": (
            "Evidence is limited to the frozen synthetic B=1.0 set with four "
            "machine-oracle and four transport-oracle contexts. Buffer responses "
            "remain descriptive because the fixed dispatcher need not be monotone."
        ),
        "old_all_ma_values_included": False,
        "failed_round3_values_included": False,
        "failed_round4_values_included": False,
        "new_simulation_count": 0,
        "new_seed_count": 0,
        "new_training_fit_count": 0,
    }
    payload["scientific_summary_sha256"] = canonical_sha256(payload)
    validate_round5_reporting_summary(payload)
    return payload


def validate_round5_reporting_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    value = deepcopy(dict(summary))
    identity = _require_sha256(
        value.pop("scientific_summary_sha256", None),
        name="oracle round5 scientific summary",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("oracle round5 scientific summary identity differs")
    context_rows = list(value.get("context_plot_rows", ()))
    method_rows = list(value.get("method_plot_rows", ()))
    family_counts = Counter(
        str(row.get("oracle_mechanism_family", "")) for row in context_rows
    )
    if (
        value.get("schema_version") != REPORTING_SCHEMA_VERSION
        or value.get("status") != "publication_ready"
        or len(context_rows) != 8
        or family_counts != Counter({"machine": 4, "transport": 4})
        or len(method_rows) < 2
        or sum(int(bool(row.get("is_primary"))) for row in method_rows) != 1
        or len(value.get("seeded_random_quantiles", ())) != 5
        or len(value.get("descriptive_interval_rows", ())) != 16
        or dict(value.get("publication_gate", {})).get(
            "publication_replacement_authorized"
        )
        is not True
        or value.get("old_all_ma_values_included") is not False
        or value.get("failed_round3_values_included") is not False
        or value.get("failed_round4_values_included") is not False
        or int(value.get("new_simulation_count", -1)) != 0
        or int(value.get("new_seed_count", -1)) != 0
        or int(value.get("new_training_fit_count", -1)) != 0
    ):
        raise ValueError("oracle round5 scientific summary scope differs")
    return {
        "valid": True,
        "scientific_summary_sha256": identity,
        "publication_replacement_authorized": True,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    values = [deepcopy(dict(row)) for row in rows]
    if not values:
        raise ValueError(f"oracle round5 reporting CSV rows are empty: {path.name}")
    fields = list(values[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in values:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, sort_keys=True)
                        if isinstance(value, (dict, list))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _set_style(style: Mapping[str, Any]) -> dict[str, str]:
    font = str(style.get("font_family", "Times New Roman")).strip()
    palette_id = str(style.get("palette", "default")).strip()
    if not font:
        raise ValueError("oracle round5 renderer font family must be nonempty")
    if palette_id == "default":
        colors = _DEFAULT_COLORS
    elif palette_id == "colorblind":
        colors = _COLORBLIND_COLORS
    else:
        raise ValueError("oracle round5 renderer palette must be default or colorblind")
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    return dict(colors)


def _render_context_oracle_diversity(
    summary: Mapping[str, Any], colors: Mapping[str, str]
) -> plt.Figure:
    rows = [deepcopy(dict(row)) for row in summary["context_plot_rows"]]
    y = np.arange(len(rows), dtype=float)
    fig, (success_ax, margin_ax) = plt.subplots(
        1,
        2,
        figsize=(10.6, 5.8),
        gridspec_kw={"width_ratios": (1.8, 1.0)},
        sharey=True,
    )
    for index, row in enumerate(rows):
        family = str(row["oracle_mechanism_family"])
        color = colors[family]
        marker = "o" if family == "machine" else "s"
        baseline = float(row["baseline_success"])
        oracle = float(row["oracle_success"])
        margin = float(row["pooled_family_margin"])
        success_ax.plot(
            [baseline, oracle],
            [y[index], y[index]],
            color=color,
            linewidth=2.0,
            alpha=0.9,
        )
        success_ax.scatter(
            baseline,
            y[index],
            marker=marker,
            facecolors="white",
            edgecolors=colors["dark"],
            s=38,
            zorder=3,
        )
        success_ax.scatter(
            oracle,
            y[index],
            marker=marker,
            color=color,
            edgecolors=colors["dark"],
            linewidths=0.5,
            s=44,
            zorder=3,
        )
        margin_ax.scatter(
            margin,
            y[index],
            marker=marker,
            color=color,
            edgecolors=colors["dark"],
            linewidths=0.5,
            s=44,
        )
        margin_ax.text(
            margin,
            y[index] - 0.18,
            f"{margin:.3f}",
            color=colors["dark"],
            fontsize=7,
            ha="center",
            va="top",
        )
    success_ax.set_yticks(y)
    success_ax.set_yticklabels([str(row["plot_label"]) for row in rows])
    success_ax.invert_yaxis()
    success_ax.set_xlim(0.0, 1.02)
    success_ax.set_xlabel("Paired deadline-success probability")
    success_ax.set_title("Baseline to practical-oracle success")
    success_ax.grid(axis="x", color=colors["light"], linewidth=0.8)
    margin_ax.axvline(0.0, color=colors["dark"], linewidth=0.8)
    margin_ax.set_xlim(left=0.0)
    margin_ax.set_xlabel("Winning-family margin")
    margin_ax.set_title("Separation from runner-up family")
    margin_ax.grid(axis="x", color=colors["light"], linewidth=0.8)
    fig.suptitle(
        "Independent paired truth across eight frozen oracle-diverse contexts",
        y=0.99,
    )
    fig.text(
        0.5,
        0.945,
        (
            "Open markers: no action; filled markers: practical oracle. "
            "Circles denote machine and squares transport."
        ),
        ha="center",
        va="top",
        fontsize=8,
        color=colors["dark"],
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig


def _random_quantile_by_metric(summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row["metric_id"]): deepcopy(dict(row))
        for row in summary["seeded_random_quantiles"]
    }


def _render_method_comparison(
    summary: Mapping[str, Any], colors: Mapping[str, str]
) -> plt.Figure:
    rows = [deepcopy(dict(row)) for row in summary["method_plot_rows"]]
    labels = [str(row["method_label"]) for row in rows]
    x = np.arange(len(rows), dtype=float)
    width = 0.23
    fig, (coverage_ax, quality_ax) = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.4),
        gridspec_kw={"width_ratios": (1.55, 1.0)},
    )
    coverage_specs = (
        ("mechanism_family_match_count", "Family match", colors["machine"], ""),
        (
            "practical_top1_match_count",
            "Practical top-1",
            colors["transport"],
            "",
        ),
        (
            "top3_practical_coverage_count",
            "Practical top-3",
            "white",
            "///",
        ),
    )
    for metric_index, (field, label, facecolor, hatch) in enumerate(coverage_specs):
        values = [float(row[field]) for row in rows]
        coverage_ax.bar(
            x + (metric_index - 1) * width,
            values,
            width,
            label=label,
            color=facecolor,
            edgecolor=(colors["machine"] if hatch else colors["dark"]),
            linewidth=0.7,
            hatch=hatch,
        )
    coverage_ax.set_xticks(x)
    coverage_ax.set_xticklabels(labels, rotation=28, ha="right")
    coverage_ax.set_ylim(0.0, 8.5)
    coverage_ax.set_ylabel("Contexts (out of 8)")
    coverage_ax.set_title("Frozen family and practical-set coverage")
    coverage_ax.grid(axis="y", color=colors["light"], linewidth=0.8)
    coverage_ax.legend(
        frameon=False,
        ncol=1,
        loc="upper right",
        fontsize=7,
    )

    random = _random_quantile_by_metric(summary)
    ndcg = random["mean_ndcg_at_5"]
    regret = random["mean_uplift_regret"]
    random_box = Rectangle(
        (float(ndcg["q05"]), float(regret["q05"])),
        float(ndcg["q95"]) - float(ndcg["q05"]),
        float(regret["q95"]) - float(regret["q05"]),
        facecolor="none",
        edgecolor=colors["transport"],
        linewidth=1.4,
        linestyle="--",
        label="Seeded-random 5–95% box",
    )
    quality_ax.add_patch(random_box)
    quality_ax.scatter(
        float(ndcg["median"]),
        float(regret["median"]),
        marker="x",
        color=colors["transport"],
        s=42,
        label="Seeded-random median",
    )
    annotation_layout = {
        "G2_KBE_1": ((-8, 9), "right", "bottom"),
        "G2_KBE_1_mechanism_stratified_epsilon_cost": (
            (-8, 24),
            "right",
            "bottom",
        ),
        "G2_score_per_cost": ((-8, 8), "right", "bottom"),
        "RA_G2_025_fixed_weight_no_retune": ((8, -10), "left", "top"),
        "projected_ridge": ((6, -1), "left", "center"),
        "structural_bottleneck": ((6, 5), "left", "bottom"),
        "seeded_random": ((6, 5), "left", "bottom"),
    }
    for row in rows:
        primary = bool(row["is_primary"])
        method_id = str(row["method_id"])
        quality_ax.scatter(
            float(row["mean_ndcg_at_5"]),
            float(row["mean_uplift_regret"]),
            marker="*" if primary else "o",
            s=90 if primary else 36,
            color=colors["machine"] if primary else colors["neutral"],
            edgecolors=colors["dark"],
            linewidths=0.5,
            zorder=3,
        )
        offset, horizontal_alignment, vertical_alignment = annotation_layout.get(
            method_id,
            ((5, 5), "left", "bottom"),
        )
        quality_ax.annotate(
            str(row["method_label"]),
            (
                float(row["mean_ndcg_at_5"]),
                float(row["mean_uplift_regret"]),
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            ha=horizontal_alignment,
            va=vertical_alignment,
        )
    quality_ax.set_xlim(0.0, 1.05)
    quality_ax.set_ylim(bottom=0.0)
    quality_ax.set_xlabel("Mean NDCG@5 (higher is better)")
    quality_ax.set_ylabel("Mean uplift regret (lower is better)")
    quality_ax.set_title("Ranking quality and paired-uplift regret")
    quality_ax.grid(color=colors["light"], linewidth=0.8)
    quality_ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("Frozen method versus deterministic and random comparators", y=0.99)
    fig.text(
        0.5,
        0.945,
        "The star marks Graph-KBE; exact action identity remains a secondary diagnostic.",
        ha="center",
        va="top",
        fontsize=8,
        color=colors["dark"],
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    return fig


def _save_figure(
    fig: plt.Figure, directory: Path, figure_id: str
) -> tuple[float, float]:
    dimensions = tuple(float(value) for value in fig.get_size_inches())
    fig.savefig(
        directory / f"{figure_id}.png",
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "IMS oracle round5 outcome-passive reporting"},
    )
    fig.savefig(
        directory / f"{figure_id}.pdf",
        bbox_inches="tight",
        metadata={
            "Title": figure_id,
            "Creator": "IMS oracle round5 outcome-passive reporting",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return dimensions


def _validate_figure_signatures(directory: Path) -> None:
    for figure_id in FIGURE_IDS:
        if (
            not (directory / f"{figure_id}.png")
            .read_bytes()
            .startswith(b"\x89PNG\r\n\x1a\n")
        ):
            raise ValueError(f"oracle round5 renderer produced an invalid PNG: {figure_id}")
        if not (directory / f"{figure_id}.pdf").read_bytes().startswith(b"%PDF"):
            raise ValueError(f"oracle round5 renderer produced an invalid PDF: {figure_id}")


def _install_transactional_directory(temporary: Path, target: Path) -> None:
    backup = target.parent / f".{target.name}.backup"
    if backup.exists():
        raise RuntimeError(f"oracle round5 renderer backup already exists: {backup}")
    if target.exists():
        os.replace(target, backup)
    try:
        os.replace(temporary, target)
    except BaseException:
        if backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def render_round5_publication_bundle(
    summary: Mapping[str, Any],
    *,
    output_dir: str | Path,
    style: Mapping[str, Any],
) -> dict[str, Any]:
    """Render figures and CSVs solely from canonical saved plot data."""

    audit = validate_round5_reporting_summary(summary)
    value = deepcopy(dict(summary))
    target = Path(output_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.render-", dir=target.parent)
    )
    style_value = {
        "font_family": str(style.get("font_family", "Times New Roman")),
        "palette": str(style.get("palette", "default")),
    }
    try:
        colors = _set_style(style_value)
        _write_json(temporary / "reporting_summary.json", value)
        _write_csv(temporary / "context_plot_data.csv", value["context_plot_rows"])
        _write_csv(temporary / "method_plot_data.csv", value["method_plot_rows"])
        _write_csv(
            temporary / "seeded_random_quantiles.csv",
            value["seeded_random_quantiles"],
        )
        renderers = {
            "context_oracle_diversity": _render_context_oracle_diversity,
            "method_comparison": _render_method_comparison,
        }
        renderer_source_sha256 = _sha256(Path(__file__))
        style_sha256 = canonical_sha256(style_value)
        generated_at = datetime.now(timezone.utc).isoformat()
        rendered_outputs = []
        for figure_id in FIGURE_IDS:
            dimensions = _save_figure(
                renderers[figure_id](value, colors), temporary, figure_id
            )
            for output_format in FIGURE_FORMATS:
                output_path = temporary / f"{figure_id}.{output_format}"
                rendered_outputs.append(
                    {
                        "figure_id": figure_id,
                        "format": output_format,
                        "scientific_summary_sha256": audit["scientific_summary_sha256"],
                        "renderer_source_sha256": renderer_source_sha256,
                        "style_sha256": style_sha256,
                        "output_sha256": _sha256(output_path),
                        "width_inches": dimensions[0],
                        "height_inches": dimensions[1],
                        "generated_at_utc": generated_at,
                    }
                )
        _validate_figure_signatures(temporary)
        figure_manifest = {
            "schema_version": "oracle-round5-figure-render-manifest-v1",
            "scientific_summary_sha256": audit["scientific_summary_sha256"],
            "renderer_source_sha256": renderer_source_sha256,
            "style": style_value,
            "style_sha256": style_sha256,
            "rendered_outputs": rendered_outputs,
            "new_simulation_count": 0,
            "new_seed_count": 0,
            "new_training_fit_count": 0,
        }
        figure_manifest["figure_render_manifest_sha256"] = canonical_sha256(
            figure_manifest
        )
        _write_json(temporary / "figure_render_manifest.json", figure_manifest)
        bundle_files = [
            {
                "path": path.name,
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(temporary.iterdir(), key=lambda item: item.name)
            if path.is_file()
        ]
        bundle_manifest = {
            "schema_version": "oracle-round5-publication-bundle-manifest-v1",
            "scientific_summary_sha256": audit["scientific_summary_sha256"],
            "figure_render_manifest_sha256": figure_manifest[
                "figure_render_manifest_sha256"
            ],
            "publication_replacement_authorized": True,
            "files": bundle_files,
            "new_simulation_count": 0,
            "new_seed_count": 0,
            "new_training_fit_count": 0,
        }
        bundle_manifest["publication_bundle_manifest_sha256"] = canonical_sha256(
            bundle_manifest
        )
        _write_json(temporary / "publication_bundle_manifest.json", bundle_manifest)
        _install_transactional_directory(temporary, target)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "schema_version": "oracle-round5-publication-bundle-result-v1",
        "output_dir": str(target),
        "scientific_summary_sha256": audit["scientific_summary_sha256"],
        "figure_render_manifest_file_sha256": _sha256(
            target / "figure_render_manifest.json"
        ),
        "publication_bundle_manifest_file_sha256": _sha256(
            target / "publication_bundle_manifest.json"
        ),
        "publication_replacement_authorized": True,
    }


def render_round5_publication_bundle_from_summary(
    summary_path: str | Path,
    *,
    output_dir: str | Path,
    style: Mapping[str, Any],
) -> dict[str, Any]:
    """Restyle a saved canonical summary without touching scientific inputs."""

    summary = _load_identified(
        Path(summary_path), identity_field="scientific_summary_sha256"
    )
    return render_round5_publication_bundle(
        summary,
        output_dir=output_dir,
        style=style,
    )


def build_round5_report_package(
    *, repo_root: str | Path, protocol: Mapping[str, Any], paths: Mapping[str, Path]
) -> dict[str, Any]:
    """Build the publication package after the fixed-look gate has passed."""

    root = Path(repo_root).resolve()
    artifacts = load_round5_reporting_artifacts(protocol=protocol, paths=paths)
    summary = build_round5_reporting_summary(artifacts, protocol=protocol)
    output = Path(paths["publication_result"])
    try:
        output.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "oracle round5 publication output must stay inside repository"
        ) from exc
    return render_round5_publication_bundle(
        summary,
        output_dir=output,
        style={"font_family": "Times New Roman", "palette": "colorblind"},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Restyle an authenticated oracle round5 reporting summary"
    )
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font-family", default="Times New Roman")
    parser.add_argument(
        "--palette", choices=("default", "colorblind"), default="colorblind"
    )
    args = parser.parse_args(argv)
    result = render_round5_publication_bundle_from_summary(
        args.summary,
        output_dir=args.output_dir,
        style={"font_family": args.font_family, "palette": args.palette},
    )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
