#!/usr/bin/env python3
"""Compare two Case 2 layouts using all 120 existing aggregate metric values.

No simulations, curve fitting, or uncertainty estimates. The paper's current
figure is left in place; each candidate is exported as PNG and SVG.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "figure_data/replication_metrics_by_budget_method.csv"
OUT = Path(__file__).resolve().parents[2] / "figures" / "generated"
COUNTS = [14, 18, 44, 47, 52]
BUDGETS = np.array([0.5, 1.0, 1.5, 2.0, 2.5])
METHODS = [
    ("G2_KBE_1_mechanism_stratified_epsilon_cost", "Stratified Graph-KBE"),
    ("G2_KBE_1_raw", "Unadjusted Graph-KBE"),
    ("G2_score_per_cost", "Graph-KBE / cost"),
    ("projected_ridge", "Projected ridge"),
    ("structural_bottleneck", "Structural bottleneck"),
    ("seeded_random", "Seeded random"),
]
METRICS = [
    ("mean_practical_top5_coverage_at_10", "Practical coverage@10", 1.0, 3),
    ("mean_oracle_top5_recall_at_10", "Strict identity Recall@10", 1.0, 3),
    ("mean_ndcg_at_10", "NDCG@10", 1.0, 3),
    ("mean_selected_action_uplift_regret", "Selected-action uplift regret", 0.6, 4),
]
INK = "#253440"
BLUE = "#255E7E"
GOLD = "#AD762D"
NEUTRAL = "#6C7C86"
GRID = "#DCE3E7"
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "score", ["#F5F8FA", "#DCE9F0", "#A8C9DA", "#6B9FB9", "#255E7E"]
)
REGRET_CMAP = LinearSegmentedColormap.from_list(
    "regret", ["#FCF8F1", "#F0DEC0", "#DCB77E", "#B78543", "#895B24"]
)


def load_values() -> np.ndarray:
    with SOURCE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30
    keyed = {(row["method_id"], int(row["evaluated_action_count"])): row for row in rows}
    assert len(keyed) == 30
    values = np.empty((4, 6, 5))
    for m, (method, _) in enumerate(METHODS):
        for c, count in enumerate(COUNTS):
            row = keyed[method, count]
            assert int(row["context_count"]) == 8
            assert float(row["budget_level"]) == BUDGETS[c]
            for k, (metric, _, upper, _) in enumerate(METRICS):
                value = float(row[metric])
                assert np.isfinite(value) and 0 <= value <= upper
                values[k, m, c] = value
    # The current paper renderer reads this JSON. Lock equivalence to that input.
    original = json.loads((ROOT / "figure_data/journal_figure_data.json").read_text())["rows"]
    assert len(original) == 30
    for row in original:
        source_row = keyed[row["method_id"], int(row["evaluated_action_count"])]
        for metric, *_ in METRICS:
            assert float(row[metric]) == float(source_row[metric])
    return values


def style() -> None:
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "stix",
        "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GRID,
        "axes.linewidth": 0.5, "figure.facecolor": "white",
        "axes.facecolor": "white", "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "svg.hashsalt": "case2-redesign-2026-09-09",
    })


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # No tight crop: the declared physical footprint is reproducible.
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white", metadata={"Date": None})
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white", metadata={"CreationDate": None})


def profiles(values: np.ndarray) -> plt.Figure:
    """One method per row makes tied curves visible without changing any value."""
    fig, axes = plt.subplots(6, 4, figsize=(7.15, 5.05), sharex=True)
    fig.subplots_adjust(left=0.215, right=0.975, top=0.87, bottom=0.115,
                        hspace=0.42, wspace=0.24)
    column_labels = ["Practical\ncoverage@10", "Strict identity\nRecall@10",
                     "NDCG@10", "Selected-action\nuplift regret"]
    row_labels = ["Stratified\nGraph-KBE", "Unadjusted\nGraph-KBE", "Graph-KBE / cost",
                  "Projected ridge", "Structural\nbottleneck", "Seeded random"]
    row_colors = [BLUE, GOLD, NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL]
    for m in range(6):
        for k, (metric, _, upper, digits) in enumerate(METRICS):
            ax = axes[m, k]
            ax.set_xlim(0.42, 3.12)
            ax.set_ylim(-0.055 * upper, 1.10 * upper)
            ax.set_yticks([0, upper], ["0", f"{upper:g}"])
            ax.tick_params(axis="y", labelsize=6, length=0, pad=3)
            ax.tick_params(axis="x", length=2, width=0.45, labelsize=6.2, pad=4)
            for level in [0, upper/2, upper]:
                ax.hlines(level, BUDGETS[0], BUDGETS[-1], color=GRID, lw=0.45, zorder=1)
            line, = ax.plot(BUDGETS, values[k, m], color=row_colors[m],
                            marker="o" if m == 0 else "s" if m == 1 else "o",
                            markersize=3.0, linewidth=1.05,
                            markerfacecolor=row_colors[m] if m < 2 else "white",
                            markeredgewidth=0.8, ls="--" if m == 5 else "-", zorder=3)
            line.set_gid(f"data-{metric}-{METHODS[m][0]}")
            final = values[k, m, -1]
            # Fixed label column preserves the exact endpoint position of the mark.
            ax.text(2.66, np.clip(final, 0.05*upper, upper), f"{final:.{digits}f}",
                    ha="left", va="center", fontsize=6.5, color=row_colors[m])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(BUDGETS)
            if m == 5:
                ax.set_xticklabels([f"{b:.1f}\n{n}" for b, n in zip(BUDGETS, COUNTS)])
            if k == 0:
                ax.text(-0.31, 0.50, row_labels[m], transform=ax.transAxes,
                        ha="right", va="center", fontsize=8.3,
                        fontweight="bold" if m == 0 else "normal", color=row_colors[m])
    for k, label in enumerate(column_labels):
        pos = axes[0, k].get_position()
        fig.text(pos.x0, 0.925, f"({chr(97+k)})", ha="left", va="bottom",
                 fontsize=10, fontweight="bold")
        fig.text(pos.x0 + 0.033, 0.918, label, ha="left", va="bottom", fontsize=8.1)
    fig.text(0.595, 0.019, r"Budget $C_{\max}$ (upper tick row) / admissible actions (lower tick row)",
             ha="center", va="bottom", fontsize=7.2)
    return fig


def main() -> None:
    style()
    values = load_values()
    for builder, stem in [(profiles, "catalog_scaling_profiles")]:
        fig = builder(values)
        save(fig, stem)
        plt.close(fig)
    report = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "methods": [m for m, _ in METHODS], "action_counts": COUNTS,
        "budget_levels": BUDGETS.tolist(), "metric_fields": [m for m, *_ in METRICS],
        "context_count_per_row": 8, "metric_values_per_candidate": int(values.size),
        "values_metric_method_catalog": values.tolist(),
        "derived": {
            "coverage_gain_pp": ((values[0, 0] - values[0, 1])*100).tolist(),
            "recall_gain_pp": ((values[1, 0] - values[1, 1])*100).tolist(),
            "regret_difference": (values[3, 0] - values[3, 1]).tolist(),
        },
    }
    (OUT / "source-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote catalog_scaling_profiles PNG/SVG/PDF and source-audit.json to {OUT}")


if __name__ == "__main__":
    main()
