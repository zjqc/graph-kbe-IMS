#!/usr/bin/env python3
"""Journal restyle of the manuscript result figures.

Rules:
- Times New Roman throughout
- no in-figure titles, subtitles, or body-level footnotes
- keep axis labels, legends, colorbars, and data encodings
- panel letters (a), (b), ... only
- publication filenames only (no internal stem abbreviations)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "figure_data" / "journal_figure_data.json").read_text())
OUT = Path(__file__).resolve().parents[2] / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#666666"
INK = "#222222"

CTX = ["M1", "M2", "M3", "M4", "T1", "T2", "T3", "T4"]
CTX_FAMILY = ["machine"] * 4 + ["transport"] * 4
ACTIONS = [
    "none",
    "Gin+1",
    "Dout+1",
    "Gin+2",
    "Dout+2",
    "Gin+3",
    "Gin+4",
    "AGV+1",
    "Gm+1",
    "Gin1+Do1",
    "Gin2+Do1",
    "Gin1+Do2",
    "Gin3+Do1",
    "Gin2+Do2",
    "Gin4+Do1",
    "Gin3+Do2",
    "Gin4+Do2",
    "AGV+Gin1",
]
ACTION_FAMILY = [
    "none",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "transport",
    "machine",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "buffer",
    "transport",
]
BUF_COLS = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 300,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.35,
        }
    )


def _panel(ax, letter: str, x: float = -0.12, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        fontfamily="Times New Roman",
        va="bottom",
        ha="left",
        color=INK,
        clip_on=False,
    )


def _save(fig, stem: str, extra_names: list[str] | None = None) -> None:
    names = [stem] + list(extra_names or [])
    for name in names:
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def fig_heatmap() -> None:
    delta = np.asarray(DATA["delta"], dtype=float)
    zeta = np.asarray(DATA["zeta"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.85), gridspec_kw={"width_ratios": [1.18, 0.92], "wspace": 0.38})

    vmax = float(np.max(np.abs(delta)))
    norm = TwoSlopeNorm(vmin=-0.05, vcenter=0.0, vmax=vmax)
    im = axes[0].imshow(delta, aspect="auto", cmap="RdBu_r", norm=norm)
    axes[0].set_xticks(range(18))
    axes[0].set_xticklabels(ACTIONS, rotation=70, ha="right", fontsize=7.0)
    axes[0].set_yticks(range(8))
    axes[0].set_yticklabels(CTX)
    axes[0].spines["top"].set_visible(True)
    axes[0].spines["right"].set_visible(True)
    axes[0].axhline(3.5, color="#888888", lw=0.7)
    for i, fam in enumerate(CTX_FAMILY):
        gkbe = 8 if fam == "machine" else 17
        emp = 8 if fam == "machine" else 7
        axes[0].scatter([gkbe], [i], marker="*", s=72, c=ORANGE, zorder=5, edgecolors="white", linewidths=0.35)
        axes[0].scatter([emp], [i], marker="o", s=30, facecolors="none", edgecolors=INK, linewidths=1.05, zorder=6)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    cbar.set_label(r"$\widehat{\Delta}_c(a)$")
    cbar.outline.set_linewidth(0.6)

    emp_rank = np.zeros_like(delta, dtype=int)
    zeta_rank = np.zeros_like(delta, dtype=int)
    for i in range(8):
        emp_rank[i] = 1 + np.argsort(np.argsort(-delta[i]))
        zeta_rank[i] = 1 + np.argsort(np.argsort(-zeta[i]))
        fam_col = np.array([{"machine": BLUE, "transport": ORANGE, "buffer": GREY, "none": "#bbbbbb"}[f] for f in ACTION_FAMILY])
        jitter = (np.arange(18) % 3 - 1) * 0.07
        axes[1].scatter(
            zeta_rank[i] + jitter,
            emp_rank[i] + 0.05 * (i % 3 - 1),
            c=fam_col,
            s=24,
            alpha=0.82,
            zorder=3,
            edgecolors="white",
            linewidths=0.25,
        )
    axes[1].plot([1, 18], [1, 18], ls="--", lw=0.8, color="#bbbbbb")
    axes[1].set_xlim(0.5, 18.5)
    axes[1].set_ylim(18.5, 0.5)
    axes[1].set_xlabel("Graph-KBE rank")
    axes[1].set_ylabel("Empirical rank")
    _panel(axes[0], "a", x=-0.12, y=1.04)
    _panel(axes[1], "b", x=-0.14, y=1.04)
    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=6, label="Machine action"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markersize=6, label="AGV action"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GREY, markersize=6, label="Buffer / none"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=ORANGE, markeredgecolor="white", markersize=10, label="Graph-KBE selection"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=INK, markersize=7, label="Empirical best"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, bbox_to_anchor=(0.52, 0.035), fontsize=7.3, handletextpad=0.35, columnspacing=1.0)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.235)
    _save(fig, "uplift_heatmap")


def fig_family() -> None:
    delta = np.asarray(DATA["delta"], dtype=float)
    zeta = np.asarray(DATA["zeta"], dtype=float)
    baseline = np.array([float(r["baseline_success"]) for r in DATA["context_rows"]])
    best_buf = baseline + delta[:, BUF_COLS].max(axis=1)
    best_mac = baseline + delta[:, 8]
    best_tr = baseline + delta[:, [7, 17]].max(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.45), gridspec_kw={"wspace": 0.32})
    x = np.arange(8)
    w = 0.20
    axes[0].bar(x - 1.5 * w, baseline, w, color="#d0d0d0", label="No action")
    axes[0].bar(x - 0.5 * w, best_buf, w, color=GREY, label="Best buffer")
    axes[0].bar(x + 0.5 * w, best_mac, w, color=BLUE, label="Best machine")
    axes[0].bar(x + 1.5 * w, best_tr, w, color=ORANGE, label="Best transport")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CTX)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Paired deadline-success probability")
    axes[0].axvline(3.5, color="#dddddd", lw=1.0)
    axes[0].legend(
        frameon=False,
        ncol=4,
        fontsize=7.3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        handlelength=1.1,
        columnspacing=0.9,
    )

    for i in range(8):
        axes[1].scatter(zeta[i, 8], delta[i, 8], c=BLUE, marker="o", s=42, zorder=4, edgecolors="white", linewidths=0.4)
        axes[1].scatter(zeta[i, 7], delta[i, 7], c=ORANGE, marker="s", s=42, zorder=4, edgecolors="white", linewidths=0.4)
        b = BUF_COLS[int(np.argmax(delta[i, BUF_COLS]))]
        axes[1].scatter(zeta[i, b], delta[i, b], c=GREY, marker="D", s=30, zorder=3, edgecolors="white", linewidths=0.4)
    axes[1].axhline(0.0, color="#bbbbbb", lw=0.7)
    axes[1].axvline(0.0, color="#bbbbbb", lw=0.7)
    axes[1].set_xlim(-0.022, 0.155)
    axes[1].set_ylim(-0.05, 0.86)
    axes[1].set_xlabel(r"Graph-KBE screening score  $\zeta_c(a)$")
    axes[1].set_ylabel(r"Paired DES uplift  $\widehat{\Delta}_c(a)$")
    axes[1].legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=7, label=r"$G_{\mathrm{m}}{+}1$"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=ORANGE, markersize=7, label="AGV+1"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=GREY, markersize=6, label="Best buffer action"),
        ],
        loc="upper left",
        fontsize=7.6,
    )
    _panel(axes[0], "a", x=-0.14, y=1.04)
    _panel(axes[1], "b", x=-0.16, y=1.04)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.24)
    _save(fig, "family_score_alignment")


def fig_methods() -> None:
    wanted = [
        ("G2_KBE_1", "Graph-KBE", BLUE, "*"),
        ("G2_KBE_1_mechanism_stratified_epsilon_cost", "Family/cost", GREEN, "o"),
        ("G2_score_per_cost", "Score/cost", SKY, "s"),
        ("RA_G2_025_fixed_weight_no_retune", "Ridge-anchored", PURPLE, "o"),
        ("projected_ridge", "Projected ridge", VERM, "o"),
        ("structural_bottleneck", "Structural", GREY, "o"),
    ]
    by_id = {r["method_id"]: r for r in DATA["method_rows"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.55), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})

    x = np.arange(len(wanted))
    w = 0.26
    fam = np.array([int(by_id[k]["mechanism_family_match_count"]) for k, *_ in wanted])
    top1 = np.array([int(by_id[k]["practical_top1_match_count"]) for k, *_ in wanted])
    top3 = np.array([int(by_id[k]["top3_practical_coverage_count"]) for k, *_ in wanted])
    axes[0].bar(x - w, fam, w, color=BLUE, label="Family agreement")
    axes[0].bar(x, top1, w, color=ORANGE, label=r"Empirical $\delta$-optimal")
    axes[0].bar(x + w, top3, w, color="white", edgecolor=BLUE, hatch="///", linewidth=0.7, label="Top-three coverage")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lab for _, lab, *_ in wanted], rotation=28, ha="right")
    axes[0].set_ylabel("Contexts (out of 8)")
    axes[0].set_ylim(0, 8.6)
    axes[0].legend(loc="upper right", fontsize=7.2)

    qn = DATA["random_quantiles"]["mean_ndcg_at_5"]
    qr = DATA["random_quantiles"]["mean_uplift_regret"]
    box = Rectangle(
        (qn["q05"], qr["q05"]),
        qn["q95"] - qn["q05"],
        qr["q95"] - qr["q05"],
        fill=False,
        ls="--",
        lw=1.05,
        edgecolor=ORANGE,
        zorder=2,
    )
    axes[1].add_patch(box)
    axes[1].scatter([qn["median"]], [qr["median"]], marker="x", s=46, color=ORANGE, zorder=5, linewidths=1.2)
    offsets = {
        "Graph-KBE": (-48, 10),
        "Family/cost": (9, 8),
        "Score/cost": (10, 9),
        "Ridge-anchored": (10, -13),
        "Projected ridge": (8, -11),
        "Structural": (8, 5),
    }
    sizes = {"Score/cost": 70, "Ridge-anchored": 34, "Family/cost": 48}
    zorders = {"Score/cost": 4, "Ridge-anchored": 5, "Family/cost": 5}
    for key, lab, color, marker in wanted:
        if lab == "Graph-KBE":
            continue
        row = by_id[key]
        xx = float(row["mean_ndcg_at_5"])
        yy = float(row["mean_uplift_regret"])
        axes[1].scatter(
            [xx],
            [yy],
            marker=marker,
            s=sizes.get(lab, 48),
            c=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=zorders.get(lab, 4),
        )
        axes[1].annotate(lab, (xx, yy), textcoords="offset points", xytext=offsets[lab], fontsize=7.2, fontfamily="Times New Roman")
    gk = by_id["G2_KBE_1"]
    axes[1].scatter(
        [float(gk["mean_ndcg_at_5"])],
        [float(gk["mean_uplift_regret"])],
        marker="*",
        s=120,
        c=BLUE,
        edgecolors="white",
        linewidths=0.4,
        zorder=7,
    )
    axes[1].annotate(
        "Graph-KBE",
        (float(gk["mean_ndcg_at_5"]), float(gk["mean_uplift_regret"])),
        textcoords="offset points",
        xytext=offsets["Graph-KBE"],
        fontsize=7.2,
        fontfamily="Times New Roman",
    )
    axes[1].set_xlabel(r"Mean NDCG@5")
    axes[1].set_ylabel(r"Mean uplift regret")
    axes[1].set_xlim(0.05, 1.08)
    axes[1].set_ylim(-0.04, 0.56)
    axes[1].legend(
        handles=[
            Line2D([0], [0], marker="x", color=ORANGE, linestyle="none", markersize=7, label="Random ranking, median"),
            Line2D([0], [0], color=ORANGE, ls="--", lw=1.05, label="Random ranking, 5-95%"),
        ],
        loc="upper right",
        fontsize=7.2,
    )
    _panel(axes[0], "a", x=-0.12, y=1.04)
    _panel(axes[1], "b", x=-0.16, y=1.04)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.22)
    _save(fig, "screening_method_comparison")


def main() -> None:
    _style()
    fig_heatmap()
    fig_family()
    fig_methods()
    print("wrote journal figures to", OUT)


if __name__ == "__main__":
    main()
