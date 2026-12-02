"""Draw the revision figures from the accepted IISE revision evidence bundles.

Usage (from the repository root):
    python -B scripts/iise_revision_figures.py --output paper/iise-submission/tex_revision/main_assets
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RUN_ROOT = Path("artifacts/runs/iise_revision")
SENS = RUN_ROOT / "iise-20261128-dense-gate-07b31e/collected/evidence"
BOUNDARY = RUN_ROOT / "iise-20261128-load-boundary-e14bba/collected/evidence/boundary"
DES = RUN_ROOT / "iise-20261125-des-3ace99/collected/evidence/audit"
PROP = RUN_ROOT / "iise-20261125-xfer-c6c72177/collected/evidence/proposals/proposal_freeze.json"
REFIT = RUN_ROOT / "iise-20261126-e1-audit-fb603d/collected/evidence/analysis"

BLUE = "#1F5F9E"
LIGHT_BLUE = "#9DC3E6"
GOLD = "#E3A21A"
GRAY = "#B9B9B9"
DARK = "#262626"
RED = "#B03A2E"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})


def panel_label(ax, text, y=-0.30):
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Figure: training size
CONTEXT_BY_SHIFT = {"m016": "M1", "m024": "M2", "p008": "M3", "p016": "M4",
                    "m025": "T1", "m033": "T2", "m006": "T3", "p002": "T4"}
SIZES = [("n400", 400), ("n500", 500), ("n600", 600), ("n700", 700), ("n800", 800), ("published", 1600)]
SIZE_COLORS = [GRAY, GRAY, GRAY, GRAY, LIGHT_BLUE, BLUE]


def training_size_figure(out: Path):
    val = json.loads((SENS / "validation/validation_summary.json").read_text())
    brier = val["brier"]
    summary = json.loads((SENS / "case1_sensitivity/case1_sensitivity_summary.json").read_text())
    rows = {}
    for item in summary["per_context"]:
        rows[CONTEXT_BY_SHIFT[item["case_id"].rsplit("due_", 1)[1]]] = item["rows"]
    contexts = ["M1", "M2", "M3", "M4", "T1", "T2", "T3", "T4"]

    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.45, 1.1], wspace=0.50)

    # (a) Brier loss on the independent validation bank
    ax = fig.add_subplot(gs[0])
    xs = np.arange(len(SIZES))
    ens = [brier[k] for k, _ in SIZES]
    for i, (key, _) in enumerate(SIZES):
        seeds = [v for s, v in brier.items() if s.startswith(key + "_seed")]
        ax.scatter(np.full(len(seeds), i) + np.array([-0.12, 0.0, 0.12]), seeds, s=14,
                   facecolor="white", edgecolor=LIGHT_BLUE, linewidth=0.9, zorder=3)
    ax.plot(xs, ens, color=BLUE, lw=1.3, zorder=2)
    ax.scatter(xs, ens, s=34, marker="D", color=BLUE, zorder=4)
    ax.set_xticks(xs, [f"{n:,}" for _, n in SIZES], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(SIZES) - 0.5)
    ax.set_ylim(0.126, 0.166)
    ax.set_xlabel("Development paths")
    ax.set_ylabel("Path-weighted Brier loss")
    ax.legend(handles=[Line2D([], [], marker="D", color=BLUE, lw=1.3, ms=4.5, label="Three-model ensemble"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=LIGHT_BLUE, ms=4.5, label="Single refit")],
              loc="upper center", frameon=False, handletextpad=0.4, borderaxespad=0.0, ncol=1,
              bbox_to_anchor=(0.62, 1.02))
    panel_label(ax, "(a)", y=-0.27)

    # (b) NDCG@5 by context with top-1 misses marked
    ax = fig.add_subplot(gs[1])
    grid = np.array([[rows[c][k]["ndcg_at_k"] for c in contexts] for k, _ in SIZES])
    miss = np.array([[not rows[c][k]["top_1_near_optimal"] for c in contexts] for k, _ in SIZES])
    cmap = LinearSegmentedColormap.from_list("iise", ["#F4F4F4", LIGHT_BLUE, BLUE])
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            v = grid[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                    fontsize=6.6, color="white" if v > 0.62 else DARK)
            if miss[r, c]:
                ax.add_patch(plt.Rectangle((c - 0.46, r - 0.44), 0.92, 0.88, fill=False, ec=RED, lw=0.9))
    ax.set_xticks(range(len(contexts)), contexts)
    ax.set_yticks(range(len(SIZES)), [f"{n:,}" for _, n in SIZES])
    ax.set_ylabel("Development paths")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(3.5, color="white", lw=2.0)
    panel_label(ax, "(b)", y=-0.27)

    # (c) Context-level screening outcomes
    ax = fig.add_subplot(gs[2])
    near = [sum(rows[c][k]["top_1_near_optimal"] for c in contexts) for k, _ in SIZES]
    mean_reg = [np.mean([rows[c][k]["top_1_regret"] for c in contexts]) for k, _ in SIZES]
    bars = ax.bar(xs, near, width=0.62, color=SIZE_COLORS, edgecolor="none")
    for b, n in zip(bars, near):
        ax.text(b.get_x() + b.get_width() / 2, n + 0.15, f"{n}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 9.6)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xticks(xs, [f"{n:,}" for _, n in SIZES], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Development paths")
    ax.set_ylabel("Contexts with 0.02-optimal first choice")
    ax2 = ax.twinx()
    ax2.plot(xs, mean_reg, color=GOLD, marker="o", ms=4, lw=1.2)
    ax2.set_ylim(0, 0.40)
    ax2.set_ylabel("Mean first-choice uplift regret", color="#8A5D00")
    ax2.tick_params(axis="y", colors="#8A5D00")
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#8A5D00")
    ax2.spines["top"].set_visible(False)
    panel_label(ax, "(c)", y=-0.27)

    save(fig, out, "training_size_sensitivity")


# ---------------------------------------------------------------- Figure: transfer
SHORT = {"no_action": "None", "g_machine_plus_1": "G+1", "m_machine_plus_1": "M+1",
         "g_machine_plus_2": "G+2", "agv_plus_1": "V+1", "agv_plus_2": "V+2",
         "g_input_buffer_plus_2": r"G$^{\rm in}$+2", "d_output_buffer_plus_2": r"D$^{\rm out}$+2",
         "g_machine_plus_1_and_agv_plus_1": "G+1,V+1"}
SCENARIOS = [("machine_reference", "Machine pressure reference"),
             ("transport_reference", "Transport pressure reference"),
             ("far_capacity", "Large capacity shift"),
             ("high_release", "Higher release load"),
             ("split_grinding_adjacent", "Adjacent grinding split"),
             ("split_grinding_separate", "Separated grinding split")]


def transfer_figure(out: Path):
    freeze = json.loads(PROP.read_text())
    ranking = {c["cell_id"]: c["rankings"]["G2_KBE_1"] for c in freeze["cells"]}
    acts = {}
    with open(DES / "des_actions.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            acts.setdefault(r["cell"], {}).setdefault(r["action_id"], []).append(
                (float(r["success"]), float(r["completion_count_mean"])))
    ucb = {}
    with open(DES / "rankings.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "G2_KBE_1":
                ucb.setdefault(r["cell"], []).append(float(r["shortlist_regret_ucb"]))

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.55))
    fig.subplots_adjust(hspace=0.78, wspace=0.30)
    letters = "abcdef"
    for idx, (ax, (cell, title)) in enumerate(zip(axes.flat, SCENARIOS)):
        order = ranking[cell]
        throughput = cell == "high_release"
        col = 1 if throughput else 0
        vals = np.array([[v[col] for v in acts[cell][a]] for a in order])
        mean = vals.mean(axis=1)
        lo, hi = vals.min(axis=1), vals.max(axis=1)
        best_each = [max(acts[cell][a][b][0] for a in order) for b in range(vals.shape[1])]
        is_best = [any(acts[cell][a][b][0] >= best_each[b] - 1e-12 for b in range(vals.shape[1])) for a in order]
        xs = np.arange(len(order))
        ax.axvspan(-0.5, 4.5, color="#EAF1F8", zorder=0, lw=0)
        colors = [BLUE if i < 5 else GRAY for i in range(len(order))]
        ax.bar(xs, mean, width=0.68, color=colors, zorder=2, edgecolor="none")
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=DARK, elinewidth=0.6,
                    capsize=1.2, zorder=3)
        if throughput:
            base = np.mean([v[1] for v in acts[cell]["no_action"]])
            ax.axhline(base, color=DARK, lw=0.6, ls=(0, (3, 2)), zorder=1)
            ax.set_ylim(28, 38.2)
            ax.set_ylabel("Parts completed by 240 min")
            best_succ = max(max(v[0] for v in acts[cell][a]) for a in order)
            ax.text(0.98, 0.96, f"Max joint success {best_succ:.3f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7)
        else:
            ax.set_ylim(0, 1.24)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_ylabel("Joint deadline success")
            if not throughput:
                base = np.mean([v[0] for v in acts[cell]["no_action"]])
                ax.axhline(base, color=DARK, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for i, b in enumerate(is_best):
            if b:
                y = hi[i] + (0.25 if throughput else 0.035)
                ax.scatter([i], [y], marker="*", s=42, color=GOLD, edgecolor=DARK, linewidth=0.4, zorder=4)
        ax.set_xticks(xs, [SHORT[a] for a in order], rotation=55, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.set_xlim(-0.6, len(order) - 0.4)
        if not throughput:
            ax.text(0.98, 0.96, f"Top-5 regret UB {max(ucb[cell]):.3f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7)
        panel_label(ax, f"({letters[idx]}) {title}", y=-0.42)

    handles = [Patch(color=BLUE, label="Graph-KBE top five"), Patch(color=GRAY, label="Ranks 6 to 9"),
               Line2D([], [], marker="*", ls="", ms=7.5, mfc=GOLD, mec=DARK, mew=0.4, label="Empirical best"),
               Line2D([], [], color=DARK, lw=0.6, ls=(0, (3, 2)), label="No change")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.005),
               handlelength=1.4, columnspacing=1.4)
    save(fig, out, "transfer_screening")


# ---------------------------------------------------------------- Figure: refit on new layouts
REFIT_LAYOUTS = [("far_capacity", "Large capacity\nshift"),
                 ("split_grinding_adjacent", "Adjacent\ngrinding split"),
                 ("split_grinding_separate", "Separated\ngrinding split")]
REFIT_ARMS = [("frozen", "Frozen", LIGHT_BLUE),
              ("fine_tune_400", "Warm\n400", BLUE),
              ("fine_tune_800", "Warm\n800", "#5B8FC7"),
              ("from_scratch_400", "Scratch\n400", GRAY),
              ("from_scratch_800", "Scratch\n800", "#8A8A8A")]


def draw_brace(ax, x0, x1, y_base, depth, lw=0.6, color=DARK):
    """Curly brace (like an underbrace) spanning x0..x1, cusp pointing down.

    Coordinates use the x-axis transform of ``ax``: x in data units, y in axes
    fraction. The flat ends sit at ``y_base`` and the cusp dips to
    ``y_base - depth``. Ends are exactly at x0 and x1.
    """
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    xm = (x0 + x1) / 2.0
    half = (x1 - x0) / 2.0
    flat = half * 0.42
    curl = depth * 0.32
    verts = [
        (x0, y_base + curl),
        (x0, y_base + curl * 0.25), (x0 + flat * 0.45, y_base), (x0 + flat, y_base),
        (xm - half * 0.22, y_base), (xm - half * 0.10, y_base - depth * 0.55), (xm, y_base - depth),
        (xm + half * 0.10, y_base - depth * 0.55), (xm + half * 0.22, y_base), (x1 - flat, y_base),
        (x1 - flat * 0.45, y_base), (x1, y_base + curl * 0.25), (x1, y_base + curl),
    ]
    codes = [Path.MOVETO] + [Path.CURVE4] * 12
    patch = PathPatch(Path(verts, codes), fill=False, lw=lw, edgecolor=color,
                      transform=ax.get_xaxis_transform(), clip_on=False, capstyle="round")
    ax.add_patch(patch)


def refit_figure(out: Path):
    with open(REFIT / "e1_by_batch.csv", newline="") as fh:
        batch = {(r["cell"], r["batch"], r["arm"]): r for r in csv.DictReader(fh)}
    with open(REFIT / "e1_summary.csv", newline="") as fh:
        summary = {r["arm"]: r for r in csv.DictReader(fh)}

    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1], wspace=0.45)

    # (a) First-choice regret in each layout and batch.
    ax = fig.add_subplot(gs[0])
    xmax = 0.20
    rows, groups, y = [], [], 0.0
    for gi, (cell, title) in enumerate(REFIT_LAYOUTS):
        if gi:
            ax.axhline(y + 0.05, color="#D9D9D9", lw=0.5, zorder=0)
            y += 1.1
        for b in ("1", "2"):
            rows.append((cell, b, y))
            y += 1.0
        groups.append((title, y - 1.5))
    ax.axvspan(0, 0.02, color="#FBEFD5", lw=0, zorder=0)
    ax.text(0.0215, -0.55, "0.02 tolerance", ha="left", va="center", fontsize=6.5, color="#8A6A12")
    for cell, b, yy in rows:
        f = float(batch[(cell, b, "frozen")]["top_1_regret"])
        w = float(batch[(cell, b, "fine_tune_400")]["top_1_regret"])
        sc = batch[(cell, b, "from_scratch_400")]
        s = float(sc["top_1_regret"])
        if abs(f - w) > 1e-9:
            ax.annotate("", xy=(w + 0.005, yy), xytext=(f - 0.005, yy),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9, mutation_scale=7), zorder=2)
        if s > xmax:
            ax.scatter([xmax], [yy], marker=">", s=24, color="#8A8A8A", zorder=3, clip_on=False)
            note = "best action outside top five" if sc["shortlist_contains_best"] == "False" else ""
            ax.text(xmax - 0.007, yy, f"{s:.2f}, {note}" if note else f"{s:.2f}",
                    ha="right", va="center", fontsize=6.3, color="#5E5E5E")
        else:
            ax.scatter([s], [yy], marker="x", s=22, color="#8A8A8A", linewidth=0.9, zorder=3)
        ax.scatter([f], [yy], s=52, facecolor="white", edgecolor=BLUE, linewidth=0.9, zorder=4)
        ax.scatter([w], [yy], marker="D", s=14, color=BLUE, zorder=5)
    ax.set_yticks([yy for _, _, yy in rows], [f"Batch {b}" for _, b, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=7)
    for title, yy in groups:
        ax.text(-0.43, yy, title, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7.5)
    ax.set_ylim(y - 0.4, -1.0)
    ax.set_xlim(-0.008, xmax)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("First-choice regret")
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec=BLUE, mew=0.9, label="Frozen"),
               Line2D([], [], marker="D", ls="", ms=4.2, color=BLUE, label="Warm start, 400 paths"),
               Line2D([], [], marker="x", ls="", ms=4.5, color="#8A8A8A", mew=0.9, label="From scratch, 400 paths")]
    ax.legend(handles=handles, loc="center right", bbox_to_anchor=(1.0, 0.47), frameon=False, fontsize=6.8,
              handletextpad=0.3, borderaxespad=0.1)
    panel_label(ax, "(a)", y=-0.30)

    xs = np.arange(len(REFIT_ARMS))
    colors = [c for _, _, c in REFIT_ARMS]
    names = ["Frozen", "400", "800", "400", "800"]
    n = int(summary["frozen"]["batches"])

    # (b) Ranking quality, annotated with top-five coverage of the best action.
    ax2 = fig.add_subplot(gs[1])
    nd = [float(summary[a]["ndcg_at_k"]) for a, _, _ in REFIT_ARMS]
    ax2.bar(xs, nd, width=0.66, color=colors, edgecolor="none", zorder=2)
    for i, (a, _, _) in enumerate(REFIT_ARMS):
        cov = round(float(summary[a]["shortlist_contains_best"]) * n)
        ax2.text(i, nd[i] + 0.02, f"{cov}/{n}", ha="center", va="bottom", fontsize=7,
                 color=DARK if cov == n else RED)
    ax2.axhline(nd[0], color=BLUE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax2.set_ylim(0, 1.12)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_ylabel(r"Mean $\mathrm{NDCG@}5$")
    ax2.set_xticks(xs, names, fontsize=7)
    ax2.tick_params(axis="x", length=0, pad=2)
    for x0, label, xa, xb in ((1.5, "Warm start", 0.67, 2.33), (3.5, "Scratch", 2.67, 4.33)):
        draw_brace(ax2, xa, xb, -0.075, 0.045)
        ax2.text(x0, -0.155, label, transform=ax2.get_xaxis_transform(), ha="center", va="top", fontsize=6.8)
    panel_label(ax2, "(b)", y=-0.30)

    # (c) Mean first-choice regret over the six layout-batch combinations.
    ax3 = fig.add_subplot(gs[2])
    rg = [float(summary[a]["top_1_regret"]) for a, _, _ in REFIT_ARMS]
    ax3.bar(xs, rg, width=0.66, color=colors, edgecolor="none", zorder=2)
    for i, v in enumerate(rg):
        ax3.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax3.axhline(rg[0], color=BLUE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax3.set_ylim(0, 0.45)
    ax3.set_ylabel("Mean first-choice regret")
    ax3.set_xticks(xs, names, fontsize=7)
    ax3.tick_params(axis="x", length=0, pad=2)
    for x0, label, xa, xb in ((1.5, "Warm start", 0.67, 2.33), (3.5, "Scratch", 2.67, 4.33)):
        draw_brace(ax3, xa, xb, -0.075, 0.045)
        ax3.text(x0, -0.155, label, transform=ax3.get_xaxis_transform(), ha="center", va="top", fontsize=6.8)
    panel_label(ax3, "(c)", y=-0.30)
    save(fig, out, "transfer_refit")



# ---------------------------------------------------------------- Figure: release-load boundary
def load_boundary_figure(out: Path):
    with open(BOUNDARY / "load_grid.csv", newline="") as fh:
        grid = list(csv.DictReader(fh))
    with open(BOUNDARY / "success_by_action.csv", newline="") as fh:
        succ = {(int(r["release_total"]), r["action_id"]): r for r in csv.DictReader(fh)}
    with open(BOUNDARY / "screening_by_load.csv", newline="") as fh:
        screen = {int(r["release_total"]): r for r in csv.DictReader(fh) if r["method"] == "G2_KBE_1"}
    loads = np.array([int(r["release_total"]) for r in grid])

    fig = plt.figure(figsize=(7.1, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.30)

    # (a) Joint on-time probability across release loads.
    ax = fig.add_subplot(gs[0])
    meets = [int(r["release_total"]) for r in grid if r["catalog_service"] == "meets"]
    ax.axvspan(min(meets) - 0.5, max(meets) + 0.5, color="#FBEFD5", lw=0, zorder=0)
    ax.text(np.mean(meets), 0.06, "Service\nmet", ha="center", va="bottom", fontsize=6.8, color="#8A6A12")
    for key, color, label, marker in (("catalog_best", BLUE, "Best catalog action", "o"),
                                      ("baseline", GRAY, "No change", "s")):
        p = np.array([float(r[f"{key}_p"]) for r in grid])
        lo = np.array([float(r[f"{key}_p_lcb"]) for r in grid])
        hi = np.array([float(r[f"{key}_p_ucb"]) for r in grid])
        ax.fill_between(loads, lo, hi, color=color, alpha=0.18, lw=0, zorder=1)
        ax.plot(loads, p, color=color, lw=1.2, marker=marker, ms=3.4, label=label, zorder=3)
    top = np.array([float(succ[(L, screen[L]["top_action"])]["success_probability"]) for L in loads])
    ax.scatter(loads, top, marker="D", s=16, facecolor="white", edgecolor=DARK, linewidth=0.8, zorder=4,
               label="Graph-KBE first choice")
    ax.axhline(0.95, color=GOLD, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(loads[-1] + 0.3, 0.95, "0.95", ha="left", va="center", fontsize=7, color="#8A5D00")
    ax.set_xticks(loads)
    ax.set_xlim(loads[0] - 0.5, loads[-1] + 0.5)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Parts released in 60 min")
    ax.set_ylabel("Joint on-time probability")
    ax.legend(loc="upper right", frameon=False, fontsize=6.8, handletextpad=0.4, borderaxespad=0.1)
    panel_label(ax, "(a)", y=-0.24)

    # (b) Simultaneous upper bound on the regret of the best top-five action.
    ax = fig.add_subplot(gs[1])
    ucb = np.array([float(screen[L]["shortlist_regret_ucb"]) for L in loads])
    sep = np.array([r["distinguishability"] == "separated" for r in grid])
    ok = np.array([screen[L]["shortlist_decision"] == "certified" for L in loads])
    colors = [BLUE if (s and o) else (LIGHT_BLUE if s else "#E1E1E1") for s, o in zip(sep, ok)]
    ax.bar(loads, ucb, width=0.66, color=colors, edgecolor="none", zorder=2)
    ax.axhline(0.02, color=GOLD, lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.text(loads[0] - 0.4, 0.0205, "0.02 tolerance", ha="left", va="bottom", fontsize=6.8, color="#8A5D00")
    ax.set_xticks(loads)
    ax.set_xlim(loads[0] - 0.5, loads[-1] + 0.5)
    ax.set_ylim(0, 0.032)
    ax.set_xlabel("Parts released in 60 min")
    ax.set_ylabel("Top-five regret upper bound")
    handles = [Patch(color=BLUE, label="Within tolerance"), Patch(color=LIGHT_BLUE, label="Undecided"),
               Patch(color="#E1E1E1", label="Catalog spread below 0.02")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=6.8,
              handlelength=1.1, handletextpad=0.4)
    panel_label(ax, "(b)", y=-0.24)
    save(fig, out, "load_boundary")


FIGURES = {"training_size": training_size_figure, "transfer": transfer_figure, "refit": refit_figure, "load_boundary": load_boundary_figure}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figures", nargs="+", choices=sorted(FIGURES), default=sorted(FIGURES))
    args = parser.parse_args()
    for name in args.figures:
        FIGURES[name](args.output)


if __name__ == "__main__":
    main()
