#!/usr/bin/env python3
"""Render the Case 3 bidirectional-gates figure from frozen validation numbers.

All plotted values are copied from authenticated confirmation artifacts.
No interpolation, smoothing, or reverse-engineered estimates.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[2] / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

GREY = "#666666"
INK = "#222222"

def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fig_bidirectional() -> None:
    # Frozen validation_results.json, both replicates.
    labels = ["No action", r"$G{+}1$", r"$G{-}1$", r"AGV$+1$", r"AGV$-1$"]
    r0_r1_suc = np.array([2048, 2048, 1206, 2048, 2025], dtype=float) / 2048
    r0_r1_lcb = np.array([0.9967413503910632, 0.9967413503910632, 0.5555107496298104, 0.9967413503910632, 0.9798048451247002])
    r1_r1_suc = np.array([2048, 2048, 1196, 2048, 2018], dtype=float) / 2048
    r1_r1_lcb = np.array([0.9967413503910632, 0.9967413503910632, 0.5505862953804034, 0.9967413503910632, 0.9754324702231925])
    r0_r2_suc = np.array([2015, 2037, 796, 2048, 0], dtype=float) / 2048
    r0_r2_lcb = np.array([0.973593859420347, 0.9877320080873156, 0.3562552806091436, 0.9967413503910632, 0.0])
    r1_r2_suc = np.array([2016, 2042, 766, 2047, 0], dtype=float) / 2048
    r1_r2_lcb = np.array([0.974204708760504, 0.9913640196731058, 0.3418917534969076, 0.9956209595774889, 0.0])

    panels = [
        ("a", r"Round 1  ·  $(G,\mathrm{AGV})=(3,3)$", r0_r1_suc, r0_r1_lcb, r1_r1_suc, r1_r1_lcb, 4),
        ("b", r"Round 2  ·  $(G,\mathrm{AGV})=(3,2)$", r0_r2_suc, r0_r2_lcb, r1_r2_suc, r1_r2_lcb, 0),
    ]
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    # Two aligned panels for a full-width manuscript figure. Heights retain
    # the observed success fractions; gate colours use each validation's LCB.
    # LCB ticks are intentionally omitted: exact decision bounds are in Table 10.
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.6), sharey=True)
    x = np.arange(5)
    w = 0.29
    palette = {"selected": "#27836C", "pass": "#4F87AF", "fail": "#C57943"}

    def bar_color(index, lower_bound, selected, light=False):
        from matplotlib.colors import to_rgb

        status = "selected" if index == selected else "pass" if lower_bound >= 0.95 else "fail"
        rgb = np.array(to_rgb(palette[status]))
        return tuple(0.48 * rgb + 0.52) if light else tuple(rgb)

    for ax, (letter, subtitle, s0, l0, s1, l1, sel) in zip(axes, panels):
        for success, lower, offset, light in [(s0, l0, -0.17, False), (s1, l1, 0.17, True)]:
            colors = [bar_color(j, bound, sel, light) for j, bound in enumerate(lower)]
            ax.bar(x + offset, success, w, color=colors, edgecolor="none", linewidth=0, zorder=3)
        ax.axhline(0.95, color="#97684B", ls=(0, (4, 3)), lw=0.8, zorder=4)
        ax.text(
            0.98, 1.025, r"$p_{\min}=0.95$", transform=ax.transAxes,
            color="#805B43", fontsize=7.4, ha="right", va="bottom",
        )
        ax.text(
            sel, max(s0[sel], s1[sel]) + 0.025,
            "Selected" if letter == "a" else "No change",
            ha="center", va="bottom", fontsize=7.3, color=palette["selected"],
        )
        if letter == "b":
            ax.text(4, 0.035, "0 / 2048\nboth validations", ha="center", va="bottom",
                    fontsize=6.8, linespacing=1.25, color=palette["fail"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_xlim(-0.62, 4.62)
        ax.set_ylim(0.0, 1.10)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.grid(True, color="#E8EBED", lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.tick_params(axis="y", length=2.5, width=0.6, labelsize=8)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#A7ADB1")
            ax.spines[spine].set_linewidth(0.65)
        ax.text(
            0.0,
            1.16,
            f"({letter})",
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            fontfamily="Times New Roman",
            va="bottom",
            ha="left",
            color=INK,
            clip_on=False,
        )
        ax.text(
            0.08,
            1.16,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.0,
            fontfamily="Times New Roman",
            va="bottom",
            ha="left",
            color=INK,
            clip_on=False,
        )
    axes[0].set_ylabel("Estimated service probability", fontsize=9, labelpad=6)
    legend_elems = [
        Rectangle((0, 0), 1, 1, facecolor=palette["selected"], edgecolor="none", label="Certified decision"),
        Rectangle((0, 0), 1, 1, facecolor=palette["pass"], edgecolor="none", label="Reliability gate passed"),
        Rectangle((0, 0), 1, 1, facecolor=palette["fail"], edgecolor="none", label="Reliability gate failed"),
    ]
    fig.legend(
        handles=legend_elems,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.53, 0.04),
        fontsize=7.6,
        handlelength=1.35,
        handletextpad=0.4,
        columnspacing=1.8,
        frameon=False,
    )
    fig.text(0.53, 0.015, "Left / darker: validation 0     Right / lighter: validation 1",
             ha="center", va="bottom", fontsize=7.2, color=GREY)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.81, bottom=0.22, wspace=0.15)
    fig.savefig(OUT / "case3_bidirectional_gates.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "case3_bidirectional_gates.svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "case3_bidirectional_gates.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    _style()
    fig_bidirectional()
    print("wrote", sorted(p.name for p in OUT.glob("case3_bidirectional_gates.*")))


if __name__ == "__main__":
    main()
