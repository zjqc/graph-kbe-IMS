"""Plot isolated retrain step losses: fluctuating mean line + min-max seed band."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "G2_KBE_1": "#0072B2",
    "G1_KBE_01": "#009E73",
    "G0_ENDPOINT": "#D55E00",
    "dark_gray": "#666666",
}
LABELS = {
    "G2_KBE_1": "Graph-KBE, full regularization",
    "G1_KBE_01": "Graph-KBE, weak regularization",
    "G0_ENDPOINT": "Endpoint-only Brier",
}
LINESTYLES = {
    "G2_KBE_1": "-",
    "G1_KBE_01": "--",
    "G0_ENDPOINT": "-.",
}
MARKERS = {
    "G2_KBE_1": "o",
    "G1_KBE_01": "^",
    "G0_ENDPOINT": "s",
}
SEEDS = (2026109001, 2026109002, 2026109003)
CANDIDATES = ("G2_KBE_1", "G1_KBE_01", "G0_ENDPOINT")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or values.size == 0:
        return values
    window = min(int(window), int(values.size))
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: values.size]


def load_candidate_steps(root: Path, candidate: str) -> dict[str, np.ndarray] | None:
    series = []
    for seed in SEEDS:
        path = root / candidate / f"seed={seed}" / "step_history.jsonl"
        if not path.is_file():
            continue
        rows = _load_jsonl(path)
        if not rows:
            continue
        values = np.asarray([float(row["train_total"]) for row in rows], dtype=np.float64)
        series.append(values)
    if not series:
        return None
    length = min(arr.size for arr in series)
    if length < 2:
        return None
    stacked = np.vstack([arr[:length] for arr in series])
    return {
        "step": np.arange(1, length + 1, dtype=np.int64),
        "raw_mean": stacked.mean(axis=0),
        "raw_low": stacked.min(axis=0),
        "raw_high": stacked.max(axis=0),
        "n_seeds": int(stacked.shape[0]),
        "stacked": stacked,
    }


def render(root: Path, window: int) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(3.4, 3.15))
    xmax = 1
    ymax = 0.05
    series = []
    for candidate in CANDIDATES:
        loaded = load_candidate_steps(root, candidate)
        if loaded is None:
            continue
        smooth_stack = np.vstack(
            [_rolling_mean(loaded["stacked"][i], window) for i in range(loaded["n_seeds"])]
        )
        series.append(
            {
                "candidate": candidate,
                "steps": loaded["step"],
                "raw_mean": loaded["raw_mean"],
                "mean": smooth_stack.mean(axis=0),
                "low": smooth_stack.min(axis=0),
                "high": smooth_stack.max(axis=0),
                "raw_high": loaded["raw_high"],
            }
        )
        xmax = max(xmax, int(loaded["step"][-1]))
        ymax = max(ymax, float(np.percentile(loaded["raw_high"], 99.5)))
    if not series:
        raise FileNotFoundError(f"no step histories in {root}")
    for item in series:
        color = COLORS[item["candidate"]]
        ax.fill_between(
            item["steps"],
            item["low"],
            item["high"],
            color=color,
            alpha=0.06,
            linewidth=0,
            zorder=2,
        )
    for item in series:
        color = COLORS[item["candidate"]]
        ax.plot(
            item["steps"],
            item["raw_mean"],
            color=color,
            linewidth=0.4,
            alpha=0.10,
            zorder=3,
        )
        trend = _rolling_mean(item["mean"], 151)
        ax.plot(
            item["steps"][: trend.size],
            trend,
            color=color,
            linewidth=1.7,
            alpha=0.95,
            linestyle=LINESTYLES[item["candidate"]],
            label=LABELS[item["candidate"]],
            zorder=4,
        )
        item["trend"] = trend
    for idx, item in enumerate(series):
        color = COLORS[item["candidate"]]
        sel = np.arange(idx * 100, item["trend"].size, 300)
        ax.plot(
            item["steps"][sel],
            item["trend"][sel],
            linestyle="none",
            marker=MARKERS[item["candidate"]],
            markersize=4.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=6,
        )
    ax.set_xlabel("Training step")
    ax.set_ylabel("Training loss")
    ax.set_xlim(1, xmax)
    ax.set_ylim(0.0, ymax * 1.08)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    legend_handles = [
        plt.Line2D(
            [0], [0],
            color=COLORS[c],
            linestyle=LINESTYLES[c],
            linewidth=1.5,
            marker=MARKERS[c],
            markersize=5.0,
            markerfacecolor=COLORS[c],
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=LABELS[c],
        )
        for c in CANDIDATES
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, handlelength=2.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.25)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--stem", type=str, default="step_loss_bands")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = render(args.input_root, window=max(1, args.window))
    png = args.output_dir / f"{args.stem}.png"
    svg = args.output_dir / f"{args.stem}.svg"
    pdf = args.output_dir / f"{args.stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"png": str(png), "svg": str(svg), "pdf": str(pdf)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
