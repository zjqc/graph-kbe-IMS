#!/usr/bin/env python3
"""Rebuild the manuscript's ``training_convergence.png`` and ``.pdf``.

Pipeline:
  1. Render the three-architecture step-loss band figure from the bundled
     plotting-only retrain histories
     (``diagnostics/graph_kbe_history_retrain/tune_d1120_lr1e3_cos200_plateau``)
     using the shipped ``code/plot_step_bands.py`` script.
  2. Tight-crop white margins on the PNG. The vector PDF is copied through
     unchanged; the matplotlib legend already carries the publication labels
     and per-candidate line styles/markers.

Run from the repository root:

    python scripts/figures/build_convergence_figure.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "diagnostics" / "graph_kbe_history_retrain"
HIST_ROOT = DIAG / "tune_d1120_lr1e3_cos200_plateau"
PLOT_SCRIPT = DIAG / "code" / "plot_step_bands.py"
OUT_DIR = ROOT / "figures" / "generated"


def tight_crop(im: Image.Image, pad: int = 16, bg: int = 250) -> Image.Image:
    rgb = im.convert("RGB")
    arr = np.asarray(rgb)
    mask = ~((arr[:, :, 0] >= bg) & (arr[:, :, 1] >= bg) & (arr[:, :, 2] >= bg))
    ys, xs = np.where(mask)
    if ys.size == 0:
        return rgb
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
    return rgb.crop((x0, y0, x1, y1))


def main() -> int:
    if not HIST_ROOT.is_dir():
        print(f"missing histories: {HIST_ROOT}", file=sys.stderr)
        return 1
    tmp = OUT_DIR / "_convergence_raw"
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(PLOT_SCRIPT),
        "--input-root", str(HIST_ROOT),
        "--output-dir", str(tmp),
        "--window", "10",
        "--stem", "three_arch_200ep_step_bands",
    ]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)
    src = tmp / "three_arch_200ep_step_bands.png"
    im = tight_crop(Image.open(src))
    # matplotlib native legend kept (descriptive labels + distinct linestyles)
    dest = OUT_DIR / "training_convergence.png"
    im.save(dest)
    pdf_src = tmp / "three_arch_200ep_step_bands.pdf"
    pdf_dest = OUT_DIR / "training_convergence.pdf"
    if pdf_src.is_file():
        pdf_dest.write_bytes(pdf_src.read_bytes())
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({"wrote": str(dest), "pdf": str(pdf_dest) if pdf_src.is_file() else None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
