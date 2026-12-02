#!/usr/bin/env python3
"""Rebuild every code-generated manuscript figure into figures/generated/."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "generated"

SCRIPTS = [
    "plot_journal_figures.py",
    "plot_case2_redesign.py",
    "plot_case_analysis_figures.py",
    "build_convergence_figure.py",
]

EXPECTED = [
    "uplift_heatmap.png",
    "family_score_alignment.png",
    "screening_method_comparison.png",
    "catalog_scaling_profiles.png",
    "case3_bidirectional_gates.png",
    "training_convergence.png",
    "training_size_sensitivity.png",
    "transfer_screening.png",
    "transfer_refit.png",
    "load_boundary.png",
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        print(f"=== {name} ===", flush=True)
        subprocess.run([sys.executable, str(HERE / name)], check=True, cwd=ROOT)
    followup = ROOT / "scripts" / "iise_revision_figures.py"
    print("=== iise_revision_figures.py ===", flush=True)
    subprocess.run([sys.executable, "-B", str(followup), "--output", str(OUT)], check=True, cwd=ROOT)
    missing = [name for name in EXPECTED if not (OUT / name).is_file()]
    if missing:
        print("missing outputs:", missing)
        return 1
    print(f"all {len(EXPECTED)} code-generated manuscript figures written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
