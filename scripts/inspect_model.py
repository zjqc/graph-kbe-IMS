#!/usr/bin/env python3
"""Inspect the bundled Graph-KBE ensemble and validation predictions.

Run from the repository root:

    python scripts/inspect_model.py

Prints:
  * ensemble manifest (members, hashes, checkpoint format)
  * per-member checkpoint load status and parameter count (requires torch)
  * validation-prediction bundle summary and recomputed Brier scores
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "runs" / "main" / "full_state_graph_kbe"
ENS = RUN / "development" / "model_selection" / "selected_ensemble"
PRED = RUN / "validation" / "one_look" / "validation_predictions.npz"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads((ENS / "ensemble_manifest.json").read_text(encoding="utf-8"))
    print("== ensemble manifest ==")
    print(json.dumps(manifest, indent=2)[:4000])

    try:
        import torch
    except ImportError:
        print("\n[SKIP] torch not installed — checkpoint loading skipped")
    else:
        print("\n== member checkpoints ==")
        for wt in sorted(ENS.glob("member_*.weights.pt")):
            state = torch.load(wt, map_location="cpu", weights_only=False)
            n_params = sum(int(v.numel()) for v in state.values()) if isinstance(state, dict) else "n/a"
            print(f"  {wt.name}: sha256={sha256(wt)[:16]}… params={n_params}")

    try:
        import numpy as np
    except ImportError:
        print("\n[SKIP] numpy not installed — prediction inspection skipped")
        return 0

    print("\n== validation predictions ==")
    z = np.load(PRED)
    for k in z.files:
        print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")
    y = z["outcomes"]
    for name in ("graph_kbe_predictions", "projected_predictions", "endpoint_predictions"):
        if name in z.files:
            brier = float(np.mean((z[name] - y) ** 2))
            print(f"  recomputed Brier[{name}] = {brier:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
