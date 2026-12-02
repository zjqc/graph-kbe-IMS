#!/usr/bin/env python3
"""Machine-check the follow-up experiment evidence added for the final manuscript."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "artifacts" / "runs" / "iise_revision"
_failures = []
_count = 0

def check(name, actual, expected, tol=0.0):
    global _count
    _count += 1
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        ok = math.isclose(actual, expected, rel_tol=0.0, abs_tol=max(tol, 1e-12))
    elif isinstance(expected, tuple) and isinstance(actual, tuple):
        ok = len(actual) == len(expected) and all(math.isclose(float(a), float(e), rel_tol=0.0, abs_tol=max(tol, 1e-12)) for a, e in zip(actual, expected))
    else:
        ok = actual == expected
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: artifact={actual!r} paper={expected!r}")
    if not ok:
        _failures.append(name)

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rows(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def main():
    sens = {int(r["training_paths"]): r for r in rows(REV / "iise-20261128-dense-gate-07b31e/collected/evidence/audit/sensitivity_summary.csv")}
    check("training-size grid", sorted(sens), [400, 500, 600, 700, 800, 1600])
    expected_sens = {
        400: (0.14264183914339018, 0.517650286545411, 0.22802734375, 0.5),
        500: (0.13824542599761414, 0.734218751293559, 0.1612548828125, 0.75),
        600: (0.13669376738206884, 0.46337246039999863, 0.263916015625, 0.375),
        700: (0.13447175130661818, 0.5473374261123725, 0.3359375, 0.25),
        800: (0.13551579759010454, 0.989, 0.0, 1.0),
        1600: (0.13114255507552042, 0.976, 0.0, 1.0),
    }
    for n, (brier, ndcg, regret, hit) in expected_sens.items():
        r = sens[n]
        check(f"Brier n={n}", float(r["ensemble_brier"]), brier, 1e-9)
        check(f"NDCG@5 n={n}", float(r["ndcg_at_k"]), ndcg, 2e-3)
        check(f"top-one regret n={n}", float(r["top_1_regret"]), regret, 1e-9)
        check(f"top-one hit fraction n={n}", float(r["top_1_near_optimal"]), hit, 1e-9)

    e1 = {r["arm"]: r for r in rows(REV / "iise-20261126-e1-audit-fb603d/collected/evidence/analysis/e1_summary.csv")}
    expected_e1 = {
        "frozen": (0.0646, 1.0, 0.886),
        "fine_tune_400": (0.0263671875, 1.0, 0.949158971036407),
        "fine_tune_800": (0.0263671875, 1.0, 0.9357243090211744),
        "from_scratch_400": (0.3829752604166667, 2/3, 0.5053477257502026),
        "from_scratch_800": (0.3875325520833333, 2/3, 0.464179052697524),
    }
    for arm, (regret, cover, ndcg) in expected_e1.items():
        r = e1[arm]
        check(f"refit regret {arm}", float(r["top_1_regret"]), regret, 2e-3)
        check(f"refit shortlist coverage {arm}", float(r["shortlist_contains_best"]), cover, 1e-9)
        check(f"refit NDCG {arm}", float(r["ndcg_at_k"]), ndcg, 2e-3)

    des_audit = load_json(REV / "iise-20261125-des-3ace99/collected/evidence/audit/audit.json")
    check("transfer paired DES audit passed", des_audit["passed"], True)
    check("transfer paired DES trajectories", des_audit["completed_simulations_verified"], 110592)
    check("transfer raw vectors", des_audit["raw_vectors_verified"], 108)

    e2 = {r["method"]: r for r in rows(REV / "iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e2_summary.csv")}
    check("unit-budget Graph-KBE top-three coverage", float(e2["G2_KBE_1"]["shortlist_contains_best"]), 1.0)
    check("unit-budget Graph-KBE NDCG@3", float(e2["G2_KBE_1"]["ndcg_at_k"]), 0.8416835033136655, 1e-9)
    check("unit-budget workload first-choice coverage", float(e2["structural"]["top_1_near_optimal"]), 1.0)
    check("unit-budget workload regret", float(e2["structural"]["top_1_regret"]), 0.0)

    thr = rows(REV / "iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e4_throughput.csv")
    key = "action_id" if "action_id" in thr[0] else "action"
    pooled = next(r for r in thr if r["batch"] == "pooled" and r[key] == "g_machine_plus_1_and_agv_plus_1")
    check("throughput paired gain", float(pooled["paired_mean"]), 4.32080078125, 1e-9)
    check("throughput simultaneous interval", (float(pooled["simultaneous_lower_95"]), float(pooled["simultaneous_upper_95"])), (4.232021052487546, 4.409580510012454), 1e-9)

    wall = rows(REV / "iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e5_wall_time_summary.csv")[0]
    check("screening wall time", float(wall["screening_including_bank_total_seconds"]) / 60, 22.3, 0.05)
    check("paired DES wall time", float(wall["des_measured_total_seconds"]) / 60, 164.2, 0.05)

    bsummary = load_json(REV / "iise-20261128-load-boundary-e14bba/collected/evidence/boundary/boundary_summary.json")
    check("load-boundary audit passed", bsummary["passed"], True)
    check("load-boundary trajectories", bsummary["completed_simulations_verified"], 405504)
    check("load service bracket", bsummary["catalog_service_bracket"], [31, 32])
    loads = {int(r["release_total"]): r for r in rows(REV / "iise-20261128-load-boundary-e14bba/collected/evidence/boundary/load_grid.csv")}
    check("load 31 best service", float(loads[31]["catalog_best_p"]), 0.976806640625, 1e-9)
    check("load 31 service interval", (float(loads[31]["catalog_best_p_lcb"]), float(loads[31]["catalog_best_p_ucb"])), (0.9669521293395668, 0.9844666466789982), 1e-9)
    check("load 32 best service", float(loads[32]["catalog_best_p"]), 0.9140625, 1e-9)
    check("load 32 service interval", (float(loads[32]["catalog_best_p_lcb"]), float(loads[32]["catalog_best_p_ucb"])), (0.8969682840313502, 0.9292662525944154), 1e-9)

    print(f"\n{_count} follow-up checks, {len(_failures)} failures")
    if _failures:
        for name in _failures:
            print("  FAILED:", name)
        return 1
    print("all follow-up checks passed")
    return 0

if __name__ == "__main__":
    sys.exit(main())
