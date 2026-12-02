#!/usr/bin/env python3
"""Verify every number quoted in the manuscript against the bundled artifacts.

Run from the repository root:

    python scripts/verify_paper_results.py

Each check prints PASS/FAIL with the paper-quoted value next to the value
recovered from the frozen artifact.  The script exits non-zero on any failure.
It only reads files under the repository — no simulation is performed.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "results" / "current"
STO = ROOT / "artifacts" / "runs" / "main" / "full_state_graph_kbe"

_failures: list[str] = []
_count = 0


def check(name: str, actual, expected, tol: float = 0.0) -> None:
    """Assert actual == expected (within tol) and record the outcome."""
    global _count
    _count += 1
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        ok = math.isclose(actual, expected, rel_tol=0.0, abs_tol=max(tol, 1e-12))
    else:
        ok = actual == expected
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: artifact={actual!r} paper={expected!r}")
    if not ok:
        _failures.append(name)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    print("== manuscript evidence verification ==")
    print(f"repository root: {ROOT}")

    # ---------------------------------------------------------------
    # Baseline validation (one look, 7,900 paths / 94,800 rows)
    # ---------------------------------------------------------------
    ve = load_json(STO / "validation" / "one_look" / "validation_evaluation.json")
    check("baseline: Graph-KBE Brier", ve["graph_kbe_metrics"]["brier"],
          0.13114255502742184)
    check("baseline: paired contrast (ridge - kbe)",
          ve["projected_minus_graph_kbe"]["estimate"], -0.004094, 5e-7)
    check("baseline: paired contrast LCB (one-sided 95%)",
          ve["projected_minus_graph_kbe"]["ci_lower"], -0.005546, 5e-7)
    check("baseline: validation look count", ve["validation_look_count"], 1)
    check("baseline: path clusters", ve["graph_kbe_metrics"]["n_independent_path_clusters"], 7900)

    # recompute Briers + paired CI from raw predictions (independent re-derivation)
    try:
        import numpy as np
        from scipy import stats
        z = np.load(STO / "validation" / "one_look" / "validation_predictions.npz")
        y = z["outcomes"]
        brier = {k: float(np.mean((z[k] - y) ** 2))
                 for k in ("graph_kbe_predictions", "projected_predictions", "endpoint_predictions")}
        check("recomputed: Graph-KBE Brier == artifact",
              brier["graph_kbe_predictions"], ve["graph_kbe_metrics"]["brier"], 1e-12)
        check("recomputed: projected-ridge Brier == paper 0.127049",
              brier["projected_predictions"], 0.127049, 5e-7)
        df = (z["projected_predictions"] - y) ** 2 - (z["graph_kbe_predictions"] - y) ** 2
        # cluster mean per path (each path contributes its mean diff)
        import numpy as _np
        order = _np.argsort(z["path_ids"])
        pid_sorted = z["path_ids"][order]; d_sorted = df[order]
        uniq, starts = _np.unique(pid_sorted, return_index=True)
        cl = _np.array([d_sorted[s:e].mean() for s, e in zip(starts, list(starts[1:]) + [len(d_sorted)])])
        est = float(cl.mean())
        se = float(cl.std(ddof=1) / _np.sqrt(len(cl)))
        t_lcb = est - stats.t.ppf(0.95, len(cl) - 1) * se
        check("recomputed: paired contrast == artifact", est,
              ve["projected_minus_graph_kbe"]["estimate"], 1e-6)
        check("recomputed: paired contrast LCB == artifact", t_lcb,
              ve["projected_minus_graph_kbe"]["ci_lower"], 1e-4)
    except ImportError:
        print("[SKIP] numpy/scipy unavailable — raw prediction recomputation skipped")

    sel = load_json(STO / "development" / "model_selection" / "selection_report.json")
    check("model selection: selected candidate", sel["selected_candidate"], "G2_KBE_1")
    check("model selection: final epochs", sel["final_epoch_count"], 44)
    check("model selection: development gate", sel["development_gate_passed"], True)

    # ---------------------------------------------------------------
    # Case 1 — oracle round5 (8 contexts, 1024 paired reps/cell)
    # ---------------------------------------------------------------
    oracle = ART / "oracle_diversity_round5" / "confirmation"
    ca = load_json(oracle / "analysis" / "confirmation_analysis.json")
    check("case1: additional truth simulations", ca["additional_truth_simulation_count"], 0)
    check("case1: confirmation status", ca["status"], "confirmation_pass")

    di = load_json(oracle / "analysis" / "descriptive_intervals.json")
    contrasts = {c["analysis_context_id"]: c for c in di["contrasts"] if c["contrast_id"] == "oracle_vs_baseline"}
    check("case1: context count", len(contrasts), 8)
    paper_t6 = {
        # context_id -> (oracle action, point, lo, hi)  [Table 6]
        "machine_pressure__demand_100__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6__due_m016": ("g_machine_plus_1", 0.3115234375, 0.283203125, 0.33984375),
        "machine_pressure__demand_100__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6__due_m024": ("g_machine_plus_1", 0.6494140625, 0.6201171875, 0.6787109375),
        "machine_pressure__demand_115__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6__due_p008": ("g_machine_plus_1", 0.7802734375, 0.75390625, 0.8056640625),
        "machine_pressure__demand_115__gproc_100__nong_machines_3__g_machines_2__agv_4__nong_proc_085__buffers_6__due_p016": ("g_machine_plus_1", 0.46484375, 0.4345703125, 0.4951171875),
        "transport_pressure__demand_100__ttime_100__machines_3__agv_2__proc_085__buffers_6__due_m025": ("agv_plus_1", 0.423828125, 0.3935546875, 0.4541015625),
        "transport_pressure__demand_100__ttime_100__machines_3__agv_2__proc_085__buffers_6__due_m033": ("agv_plus_1", 0.7392578125, 0.7119140625, 0.7666015625),
        "transport_pressure__demand_100__ttime_115__machines_3__agv_2__proc_085__buffers_6__due_m006": ("agv_plus_1", 0.55078125, 0.5205078125, 0.5810546875),
        "transport_pressure__demand_100__ttime_115__machines_3__agv_2__proc_085__buffers_6__due_p002": ("agv_plus_1", 0.2529296875, 0.2265625, 0.27932128906249787),
    }
    for cid, (act, pt, lo, hi) in paper_t6.items():
        c = contrasts[cid]
        check(f"case1: oracle action {cid[:38]}…", c["action_id"], act)
        check(f"case1: uplift point {cid[:38]}…", c["point_estimate"], pt)
        check(f"case1: uplift CI {cid[:38]}…", (c["percentile_95_lower"], c["percentile_95_upper"]), (lo, hi))

    me = load_json(oracle / "analysis" / "method_evaluation.json")
    methods = me["evaluation"]["methods"]
    paper_t7 = {
        "G2_KBE_1": dict(family=8, exact=4, top3=8, ndcg=0.9760728322966599, regret=0.0),
        "G2_KBE_1_mechanism_stratified_epsilon_cost": dict(family=8, exact=4, top3=8, ndcg=0.9848899364512255, regret=0.0),
        "G2_score_per_cost": dict(family=6, exact=6, top3=6, ndcg=0.757908955074219, regret=0.1171875),
        "RA_G2_025_fixed_weight_no_retune": dict(family=6, exact=2, top3=6, ndcg=0.7617195800054539, regret=0.1163330078125),
        "projected_ridge": dict(family=2, exact=2, top3=2, ndcg=0.27365076227940843, regret=0.377685546875),
        "seeded_random": dict(family=0, exact=0, top3=1, ndcg=0.17549996841847937, regret=0.517822265625),
        "structural_bottleneck": dict(family=2, exact=2, top3=2, ndcg=0.26741787215970525, regret=0.421142578125),
    }
    for mid, exp in paper_t7.items():
        m = methods[mid]
        check(f"case1: {mid} family matches", m["mechanism_family_match_count"], exp["family"])
        check(f"case1: {mid} exact top1", m["raw_exact_top1_match_count"], exp["exact"])
        check(f"case1: {mid} top3 practical", m["top3_practical_coverage_count"], exp["top3"])
        check(f"case1: {mid} NDCG@5", m["mean_ndcg_at_5"], exp["ndcg"], 1e-9)
        check(f"case1: {mid} mean regret", m["mean_uplift_regret"], exp["regret"], 1e-9)
    rd = me["seeded_random_distribution"]["metrics"]["mean_ndcg_at_5"]
    check("case1: seeded-random distribution n", len(rd), 1000)
    try:
        import numpy as np
        med = float(np.median(rd)); lo = float(np.percentile(rd, 5)); hi = float(np.percentile(rd, 95))
        check("case1: seeded-random NDCG median", med, 0.2120, 0.005)
        check("case1: seeded-random NDCG 5–95% span", (round(lo, 3), round(hi, 3)), (0.094, 0.378), 0.0)
    except ImportError:
        pass

    # ---------------------------------------------------------------
    # Case 2 — replication replication (52 actions)
    # ---------------------------------------------------------------
    bed = ART / "budgeted_action_ranking" / "replication_publication_bundle"
    rv = load_json(bed / "replication_verdict.json")
    check("case2: original confirmation status", rv["original_confirmation_status"],
          "failed_negative_result")
    check("case2: original strict Recall@10", rv["original_primary_macro_metrics"]["mean_oracle_top5_recall_at_10"], 0.74)
    check("case2: replication status", rv["replication_status"], "passed")
    mm = rv["replication_primary_macro_metrics"]
    check("case2: replication mean NDCG@10", mm["mean_ndcg_at_10"], 0.9330636736418105)
    check("case2: replication practical top5 coverage", mm["mean_practical_top5_coverage_at_10"], 0.995)
    check("case2: replication mean uplift regret", mm["mean_selected_action_uplift_regret"], 0.003466796875)

    rows = list(csv.DictReader((bed / "replication_metrics_by_budget_method.csv").open(newline="", encoding="utf-8")))
    budget_map = {}
    for r in rows:
        budget_map.setdefault(float(r["budget_level"]), set()).add(int(r["evaluated_action_count"]))
    expected_map = {0.5: 14, 1.0: 18, 1.5: 44, 2.0: 47, 2.5: 52}
    for b, n in expected_map.items():
        check(f"case2: budget {b} → {n} actions", budget_map.get(b, set()).pop(), n)

    # ---------------------------------------------------------------
    # Case 3 — bidirectional right-sizing
    # ---------------------------------------------------------------
    c3 = ART / "bidirectional_rightsizing_round4"
    gate = load_json(c3 / "case_gate.json")
    check("case3: manuscript claim gate", gate["manuscript_claim_gate_passed"], True)
    check("case3: expected decision path", gate["expected_decision_path"], ["agv_minus_1", "no_action"])
    for rp in gate["replicate_paths"]:
        check(f"case3: {rp['replicate_id']} path", rp["selected_action_path"], ["agv_minus_1", "no_action"])

    vr = load_json(c3 / "validation_results.json")
    check("case3: paired reps", vr["precision_diagnostics"]["n_pairs"], 2048)
    check("case3: freeze id", vr["protocol_freeze_identity_sha256"],
          "5ec9ba30ed4f3f3998452099a4da0e827f0e6df0d57d8028e53619963216ef81")
    exp_lcb = {  # (replicate, round, action_id) -> LCB
        (0, 0, "agv_minus_1"): 0.9798048451247002,
        (1, 0, "agv_minus_1"): 0.9754324702231925,
        (0, 0, "g_machine_minus_1"): 0.5555107496298104,
        (1, 0, "g_machine_minus_1"): 0.5505862953804034,
        (0, 1, "g_machine_minus_1"): 0.3562552806091436,
        (1, 1, "g_machine_minus_1"): 0.3418917534969076,
    }
    for rep in vr["replicates"]:
        ri = rep["replicate_index"]
        for rd_i, rnd in enumerate(rep["rounds"]):
            for a in rnd["actions"]:
                key = (ri, rd_i, a["action_id"])
                if key in exp_lcb:
                    check(f"case3: LCB rep{ri} r{rd_i} {a['action_id']}",
                          a["candidate_reliability_lcb"], exp_lcb[key], 1e-9)
    # success counts round1 agv_minus_1
    succ = []
    for rep in vr["replicates"]:
        am = {a["action_id"]: a for a in rep["rounds"][0]["action_metrics"]}
        succ.append(int(round(am["agv_minus_1"]["success_hat"] * 2048)))
    check("case3: AGV-1 round-1 successes (both vals)", sorted(succ), [2018, 2025])
    r1_fail = []
    for rep in vr["replicates"]:
        am = {a["action_id"]: a for a in rep["rounds"][1]["action_metrics"]}
        r1_fail.append(int(round(am["agv_minus_1"]["success_hat"] * 2048)))
    check("case3: further AGV-1 round-2 successes", sorted(set(r1_fail)), [0])

    # ---------------------------------------------------------------
    # Timing (prospective design evidence)
    # ---------------------------------------------------------------
    ped = load_json(ART / "prospective_design" /
                    "prospective_analysis" / "prospective_analysis.json")
    rt = ped["runtime"]
    check("timing: proposal wall time (min)", rt["proposal_total_wall_seconds"] / 60, 21.8, 0.1)
    check("timing: truth wall time (min)", rt["truth_parallel_wall_seconds"] / 60, 55.3, 0.1)
    check("timing: wall-clock speedup", rt["observed_wall_time_speedup"], 2.5343623808328766)
    check("timing: path evaluation ratio", rt["path_evaluation_ratio"], 128.0)

    print(f"\n{_count} checks, {len(_failures)} failures")
    if _failures:
        for f in _failures:
            print("  FAILED:", f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
