"""Canonical locations for immutable evidence and disposable future runs."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
RESULT_ROOT = ARTIFACT_ROOT / "results"
RUN_ROOT = ARTIFACT_ROOT / "runs"

CURRENT_DOOB_H_GNN = RESULT_ROOT / "current" / "doob_h_gnn_full"
CURRENT_SMALL_CASE_SUITE = RESULT_ROOT / "current" / "small_case_suite"
EXPERIMENT_ROOT = RESULT_ROOT / "current" / "next_experiments"
EVIDENCE_DOOB_H_FIXED = RESULT_ROOT / "evidence" / "doob_h_fixed_mlp"
EVIDENCE_LGBM_20260605 = RESULT_ROOT / "evidence" / "lgbm_economic_design_20260605"
LEGACY_DAG_DOOB = RESULT_ROOT / "legacy" / "dag_doob"
LEGACY_ECONOMIC_20260604 = RESULT_ROOT / "legacy" / "economic_design_20260604"

SMALL_CASE_RUN_ROOT = RUN_ROOT / "small_case_suite"
