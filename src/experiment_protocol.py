"""Frozen protocol and reproducibility artifacts for the staged V15 experiments."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .artifact_storage import PROJECT_ROOT, EXPERIMENT_ROOT


V15_RESULT_ROOT = EXPERIMENT_ROOT
PHASE0_DIRNAME = "phase00_protocol"
PHASE1_DIRNAME = "phase01_checkpoint_policy"
PROTOCOL_SCHEMA_VERSION = "v15-experiment-protocol-v1"
RUN_RECORD_SCHEMA_VERSION = "v15-run-record-v1"

MODEL_SEEDS = [2026061901, 2026061902, 2026061903]
PATH_SEEDS = [2026061911, 2026061912, 2026061913]
SPLIT_SEEDS = [2026061921, 2026061922, 2026061923]
CRN_SEED_OFFSETS = [0, 7919, 1543]

ACTIONS = [
    {"id": "noop", "name": "无需调整（no-op）", "cost": 0.0, "apply": {}},
    {"id": "g_machine_plus_1", "name": "G列机器 +1", "cost": 1.0, "apply": {"machines_per_stage": {"G": 1}}},
    {"id": "agv_plus_1", "name": "AGV +1", "cost": 0.9, "apply": {"agv_count": 1}},
    {"id": "g_input_buffer_plus_4", "name": "G输入缓冲 +4", "cost": 0.32, "apply": {"buffer_in_capacity": {"G": 4}}},
    {"id": "m_input_buffer_minus_1", "name": "M输入缓冲 -1", "cost": 0.08, "apply": {"buffer_in_capacity": {"M": -1}}},
    {"id": "m_input_buffer_minus_2", "name": "M输入缓冲 -2", "cost": 0.16, "apply": {"buffer_in_capacity": {"M": -2}}},
    {"id": "d_output_buffer_plus_2", "name": "D输出缓冲 +2", "cost": 0.22, "apply": {"buffer_out_capacity": {"D": 2}}},
    {
        "id": "g_machine_plus_1_and_agv_plus_1",
        "name": "G列机器 +1 且 AGV +1",
        "cost": 1.9,
        "apply": {"machines_per_stage": {"G": 1}, "agv_count": 1},
    },
    {
        "id": "g_machine_plus_1_and_g_input_buffer_plus_2",
        "name": "G列机器 +1 且 G输入缓冲 +2",
        "cost": 1.16,
        "apply": {"machines_per_stage": {"G": 1}, "buffer_in_capacity": {"G": 2}},
    },
]

METRICS = [
    "auc",
    "brier",
    "brier_skill",
    "ece",
    "calibration_gap",
    "path_kendall_tau",
    "generator_residual_mse",
    "generator_residual_mae",
    "crn_delta_p",
    "crn_delta_cvar",
    "decisive_action_sign_accuracy",
    "action_spearman",
    "action_kendall",
    "top3_recall",
    "utility_hat",
    "utility_lcb",
]

BASELINES = [
    {
        "model_id": "M0",
        "model_variant": "mlp",
        "root": Path("artifacts/results/evidence/doob_h_fixed_mlp"),
        "checkpoint": Path("doob_h_model/doob_h_mlp_best.pt"),
    },
    {
        "model_id": "G0",
        "model_variant": "gnn",
        "root": Path("artifacts/results/current/doob_h_gnn_full"),
        "checkpoint": Path("doob_h_model/doob_h_gnn_best.pt"),
    },
]


class Phase0Error(RuntimeError):
    """Raised when Phase 0 artifacts cannot be created or resumed safely."""


class Phase1Error(RuntimeError):
    """Raised when Phase 1 artifacts cannot be created or resumed safely."""


def _write_json(path: Path, payload: Any) -> None:
    path.write_bytes(_json_bytes(payload))


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_protocol() -> dict[str, Any]:
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "program": "V15 complete staged experiment program",
        "execution_environment": {"python": r"C:\Users\dell\.conda\envs\ADGenv\python.exe", "baseline_tests": 118},
        "model_seeds": MODEL_SEEDS,
        "path_seeds": PATH_SEEDS,
        "split_seeds": SPLIT_SEEDS,
        "crn_seed_offsets": CRN_SEED_OFFSETS,
        "model_variants": ["mlp", "gnn", "gnn_no_message", "gnn_identity", "gnn_attention", "hybrid"],
        "checkpoint_policies": ["predictive", "harmonic"],
        "resource_conditioning": {"enabled_in_phase": "phase5", "default": False},
        "actions": ACTIONS,
        "metrics": METRICS,
        "phases": [f"phase{i}" for i in range(9)],
        "approval_gate": "commit, report, and pause after every phase",
    }


def build_run_record_schema() -> dict[str, Any]:
    required = ["schema_version", "phase", "run_id", "status", "seeds", "data_identity", "metrics", "artifacts"]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://local.invalid/v15/run_record.schema.json",
        "title": "V15 experiment run record",
        "type": "object",
        "required": required,
        "additionalProperties": True,
        "properties": {
            "schema_version": {"const": RUN_RECORD_SCHEMA_VERSION},
            "phase": {"type": "string", "pattern": "^phase[0-8]$"},
            "run_id": {"type": "string", "minLength": 1},
            "status": {"enum": ["planned", "running", "complete", "failed", "invalid"]},
            "seeds": {
                "type": "object",
                "required": ["model", "path", "split", "crn_offsets"],
                "properties": {
                    name: {"type": "array", "minItems": 1, "items": {"type": "integer"}}
                    for name in ("model", "path", "split", "crn_offsets")
                },
            },
            "data_identity": {"type": "object", "minProperties": 1},
            "metrics": {"type": "object", "minProperties": 1},
            "artifacts": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
        },
    }


def build_phase1_checkpoint_policy() -> dict[str, Any]:
    return {
        "schema_version": "v15-checkpoint-policy-v1",
        "checkpoint_policy_values": ["predictive", "harmonic"],
        "default_alias_policy": "harmonic",
        "roundtrip_compatibility": {
            "implemented": ["mlp", "gnn", "gnn_no_message"],
            "phase3_pending": ["gnn_identity", "gnn_attention", "hybrid"],
            "pending_behavior": "fail explicitly; never collapse to an implemented family",
        },
        "predictive": {
            "formula": "brier + 0.5 * ece + 0.5 * abs(calibration_gap)",
            "eligible_epoch": "epoch >= warmup_epochs",
            "tie_break": ["epoch"],
        },
        "harmonic": {
            "candidate_reference": "best_predictive",
            "brier_tolerance": 0.01,
            "ece_tolerance": 0.015,
            "objective": "min(generator_residual_mse)",
            "tie_break": ["predictive_metric", "epoch"],
        },
        "files": {
            "predictive": "{model_label}_best_predictive.pt",
            "harmonic": "{model_label}_best_harmonic.pt",
            "default_alias": "{model_label}_best.pt",
        },
    }


def _relative_file_row(path: Path, repo_root: Path) -> dict[str, Any]:
    if not path.is_file():
        raise Phase0Error(f"baseline evidence file is missing: {path}")
    return {
        "path": path.relative_to(repo_root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _metrics_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    val = dict(summary.get("val_final") or {})
    return {
        "best_epoch": summary.get("best_epoch"),
        "best_selection_metric": summary.get("best_selection_metric"),
        **{name: val.get(name) for name in METRICS if name in val},
        "loss_weights": summary.get("loss_weights"),
    }


def build_baseline_evidence(repo_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    for spec in BASELINES:
        root = repo_root / spec["root"]
        summary_path = root / "doob_h_model/doob_h_learning_summary.json"
        report_path = root / "report.json"
        config_path = root / "resolved_config.json"
        checkpoint_path = root / spec["checkpoint"]
        checkpoint_meta_path = checkpoint_path.with_name(checkpoint_path.stem + "_meta.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        warmup_epochs = int((summary.get("loss_weights") or {}).get("warmup_epochs", 0))
        best_epoch = int(summary.get("best_epoch", -1))
        models.append(
            {
                "model_id": spec["model_id"],
                "model_variant": spec["model_variant"],
                "source_root": spec["root"].as_posix(),
                "metrics": _metrics_from_summary(summary),
                "sample_counts": {
                    "train_rows": int((summary.get("train_final") or {}).get("n", 0)),
                    "val_rows": int((summary.get("val_final") or {}).get("n", 0)),
                },
                "measurement_warning": {
                    "generator_warmup_epochs": warmup_epochs,
                    "best_before_generator_warmup": best_epoch < warmup_epochs,
                },
                "files": [
                    _relative_file_row(summary_path, repo_root),
                    _relative_file_row(checkpoint_path, repo_root),
                    _relative_file_row(report_path, repo_root),
                    _relative_file_row(config_path, repo_root),
                    _relative_file_row(checkpoint_meta_path, repo_root),
                ],
            }
        )
    return {
        "schema_version": "v15-baseline-evidence-v1",
        "controlled_comparison": False,
        "comparison_warning": "Historical M0/G0 artifacts use different sampled row counts; Phase 2 must share bank and split hashes.",
        "models": models,
    }


def render_phase0_summary(baselines: dict[str, Any]) -> str:
    by_id = {row["model_id"]: row for row in baselines["models"]}
    mlp = by_id["M0"]
    gnn = by_id["G0"]
    return "\n".join(
        [
            "# V15 Phase 0 Protocol Freeze",
            "",
            "## Frozen evidence",
            "",
            f"- M0 rows: train {mlp['sample_counts']['train_rows']}, validation {mlp['sample_counts']['val_rows']}.",
            f"- G0 rows: train {gnn['sample_counts']['train_rows']}, validation {gnn['sample_counts']['val_rows']}.",
            "- MLP best epoch 5 occurs before generator warmup 12.",
            "- The historical M0/G0 table is not a controlled architecture comparison because sampled row counts differ.",
            "",
            "## Execution contract",
            "",
            "- Three model, path, and split seeds are frozen in `experiment_protocol.json`.",
            "- Nine benchmark actions and all required predictive, harmonic, action-alignment, and economic metrics are frozen.",
            "- Every later phase must commit, report, and pause for user approval.",
            "",
        ]
    )


def _manifest_rows(phase_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(phase_dir.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name == "sha256_manifest.json":
            continue
        rows.append({"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return rows


def _phase_result() -> dict[str, Any]:
    return {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "phase": "phase0",
        "run_id": "phase0_protocol_freeze",
        "status": "complete",
        "seeds": {"model": MODEL_SEEDS, "path": PATH_SEEDS, "split": SPLIT_SEEDS, "crn_offsets": CRN_SEED_OFFSETS},
        "data_identity": {"baseline_evidence": "baseline_evidence.json", "controlled_comparison": False},
        "metrics": {"baseline_model_count": len(BASELINES), "action_count": len(ACTIONS), "metric_count": len(METRICS)},
        "artifacts": ["experiment_protocol.json", "run_record.schema.json", "baseline_evidence.json", "phase_summary.md"],
    }


def _canonical_phase0_files(repo_root: Path) -> dict[str, bytes]:
    baselines = build_baseline_evidence(repo_root)
    return {
        "experiment_protocol.json": _json_bytes(build_protocol()),
        "run_record.schema.json": _json_bytes(build_run_record_schema()),
        "baseline_evidence.json": _json_bytes(baselines),
        "phase_result.json": _json_bytes(_phase_result()),
        "phase_summary.md": render_phase0_summary(baselines).encode("utf-8"),
    }


def verify_phase0(phase_dir: Path, *, repo_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    manifest_path = phase_dir / "sha256_manifest.json"
    if not manifest_path.is_file():
        raise Phase0Error(f"Phase 0 manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "v15-phase-manifest-v1" or manifest.get("verified") is not True:
        raise Phase0Error("manifest metadata mismatch")
    canonical = _canonical_phase0_files(repo_root)
    for name, expected_bytes in canonical.items():
        path = phase_dir / name
        if not path.is_file() or path.read_bytes() != expected_bytes:
            raise Phase0Error(f"canonical Phase 0 payload mismatch: {name}")
    expected = {row["path"]: row for row in manifest.get("files", [])}
    if len(expected) != len(manifest.get("files", [])):
        raise Phase0Error("manifest metadata mismatch: duplicate file rows")
    current = {row["path"]: row for row in _manifest_rows(phase_dir)}
    if expected.keys() != current.keys():
        raise Phase0Error("hash mismatch: Phase 0 file set changed")
    for name, row in expected.items():
        if row.get("bytes") != current[name]["bytes"] or row.get("sha256") != current[name]["sha256"]:
            raise Phase0Error(f"hash mismatch: {name}")
    return {"verified": True, "checked": len(current)}


def create_phase0(output_root: Path = V15_RESULT_ROOT, *, resume: bool = False, repo_root: Path = PROJECT_ROOT) -> Path:
    output_root = Path(output_root)
    phase_dir = output_root / PHASE0_DIRNAME
    if phase_dir.exists():
        if not resume:
            raise Phase0Error(f"Phase 0 output already exists at {phase_dir}; pass --resume to verify it")
        verify_phase0(phase_dir, repo_root=repo_root)
        return phase_dir

    output_root.mkdir(parents=True, exist_ok=True)
    staging_dir = output_root / f".{PHASE0_DIRNAME}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir()
    try:
        for name, content in _canonical_phase0_files(repo_root).items():
            (staging_dir / name).write_bytes(content)
        rows = _manifest_rows(staging_dir)
        _write_json(
            staging_dir / "sha256_manifest.json",
            {"schema_version": "v15-phase-manifest-v1", "verified": True, "files": rows},
        )
        verify_phase0(staging_dir, repo_root=repo_root)
        staging_dir.replace(phase_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return phase_dir


def _default_phase1_source_files(repo_root: Path) -> list[Path]:
    relative_paths = [
        "run_v15_experiment_matrix.py",
        "src/doob_action_exact.py",
        "src/doob_h_learning.py",
        "src/v15_experiment_protocol.py",
        "tests/test_doob_h_checkpoint.py",
        "tests/test_doob_h_checkpoint_selection.py",
        "tests/test_doob_h_dual_checkpoint.py",
        "tests/test_doob_h_early_stopping.py",
        "tests/test_doob_h_gnn_checkpoint.py",
        "tests/test_doob_h_pipeline_checkpoint_integration.py",
        "tests/test_v15_phase1_protocol.py",
    ]
    return [repo_root / relative for relative in relative_paths]


def _source_evidence(source_files: list[Path], repo_root: Path) -> dict[str, Any]:
    rows = []
    for raw_path in source_files:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise Phase1Error(f"Phase 1 source evidence file is missing: {path}")
        try:
            display_path = path.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            display_path = path.as_posix()
        rows.append({"path": display_path, "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return {"schema_version": "v15-phase1-source-evidence-v1", "files": rows}


def _phase1_result() -> dict[str, Any]:
    return {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "phase": "phase1",
        "run_id": "phase1_post_warmup_dual_checkpoints",
        "status": "complete",
        "seeds": {"model": MODEL_SEEDS, "path": PATH_SEEDS, "split": SPLIT_SEEDS, "crn_offsets": CRN_SEED_OFFSETS},
        "data_identity": {"protocol": "../phase00_protocol/experiment_protocol.json", "source_evidence": "source_evidence.json"},
        "metrics": {
            "pre_warmup_checkpoint_allowed": False,
            "checkpoint_count_per_model": 3,
            "predictive_residual_weight": 0.0,
            "harmonic_brier_tolerance": 0.01,
            "harmonic_ece_tolerance": 0.015,
        },
        "artifacts": ["checkpoint_policy.json", "source_evidence.json", "phase_summary.md"],
    }


def _render_phase1_summary() -> str:
    return "\n".join(
        [
            "# V15 Phase 1 Checkpoint Policy",
            "",
            "- Epochs before generator warmup are never checkpoint eligible.",
            "- Predictive selection uses Brier + 0.5 ECE + 0.5 absolute calibration gap.",
            "- Harmonic selection minimizes generator residual within Brier 0.01 and ECE 0.015 of the predictive checkpoint.",
            "- The compatibility `{model_label}_best.pt` alias defaults to the harmonic checkpoint.",
            "- Predictive and harmonic checkpoint paths remain separately loadable and auditable.",
            "- Roundtrip loading is verified for MLP, GNN, and no-message GNN; Phase 3 variants fail explicitly until their architectures exist.",
            "",
        ]
    )


def _canonical_phase1_files(source_files: list[Path], repo_root: Path) -> dict[str, bytes]:
    return {
        "checkpoint_policy.json": _json_bytes(build_phase1_checkpoint_policy()),
        "source_evidence.json": _json_bytes(_source_evidence(source_files, repo_root)),
        "phase_result.json": _json_bytes(_phase1_result()),
        "phase_summary.md": _render_phase1_summary().encode("utf-8"),
    }


def verify_phase1(
    phase_dir: Path,
    *,
    repo_root: Path = PROJECT_ROOT,
    source_files: list[Path] | None = None,
) -> dict[str, Any]:
    source_files = list(source_files) if source_files is not None else _default_phase1_source_files(repo_root)
    manifest_path = Path(phase_dir) / "sha256_manifest.json"
    if not manifest_path.is_file():
        raise Phase1Error(f"Phase 1 manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "v15-phase-manifest-v1" or manifest.get("verified") is not True:
        raise Phase1Error("manifest metadata mismatch")
    canonical = _canonical_phase1_files(source_files, repo_root)
    for name, expected_bytes in canonical.items():
        path = Path(phase_dir) / name
        if not path.is_file() or path.read_bytes() != expected_bytes:
            raise Phase1Error(f"canonical Phase 1 payload mismatch: {name}")
    expected = {row["path"]: row for row in manifest.get("files", [])}
    if len(expected) != len(manifest.get("files", [])):
        raise Phase1Error("manifest metadata mismatch: duplicate file rows")
    current = {row["path"]: row for row in _manifest_rows(Path(phase_dir))}
    if expected.keys() != current.keys():
        raise Phase1Error("hash mismatch: Phase 1 file set changed")
    for name, row in expected.items():
        if row.get("bytes") != current[name]["bytes"] or row.get("sha256") != current[name]["sha256"]:
            raise Phase1Error(f"hash mismatch: {name}")
    return {"verified": True, "checked": len(current)}


def create_phase1(
    output_root: Path = V15_RESULT_ROOT,
    *,
    resume: bool = False,
    repo_root: Path = PROJECT_ROOT,
    source_files: list[Path] | None = None,
) -> Path:
    output_root = Path(output_root)
    source_files = list(source_files) if source_files is not None else _default_phase1_source_files(repo_root)
    phase_dir = output_root / PHASE1_DIRNAME
    if phase_dir.exists():
        if not resume:
            raise Phase1Error(f"Phase 1 output already exists at {phase_dir}; pass --resume to verify it")
        verify_phase1(phase_dir, repo_root=repo_root, source_files=source_files)
        return phase_dir

    output_root.mkdir(parents=True, exist_ok=True)
    staging_dir = output_root / f".{PHASE1_DIRNAME}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir()
    try:
        for name, content in _canonical_phase1_files(source_files, repo_root).items():
            (staging_dir / name).write_bytes(content)
        _write_json(
            staging_dir / "sha256_manifest.json",
            {"schema_version": "v15-phase-manifest-v1", "verified": True, "files": _manifest_rows(staging_dir)},
        )
        verify_phase1(staging_dir, repo_root=repo_root, source_files=source_files)
        staging_dir.replace(phase_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return phase_dir
