"""Authenticated D1 qualification runner for the Graph-KBE successor."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import gc
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Any
import uuid

import numpy as np

from .full_state_graph_contract import canonical_sha256
from .full_state_graph_kbe import (
    FULL_STATE_KBE_DATASET_SCHEMA,
    FULL_STATE_KBE_IDENTITY_SCHEMA,
    fit_graph_candidate_fixed_epoch_fold,
    fit_graph_ensemble_full,
    fit_projected_graph_ridge,
    hash_full_state_kbe_dataset,
    materialize_full_state_kbe_dataset,
    predict_graph_ensemble,
    predict_graph_ensemble_for_paths,
    predict_projected_graph_ridge,
    predict_projected_graph_ridge_for_paths,
    validate_full_state_kbe_dataset,
)
from .graph_kbe_successor import (
    convex_successor_predictions,
    evaluate_successor_development_gate,
    one_sided_simultaneous_cluster_interval,
    path_cluster_brier_contrast,
    plan_successor_validation_size,
    validate_successor_seed_namespaces,
)


SUCCESSOR_MERGE_SCHEMA = "successor_D0_D1_dataset_merge_v1"
SUCCESSOR_FOLD_SCHEMA = "successor_D1_cross_fit_folds_v1"
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")


_ROW_ARRAY_FIELDS = (
    "row_times",
    "terminal_times",
    "source_rows",
    "outcomes",
)
_EVENT_ARRAY_FIELDS = (
    "rates",
    "event_group_id",
    "event_kind",
    "event_entity_id",
)
_INTERFACE_ARRAY_FIELDS = (
    "interface_times",
    "interface_kind",
    "interface_entity_id",
    "interface_terminal_mask",
    "interface_targets",
    "interface_metadata_json",
)
_PATH_ARRAY_FIELDS = (
    "path_calendar_sha256",
    "path_outcomes",
)
_GRAPH_COLLECTIONS = (
    "current_graphs",
    "successor_graphs",
    "interface_pre_graphs",
    "interface_post_graphs",
)


def generate_graph_kbe_bank(**kwargs):
    """Lazy bank-generator bridge; keeps module import torch-free."""

    from .full_state_graph_bank_runner import generate_graph_kbe_bank as run

    return run(**kwargs)


def verify_graph_kbe_bank_artifacts(*args, **kwargs):
    """Lazy raw-bank verifier bridge."""

    from .full_state_graph_bank_runner import (
        verify_graph_kbe_bank_artifacts as verify,
    )

    return verify(*args, **kwargs)


def load_verified_full_state_kbe_dataset(*args, **kwargs):
    """Lazy dataset-loader bridge."""

    from .full_state_graph_runner import (
        load_verified_full_state_kbe_dataset as load,
    )

    return load(*args, **kwargs)


def resolve_git_identity(*args, **kwargs):
    """Lazy Git-identity bridge."""

    from .full_state_graph_bank_runner import resolve_git_identity as run

    return run(*args, **kwargs)


def inspect_formal_process_exclusivity(*args, **kwargs):
    """Lazy project-process audit bridge."""

    from .full_state_graph_bank_runner import (
        inspect_formal_process_exclusivity as inspect,
    )

    return inspect(*args, **kwargs)


def preflight_graph_kbe_development_model(*args, **kwargs):
    """Lazy frozen-model preflight bridge."""

    from .full_state_graph_runner import (
        preflight_graph_kbe_development_model as preflight,
    )

    return preflight(*args, **kwargs)


def load_verified_graph_ensemble(*args, **kwargs):
    """Lazy frozen-ensemble loader bridge."""

    from .full_state_graph_runner import (
        load_verified_graph_ensemble as load,
    )

    return load(*args, **kwargs)


def load_frozen_projected_graph_ridge(*args, **kwargs):
    """Lazy frozen projected-ridge loader bridge."""

    from .full_state_graph_runner import (
        _load_frozen_projected_ridge as load,
    )

    return load(*args, **kwargs)


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_object(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid successor JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"successor JSON artifact is not an object: {path}")
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(child) for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("successor JSON contains a nonfinite float")
        return value
    raise TypeError(
        f"unsupported successor JSON value: {type(value).__name__}"
    )


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = _jsonable(dict(payload))
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json_exclusive(
    path: str | Path, payload: Mapping[str, Any]
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    normalized = _jsonable(dict(payload))
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_npz_atomic(path: str | Path, **arrays: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz"
    )
    try:
        np.savez_compressed(
            temporary,
            **{
                str(name): np.asarray(value)
                for name, value in arrays.items()
            },
        )
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_npz_exact(
    path: str | Path,
    *,
    expected_fields: set[str],
) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as source:
        if set(source.files) != expected_fields:
            raise ValueError("successor NPZ field set changed")
        return {
            name: np.asarray(source[name]).copy() for name in source.files
        }


def _normal_path(path: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path))))


def _configured_path(repo_root: Path, relative: Any) -> Path:
    value = PurePosixPath(str(relative))
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise ValueError("successor configured path escapes the repository")
    return repo_root.joinpath(*value.parts).resolve()


def _reject_completed_validation_path(path: str | Path) -> None:
    normalized = [
        value.lower()
        for value in PurePosixPath(str(path).replace("\\", "/")).parts
    ]
    if any(
        normalized[index : index + 2] == ["validation", "one_look"]
        for index in range(max(0, len(normalized) - 1))
    ):
        raise ValueError(
            "successor cannot read the completed validation partition"
        )


def validate_successor_protocol(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every frozen scientific and information-boundary field."""

    if not isinstance(protocol, Mapping):
        raise ValueError("successor protocol must be a mapping")
    value = dict(protocol)
    required_top_level = {
        "schema_version",
        "status",
        "predecessor",
        "d0",
        "candidate_family",
        "d1",
        "model",
        "training",
        "projected_ridge",
        "development_gate",
        "round2_sizing",
        "seed_namespaces",
        "bank_generation",
        "materialization",
        "runtime",
        "storage",
        "information_boundary",
    }
    if set(value) != required_top_level:
        raise ValueError("successor protocol top-level field set changed")
    if (
        value["schema_version"]
        != "ridge-anchored-graph-kbe-successor-v1"
        or value["status"] != "preregistered_before_D1_generation"
    ):
        raise ValueError("successor protocol schema or status changed")
    expected_candidates = [
        {
            "id": "RA_G2_025",
            "weight": 0.25,
            "design_alternative": 0.0035,
        },
        {
            "id": "RA_G2_050",
            "weight": 0.5,
            "design_alternative": 0.0045,
        },
    ]
    if value["candidate_family"] != expected_candidates:
        raise ValueError("successor candidate family changed")
    d0 = dict(value["d0"])
    expected_d0 = {
        "dataset_directory": (
            "artifacts/runs/main/full_state_graph_kbe/"
            "development/materialized_v3"
        ),
        "dataset_manifest_sha256": (
            "3b4f64741b98edc3ffdf4b31bd0d902f1e824c363156fd3ef3646d8631f2c274"
        ),
        "dataset_sha256": (
            "2d38052c3dc90858f8a88eb3fe5de45caa6c19cc6e7ec18cd17ef1bbfa3e6b13"
        ),
        "oof_path": (
            "artifacts/runs/main/full_state_graph_kbe/"
            "development/model_selection/cross_fitted_predictions.npz"
        ),
        "oof_sha256": (
            "96b0027fed7fa9d7b9817d6bdbb0d511eaf61d282116e3abf985b0eda3a088c5"
        ),
        "role": "design_only_not_formal_qualification",
    }
    if d0 != expected_d0:
        raise ValueError("successor D0 authentication contract changed")
    d1 = dict(value["d1"])
    if (
        set(d1)
        != {
            "path_count",
            "seed_range",
            "seed_values_sha256",
            "rows_per_path",
            "worker_slots",
            "raw_output_directory",
            "dataset_output_directory",
            "qualification_output_directory",
        }
        or int(d1["path_count"]) != 3800
        or [int(child) for child in d1["seed_range"]]
        != [2026140001, 2026143800]
        or d1["seed_values_sha256"]
        != "3aa18c7668e9c445acae9468ddeef49079142403f1ab85c1d767d6ff70831528"
        or int(d1["rows_per_path"]) != 12
        or int(d1["worker_slots"]) != 42
    ):
        raise ValueError("successor D1 contract changed")
    for name in (
        "raw_output_directory",
        "dataset_output_directory",
        "qualification_output_directory",
    ):
        _reject_completed_validation_path(d1[name])
        if not str(d1[name]).startswith(
            "artifacts/runs/main/full_state_graph_kbe_successor/d1/"
        ):
            raise ValueError("successor D1 output path changed")
    expected_model = {
        "activation": "silu",
        "calibrator": "none",
        "dropout": 0.05,
        "fold_count": 5,
        "fold_seed": 2026149011,
        "hidden_dim": 96,
        "message_blocks": 3,
        "mlp_layers": 2,
        "model_seeds": [2026149001, 2026149002, 2026149003],
        "variance_seed": 2026149031,
    }
    if dict(value["model"]) != expected_model:
        raise ValueError("successor model contract changed")
    expected_training = {
        "batch_paths": 8,
        "checkpoint_metric": "none_fixed_before_outer_evaluation",
        "early_stopping_allowed": False,
        "epoch_rule": (
            "candidate_specific_median_of_15_authenticated_D0_"
            "fold_best_epochs"
        ),
        "fixed_epoch_counts": {
            "G0_ENDPOINT": 35,
            "G2_KBE_1": 44,
        },
        "fixed_epoch_source": {
            "path": (
                "artifacts/runs/main/full_state_graph_kbe/"
                "development/model_selection/candidate_reports.json"
            ),
            "sha256": (
                "12d0c53a56108e4387595a99a0eba4478e5addcb9e74f770c43dd7789accfd9b"
            ),
        },
        "gradient_clip_norm": 1.0,
        "learning_rate": 0.0003,
        "maximum_epochs": 80,
        "optimizer": "adamw",
        "shuffle_rule": "deterministic_seed_plus_epoch_whole_paths",
        "weight_decay": 0.0001,
    }
    if dict(value["training"]) != expected_training:
        raise ValueError("successor training contract changed")
    if dict(value["projected_ridge"]) != {
        "historical_checkpoint_allowed": False,
        "penalty": 0.001,
        "standardization": "training_paths_only",
    }:
        raise ValueError("successor projected ridge contract changed")
    expected_gate = {
        "calibration_bins": 10,
        "family_alpha": 0.05,
        "family_size": 2,
        "gate5a_null_margin": 0.0025,
        "gate5b_null_margin": 0.0,
        "maximum_absolute_calibration_gap": 0.05,
        "maximum_ece": 0.05,
        "minimum_brier_skill": 0.05,
        "selection_rule": "maximum_gate5a_lower_then_smaller_weight",
    }
    if dict(value["development_gate"]) != expected_gate:
        raise ValueError("successor development gate changed")
    if dict(value["round2_sizing"]) != {
        "inflation": 1.2,
        "maximum_n": 20000,
        "minimum_n": 5000,
        "one_sided_alpha": 0.05,
        "power": 0.8,
        "round_to": 100,
        "validation_seed_first": 2026150001,
    }:
        raise ValueError("successor V2 sizing contract changed")
    if dict(value["bank_generation"]) != {
        "block_length": 4,
        "case_id": "mini_terminal_g",
        "doob_successor_mode": "exact_event_csr",
        "evidence_partition": "successor_development_qualification",
        "replicate": 0,
        "target_terminal_fractions": [0.2, 0.5, 0.8],
    }:
        raise ValueError("successor bank generation contract changed")
    if dict(value["materialization"]) != {
        "artifact_schema": "full_state_graph_dataset_artifact_v3",
        "compression": "npz_compressed",
        "graph_shard_size": 2048,
        "pickle_allowed": False,
        "round_trip_validation_required": True,
    }:
        raise ValueError("successor materialization contract changed")
    if dict(value["runtime"]) != {
        "deterministic_algorithms": True,
        "gpu_device": "cuda:0",
        "mixed_precision": False,
        "native_threads_per_worker": 1,
        "python_executable": (
            "<DRIVE>\\Users\\user\\.conda\\envs\\ADGenv\\python.exe"
        ),
        "tf32": False,
    }:
        raise ValueError("successor runtime contract changed")
    boundary = dict(value["information_boundary"])
    if boundary != {
        "completed_validation_partition_read_allowed": False,
        "forbidden_path_components": ["validation/one_look"],
        "historical_gate5_reopen_allowed": False,
        "open_allowed_before_V2_fixed_sequence_pass": False,
        "validation_generation_allowed_before_D1_pass_and_new_freeze": False,
    }:
        raise ValueError("successor information boundary changed")
    predecessor = dict(value["predecessor"])
    if predecessor != {
        "completed_validation_reuse_allowed": False,
        "completed_validation_seed_range": [2026110001, 2026117900],
        "gate5_evaluation_sha256": (
            "99a93a2943b89108e99878282413a8e7b926ea064a309d384dabe6f1dec7ce02"
        ),
        "gate5_result_manifest_sha256": (
            "6d0d5582514e6a2e1763acd67e0fd1fbedd834d2b282fb700a233a9b9dfbdea8"
        ),
        "open_allowed": False,
        "post_gate5_diagnostic_identity": (
            "43690fb312fff8836a1eb5f836affc4d4628c0c623726c2197678d85594f0559"
        ),
        "terminal_status": "G5A_failed_G5B_not_tested",
    }:
        raise ValueError("successor predecessor boundary changed")
    storage = dict(value["storage"])
    if storage != {
        "logical_run_root": (
            "artifacts/runs/main/full_state_graph_kbe_successor"
        ),
        "maximum_peak_ram_fraction": 0.7,
        "maximum_projected_disk_fraction": 0.7,
        "physical_run_root": (
            "<DRIVE>\\<DATA>\\runs\\main\\"
            "full_state_graph_kbe_successor"
        ),
        "tracked_historical_evidence_deletion_allowed": False,
    }:
        raise ValueError("successor storage contract changed")
    if canonical_sha256(value["seed_namespaces"]) != (
        "94639a3a228d238fd967fa00cadc6c18e12027171586a506b650ae1fc47d76a4"
    ):
        raise ValueError("successor seed namespace freeze changed")
    seed_audit = validate_successor_seed_namespaces(
        value["seed_namespaces"]
    )
    return {
        "schema": "successor_protocol_audit_v1",
        "protocol_valid": True,
        "protocol_sha256": canonical_sha256(value),
        "candidate_ids": [
            str(candidate["id"]) for candidate in expected_candidates
        ],
        "d1_path_count": int(d1["path_count"]),
        "completed_validation_partition_read_allowed": False,
        "seed_namespace_audit": seed_audit,
    }


def select_lightweight_screen_paths(
    *,
    path_count: int,
    screen_path_count: int,
    selection_seed: int,
) -> np.ndarray:
    """Return an outcome-blind SHA-256 ranking of declared D1 path IDs."""

    total = int(path_count)
    selected_count = int(screen_path_count)
    seed = int(selection_seed)
    if (
        total <= 0
        or selected_count < 2
        or selected_count > total
        or seed < 0
    ):
        raise ValueError("lightweight D1 screen selection contract is invalid")
    ranked = sorted(
        range(total),
        key=lambda path_id: (
            hashlib.sha256(
                (
                    # frozen hash namespace: deterministic path selection input, do not rename
                    "v15-lite-screen-v1:"
                    f"{seed}:{path_id}"
                ).encode("utf-8")
            ).hexdigest(),
            path_id,
        ),
    )
    return np.asarray(ranked[:selected_count], dtype=np.int64)


def validate_successor_lightweight_protocol(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the zero-fit, minimum-sufficient successor screen."""

    if not isinstance(protocol, Mapping):
        raise ValueError("lightweight successor protocol must be a mapping")
    value = dict(protocol)
    if set(value) != {
        "schema_version",
        "status",
        "source_successor_protocol",
        "historical_qualification",
        "d1",
        "frozen_model",
        "candidate",
        "planning",
        "analysis",
        "runtime",
        "information_boundary",
    }:
        raise ValueError(
            "lightweight successor protocol top-level field set changed"
        )
    if (
        value["schema_version"]
        != "ridge-anchored-graph-kbe-lightweight-screen-v1"
        or value["status"]
        != "frozen_after_D1_materialization_before_D1_outcome_analysis"
    ):
        raise ValueError(
            "lightweight successor protocol schema or status changed"
        )
    if dict(value["source_successor_protocol"]) != {
        "canonical_sha256": (
            "e06e1e5b5ceed7e40658520f957f4e4061cdd84f9f056044c7f9f29177ae17c0"
        ),
        "path": "configs/graph_kbe_successor_preregistration.json",
    }:
        raise ValueError("lightweight source successor protocol changed")
    if dict(value["historical_qualification"]) != {
        "cross_fit_fit_count": 30,
        "output_namespace_created": False,
        "run_started_ledger_created": False,
        "status": "paused_before_start_ledger_and_superseded_as_default",
    }:
        raise ValueError("lightweight historical qualification boundary changed")
    d1 = dict(value["d1"])
    if d1 != {
        "dataset_manifest_sha256": (
            "97f0ad235d215766d3ca8d8017d46cf995b13bfca14e2b18957ca31a8a537e42"
        ),
        "dataset_output_directory": (
            "artifacts/runs/main/full_state_graph_kbe_successor/"
            "d1/materialized_v1"
        ),
        "dataset_sha256": (
            "c02bba575b76d9c739c71a1b88bb1c4302763edc6d91b76249841f0090a1fead"
        ),
        "path_count": 3800,
        "rows_per_path": 12,
        "screen_output_directory": (
            "artifacts/runs/main/full_state_graph_kbe_successor/"
            "d1/lightweight_screen_v1"
        ),
        "screen_path_count": 400,
        "selection_identity_sha256": (
            "79f371bc1ec1cebed0018b4e064d80ff37a36a810df096975ee49f53f5e0cebd"
        ),
        "selection_rule": "sha256_ranked_path_id_v1",
        "selection_seed": 2026149501,
    }:
        raise ValueError("lightweight D1 screen contract changed")
    _reject_completed_validation_path(d1["dataset_output_directory"])
    _reject_completed_validation_path(d1["screen_output_directory"])
    selected_paths = select_lightweight_screen_paths(
        path_count=int(d1["path_count"]),
        screen_path_count=int(d1["screen_path_count"]),
        selection_seed=int(d1["selection_seed"]),
    )
    if canonical_sha256(selected_paths.tolist()) != str(
        d1["selection_identity_sha256"]
    ):
        raise ValueError("lightweight D1 screen selection identity changed")
    if dict(value["frozen_model"]) != {
        "development_model_directory": (
            "artifacts/runs/main/full_state_graph_kbe/"
            "development/model_selection"
        ),
        "manifest_file_sha256": (
            "e57f19276334a3603d32eeb4cb4cc446093881a442829ed157be96faabf95a38"
        ),
        "projected_ridge_file": "projected_ridge.json",
        "selected_candidate": "G2_KBE_1",
        "selected_ensemble_directory": "selected_ensemble",
    }:
        raise ValueError("lightweight frozen model contract changed")
    if dict(value["candidate"]) != {
        "graph_base": "G2_KBE_1",
        "id": "RA_G2_025",
        "projected_ridge_weight": 0.75,
        "weight": 0.25,
    }:
        raise ValueError("lightweight candidate contract changed")
    if dict(value["planning"]) != {
        "design_effect": 0.0035,
        "d0_path_standard_deviation": 0.019870039931589933,
        "inflation": 1.2,
        "normal_approx_inflated_path_requirement": 239.11718119968572,
        "path_cluster_stability_floor": 400,
        "power": 0.8,
        "round_to": 100,
    }:
        raise ValueError("lightweight planning contract changed")
    if dict(value["analysis"]) != {
        "claim_scope": (
            "illustrative_independent_development_screen_not_confirmation"
        ),
        "estimand": (
            "path_balanced_projected_ridge_minus_RA_G2_025_brier"
        ),
        "family_size": 1,
        "null_margin": 0.0,
        "one_sided_alpha": 0.05,
        "pass_rule": (
            "student_t_lower_bound_strictly_above_null_margin"
        ),
    }:
        raise ValueError("lightweight analysis contract changed")
    runtime = dict(value["runtime"])
    if {
        name: runtime[name]
        for name in (
            "batch_paths",
            "gpu_device",
            "mixed_precision",
            "screen_training_fit_count",
            "tf32",
        )
    } != {
        "batch_paths": 8,
        "gpu_device": "cuda:0",
        "mixed_precision": False,
        "screen_training_fit_count": 0,
        "tf32": False,
    }:
        raise ValueError("lightweight runtime contract changed")
    if dict(runtime.get("future_training_binding", {})) != {
        "applies_only_after_separate_training_approval": True,
        "coalesce_graph_transfers": False,
        "evaluator_file_sha256": (
            "ba6c1b24b97964981eae35807e550af4ac0ecf1e5354e9d7ffd50c1af74c5c50"
        ),
        "evaluator_identity_sha256": (
            "34a92016ce14253b7335c5bcbf7d214500c17a6e7c8cbb588a16d253475a105f"
        ),
        "evaluator_path": (
            "artifacts/runs/main/full_state_graph_kbe/development/"
            "model_selection/g3r2r1_performance_evaluator.json"
        ),
        "measured_speedup": 3.936769441599826,
        "native_threads_per_worker": 1,
        "output_identity_sha256": (
            "5219ef1f91d622acb4e0244cdb8a7a508cd1ce4a13fbd3a021a5b5199796e55d"
        ),
        "oversubscription_forbidden": True,
        "prefetch_batches": True,
        "profile": "seed-workers-3",
        "worker_count": 3,
    }:
        raise ValueError("lightweight future-training parallel binding changed")
    if dict(value["information_boundary"]) != {
        "completed_validation_partition_read_allowed": False,
        "formal_confirmation_claim_allowed": False,
        "new_candidate_selection_allowed": False,
        "new_model_fit_allowed": False,
        "open_allowed": False,
        "round2_generation_allowed": False,
    }:
        raise ValueError("lightweight information boundary changed")
    return {
        "schema": "successor_lightweight_protocol_audit_v1",
        "protocol_valid": True,
        "protocol_sha256": canonical_sha256(value),
        "screen_path_count": int(d1["screen_path_count"]),
        "selection_identity_sha256": str(
            d1["selection_identity_sha256"]
        ),
        "training_fit_count": 0,
        "claim_scope": str(value["analysis"]["claim_scope"]),
    }


def _authenticate_successor_fixed_epoch_source(
    repo_root: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate and rederive the D0-only fixed epoch counts."""

    training = dict(protocol["training"])
    source = dict(training["fixed_epoch_source"])
    source_path = _configured_path(Path(repo_root).resolve(), source["path"])
    _reject_completed_validation_path(source_path)
    expected_sha256 = str(source["sha256"])
    if (
        not source_path.is_file()
        or _HEX_64.fullmatch(expected_sha256) is None
        or _file_sha256(source_path) != expected_sha256
    ):
        raise ValueError("successor fixed epoch source SHA-256 mismatch")
    reports = _load_json_object(source_path)
    expected_counts = {
        str(name): int(value)
        for name, value in dict(training["fixed_epoch_counts"]).items()
    }
    observed_counts: dict[str, int] = {}
    observed_epochs: dict[str, list[int]] = {}
    for candidate_id in ("G2_KBE_1", "G0_ENDPOINT"):
        candidate_report = reports.get(candidate_id)
        if not isinstance(candidate_report, Mapping):
            raise ValueError(
                "successor fixed epoch source candidate report is absent"
            )
        fold_reports = candidate_report.get("fold_reports")
        if not isinstance(fold_reports, list) or len(fold_reports) != 15:
            raise ValueError(
                "successor fixed epoch source fold count changed"
            )
        epochs: list[int] = []
        for report in fold_reports:
            if not isinstance(report, Mapping):
                raise ValueError(
                    "successor fixed epoch source fold report changed"
                )
            raw_epoch = report.get("best_epoch_one_based")
            epoch = int(raw_epoch)
            if (
                isinstance(raw_epoch, bool)
                or float(raw_epoch) != float(epoch)
                or epoch <= 0
            ):
                raise ValueError(
                    "successor fixed epoch source contains an invalid epoch"
                )
            epochs.append(epoch)
        median_epoch = sorted(epochs)[len(epochs) // 2]
        if median_epoch != expected_counts[candidate_id]:
            raise ValueError(
                "successor fixed epoch derivation differs from the freeze"
            )
        observed_counts[candidate_id] = median_epoch
        observed_epochs[candidate_id] = epochs
    return {
        "schema": "successor_D0_fixed_epoch_authentication_v1",
        "epoch_rule": str(training["epoch_rule"]),
        "source_path": str(source["path"]),
        "source_sha256": expected_sha256,
        "source_fold_count_per_candidate": 15,
        "fixed_epoch_counts": observed_counts,
        "best_epochs_one_based": observed_epochs,
        "outer_D1_outcomes_used": False,
    }


def _concatenate_typed(
    d0: Mapping[str, Any],
    d1: Mapping[str, Any],
    name: str,
) -> np.ndarray:
    left = np.asarray(d0[name])
    right = np.asarray(d1[name])
    if left.dtype != right.dtype and not (
        left.dtype.kind == right.dtype.kind == "U"
    ):
        raise ValueError(
            f"successor component dataset dtype differs for {name}"
        )
    return np.concatenate([left, right])


def merge_full_state_kbe_datasets(
    d0: Mapping[str, Any],
    d1: Mapping[str, Any],
    *,
    analysis_source_commit: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compose D0 and D1 while reindexing every D1 ownership relation."""

    validate_full_state_kbe_dataset(d0)
    validate_full_state_kbe_dataset(d1)
    commit = str(analysis_source_commit).strip().lower()
    if _HEX_40.fullmatch(commit) is None:
        raise ValueError(
            "successor merge analysis_source_commit must be lowercase 40-hex"
        )
    for name, expected in (
        ("schema", FULL_STATE_KBE_DATASET_SCHEMA),
        ("identity_schema", FULL_STATE_KBE_IDENTITY_SCHEMA),
    ):
        if str(d0.get(name, "")) != expected or str(
            d1.get(name, "")
        ) != expected:
            raise ValueError(f"successor component dataset {name} changed")
    if int(d0["expected_rows_per_path"]) != int(
        d1["expected_rows_per_path"]
    ):
        raise ValueError("successor component row counts per path differ")
    if str(d0["graph_context_sha256"]) != str(
        d1["graph_context_sha256"]
    ):
        raise ValueError("successor component graph context differs")

    d0_path_count = int(d0["path_count"])
    d0_row_count = int(d0["row_count"])
    d0_event_count = int(d0["event_count"])
    d0_interface_count = int(d0["interface_count"])
    d1_path_count = int(d1["path_count"])
    d1_row_count = int(d1["row_count"])
    d1_event_count = int(d1["event_count"])
    d1_interface_count = int(d1["interface_count"])
    d1_source_ids = np.asarray(
        d1["source_path_id_by_path"], dtype=np.int64
    )
    source_offset = (
        int(np.max(np.asarray(d0["source_path_id_by_path"], dtype=np.int64)))
        + 1
        - int(np.min(d1_source_ids))
    )
    shifted_d1_sources = d1_source_ids + source_offset
    component_identity = {
        "schema": SUCCESSOR_MERGE_SCHEMA,
        "analysis_source_commit": commit,
        "d0_dataset_sha256": str(d0["dataset_sha256"]),
        "d1_dataset_sha256": str(d1["dataset_sha256"]),
        "d0_source_commit": str(d0["source_commit"]),
        "d1_source_commit": str(d1["source_commit"]),
        "d1_path_offset": d0_path_count,
        "d1_row_offset": d0_row_count,
        "d1_event_offset": d0_event_count,
        "d1_interface_offset": d0_interface_count,
        "d1_source_path_offset": source_offset,
    }
    merged: dict[str, Any] = {
        "schema": FULL_STATE_KBE_DATASET_SCHEMA,
        "identity_schema": FULL_STATE_KBE_IDENTITY_SCHEMA,
        "source_commit": commit,
        "source_data_identity": canonical_sha256(component_identity),
        "expected_rows_per_path": int(d0["expected_rows_per_path"]),
        "graph_context_sha256": str(d0["graph_context_sha256"]),
        "path_count": d0_path_count + d1_path_count,
        "row_count": d0_row_count + d1_row_count,
        "event_count": d0_event_count + d1_event_count,
        "interface_count": d0_interface_count + d1_interface_count,
    }
    for name in _ROW_ARRAY_FIELDS:
        merged[name] = _concatenate_typed(d0, d1, name)
    for name in _EVENT_ARRAY_FIELDS:
        merged[name] = _concatenate_typed(d0, d1, name)
    for name in _INTERFACE_ARRAY_FIELDS:
        merged[name] = _concatenate_typed(d0, d1, name)
    for name in _PATH_ARRAY_FIELDS:
        merged[name] = _concatenate_typed(d0, d1, name)
    for name in _GRAPH_COLLECTIONS:
        merged[name] = tuple(d0[name]) + tuple(d1[name])

    merged["path_ids"] = np.concatenate(
        [
            np.asarray(d0["path_ids"], dtype=np.int64),
            np.asarray(d1["path_ids"], dtype=np.int64) + d0_path_count,
        ]
    ).astype(np.int64, copy=False)
    merged["source_path_id_by_path"] = np.concatenate(
        [
            np.asarray(d0["source_path_id_by_path"], dtype=np.int64),
            shifted_d1_sources,
        ]
    ).astype(np.int64, copy=False)
    merged["source_path_ids"] = merged["source_path_id_by_path"][
        merged["path_ids"]
    ]
    merged["event_offsets"] = np.concatenate(
        [
            np.asarray(d0["event_offsets"], dtype=np.int64),
            np.asarray(d1["event_offsets"], dtype=np.int64)[1:]
            + d0_event_count,
        ]
    ).astype(np.int64, copy=False)
    merged["event_row"] = np.concatenate(
        [
            np.asarray(d0["event_row"], dtype=np.int64),
            np.asarray(d1["event_row"], dtype=np.int64) + d0_row_count,
        ]
    ).astype(np.int64, copy=False)
    merged["interface_path_ids"] = np.concatenate(
        [
            np.asarray(d0["interface_path_ids"], dtype=np.int64),
            np.asarray(d1["interface_path_ids"], dtype=np.int64)
            + d0_path_count,
        ]
    ).astype(np.int64, copy=False)

    merged["dataset_sha256"] = hash_full_state_kbe_dataset(merged)
    validate_full_state_kbe_dataset(merged)
    manifest = {
        **component_identity,
        "d0_path_count": d0_path_count,
        "d1_path_count": d1_path_count,
        "merged_path_count": int(merged["path_count"]),
        "merged_row_count": int(merged["row_count"]),
        "merged_event_count": int(merged["event_count"]),
        "merged_interface_count": int(merged["interface_count"]),
        "merged_source_data_identity": str(
            merged["source_data_identity"]
        ),
        "merged_dataset_sha256": str(merged["dataset_sha256"]),
    }
    manifest["identity_sha256"] = canonical_sha256(manifest)
    return merged, manifest


def build_d1_cross_fit_folds(
    merged_dataset: Mapping[str, Any],
    *,
    d0_path_count: int,
    fold_count: int,
    fold_seed: int,
) -> list[dict[str, Any]]:
    """Build folds whose validation side contains D1 paths only."""

    validate_full_state_kbe_dataset(merged_dataset)
    path_count = int(merged_dataset["path_count"])
    d0_count = int(d0_path_count)
    count = int(fold_count)
    seed = int(fold_seed)
    if d0_count <= 0 or d0_count >= path_count:
        raise ValueError("successor D0 path count is invalid")
    d1_paths = np.arange(d0_count, path_count, dtype=np.int64)
    if count < 2 or count > d1_paths.size:
        raise ValueError(
            "successor fold_count must be in [2, D1 path count]"
        )
    shuffled = d1_paths.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    d0_paths = np.arange(d0_count, dtype=np.int64)
    row_paths = np.asarray(merged_dataset["path_ids"], dtype=np.int64)
    folds: list[dict[str, Any]] = []
    coverage = np.zeros(int(merged_dataset["row_count"]), dtype=np.uint8)
    for fold_index, raw_validation_paths in enumerate(
        np.array_split(shuffled, count)
    ):
        validation_paths = np.sort(raw_validation_paths).astype(
            np.int64, copy=False
        )
        remaining_d1 = np.setdiff1d(
            d1_paths, validation_paths, assume_unique=True
        )
        train_paths = np.concatenate([d0_paths, remaining_d1]).astype(
            np.int64, copy=False
        )
        validation_rows = np.flatnonzero(
            np.isin(row_paths, validation_paths)
        ).astype(np.int64)
        train_rows = np.flatnonzero(
            np.isin(row_paths, train_paths)
        ).astype(np.int64)
        if (
            validation_rows.size == 0
            or train_rows.size == 0
            or np.intersect1d(train_paths, validation_paths).size
            or np.any(validation_rows < d0_count * int(
                merged_dataset["expected_rows_per_path"]
            ))
        ):
            raise RuntimeError("successor D1 fold contains whole-path leakage")
        coverage[validation_rows] += 1
        folds.append(
            {
                "schema": SUCCESSOR_FOLD_SCHEMA,
                "fold_index": fold_index,
                "fold_seed": seed,
                "train_paths": train_paths,
                "validation_paths": validation_paths,
                "train_rows": train_rows,
                "validation_rows": validation_rows,
            }
        )
    d0_row_count = d0_count * int(
        merged_dataset["expected_rows_per_path"]
    )
    if np.any(coverage[:d0_row_count] != 0) or np.any(
        coverage[d0_row_count:] != 1
    ):
        raise RuntimeError("successor D1 fold coverage is incomplete")
    return folds


def _load_authenticated_d0_oof(
    path: str | Path,
    *,
    expected_sha256: str,
    dataset: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the historical development OOF without using it as D1."""

    source = Path(path)
    expected = str(expected_sha256)
    if _HEX_64.fullmatch(expected) is None:
        raise ValueError("successor D0 OOF expected SHA-256 is invalid")
    observed = _file_sha256(source)
    if observed != expected:
        raise ValueError("successor D0 OOF SHA-256 mismatch")
    arrays = _load_npz_exact(
        source,
        expected_fields={
            "G0_ENDPOINT",
            "G1_KBE_01",
            "G2_KBE_1",
            "PROJECTED_RIDGE",
            "outcomes",
            "path_ids",
        },
    )
    row_count = int(dataset["row_count"])
    for name in (
        "G0_ENDPOINT",
        "G1_KBE_01",
        "G2_KBE_1",
        "PROJECTED_RIDGE",
    ):
        values = np.asarray(arrays[name], dtype=np.float64).reshape(-1)
        if (
            values.size != row_count
            or not np.all(np.isfinite(values))
            or np.any(values < 0.0)
            or np.any(values > 1.0)
        ):
            raise ValueError(f"successor D0 OOF {name} is invalid")
    outcomes = np.asarray(arrays["outcomes"], dtype=np.float64).reshape(-1)
    path_ids = np.asarray(arrays["path_ids"])
    if (
        outcomes.size != row_count
        or path_ids.dtype.kind not in "iu"
        or not np.array_equal(
            outcomes,
            np.asarray(dataset["outcomes"], dtype=np.float64),
        )
        or not np.array_equal(
            path_ids.astype(np.int64, copy=False),
            np.asarray(dataset["path_ids"], dtype=np.int64),
        )
    ):
        raise ValueError("successor D0 OOF differs from the D0 dataset")
    return {
        "schema": "successor_D0_oof_authentication_v1",
        "oof_sha256": observed,
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "row_count": row_count,
        "path_count": int(dataset["path_count"]),
        "field_names": sorted(arrays),
        "design_only": True,
        "used_for_D1_candidate_qualification": False,
    }


def _serializable_fold_report(report: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {
        "model",
        "training",
        "validation_predictions",
        "validation_row_indices",
        "evaluation_predictions",
        "evaluation_row_indices",
        "evaluation_path_ids",
        "evaluation_outcomes_by_row",
    }
    return _jsonable(
        {
            key: value
            for key, value in report.items()
            if key not in excluded
        }
    )


def cross_fit_successor_bases(
    dataset: Mapping[str, Any],
    *,
    d0_path_count: int,
    folds: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Cross-fit ridge, G2, and endpoint on D1 while D0 is always training."""

    validate_full_state_kbe_dataset(dataset)
    d0_count = int(d0_path_count)
    path_count = int(dataset["path_count"])
    if d0_count <= 0 or d0_count >= path_count:
        raise ValueError("successor cross-fit D0 path count is invalid")
    model = dict(protocol["model"])
    seeds = tuple(int(value) for value in model["model_seeds"])
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("successor cross-fit requires three model seeds")
    fold_values = [dict(value) for value in folds]
    if len(fold_values) != int(model["fold_count"]):
        raise ValueError("successor cross-fit fold count changed")
    if str(device) != str(dict(protocol["runtime"])["gpu_device"]):
        raise ValueError("successor cross-fit device differs from the freeze")
    training_contract = dict(protocol["training"])
    fixed_epoch_counts = {
        str(name): int(value)
        for name, value in dict(
            training_contract["fixed_epoch_counts"]
        ).items()
    }
    training = {
        **training_contract,
        "model_config": {
            name: model[name]
            for name in (
                "hidden_dim",
                "message_blocks",
                "mlp_layers",
                "activation",
                "dropout",
            )
        },
    }
    candidates = (
        {
            "id": "G2_KBE_1",
            "lambda_kbe": 1.0,
            "lambda_interface": 1.0,
        },
        {
            "id": "G0_ENDPOINT",
            "lambda_kbe": 0.0,
            "lambda_interface": 0.0,
        },
    )
    row_paths = np.asarray(dataset["path_ids"], dtype=np.int64)
    d1_global_rows = np.flatnonzero(row_paths >= d0_count).astype(np.int64)
    d1_row_count = int(d1_global_rows.size)
    if d1_row_count == 0:
        raise ValueError("successor cross-fit D1 rows are empty")
    local_by_global = np.full(
        int(dataset["row_count"]), -1, dtype=np.int64
    )
    local_by_global[d1_global_rows] = np.arange(
        d1_row_count, dtype=np.int64
    )
    predictions = {
        "PROJECTED_RIDGE": np.zeros(d1_row_count, dtype=np.float64),
        "G2_KBE_1": np.zeros(d1_row_count, dtype=np.float64),
        "G0_ENDPOINT": np.zeros(d1_row_count, dtype=np.float64),
    }
    contribution_count = {
        "PROJECTED_RIDGE": np.zeros(d1_row_count, dtype=np.uint8),
        "G2_KBE_1": np.zeros(d1_row_count, dtype=np.uint8),
        "G0_ENDPOINT": np.zeros(d1_row_count, dtype=np.uint8),
    }
    reference_probability = np.zeros(d1_row_count, dtype=np.float64)
    reference_count = np.zeros(d1_row_count, dtype=np.uint8)
    path_outcomes = np.asarray(
        dataset["path_outcomes"], dtype=np.float64
    )
    fold_reports: list[dict[str, Any]] = []
    for expected_fold_index, fold in enumerate(fold_values):
        if int(fold.get("fold_index", -1)) != expected_fold_index:
            raise ValueError("successor cross-fit fold order changed")
        train_paths = np.asarray(
            fold["train_paths"], dtype=np.int64
        ).reshape(-1)
        validation_paths = np.asarray(
            fold["validation_paths"], dtype=np.int64
        ).reshape(-1)
        validation_rows = np.asarray(
            fold["validation_rows"], dtype=np.int64
        ).reshape(-1)
        if (
            not set(range(d0_count)).issubset(set(train_paths.tolist()))
            or np.intersect1d(train_paths, validation_paths).size
            or np.any(validation_paths < d0_count)
        ):
            raise ValueError("successor cross-fit fold has path leakage")
        local_rows = local_by_global[validation_rows]
        if np.any(local_rows < 0) or np.unique(local_rows).size != local_rows.size:
            raise ValueError("successor cross-fit validation row binding changed")
        ridge = fit_projected_graph_ridge(
            dataset,
            train_paths=train_paths,
            ridge_penalty=float(
                dict(protocol["projected_ridge"])["penalty"]
            ),
            dataset_already_validated=True,
        )
        ridge_all = np.asarray(
            predict_projected_graph_ridge(
                ridge,
                dataset,
                dataset_already_validated=True,
            ),
            dtype=np.float64,
        ).reshape(-1)
        if ridge_all.size != int(dataset["row_count"]):
            raise RuntimeError("successor ridge prediction row count changed")
        predictions["PROJECTED_RIDGE"][local_rows] = ridge_all[
            validation_rows
        ]
        contribution_count["PROJECTED_RIDGE"][local_rows] += 1
        train_climatology = float(np.mean(path_outcomes[train_paths]))
        if not math.isfinite(train_climatology):
            raise FloatingPointError(
                "successor fold training climatology is nonfinite"
            )
        reference_probability[local_rows] = train_climatology
        reference_count[local_rows] += 1
        current_reports: dict[str, list[dict[str, Any]]] = {
            candidate["id"]: [] for candidate in candidates
        }
        for candidate in candidates:
            candidate_id = str(candidate["id"])
            for seed in seeds:
                report = fit_graph_candidate_fixed_epoch_fold(
                    dataset,
                    train_paths=train_paths,
                    evaluation_paths=validation_paths,
                    candidate=candidate,
                    model_seed=seed,
                    training=training,
                    epoch_count=fixed_epoch_counts[candidate_id],
                    device=str(device),
                    dataset_already_validated=True,
                )
                report_rows = np.asarray(
                    report.get("evaluation_row_indices", ()),
                    dtype=np.int64,
                ).reshape(-1)
                if (
                    str(report.get("candidate_id", "")) != candidate_id
                    or int(report.get("model_seed", -1)) != seed
                    or int(report.get("fixed_epoch_count", -1))
                    != fixed_epoch_counts[candidate_id]
                    or report.get("epoch_rule")
                    != "fixed_before_evaluation"
                    or not np.array_equal(report_rows, validation_rows)
                ):
                    raise RuntimeError(
                        "successor fold report identity changed"
                    )
                values = np.asarray(
                    report.get("evaluation_predictions", ()),
                    dtype=np.float64,
                ).reshape(-1)
                if (
                    values.size != validation_rows.size
                    or not np.all(np.isfinite(values))
                    or np.any(values < 0.0)
                    or np.any(values > 1.0)
                ):
                    raise RuntimeError(
                        "successor fold predictions are invalid"
                    )
                predictions[candidate_id][local_rows] += (
                    values / float(len(seeds))
                )
                contribution_count[candidate_id][local_rows] += 1
                current_reports[candidate_id].append(
                    _serializable_fold_report(report)
                )
                report.pop("model", None)
        fold_reports.append(
            {
                "schema": "successor_D1_fold_report_v1",
                "fold_index": expected_fold_index,
                "train_paths": train_paths,
                "validation_paths": validation_paths,
                "validation_rows": validation_rows,
                "train_climatology": train_climatology,
                "candidate_reports": current_reports,
            }
        )
    expected_contributions = {
        "PROJECTED_RIDGE": 1,
        "G2_KBE_1": len(seeds),
        "G0_ENDPOINT": len(seeds),
    }
    for name, expected in expected_contributions.items():
        if np.any(contribution_count[name] != expected):
            raise RuntimeError(
                f"successor {name} OOF contributions are incomplete"
            )
        if (
            not np.all(np.isfinite(predictions[name]))
            or np.any(predictions[name] < 0.0)
            or np.any(predictions[name] > 1.0)
        ):
            raise RuntimeError(f"successor {name} OOF predictions are invalid")
    if np.any(reference_count != 1):
        raise RuntimeError("successor D1 skill references are incomplete")
    return {
        "schema": "successor_D1_cross_fitted_bases_v1",
        "d1_global_rows": d1_global_rows,
        "outcomes": np.asarray(
            dataset["outcomes"], dtype=np.float64
        )[d1_global_rows],
        "path_ids": row_paths[d1_global_rows],
        "PROJECTED_RIDGE": predictions["PROJECTED_RIDGE"],
        "G2_KBE_1": predictions["G2_KBE_1"],
        "G0_ENDPOINT": predictions["G0_ENDPOINT"],
        "reference_probability": reference_probability,
        "ridge_contribution_count": contribution_count[
            "PROJECTED_RIDGE"
        ],
        "g2_contribution_count": contribution_count["G2_KBE_1"],
        "endpoint_contribution_count": contribution_count["G0_ENDPOINT"],
        "fold_reports": fold_reports,
        "fixed_epoch_counts": fixed_epoch_counts,
        "epoch_rule": str(training_contract["epoch_rule"]),
        "epoch_source_sha256": str(
            dict(training_contract["fixed_epoch_source"])["sha256"]
        ),
    }


def _validated_d1_raw_metadata(
    metadata: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    value = dict(metadata)
    d1 = dict(protocol["d1"])
    expected_range = [int(child) for child in d1["seed_range"]]
    if (
        int(value.get("path_count", -1)) != int(d1["path_count"])
        or [int(child) for child in value.get("seed_range", [])]
        != expected_range
        or str(value.get("seed_manifest_sha256", ""))
        != str(d1["seed_values_sha256"])
        or int(value.get("worker_slots", -1)) != int(d1["worker_slots"])
        or value.get("evidence_partition")
        != "successor_development_qualification"
        or _HEX_40.fullmatch(str(value.get("source_commit", ""))) is None
    ):
        raise ValueError("successor D1 raw bank differs from the freeze")
    return value


def generate_successor_d1_bank(
    *,
    repo_root: Path,
    output_dir: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate the exact preregistered 3,800-path D1 bank."""

    protocol_audit = validate_successor_protocol(protocol)
    root = Path(repo_root).resolve()
    output = Path(output_dir).resolve()
    _reject_completed_validation_path(output)
    expected_output = _configured_path(
        root, dict(protocol["d1"])["raw_output_directory"]
    )
    if _normal_path(output) != _normal_path(expected_output):
        raise ValueError("output differs from the configured D1 raw path")
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError(
            "successor D1 generation has a competing project process"
        )
    storage_audit = _audit_successor_storage(protocol)
    if storage_audit.get("storage_ready") is not True:
        raise RuntimeError(
            "successor D1 generation storage preflight is blocked"
        )
    d1 = dict(protocol["d1"])
    generation = dict(protocol["bank_generation"])
    result = generate_graph_kbe_bank(
        repo_root=root,
        output_dir=output,
        case_id=str(generation["case_id"]),
        replicate=int(generation["replicate"]),
        n_rep=int(d1["path_count"]),
        base_seed=int(d1["seed_range"][0]),
        worker_slots=int(d1["worker_slots"]),
        target_fractions=[
            float(child)
            for child in generation["target_terminal_fractions"]
        ],
        block_length=int(generation["block_length"]),
        require_clean_wt=True,
        phase="development",
        evidence_partition=str(generation["evidence_partition"]),
        tau_min=0.0,
        doob_successor_mode=str(generation["doob_successor_mode"]),
    )
    metadata = _validated_d1_raw_metadata(
        dict(result.get("metadata", {})),
        protocol=protocol,
    )
    return {
        "schema": "successor_D1_raw_generation_v1",
        "status": "D1_raw_bank_generated",
        "protocol_sha256": protocol_audit["protocol_sha256"],
        "output_directory": str(output),
        "raw_result_manifest_sha256": _file_sha256(
            output / "sha256_manifest.json"
        ),
        "path_count": int(metadata["path_count"]),
        "seed_range": [int(child) for child in metadata["seed_range"]],
        "seed_values_sha256": str(metadata["seed_manifest_sha256"]),
        "worker_slots": int(metadata["worker_slots"]),
        "source_commit": str(metadata["source_commit"]),
    }


def materialize_successor_d1_dataset(
    *,
    raw_run_dir: Path,
    output_dir: Path,
    expected_raw_manifest_sha256: str,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the D1 bank and atomically materialize typed graphs."""

    raw_root = Path(raw_run_dir).resolve()
    output = Path(output_dir).resolve()
    _reject_completed_validation_path(raw_root)
    _reject_completed_validation_path(output)
    protocol_audit = validate_successor_protocol(protocol)
    identity = dict(git_identity)
    if (
        identity.get("source_tree_clean") is not True
        or _HEX_40.fullmatch(str(identity.get("source_commit", ""))) is None
        or not str(identity.get("repo_root", "")).strip()
    ):
        raise ValueError(
            "successor D1 materialization requires a clean repository identity"
        )
    repo_root = Path(str(identity["repo_root"])).resolve()
    expected_raw = _configured_path(
        repo_root, dict(protocol["d1"])["raw_output_directory"]
    )
    expected_output = _configured_path(
        repo_root, dict(protocol["d1"])["dataset_output_directory"]
    )
    if (
        _normal_path(raw_root) != _normal_path(expected_raw)
        or _normal_path(output) != _normal_path(expected_output)
    ):
        raise ValueError(
            "successor D1 materialization paths differ from the protocol"
        )
    metadata_path = raw_root / "run_metadata.json"
    raw_manifest_path = raw_root / "raw_path_tape_manifest.json"
    top_manifest_path = raw_root / "sha256_manifest.json"
    expected_raw_manifest = str(expected_raw_manifest_sha256).lower()
    if (
        _HEX_64.fullmatch(expected_raw_manifest) is None
        or _file_sha256(top_manifest_path) != expected_raw_manifest
    ):
        raise ValueError("successor D1 raw result manifest SHA-256 mismatch")
    verification = verify_graph_kbe_bank_artifacts(raw_root)
    metadata = _validated_d1_raw_metadata(
        _load_json_object(metadata_path),
        protocol=protocol,
    )
    if str(metadata.get("phase", "")) != "development":
        raise ValueError("successor D1 raw bank has the wrong phase")
    raw_manifest = _load_json_object(raw_manifest_path)
    if int(raw_manifest.get("n_paths", -1)) != int(
        dict(protocol["d1"])["path_count"]
    ):
        raise ValueError("successor D1 raw manifest path count changed")
    shards: list[dict[str, Any]] = []
    for expected_index, raw_row in enumerate(raw_manifest.get("shards", [])):
        row = dict(raw_row)
        relative = PurePosixPath(str(row.get("relative_path", "")))
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
        ):
            raise ValueError("successor D1 raw shard path escapes root")
        if int(row.get("shard_index", expected_index)) != expected_index:
            raise ValueError("successor D1 raw shard order changed")
        path = raw_root.joinpath(*relative.parts).resolve()
        try:
            path.relative_to(raw_root)
        except ValueError as error:
            raise ValueError(
                "successor D1 raw shard path escapes root"
            ) from error
        row["path"] = str(path)
        shards.append(row)
    if not shards:
        raise ValueError("successor D1 raw manifest contains no shards")
    path_tapes = {
        "storage": "npz_shards",
        "shards": shards,
        "n_paths": int(raw_manifest["n_paths"]),
    }
    dataset = materialize_full_state_kbe_dataset(
        path_tapes,
        expected_rows_per_path=int(dict(protocol["d1"])["rows_per_path"]),
        source_commit=str(metadata["source_commit"]),
        source_data_identity=str(metadata["scientific_result_sha256"]),
    )
    raw_audit = dict(metadata.get("raw_audit", {}))
    raw_freeze = {
        "schema": "successor_D1_raw_freeze_v1",
        "status": "D1_raw_locked_before_qualification",
        "evidence_partition": str(metadata["evidence_partition"]),
        "confirmation_outcomes_used_for_tuning": metadata.get(
            "confirmation_outcomes_used_for_tuning"
        ),
        "generator_source_commit": str(metadata["source_commit"]),
        "path_count": int(metadata["path_count"]),
        "seed_range": [int(child) for child in metadata["seed_range"]],
        "seed_values_sha256": str(metadata["seed_manifest_sha256"]),
        "worker_slots": int(metadata["worker_slots"]),
        "scientific_result_sha256": str(
            metadata["scientific_result_sha256"]
        ),
        "graph_context_sha256": str(raw_audit.get("context_sha256", "")),
        "calendar_sequence_sha256": str(
            raw_audit.get("calendar_sequence_sha256", "")
        ),
        "raw_run_metadata_sha256": _file_sha256(metadata_path),
        "raw_path_tape_manifest_sha256": _file_sha256(raw_manifest_path),
        "raw_top_manifest_sha256": _file_sha256(top_manifest_path),
        "verified_file_count": int(
            dict(verification).get("verified_file_count", 0)
        ),
    }
    if (
        raw_freeze["confirmation_outcomes_used_for_tuning"] is not False
        or any(
            _HEX_64.fullmatch(str(raw_freeze[name])) is None
            for name in (
                "seed_values_sha256",
                "scientific_result_sha256",
                "graph_context_sha256",
                "calendar_sequence_sha256",
                "raw_run_metadata_sha256",
                "raw_path_tape_manifest_sha256",
                "raw_top_manifest_sha256",
            )
        )
    ):
        raise ValueError("successor D1 raw freeze is incomplete")
    from .full_state_graph_runner import (
        GRAPH_DATASET_ARTIFACT_V3_SCHEMA,
        load_verified_full_state_kbe_dataset,
        save_full_state_kbe_dataset,
    )

    manifest = save_full_state_kbe_dataset(
        dataset,
        output,
        graph_shard_size=int(
            dict(protocol["materialization"])["graph_shard_size"]
        ),
        provenance={
            **raw_freeze,
            "raw_freeze_sha256": canonical_sha256(raw_freeze),
            "analysis_source_commit": str(identity["source_commit"]),
            "protocol_sha256": protocol_audit["protocol_sha256"],
        },
        dataset_already_validated=True,
        artifact_schema=GRAPH_DATASET_ARTIFACT_V3_SCHEMA,
    )
    expected_dataset_sha = str(dataset["dataset_sha256"])
    expected_counts = {
        name: int(dataset[name])
        for name in (
            "path_count",
            "row_count",
            "event_count",
            "interface_count",
        )
    }
    del dataset
    gc.collect()
    restored = load_verified_full_state_kbe_dataset(
        output,
        expected_manifest_sha256=str(
            manifest["dataset_manifest_sha256"]
        ),
    )
    if (
        str(restored["dataset_sha256"]) != expected_dataset_sha
        or any(
            int(restored[name]) != expected
            for name, expected in expected_counts.items()
        )
    ):
        raise RuntimeError(
            "successor D1 dataset changed during artifact round trip"
        )
    del restored
    gc.collect()
    return {
        "schema": "successor_D1_materialization_v1",
        "status": "D1_dataset_materialized",
        "protocol_sha256": protocol_audit["protocol_sha256"],
        "dataset_sha256": expected_dataset_sha,
        "dataset_manifest_sha256": str(
            manifest["dataset_manifest_sha256"]
        ),
        "input_raw_result_manifest_sha256": expected_raw_manifest,
        "raw_freeze_sha256": canonical_sha256(raw_freeze),
        "round_trip_verified": True,
        **expected_counts,
    }


def _gate_artifact(gate: Mapping[str, Any]) -> dict[str, Any]:
    value = _jsonable(dict(gate))
    for report in value.get("candidate_reports", []):
        report.pop("predictions", None)
    return value


def _full_refit_successor(
    *,
    dataset: Mapping[str, Any],
    merge_manifest: Mapping[str, Any],
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    selected_candidate: Mapping[str, Any],
    output_dir: Path,
    device: str,
) -> dict[str, Any]:
    """Refit and round-trip ridge, G2, and endpoint after a D1 pass."""

    from .full_state_graph_runner import (
        GRAPH_ENSEMBLE_SCHEMA,
        load_verified_graph_ensemble,
        save_graph_ensemble_atomic,
    )
    from .main_strict_state_model import RidgeProbabilityModel

    training_contract = dict(protocol["training"])
    fixed_epoch_counts = {
        str(name): int(value)
        for name, value in dict(
            training_contract["fixed_epoch_counts"]
        ).items()
    }
    g2_epochs = fixed_epoch_counts["G2_KBE_1"]
    endpoint_epochs = fixed_epoch_counts["G0_ENDPOINT"]
    seeds = [int(value) for value in dict(protocol["model"])["model_seeds"]]
    training = {
        **training_contract,
        "model_config": {
            name: dict(protocol["model"])[name]
            for name in (
                "hidden_dim",
                "message_blocks",
                "mlp_layers",
                "activation",
                "dropout",
            )
        },
    }
    all_paths = np.arange(int(dataset["path_count"]), dtype=np.int64)
    ridge = fit_projected_graph_ridge(
        dataset,
        train_paths=all_paths,
        ridge_penalty=float(dict(protocol["projected_ridge"])["penalty"]),
        dataset_already_validated=True,
    )
    g2_candidate = {
        "id": "G2_KBE_1",
        "lambda_kbe": 1.0,
        "lambda_interface": 1.0,
        "training": training,
    }
    endpoint_candidate = {
        "id": "G0_ENDPOINT",
        "lambda_kbe": 0.0,
        "lambda_interface": 0.0,
        "training": training,
    }
    g2_models = fit_graph_ensemble_full(
        dataset,
        candidate=g2_candidate,
        model_seeds=seeds,
        epoch_count=g2_epochs,
        device=str(device),
        dataset_already_validated=True,
    )
    endpoint_models = fit_graph_ensemble_full(
        dataset,
        candidate=endpoint_candidate,
        model_seeds=seeds,
        epoch_count=endpoint_epochs,
        device=str(device),
        dataset_already_validated=True,
    )
    batch_paths = int(dict(protocol["training"])["batch_paths"])
    original_ridge = predict_projected_graph_ridge(
        ridge, dataset, dataset_already_validated=True
    )
    original_g2 = predict_graph_ensemble(
        g2_models,
        dataset,
        batch_paths=batch_paths,
        device=str(device),
        dataset_already_validated=True,
    )
    original_endpoint = predict_graph_ensemble(
        endpoint_models,
        dataset,
        batch_paths=batch_paths,
        device=str(device),
        dataset_already_validated=True,
    )
    root = Path(output_dir)
    evidence_paths = {
        "merge_manifest": root / "merge_manifest.json",
        "d1_oof_predictions": root / "d1_oof_predictions.npz",
        "gate_result": root / "gate_result.json",
    }
    if any(not path.is_file() for path in evidence_paths.values()):
        raise FileNotFoundError(
            "successor full refit requires frozen merge, OOF, and gate evidence"
        )
    evidence_hashes = {
        name: _file_sha256(path) for name, path in evidence_paths.items()
    }
    protocol_sha = canonical_sha256(protocol)
    source_commit = str(git_identity["source_commit"])
    training_provenance = {
        "schema": "graph_kbe_training_data_provenance_v1",
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "dataset_manifest_sha256": evidence_hashes["merge_manifest"],
        "graph_context_sha256": str(dataset["graph_context_sha256"]),
        "calendar_sequence_sha256": canonical_sha256(
            np.asarray(dataset["path_calendar_sha256"]).tolist()
        ),
        "terminal_t": float(
            np.max(np.asarray(dataset["terminal_times"], dtype=np.float64))
        ),
        "raw_freeze_sha256": str(merge_manifest["identity_sha256"]),
    }

    def metadata(candidate_id: str, epoch_count: int) -> dict[str, Any]:
        return {
            "schema": GRAPH_ENSEMBLE_SCHEMA,
            "selected_candidate": candidate_id,
            "model_seeds": seeds,
            "ensemble_weights": [1.0 / 3.0] * 3,
            "epoch_count": int(epoch_count),
            "context_sha256": str(dataset["graph_context_sha256"]),
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "protocol_sha256": protocol_sha,
            "source_commit": source_commit,
            "generator_source_commit": source_commit,
            "training_data_provenance": training_provenance,
        }

    g2_dir = root / "full_refit" / "G2_KBE_1"
    endpoint_dir = root / "full_refit" / "G0_ENDPOINT"
    g2_files = save_graph_ensemble_atomic(
        g2_dir, g2_models, metadata("G2_KBE_1", g2_epochs)
    )
    endpoint_files = save_graph_ensemble_atomic(
        endpoint_dir,
        endpoint_models,
        metadata("G0_ENDPOINT", endpoint_epochs),
    )
    ridge_payload = {
        "schema": "successor_projected_ridge_freeze_v1",
        "feature_names": list(ridge["feature_names"]),
        "train_paths": np.asarray(ridge["train_paths"], dtype=np.int64),
        "train_row_count": int(ridge["train_row_count"]),
        "ridge_penalty": float(ridge["ridge_penalty"]),
        "dataset_sha256": str(ridge["dataset_sha256"]),
        "model": ridge["model"].to_payload(),
    }
    ridge_path = root / "full_refit" / "projected_ridge.json"
    _write_json_atomic(ridge_path, ridge_payload)
    restored_ridge_payload = _load_json_object(ridge_path)
    restored_ridge = {
        "schema": "projected_graph_ridge_v1",
        "feature_names": tuple(restored_ridge_payload["feature_names"]),
        "model": RidgeProbabilityModel.from_payload(
            restored_ridge_payload["model"]
        ),
    }
    restored_g2 = load_verified_graph_ensemble(
        g2_dir,
        g2_files,
        device=str(device),
        expected_training_data_provenance=training_provenance,
    )
    restored_endpoint = load_verified_graph_ensemble(
        endpoint_dir,
        endpoint_files,
        device=str(device),
        expected_training_data_provenance=training_provenance,
    )
    round_trip_ridge = predict_projected_graph_ridge(
        restored_ridge, dataset, dataset_already_validated=True
    )
    round_trip_g2 = predict_graph_ensemble(
        restored_g2,
        dataset,
        batch_paths=batch_paths,
        device=str(device),
        dataset_already_validated=True,
    )
    round_trip_endpoint = predict_graph_ensemble(
        restored_endpoint,
        dataset,
        batch_paths=batch_paths,
        device=str(device),
        dataset_already_validated=True,
    )
    if not (
        np.array_equal(original_ridge, round_trip_ridge)
        and np.array_equal(original_g2, round_trip_g2)
        and np.array_equal(original_endpoint, round_trip_endpoint)
    ):
        raise RuntimeError(
            "successor full-refit prediction round trip changed"
        )
    selected_weight = float(selected_candidate["weight"])
    successor_predictions = convex_successor_predictions(
        round_trip_ridge,
        round_trip_g2,
        weight=selected_weight,
    )
    prediction_path = root / "full_refit" / "round_trip_predictions.npz"
    _write_npz_atomic(
        prediction_path,
        PROJECTED_RIDGE=round_trip_ridge,
        G2_KBE_1=round_trip_g2,
        G0_ENDPOINT=round_trip_endpoint,
        SUCCESSOR=successor_predictions,
        outcomes=np.asarray(dataset["outcomes"], dtype=np.float64),
        path_ids=np.asarray(dataset["path_ids"], dtype=np.int64),
    )
    return {
        "schema": "successor_full_refit_freeze_v1",
        "status": "full_refit_frozen",
        "selected_candidate_id": str(
            selected_candidate["candidate_id"]
        ),
        "selected_weight": selected_weight,
        "g2_epoch_count": g2_epochs,
        "endpoint_epoch_count": endpoint_epochs,
        "epoch_rule": str(training_contract["epoch_rule"]),
        "epoch_source_sha256": str(
            dict(training_contract["fixed_epoch_source"])["sha256"]
        ),
        "outer_D1_outcomes_used_for_epoch_selection": False,
        "model_seeds": seeds,
        "model_seed_values_sha256": canonical_sha256(seeds),
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "merge_manifest_sha256": str(merge_manifest["identity_sha256"]),
        "merge_manifest_file_sha256": evidence_hashes["merge_manifest"],
        "d1_oof_predictions_sha256": evidence_hashes[
            "d1_oof_predictions"
        ],
        "gate_result_sha256": evidence_hashes["gate_result"],
        "protocol_sha256": protocol_sha,
        "analysis_source_commit": source_commit,
        "training_data_provenance": training_provenance,
        "projected_ridge_file": "full_refit/projected_ridge.json",
        "projected_ridge_sha256": _file_sha256(ridge_path),
        "g2_directory": "full_refit/G2_KBE_1",
        "g2_files": g2_files,
        "endpoint_directory": "full_refit/G0_ENDPOINT",
        "endpoint_files": endpoint_files,
        "round_trip_predictions_file": (
            "full_refit/round_trip_predictions.npz"
        ),
        "round_trip_predictions_sha256": _file_sha256(prediction_path),
        "round_trip_exact": True,
        "confirmation_outcomes_used": False,
    }


def _verify_empty_result_directory(output_dir: Path) -> Path:
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(
            f"successor qualification output already exists: {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    return output


def _result_file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "sha256_manifest.json"
    }


def _authenticate_successor_d1_dataset_manifest(
    dataset_dir: Path,
    *,
    expected_manifest_sha256: str,
    protocol: Mapping[str, Any],
    dataset: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind the generated D1 artifact to its externally recorded manifest."""

    root = Path(dataset_dir).resolve()
    manifest_path = root / "dataset_manifest.json"
    expected = str(expected_manifest_sha256).lower()
    if (
        _HEX_64.fullmatch(expected) is None
        or _file_sha256(manifest_path) != expected
    ):
        raise ValueError("successor D1 dataset manifest SHA-256 mismatch")
    manifest = _load_json_object(manifest_path)
    metadata_path = root / "dataset_metadata.json"
    declared_metadata_sha = str(
        dict(manifest.get("files", {})).get("dataset_metadata.json", "")
    )
    if (
        _HEX_64.fullmatch(declared_metadata_sha) is None
        or _file_sha256(metadata_path) != declared_metadata_sha
    ):
        raise ValueError("successor D1 dataset metadata SHA-256 mismatch")
    metadata = _load_json_object(metadata_path)
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("successor D1 dataset provenance is absent")
    provenance_value = dict(provenance)
    d1 = dict(protocol["d1"])
    raw_freeze_fields = (
        "schema",
        "status",
        "evidence_partition",
        "confirmation_outcomes_used_for_tuning",
        "generator_source_commit",
        "path_count",
        "seed_range",
        "seed_values_sha256",
        "worker_slots",
        "scientific_result_sha256",
        "graph_context_sha256",
        "calendar_sequence_sha256",
        "raw_run_metadata_sha256",
        "raw_path_tape_manifest_sha256",
        "raw_top_manifest_sha256",
        "verified_file_count",
    )
    if any(name not in provenance_value for name in raw_freeze_fields):
        raise ValueError("successor D1 dataset raw freeze is incomplete")
    raw_freeze = {
        name: provenance_value[name] for name in raw_freeze_fields
    }
    if (
        manifest.get("schema")
        != dict(protocol["materialization"])["artifact_schema"]
        or provenance_value.get("protocol_sha256")
        != canonical_sha256(protocol)
        or manifest.get("dataset_sha256") != dataset["dataset_sha256"]
        or manifest.get("source_commit") != dataset["source_commit"]
        or metadata.get("dataset_sha256") != dataset["dataset_sha256"]
        or metadata.get("source_commit") != dataset["source_commit"]
        or raw_freeze["schema"] != "successor_D1_raw_freeze_v1"
        or raw_freeze["status"] != "D1_raw_locked_before_qualification"
        or raw_freeze["evidence_partition"]
        != "successor_development_qualification"
        or raw_freeze["confirmation_outcomes_used_for_tuning"] is not False
        or int(raw_freeze["path_count"]) != int(d1["path_count"])
        or [int(value) for value in raw_freeze["seed_range"]]
        != [int(value) for value in d1["seed_range"]]
        or raw_freeze["seed_values_sha256"] != d1["seed_values_sha256"]
        or int(raw_freeze["worker_slots"]) != int(d1["worker_slots"])
        or provenance_value.get("raw_freeze_sha256")
        != canonical_sha256(raw_freeze)
        or _HEX_40.fullmatch(
            str(provenance_value.get("analysis_source_commit", ""))
        )
        is None
        or _HEX_40.fullmatch(
            str(raw_freeze["generator_source_commit"])
        )
        is None
    ):
        raise ValueError("successor D1 dataset provenance differs from freeze")
    hash_fields = (
        "seed_values_sha256",
        "scientific_result_sha256",
        "graph_context_sha256",
        "calendar_sequence_sha256",
        "raw_run_metadata_sha256",
        "raw_path_tape_manifest_sha256",
        "raw_top_manifest_sha256",
    )
    if any(
        _HEX_64.fullmatch(str(raw_freeze[name])) is None
        for name in hash_fields
    ):
        raise ValueError("successor D1 dataset provenance hash is invalid")
    return {
        "schema": "successor_D1_dataset_authentication_v1",
        "dataset_manifest_sha256": expected,
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "raw_freeze_sha256": str(provenance_value["raw_freeze_sha256"]),
        "analysis_source_commit": str(
            provenance_value["analysis_source_commit"]
        ),
        "generator_source_commit": str(
            raw_freeze["generator_source_commit"]
        ),
        "path_count": int(raw_freeze["path_count"]),
        "seed_range": [int(value) for value in raw_freeze["seed_range"]],
        "seed_values_sha256": str(raw_freeze["seed_values_sha256"]),
        "confirmation_outcomes_used": False,
        "completed_validation_partition_read_count": 0,
    }


def run_successor_d1_qualification(
    *,
    d0_dataset_dir: Path,
    d0_oof_path: Path,
    d1_dataset_dir: Path,
    output_dir: Path,
    expected_d1_manifest_sha256: str,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Run the one-attempt D1 cross-fit, gate, sizing, and conditional refit."""

    protocol_audit = validate_successor_protocol(protocol)
    identity = dict(git_identity)
    if (
        identity.get("source_tree_clean") is not True
        or _HEX_40.fullmatch(str(identity.get("source_commit", ""))) is None
        or not str(identity.get("repo_root", "")).strip()
    ):
        raise ValueError(
            "successor qualification requires a clean repository identity"
        )
    root = Path(str(identity["repo_root"])).resolve()
    supplied_paths = {
        "d0_dataset": Path(d0_dataset_dir).resolve(),
        "d0_oof": Path(d0_oof_path).resolve(),
        "d1_dataset": Path(d1_dataset_dir).resolve(),
        "output": Path(output_dir).resolve(),
    }
    for path in supplied_paths.values():
        _reject_completed_validation_path(path)
    expected_paths = {
        "d0_dataset": _configured_path(
            root, dict(protocol["d0"])["dataset_directory"]
        ),
        "d0_oof": _configured_path(root, dict(protocol["d0"])["oof_path"]),
        "d1_dataset": _configured_path(
            root, dict(protocol["d1"])["dataset_output_directory"]
        ),
        "output": _configured_path(
            root, dict(protocol["d1"])["qualification_output_directory"]
        ),
    }
    if any(
        _normal_path(supplied_paths[name])
        != _normal_path(expected_paths[name])
        for name in expected_paths
    ):
        raise ValueError(
            "successor qualification paths differ from the protocol"
        )
    if str(device) != str(dict(protocol["runtime"])["gpu_device"]):
        raise ValueError("successor qualification device differs from protocol")
    if supplied_paths["output"].exists():
        raise FileExistsError(
            "successor qualification output already exists: "
            f"{supplied_paths['output']}"
        )
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError(
            "successor qualification has a competing project process"
        )
    storage_audit = _audit_successor_storage(protocol)
    if storage_audit.get("storage_ready") is not True:
        raise RuntimeError("successor qualification storage preflight blocked")
    fixed_epoch_audit = _authenticate_successor_fixed_epoch_source(
        root, protocol
    )

    d0 = load_verified_full_state_kbe_dataset(
        supplied_paths["d0_dataset"],
        expected_manifest_sha256=str(
            dict(protocol["d0"])["dataset_manifest_sha256"]
        ),
    )
    if str(d0["dataset_sha256"]) != str(
        dict(protocol["d0"])["dataset_sha256"]
    ):
        raise ValueError("successor D0 dataset SHA-256 changed")
    expected_d1_manifest = str(expected_d1_manifest_sha256).lower()
    d1 = load_verified_full_state_kbe_dataset(
        supplied_paths["d1_dataset"],
        expected_manifest_sha256=expected_d1_manifest,
    )
    if (
        int(d1["path_count"]) != int(dict(protocol["d1"])["path_count"])
        or int(d1["expected_rows_per_path"])
        != int(dict(protocol["d1"])["rows_per_path"])
    ):
        raise ValueError("successor D1 dataset counts changed")
    d1_dataset_audit = _authenticate_successor_d1_dataset_manifest(
        supplied_paths["d1_dataset"],
        expected_manifest_sha256=expected_d1_manifest,
        protocol=protocol,
        dataset=d1,
    )
    d0_oof_audit = _load_authenticated_d0_oof(
        supplied_paths["d0_oof"],
        expected_sha256=str(dict(protocol["d0"])["oof_sha256"]),
        dataset=d0,
    )
    merged, merge_manifest = merge_full_state_kbe_datasets(
        d0,
        d1,
        analysis_source_commit=str(identity["source_commit"]),
    )
    folds = build_d1_cross_fit_folds(
        merged,
        d0_path_count=int(d0["path_count"]),
        fold_count=int(dict(protocol["model"])["fold_count"]),
        fold_seed=int(dict(protocol["model"])["fold_seed"]),
    )

    output = _verify_empty_result_directory(supplied_paths["output"])
    start = {
        "schema": "successor_D1_run_started_v1",
        "status": "D1_qualification_started",
        "source_commit": str(identity["source_commit"]),
        "protocol_sha256": str(protocol_audit["protocol_sha256"]),
        "d0_dataset_directory": str(supplied_paths["d0_dataset"]),
        "d0_oof_path": str(supplied_paths["d0_oof"]),
        "d1_dataset_directory": str(supplied_paths["d1_dataset"]),
        "d1_dataset_manifest_sha256": expected_d1_manifest,
        "fixed_epoch_source_sha256": str(
            fixed_epoch_audit["source_sha256"]
        ),
        "device": str(device),
        "process_audit": process_audit,
        "storage_audit": storage_audit,
        "confirmation_outcomes_used": False,
        "completed_validation_partition_read_count": 0,
    }
    try:
        _write_json_exclusive(output / "run_started.json", start)
        _write_json_atomic(
            output / "d0_oof_authentication.json", d0_oof_audit
        )
        _write_json_atomic(
            output / "d1_dataset_authentication.json", d1_dataset_audit
        )
        _write_json_atomic(
            output / "fixed_epoch_source_authentication.json",
            fixed_epoch_audit,
        )
        _write_json_atomic(output / "merge_manifest.json", merge_manifest)
        _write_json_atomic(
            output / "fold_assignment.json",
            {
                "schema": "successor_D1_fold_assignment_v1",
                "fold_seed": int(dict(protocol["model"])["fold_seed"]),
                "fold_count": len(folds),
                "folds": [
                    {
                        "fold_index": int(fold["fold_index"]),
                        "train_paths": fold["train_paths"],
                        "validation_paths": fold["validation_paths"],
                        "validation_rows": fold["validation_rows"],
                    }
                    for fold in folds
                ],
            },
        )
        cross_fit = cross_fit_successor_bases(
            merged,
            d0_path_count=int(d0["path_count"]),
            folds=folds,
            protocol=protocol,
            device=str(device),
        )
        gate = evaluate_successor_development_gate(
            outcomes=cross_fit["outcomes"],
            path_ids=cross_fit["path_ids"],
            projected_ridge=cross_fit["PROJECTED_RIDGE"],
            graph_kbe=cross_fit["G2_KBE_1"],
            endpoint=cross_fit["G0_ENDPOINT"],
            reference_probability=cross_fit["reference_probability"],
            candidates=protocol["candidate_family"],
            gate_policy=protocol["development_gate"],
            integrity_error_count=0,
        )
        gate_value = _gate_artifact(gate)
        _write_json_atomic(
            output / "fold_reports.json",
            {
                "schema": "successor_D1_fold_reports_v1",
                "reports": cross_fit["fold_reports"],
                "fixed_epoch_counts": cross_fit["fixed_epoch_counts"],
                "epoch_rule": cross_fit["epoch_rule"],
                "epoch_source_sha256": cross_fit[
                    "epoch_source_sha256"
                ],
                "outer_D1_outcomes_used_for_epoch_selection": False,
            },
        )
        _write_npz_atomic(
            output / "d1_oof_predictions.npz",
            outcomes=cross_fit["outcomes"],
            path_ids=cross_fit["path_ids"],
            PROJECTED_RIDGE=cross_fit["PROJECTED_RIDGE"],
            G2_KBE_1=cross_fit["G2_KBE_1"],
            G0_ENDPOINT=cross_fit["G0_ENDPOINT"],
            reference_probability=cross_fit["reference_probability"],
            ridge_contribution_count=cross_fit[
                "ridge_contribution_count"
            ],
            g2_contribution_count=cross_fit["g2_contribution_count"],
            endpoint_contribution_count=cross_fit[
                "endpoint_contribution_count"
            ],
        )
        _write_json_atomic(output / "gate_result.json", gate_value)
        round2_plan = None
        model_freeze = None
        if gate["development_gate_passed"]:
            selected = next(
                report
                for report in gate["candidate_reports"]
                if report["candidate_id"] == gate["selected_candidate_id"]
            )
            round2_plan = plan_successor_validation_size(
                selected_candidate=selected,
                gate5a_path_sd=float(
                    selected["projected_minus_candidate"]["path_sd"]
                ),
                gate5b_path_sd=float(
                    selected["endpoint_minus_candidate"]["path_sd"]
                ),
                policy=protocol["round2_sizing"],
            )
            _write_json_atomic(output / "round2_size_plan.json", round2_plan)
            if round2_plan["status"] == "V2_size_feasible":
                model_freeze = _full_refit_successor(
                    dataset=merged,
                    merge_manifest=merge_manifest,
                    protocol=protocol,
                    git_identity=identity,
                    selected_candidate=selected,
                    output_dir=output,
                    device=str(device),
                )
                _write_json_atomic(
                    output / "model_freeze.json", model_freeze
                )
                status = "D1_qualification_passed_full_refit_frozen"
            else:
                status = "D1_passed_V2_precision_infeasible"
        else:
            status = str(gate["status"])
        terminal = {
            "schema": "successor_D1_development_terminal_v1",
            "status": status,
            "source_commit": str(identity["source_commit"]),
            "protocol_sha256": str(protocol_audit["protocol_sha256"]),
            "d0_dataset_sha256": str(d0["dataset_sha256"]),
            "d1_dataset_sha256": str(d1["dataset_sha256"]),
            "d1_dataset_manifest_sha256": expected_d1_manifest,
            "fixed_epoch_source_sha256": str(
                fixed_epoch_audit["source_sha256"]
            ),
            "merged_dataset_sha256": str(merged["dataset_sha256"]),
            "merge_manifest_sha256": str(
                merge_manifest["identity_sha256"]
            ),
            "development_gate_passed": bool(
                gate["development_gate_passed"]
            ),
            "selected_candidate_id": gate["selected_candidate_id"],
            "round2_size_status": (
                None if round2_plan is None else str(round2_plan["status"])
            ),
            "full_refit_frozen": model_freeze is not None,
            "successor_validation_generation_allowed": False,
            "confirmation_outcomes_used": False,
            "completed_validation_partition_read_count": 0,
        }
        _write_json_atomic(output / "development_terminal.json", terminal)
        manifest = {
            "schema": "successor_D1_result_manifest_v1",
            "status": status,
            "source_commit": str(identity["source_commit"]),
            "protocol_sha256": str(protocol_audit["protocol_sha256"]),
            "d1_dataset_manifest_sha256": expected_d1_manifest,
            "gate_status": str(gate["status"]),
            "files": _result_file_hashes(output),
            "confirmation_outcomes_used": False,
            "completed_validation_partition_read_count": 0,
        }
        _write_json_atomic(output / "sha256_manifest.json", manifest)
        return {
            **terminal,
            "result_manifest_sha256": _file_sha256(
                output / "sha256_manifest.json"
            ),
        }
    except Exception as error:
        if not (output / "sha256_manifest.json").exists():
            failure = {
                "schema": "successor_D1_failure_v1",
                "status": "D1_qualification_failed_preserved",
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "source_commit": str(identity["source_commit"]),
                "protocol_sha256": str(protocol_audit["protocol_sha256"]),
                "d1_dataset_manifest_sha256": expected_d1_manifest,
                "partial_terminal_present": (
                    output / "development_terminal.json"
                ).is_file(),
                "successor_validation_generation_allowed": False,
                "confirmation_outcomes_used": False,
                "completed_validation_partition_read_count": 0,
            }
            try:
                _write_json_exclusive(
                    output / "development_failure.json", failure
                )
            except FileExistsError:
                pass
        raise


def verify_successor_d1_result(
    result_dir: Path,
    *,
    expected_manifest_sha256: str,
    protocol: Mapping[str, Any],
    recompute_gate: bool = True,
) -> dict[str, Any]:
    """Rehash and optionally recompute a terminal D1 result."""

    protocol_audit = validate_successor_protocol(protocol)
    root = Path(result_dir).resolve()
    _reject_completed_validation_path(root)
    manifest_path = root / "sha256_manifest.json"
    expected_manifest = str(expected_manifest_sha256).lower()
    if (
        _HEX_64.fullmatch(expected_manifest) is None
        or _file_sha256(manifest_path) != expected_manifest
    ):
        raise ValueError("successor D1 result manifest SHA-256 mismatch")
    manifest = _load_json_object(manifest_path)
    expected_manifest_fields = {
        "schema",
        "status",
        "source_commit",
        "protocol_sha256",
        "d1_dataset_manifest_sha256",
        "gate_status",
        "files",
        "confirmation_outcomes_used",
        "completed_validation_partition_read_count",
    }
    if (
        set(manifest) != expected_manifest_fields
        or manifest.get("schema") != "successor_D1_result_manifest_v1"
        or manifest.get("protocol_sha256")
        != protocol_audit["protocol_sha256"]
        or _HEX_40.fullmatch(str(manifest.get("source_commit", ""))) is None
        or _HEX_64.fullmatch(
            str(manifest.get("d1_dataset_manifest_sha256", ""))
        )
        is None
        or manifest.get("confirmation_outcomes_used") is not False
        or int(
            manifest.get("completed_validation_partition_read_count", -1)
        )
        != 0
    ):
        raise ValueError("successor D1 result manifest contract changed")
    declared = {
        str(name): str(digest)
        for name, digest in dict(manifest.get("files", {})).items()
    }
    actual_names = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "sha256_manifest.json"
    }
    if set(declared) != actual_names:
        raise ValueError("successor D1 result file set changed")
    for relative_name, expected_sha in declared.items():
        relative = PurePosixPath(relative_name)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
        ):
            raise ValueError("successor D1 result path escapes root")
        path = root.joinpath(*relative.parts).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("successor D1 result path escapes root") from error
        if (
            not path.is_file()
            or _HEX_64.fullmatch(expected_sha) is None
            or _file_sha256(path) != expected_sha
        ):
            raise ValueError(
                f"successor D1 result hash mismatch: {relative_name}"
            )
    terminal = _load_json_object(root / "development_terminal.json")
    fixed_epoch_authentication = _load_json_object(
        root / "fixed_epoch_source_authentication.json"
    )
    training = dict(protocol["training"])
    fixed_epoch_source = dict(training["fixed_epoch_source"])
    fixed_epoch_counts = {
        str(name): int(value)
        for name, value in dict(training["fixed_epoch_counts"]).items()
    }
    try:
        source_fold_count = int(
            fixed_epoch_authentication.get(
                "source_fold_count_per_candidate", -1
            )
        )
    except (TypeError, ValueError):
        source_fold_count = -1
    recorded_epochs = fixed_epoch_authentication.get(
        "best_epochs_one_based"
    )
    epoch_derivation_valid = isinstance(recorded_epochs, Mapping)
    if epoch_derivation_valid:
        for candidate_id, expected_count in fixed_epoch_counts.items():
            raw_values = recorded_epochs.get(candidate_id)
            if not isinstance(raw_values, list) or len(raw_values) != 15:
                epoch_derivation_valid = False
                break
            try:
                values = [int(value) for value in raw_values]
            except (TypeError, ValueError):
                epoch_derivation_valid = False
                break
            if (
                any(
                    isinstance(raw, bool)
                    or float(raw) != float(value)
                    or value <= 0
                    for raw, value in zip(raw_values, values)
                )
                or sorted(values)[len(values) // 2] != expected_count
            ):
                epoch_derivation_valid = False
                break
    if (
        terminal.get("status") != manifest.get("status")
        or terminal.get("source_commit") != manifest.get("source_commit")
        or terminal.get("protocol_sha256")
        != manifest.get("protocol_sha256")
        or terminal.get("d1_dataset_manifest_sha256")
        != manifest.get("d1_dataset_manifest_sha256")
        or terminal.get("successor_validation_generation_allowed")
        is not False
        or terminal.get("confirmation_outcomes_used") is not False
        or terminal.get("fixed_epoch_source_sha256")
        != fixed_epoch_source["sha256"]
        or fixed_epoch_authentication.get("schema")
        != "successor_D0_fixed_epoch_authentication_v1"
        or fixed_epoch_authentication.get("source_sha256")
        != fixed_epoch_source["sha256"]
        or fixed_epoch_authentication.get("source_path")
        != fixed_epoch_source["path"]
        or fixed_epoch_authentication.get("epoch_rule")
        != training["epoch_rule"]
        or source_fold_count != 15
        or fixed_epoch_authentication.get("fixed_epoch_counts")
        != training["fixed_epoch_counts"]
        or fixed_epoch_authentication.get("outer_D1_outcomes_used")
        is not False
        or not epoch_derivation_valid
    ):
        raise ValueError("successor D1 terminal contract changed")
    recomputed_gate = None
    if bool(recompute_gate):
        arrays = _load_npz_exact(
            root / "d1_oof_predictions.npz",
            expected_fields={
                "outcomes",
                "path_ids",
                "PROJECTED_RIDGE",
                "G2_KBE_1",
                "G0_ENDPOINT",
                "reference_probability",
                "ridge_contribution_count",
                "g2_contribution_count",
                "endpoint_contribution_count",
            },
        )
        if (
            np.any(arrays["ridge_contribution_count"] != 1)
            or np.any(arrays["g2_contribution_count"] != 3)
            or np.any(arrays["endpoint_contribution_count"] != 3)
        ):
            raise ValueError(
                "successor D1 OOF contribution counts changed"
            )
        recomputed_gate = _gate_artifact(
            evaluate_successor_development_gate(
                outcomes=arrays["outcomes"],
                path_ids=arrays["path_ids"],
                projected_ridge=arrays["PROJECTED_RIDGE"],
                graph_kbe=arrays["G2_KBE_1"],
                endpoint=arrays["G0_ENDPOINT"],
                reference_probability=arrays["reference_probability"],
                candidates=protocol["candidate_family"],
                gate_policy=protocol["development_gate"],
                integrity_error_count=0,
            )
        )
        if recomputed_gate != _load_json_object(root / "gate_result.json"):
            raise ValueError("successor D1 gate recomputation changed")
    return {
        "schema": "successor_D1_result_verification_v1",
        "status": "D1_result_verified",
        "result_status": str(manifest["status"]),
        "result_manifest_sha256": expected_manifest,
        "d1_dataset_manifest_sha256": str(
            manifest["d1_dataset_manifest_sha256"]
        ),
        "verified_file_count": len(declared),
        "gate_recomputed": bool(recompute_gate),
        "gate_status": (
            None
            if recomputed_gate is None
            else str(recomputed_gate["status"])
        ),
        "fixed_epoch_source_sha256": str(
            fixed_epoch_source["sha256"]
        ),
        "successor_validation_generation_allowed": False,
        "confirmation_outcomes_used": False,
        "completed_validation_partition_read_count": 0,
    }


def _authenticate_lightweight_source_protocol(
    repo_root: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    source = dict(protocol["source_successor_protocol"])
    path = _configured_path(repo_root, source["path"])
    source_protocol = _load_json_object(path)
    source_audit = validate_successor_protocol(source_protocol)
    if source_audit["protocol_sha256"] != str(source["canonical_sha256"]):
        raise ValueError(
            "lightweight source successor protocol SHA-256 changed"
        )
    return {
        "schema": "successor_lightweight_source_protocol_audit_v1",
        "path": str(path),
        "canonical_sha256": str(source_audit["protocol_sha256"]),
        "historical_qualification_resumed": False,
    }


def _authenticate_lightweight_parallel_binding(
    repo_root: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    binding = dict(
        dict(protocol["runtime"])["future_training_binding"]
    )
    path = _configured_path(repo_root, binding["evaluator_path"])
    if _file_sha256(path) != str(binding["evaluator_file_sha256"]):
        raise ValueError(
            "lightweight future-training evaluator file SHA-256 changed"
        )
    evaluator = _load_json_object(path)
    selection = dict(evaluator.get("selection", {}))
    if (
        evaluator.get("evaluator_sha256")
        != binding["evaluator_identity_sha256"]
        or selection.get("selected_profile") != binding["profile"]
        or int(selection.get("selected_worker_count", -1))
        != int(binding["worker_count"])
    ):
        raise ValueError(
            "lightweight future-training parallel binding changed"
        )
    return {
        "schema": "successor_lightweight_parallel_audit_v1",
        "status": "verified_but_not_started",
        "evaluator_file_sha256": str(
            binding["evaluator_file_sha256"]
        ),
        "evaluator_identity_sha256": str(
            binding["evaluator_identity_sha256"]
        ),
        "profile": str(binding["profile"]),
        "worker_count": int(binding["worker_count"]),
        "native_threads_per_worker": int(
            binding["native_threads_per_worker"]
        ),
        "prefetch_batches": bool(binding["prefetch_batches"]),
        "coalesce_graph_transfers": bool(
            binding["coalesce_graph_transfers"]
        ),
        "measured_speedup": float(binding["measured_speedup"]),
        "output_identity_sha256": str(
            binding["output_identity_sha256"]
        ),
        "future_training_started": False,
    }


def _path_balanced_brier(
    outcomes: np.ndarray,
    predictions: np.ndarray,
    path_ids: np.ndarray,
) -> float:
    unique_paths = np.unique(path_ids)
    if unique_paths.size < 2:
        raise ValueError(
            "lightweight screen requires at least two path clusters"
        )
    losses = (outcomes - predictions) ** 2
    return float(
        np.mean(
            [
                float(np.mean(losses[path_ids == path_id]))
                for path_id in unique_paths
            ]
        )
    )


def _lightweight_screen_result(
    *,
    protocol: Mapping[str, Any],
    outcomes: np.ndarray,
    path_ids: np.ndarray,
    projected_ridge: np.ndarray,
    graph_kbe: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    candidate_value = dict(protocol["candidate"])
    analysis = dict(protocol["analysis"])
    candidate = convex_successor_predictions(
        projected_ridge,
        graph_kbe,
        weight=float(candidate_value["weight"]),
    )
    contrast = path_cluster_brier_contrast(
        outcomes,
        projected_ridge,
        candidate,
        path_ids,
    )
    interval = one_sided_simultaneous_cluster_interval(
        contrast["path_contributions"],
        family_alpha=float(analysis["one_sided_alpha"]),
        family_size=int(analysis["family_size"]),
    )
    null_margin = float(analysis["null_margin"])
    supported = (
        float(interval["estimate"]) > null_margin
        and float(interval["lower_bound"]) > null_margin
    )
    status = (
        "lightweight_screen_direction_supported"
        if supported
        else "lightweight_screen_direction_not_supported"
    )
    result = {
        "schema": "successor_lightweight_screen_result_v1",
        "status": status,
        "candidate_id": str(candidate_value["id"]),
        "candidate_weight": float(candidate_value["weight"]),
        "comparator": "PROJECTED_RIDGE",
        "path_count": int(contrast["path_count"]),
        "row_count": int(outcomes.size),
        "projected_ridge_brier": _path_balanced_brier(
            outcomes, projected_ridge, path_ids
        ),
        "candidate_brier": _path_balanced_brier(
            outcomes, candidate, path_ids
        ),
        "primary": {
            name: interval[name]
            for name in (
                "family_alpha",
                "family_size",
                "per_candidate_alpha",
                "critical_quantile",
                "estimate",
                "path_sd",
                "standard_error",
                "lower_bound",
            )
        },
        "null_margin": null_margin,
        "direction_supported": supported,
        "claim_scope": str(analysis["claim_scope"]),
        "training_fit_count": 0,
        "formal_confirmation_claim_allowed": False,
        "round2_generation_allowed": False,
        "open_allowed": False,
    }
    result["result_identity_sha256"] = canonical_sha256(result)
    return result, candidate


def run_successor_lightweight_screen(
    *,
    d1_dataset_dir: Path,
    development_model_dir: Path,
    output_dir: Path,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Evaluate one frozen successor on 400 outcome-blind D1 paths."""

    protocol_audit = validate_successor_lightweight_protocol(protocol)
    identity = dict(git_identity)
    if (
        identity.get("source_tree_clean") is not True
        or _HEX_40.fullmatch(str(identity.get("source_commit", ""))) is None
        or not str(identity.get("repo_root", "")).strip()
    ):
        raise ValueError(
            "lightweight screen requires a clean repository identity"
        )
    root = Path(str(identity["repo_root"])).resolve()
    d1_value = dict(protocol["d1"])
    model_value = dict(protocol["frozen_model"])
    runtime = dict(protocol["runtime"])
    supplied = {
        "d1_dataset": Path(d1_dataset_dir).resolve(),
        "development_model": Path(development_model_dir).resolve(),
        "output": Path(output_dir).resolve(),
    }
    expected = {
        "d1_dataset": _configured_path(
            root, d1_value["dataset_output_directory"]
        ),
        "development_model": _configured_path(
            root, model_value["development_model_directory"]
        ),
        "output": _configured_path(
            root, d1_value["screen_output_directory"]
        ),
    }
    if any(
        _normal_path(supplied[name]) != _normal_path(expected[name])
        for name in expected
    ):
        raise ValueError(
            "lightweight screen paths differ from the frozen protocol"
        )
    for path in supplied.values():
        _reject_completed_validation_path(path)
    if str(device) != str(runtime["gpu_device"]):
        raise ValueError("lightweight screen device differs from protocol")
    if supplied["output"].exists():
        raise FileExistsError(
            "lightweight screen output already exists: "
            f"{supplied['output']}"
        )
    expected_d1_manifest = str(
        d1_value["dataset_manifest_sha256"]
    )
    d1_manifest_path = supplied["d1_dataset"] / "dataset_manifest.json"
    if _file_sha256(d1_manifest_path) != expected_d1_manifest:
        raise ValueError(
            "lightweight D1 dataset manifest SHA-256 mismatch"
        )
    if (
        _file_sha256(
            supplied["development_model"] / "sha256_manifest.json"
        )
        != str(model_value["manifest_file_sha256"])
    ):
        raise ValueError(
            "lightweight frozen development manifest SHA-256 mismatch"
        )
    source_audit = _authenticate_lightweight_source_protocol(root, protocol)
    parallel_audit = _authenticate_lightweight_parallel_binding(
        root, protocol
    )
    model_preflight = preflight_graph_kbe_development_model(
        supplied["development_model"],
        validation_freeze={
            "source_final_manifest_sha256": str(
                model_value["manifest_file_sha256"]
            ),
            "selected_candidate": str(model_value["selected_candidate"]),
        },
    )
    development_manifest = dict(model_preflight["manifest"])
    selected_paths = select_lightweight_screen_paths(
        path_count=int(d1_value["path_count"]),
        screen_path_count=int(d1_value["screen_path_count"]),
        selection_seed=int(d1_value["selection_seed"]),
    )
    if canonical_sha256(selected_paths.tolist()) != str(
        d1_value["selection_identity_sha256"]
    ):
        raise ValueError("lightweight selected-path identity changed")
    output = _verify_empty_result_directory(supplied["output"])
    start = {
        "schema": "successor_lightweight_run_started_v1",
        "status": "lightweight_screen_started_before_D1_outcome_analysis",
        "source_commit": str(identity["source_commit"]),
        "protocol_sha256": str(protocol_audit["protocol_sha256"]),
        "d1_dataset_manifest_sha256": expected_d1_manifest,
        "development_model_manifest_sha256": str(
            model_value["manifest_file_sha256"]
        ),
        "selected_path_ids": selected_paths,
        "selection_identity_sha256": str(
            d1_value["selection_identity_sha256"]
        ),
        "selection_rule": str(d1_value["selection_rule"]),
        "device": str(device),
        "training_fit_count": 0,
        "claim_scope": str(dict(protocol["analysis"])["claim_scope"]),
        "confirmation_outcomes_used_for_selection": False,
        "completed_validation_partition_read_count": 0,
    }
    try:
        _write_json_exclusive(output / "run_started.json", start)
        _write_json_atomic(
            output / "source_protocol_authentication.json",
            source_audit,
        )
        _write_json_atomic(
            output / "parallel_runtime_authentication.json",
            parallel_audit,
        )
        _write_json_atomic(
            output / "development_model_preflight.json",
            {
                name: value
                for name, value in model_preflight.items()
                if name != "manifest"
            },
        )
        dataset = load_verified_full_state_kbe_dataset(
            supplied["d1_dataset"],
            expected_manifest_sha256=expected_d1_manifest,
        )
        unique_paths = np.unique(
            np.asarray(dataset["path_ids"], dtype=np.int64)
        )
        if (
            str(dataset["dataset_sha256"])
            != str(d1_value["dataset_sha256"])
            or int(dataset["path_count"]) != int(d1_value["path_count"])
            or int(dataset["expected_rows_per_path"])
            != int(d1_value["rows_per_path"])
            or not np.array_equal(
                unique_paths,
                np.arange(int(d1_value["path_count"]), dtype=np.int64),
            )
        ):
            raise ValueError("lightweight D1 dataset identity changed")
        d1_audit = {
            "schema": "successor_lightweight_D1_dataset_audit_v1",
            "dataset_manifest_sha256": expected_d1_manifest,
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "path_count": int(dataset["path_count"]),
            "rows_per_path": int(dataset["expected_rows_per_path"]),
            "selected_path_count": int(selected_paths.size),
            "selection_identity_sha256": str(
                d1_value["selection_identity_sha256"]
            ),
            "outcomes_parsed_after_start_ledger": True,
        }
        _write_json_atomic(
            output / "d1_dataset_authentication.json", d1_audit
        )
        training_provenance = dict(
            development_manifest["training_data_provenance"]
        )
        models = load_verified_graph_ensemble(
            supplied["development_model"]
            / str(model_value["selected_ensemble_directory"]),
            development_manifest["selected_ensemble_files"],
            device=str(device),
            expected_training_data_provenance=training_provenance,
        )
        ridge = load_frozen_projected_graph_ridge(
            supplied["development_model"],
            manifest=development_manifest,
        )
        graph = predict_graph_ensemble_for_paths(
            models,
            dataset,
            selected_paths,
            batch_paths=int(runtime["batch_paths"]),
            device=str(device),
            dataset_already_validated=True,
        )
        projected = predict_projected_graph_ridge_for_paths(
            ridge,
            dataset,
            selected_paths,
            dataset_already_validated=True,
        )
        for name in ("row_indices", "path_ids", "outcomes"):
            if not np.array_equal(graph[name], projected[name]):
                raise RuntimeError(
                    "lightweight model prediction alignment changed"
                )
        screen_result, candidate = _lightweight_screen_result(
            protocol=protocol,
            outcomes=np.asarray(graph["outcomes"], dtype=np.float64),
            path_ids=np.asarray(graph["path_ids"], dtype=np.int64),
            projected_ridge=np.asarray(
                projected["predictions"], dtype=np.float64
            ),
            graph_kbe=np.asarray(
                graph["predictions"], dtype=np.float64
            ),
        )
        _write_npz_atomic(
            output / "lightweight_predictions.npz",
            outcomes=graph["outcomes"],
            path_ids=graph["path_ids"],
            row_indices=graph["row_indices"],
            PROJECTED_RIDGE=projected["predictions"],
            G2_KBE_1=graph["predictions"],
            RA_G2_025=candidate,
        )
        _write_json_atomic(output / "screen_result.json", screen_result)
        terminal = {
            "schema": "successor_lightweight_terminal_v1",
            "status": str(screen_result["status"]),
            "source_commit": str(identity["source_commit"]),
            "protocol_sha256": str(protocol_audit["protocol_sha256"]),
            "d1_dataset_manifest_sha256": expected_d1_manifest,
            "development_model_manifest_sha256": str(
                model_value["manifest_file_sha256"]
            ),
            "selection_identity_sha256": str(
                d1_value["selection_identity_sha256"]
            ),
            "screen_result_identity_sha256": str(
                screen_result["result_identity_sha256"]
            ),
            "training_fit_count": 0,
            "future_training_started": False,
            "formal_confirmation_claim_allowed": False,
            "round2_generation_allowed": False,
            "open_allowed": False,
            "claim_scope": str(screen_result["claim_scope"]),
        }
        _write_json_atomic(
            output / "development_terminal.json", terminal
        )
        manifest = {
            "schema": "successor_lightweight_result_manifest_v1",
            "status": str(screen_result["status"]),
            "source_commit": str(identity["source_commit"]),
            "protocol_sha256": str(protocol_audit["protocol_sha256"]),
            "d1_dataset_manifest_sha256": expected_d1_manifest,
            "development_model_manifest_sha256": str(
                model_value["manifest_file_sha256"]
            ),
            "selection_identity_sha256": str(
                d1_value["selection_identity_sha256"]
            ),
            "claim_scope": str(screen_result["claim_scope"]),
            "training_fit_count": 0,
            "files": _result_file_hashes(output),
        }
        _write_json_atomic(output / "sha256_manifest.json", manifest)
        return {
            **terminal,
            "result_manifest_sha256": _file_sha256(
                output / "sha256_manifest.json"
            ),
        }
    except Exception as error:
        if not (output / "sha256_manifest.json").exists():
            failure = {
                "schema": "successor_lightweight_failure_v1",
                "status": "lightweight_screen_failed_preserved",
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "source_commit": str(identity["source_commit"]),
                "protocol_sha256": str(
                    protocol_audit["protocol_sha256"]
                ),
                "training_fit_count": 0,
                "future_training_started": False,
                "formal_confirmation_claim_allowed": False,
            }
            try:
                _write_json_exclusive(
                    output / "development_failure.json", failure
                )
            except FileExistsError:
                pass
        raise


def verify_successor_lightweight_screen(
    result_dir: Path,
    *,
    expected_manifest_sha256: str,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Rehash and recompute the lightweight screen from saved predictions."""

    protocol_audit = validate_successor_lightweight_protocol(protocol)
    root = Path(result_dir).resolve()
    _reject_completed_validation_path(root)
    manifest_path = root / "sha256_manifest.json"
    expected_manifest = str(expected_manifest_sha256).lower()
    if (
        _HEX_64.fullmatch(expected_manifest) is None
        or _file_sha256(manifest_path) != expected_manifest
    ):
        raise ValueError(
            "lightweight screen result manifest SHA-256 mismatch"
        )
    manifest = _load_json_object(manifest_path)
    if (
        set(manifest)
        != {
            "schema",
            "status",
            "source_commit",
            "protocol_sha256",
            "d1_dataset_manifest_sha256",
            "development_model_manifest_sha256",
            "selection_identity_sha256",
            "claim_scope",
            "training_fit_count",
            "files",
        }
        or manifest.get("schema")
        != "successor_lightweight_result_manifest_v1"
        or manifest.get("protocol_sha256")
        != protocol_audit["protocol_sha256"]
        or _HEX_40.fullmatch(str(manifest.get("source_commit", "")))
        is None
        or int(manifest.get("training_fit_count", -1)) != 0
        or manifest.get("claim_scope")
        != dict(protocol["analysis"])["claim_scope"]
    ):
        raise ValueError(
            "lightweight screen result manifest contract changed"
        )
    declared = {
        str(name): str(digest)
        for name, digest in dict(manifest["files"]).items()
    }
    actual_names = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "sha256_manifest.json"
    }
    if set(declared) != actual_names:
        raise ValueError("lightweight screen result file set changed")
    for relative_name, expected_sha in declared.items():
        relative = PurePosixPath(relative_name)
        if (
            relative.is_absolute()
            or not relative.parts
            or ".." in relative.parts
        ):
            raise ValueError("lightweight screen result path escapes root")
        path = root.joinpath(*relative.parts).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "lightweight screen result path escapes root"
            ) from error
        if (
            not path.is_file()
            or _HEX_64.fullmatch(expected_sha) is None
            or _file_sha256(path) != expected_sha
        ):
            raise ValueError(
                f"lightweight screen result hash mismatch: {relative_name}"
            )
    d1_value = dict(protocol["d1"])
    selected_paths = select_lightweight_screen_paths(
        path_count=int(d1_value["path_count"]),
        screen_path_count=int(d1_value["screen_path_count"]),
        selection_seed=int(d1_value["selection_seed"]),
    )
    start = _load_json_object(root / "run_started.json")
    if (
        start.get("selected_path_ids") != selected_paths.tolist()
        or start.get("selection_identity_sha256")
        != d1_value["selection_identity_sha256"]
        or int(start.get("training_fit_count", -1)) != 0
        or start.get("confirmation_outcomes_used_for_selection")
        is not False
    ):
        raise ValueError("lightweight screen start ledger changed")
    arrays = _load_npz_exact(
        root / "lightweight_predictions.npz",
        expected_fields={
            "outcomes",
            "path_ids",
            "row_indices",
            "PROJECTED_RIDGE",
            "G2_KBE_1",
            "RA_G2_025",
        },
    )
    sizes = {int(value.size) for value in arrays.values()}
    path_ids = np.asarray(arrays["path_ids"], dtype=np.int64)
    if (
        len(sizes) != 1
        or next(iter(sizes)) == 0
        or not np.array_equal(
            arrays["row_indices"],
            np.sort(
                np.asarray(arrays["row_indices"], dtype=np.int64),
                kind="stable",
            ),
        )
        or np.unique(path_ids).size != int(
            d1_value["screen_path_count"]
        )
        or set(np.unique(path_ids).tolist()) != set(selected_paths.tolist())
    ):
        raise ValueError("lightweight screen prediction alignment changed")
    recomputed, candidate = _lightweight_screen_result(
        protocol=protocol,
        outcomes=np.asarray(arrays["outcomes"], dtype=np.float64),
        path_ids=path_ids,
        projected_ridge=np.asarray(
            arrays["PROJECTED_RIDGE"], dtype=np.float64
        ),
        graph_kbe=np.asarray(arrays["G2_KBE_1"], dtype=np.float64),
    )
    if not np.array_equal(
        candidate, np.asarray(arrays["RA_G2_025"], dtype=np.float64)
    ):
        raise ValueError(
            "lightweight successor prediction recomputation changed"
        )
    if recomputed != _load_json_object(root / "screen_result.json"):
        raise ValueError("lightweight screen primary recomputation changed")
    terminal = _load_json_object(root / "development_terminal.json")
    if (
        terminal.get("status") != manifest.get("status")
        or terminal.get("source_commit") != manifest.get("source_commit")
        or terminal.get("protocol_sha256")
        != manifest.get("protocol_sha256")
        or terminal.get("screen_result_identity_sha256")
        != recomputed["result_identity_sha256"]
        or int(terminal.get("training_fit_count", -1)) != 0
        or terminal.get("future_training_started") is not False
        or terminal.get("formal_confirmation_claim_allowed") is not False
        or terminal.get("round2_generation_allowed") is not False
        or terminal.get("open_allowed") is not False
    ):
        raise ValueError("lightweight screen terminal contract changed")
    return {
        "schema": "successor_lightweight_verification_v1",
        "status": "lightweight_screen_result_verified",
        "result_status": str(manifest["status"]),
        "result_manifest_sha256": expected_manifest,
        "verified_file_count": len(declared),
        "primary_recomputed": True,
        "training_fit_count": 0,
        "formal_confirmation_claim_allowed": False,
        "future_training_started": False,
    }


def _audit_successor_storage(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    storage = dict(protocol["storage"])
    physical = Path(str(storage["physical_run_root"]))
    volume = Path(physical.anchor) if physical.anchor else physical
    usage = shutil.disk_usage(volume)
    estimated_raw_bytes_per_path = 2_096_872.03125
    path_count = int(dict(protocol["d1"])["path_count"])
    required = int(
        math.ceil(estimated_raw_bytes_per_path * path_count * 3.0)
    )
    projected_fraction = float((usage.used + required) / usage.total)
    ready = (
        usage.free >= required
        and projected_fraction
        <= float(storage["maximum_projected_disk_fraction"])
    )
    return {
        "schema": "successor_storage_audit_v1",
        "volume": str(volume),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "estimated_raw_bytes_per_path": estimated_raw_bytes_per_path,
        "required_free_bytes": required,
        "projected_used_fraction": projected_fraction,
        "maximum_projected_disk_fraction": float(
            storage["maximum_projected_disk_fraction"]
        ),
        "storage_ready": ready,
    }


def _audit_successor_inputs(
    repo_root: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    d0 = dict(protocol["d0"])
    dataset_manifest = (
        _configured_path(root, d0["dataset_directory"])
        / "dataset_manifest.json"
    )
    oof_path = _configured_path(root, d0["oof_path"])
    dataset_ready = (
        dataset_manifest.is_file()
        and _file_sha256(dataset_manifest)
        == str(d0["dataset_manifest_sha256"])
    )
    oof_ready = (
        oof_path.is_file()
        and _file_sha256(oof_path) == str(d0["oof_sha256"])
    )
    try:
        fixed_epoch_audit = _authenticate_successor_fixed_epoch_source(
            root, protocol
        )
        fixed_epoch_source_ready = True
        fixed_epoch_source_error = None
    except (OSError, TypeError, ValueError) as error:
        fixed_epoch_audit = None
        fixed_epoch_source_ready = False
        fixed_epoch_source_error = str(error)
    d1 = dict(protocol["d1"])
    paths = {
        name: _configured_path(root, d1[field])
        for name, field in (
            ("raw", "raw_output_directory"),
            ("dataset", "dataset_output_directory"),
            ("qualification", "qualification_output_directory"),
        )
    }
    return {
        "schema": "successor_input_audit_v1",
        "D0_dataset_manifest_ready": dataset_ready,
        "D0_oof_ready": oof_ready,
        "D0_fixed_epoch_source_ready": fixed_epoch_source_ready,
        "D0_fixed_epoch_source": fixed_epoch_audit,
        "D0_fixed_epoch_source_error": fixed_epoch_source_error,
        "D1_raw_exists": paths["raw"].exists(),
        "D1_dataset_exists": paths["dataset"].exists(),
        "D1_qualification_exists": paths["qualification"].exists(),
        "inputs_ready": (
            dataset_ready and oof_ready and fixed_epoch_source_ready
        ),
    }


def audit_successor_readiness(
    *,
    repo_root: Path,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Read-only preflight over project-owned successor surfaces."""

    root = Path(repo_root).resolve()
    protocol_audit = validate_successor_protocol(protocol)
    identity = dict(git_identity)
    if (
        identity.get("source_tree_clean") is not True
        or _HEX_40.fullmatch(str(identity.get("source_commit", ""))) is None
    ):
        raise ValueError("successor audit requires a clean source identity")
    process = inspect_formal_process_exclusivity(root)
    storage = _audit_successor_storage(protocol)
    inputs = _audit_successor_inputs(root, protocol)
    ready = (
        process.get("exclusive") is True
        and storage.get("storage_ready") is True
        and inputs.get("inputs_ready") is True
    )
    return {
        "schema": "successor_readiness_audit_v1",
        "status": (
            "successor_audit_ready"
            if ready
            else "successor_audit_blocked"
        ),
        "ready": ready,
        "source": identity,
        "protocol": protocol_audit,
        "process": process,
        "storage": storage,
        "inputs": inputs,
        "successor_validation_generation_allowed": False,
        "confirmation_outcomes_used": False,
        "completed_validation_partition_read_count": 0,
    }


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(
            "configs/graph_kbe_successor_preregistration.json"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=(
            "audit-only",
            "generate-d1",
            "materialize-d1",
            "qualify-d1",
            "verify-d1",
            "screen-d1-lite",
            "verify-d1-lite",
        ),
        required=True,
    )
    parser.add_argument("--raw-run-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-raw-manifest-sha256")
    parser.add_argument("--expected-d1-manifest-sha256")
    parser.add_argument("--expected-result-manifest-sha256")
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = args.repo_root.resolve()
    protocol_path = (
        args.protocol
        if args.protocol.is_absolute()
        else root / args.protocol
    ).resolve()
    lightweight_mode = args.mode in {
        "screen-d1-lite",
        "verify-d1-lite",
    }
    canonical_protocol = (
        root
        / "configs"
        / (
            "graph_kbe_successor_lightweight_screen.json"
            if lightweight_mode
            else "graph_kbe_successor_preregistration.json"
        )
    ).resolve()
    if protocol_path != canonical_protocol:
        raise ValueError("successor CLI protocol path is not canonical")
    protocol = _load_json_object(protocol_path)
    if lightweight_mode:
        validate_successor_lightweight_protocol(protocol)
    else:
        validate_successor_protocol(protocol)
    identity = resolve_git_identity(root, require_clean=True)
    identity = {**identity, "repo_root": str(root)}
    if args.mode == "screen-d1-lite":
        if args.dataset_dir is None or args.output_dir is None:
            raise ValueError(
                "screen-d1-lite requires --dataset-dir and --output-dir"
            )
        result = run_successor_lightweight_screen(
            d1_dataset_dir=(
                args.dataset_dir
                if args.dataset_dir.is_absolute()
                else root / args.dataset_dir
            ),
            development_model_dir=_configured_path(
                root,
                dict(protocol["frozen_model"])[
                    "development_model_directory"
                ],
            ),
            output_dir=(
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            ),
            protocol=protocol,
            git_identity=identity,
            device=str(args.device),
        )
        print(_strict_json_dumps(result))
        return (
            0
            if result["status"]
            == "lightweight_screen_direction_supported"
            else 2
        )
    if args.mode == "verify-d1-lite":
        if (
            args.output_dir is None
            or args.expected_result_manifest_sha256 is None
        ):
            raise ValueError(
                "verify-d1-lite requires --output-dir and "
                "--expected-result-manifest-sha256"
            )
        result = verify_successor_lightweight_screen(
            (
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            ),
            expected_manifest_sha256=str(
                args.expected_result_manifest_sha256
            ),
            protocol=protocol,
        )
        print(_strict_json_dumps(result))
        return 0
    if args.mode == "audit-only":
        result = audit_successor_readiness(
            repo_root=root,
            protocol=protocol,
            git_identity=identity,
        )
        print(_strict_json_dumps(result))
        return 0 if result["ready"] else 2
    if args.mode == "generate-d1":
        if args.output_dir is None:
            raise ValueError("generate-d1 requires --output-dir")
        result = generate_successor_d1_bank(
            repo_root=root,
            output_dir=(
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            ),
            protocol=protocol,
        )
        print(_strict_json_dumps(result))
        return 0
    if args.mode == "materialize-d1":
        if (
            args.raw_run_dir is None
            or args.output_dir is None
            or args.expected_raw_manifest_sha256 is None
        ):
            raise ValueError(
                "materialize-d1 requires --raw-run-dir, --output-dir, "
                "and --expected-raw-manifest-sha256"
            )
        result = materialize_successor_d1_dataset(
            raw_run_dir=(
                args.raw_run_dir
                if args.raw_run_dir.is_absolute()
                else root / args.raw_run_dir
            ),
            output_dir=(
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            ),
            expected_raw_manifest_sha256=str(
                args.expected_raw_manifest_sha256
            ),
            protocol=protocol,
            git_identity=identity,
        )
        print(_strict_json_dumps(result))
        return 0
    if args.mode == "qualify-d1":
        if (
            args.dataset_dir is None
            or args.output_dir is None
            or args.expected_d1_manifest_sha256 is None
        ):
            raise ValueError(
                "qualify-d1 requires --dataset-dir, --output-dir, "
                "and --expected-d1-manifest-sha256"
            )
        result = run_successor_d1_qualification(
            d0_dataset_dir=_configured_path(
                root, dict(protocol["d0"])["dataset_directory"]
            ),
            d0_oof_path=_configured_path(
                root, dict(protocol["d0"])["oof_path"]
            ),
            d1_dataset_dir=(
                args.dataset_dir
                if args.dataset_dir.is_absolute()
                else root / args.dataset_dir
            ),
            output_dir=(
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            ),
            expected_d1_manifest_sha256=str(
                args.expected_d1_manifest_sha256
            ),
            protocol=protocol,
            git_identity=identity,
            device=str(args.device),
        )
        print(_strict_json_dumps(result))
        return (
            0
            if result["status"]
            == "D1_qualification_passed_full_refit_frozen"
            else 2
        )
    if (
        args.output_dir is None
        or args.expected_result_manifest_sha256 is None
    ):
        raise ValueError(
            "verify-d1 requires --output-dir and "
            "--expected-result-manifest-sha256"
        )
    result = verify_successor_d1_result(
        (
            args.output_dir
            if args.output_dir.is_absolute()
            else root / args.output_dir
        ),
        expected_manifest_sha256=str(
            args.expected_result_manifest_sha256
        ),
        protocol=protocol,
        recompute_gate=True,
    )
    print(_strict_json_dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
