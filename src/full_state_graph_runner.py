"""Audited development selection and atomic Graph-KBE ensemble artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from statistics import NormalDist
import time
from typing import Any
import uuid

import numpy as np

from .full_state_graph_contract import (
    FullStateGraph,
    canonical_sha256,
    validate_full_state_graph,
)
from .full_state_graph_kbe import (
    _attach_verified_loss_batch_index,
    _clip_finite_gradients,
    _dataset_hash_payload,
    _require_finite_model_state,
    _validate_dataset_structure,
    _validated_probability_vector,
    FULL_STATE_KBE_ARRAY_FIELDS,
    FULL_STATE_KBE_DATASET_SCHEMA,
    FULL_STATE_KBE_IDENTITY_SCHEMA,
    fit_graph_candidate_fold,
    fit_graph_ensemble_full,
    fit_projected_graph_ridge,
    full_state_graph_kbe_losses,
    materialize_full_state_kbe_dataset,
    predict_graph_ensemble,
    predict_projected_graph_ridge,
    select_graph_kbe_candidate,
    validate_full_state_kbe_dataset,
    whole_path_folds,
)
from .full_state_graph_model import (
    FullStateGraphCommittor,
    load_full_state_graph_checkpoint,
    save_full_state_graph_checkpoint,
)
from .graph_kbe_runtime import (
    FitExecutionTracker,
    PeakProcessTreeMemorySampler,
    RuntimeEvidenceSession,
    build_expected_fit_schedule,
    build_invalid_runtime_evidence,
    build_runtime_comparability_key,
    collect_process_lifetime_peak_memory,
    collect_runtime_identity,
    configure_formal_torch_runtime,
    expected_fit_schedule_sha256,
    runtime_identity_sha256,
    validate_runtime_identity_contract,
)
from .main_aliasing_runner import (
    _file_sha256,
    _write_json_atomic as _shared_write_json_atomic,
)


GRAPH_ENSEMBLE_SCHEMA = "v15_full_state_graph_ensemble_v2"
LEGACY_GRAPH_ENSEMBLE_SCHEMA = "v15_full_state_graph_ensemble_v1"
GRAPH_DEVELOPMENT_SCHEMA = "v15_full_state_graph_development_v1"
GRAPH_DATASET_ARTIFACT_SCHEMA = "v15_full_state_graph_dataset_artifact_v2"
GRAPH_DATASET_ARTIFACT_V3_SCHEMA = "v15_full_state_graph_dataset_artifact_v3"
GRAPH_TRAINING_DATA_PROVENANCE_SCHEMA = (
    "v15_graph_kbe_training_data_provenance_v1"
)
_ARTIFACT_VERIFICATION_TOKEN = object()
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_HEX_64 = re.compile(r"^[0-9a-f]{64}$")
_DEVELOPMENT_RAW_FREEZE_V1_FIELDS = {
    "schema",
    "status",
    "evidence_partition",
    "confirmation_outcomes_used_for_tuning",
    "model_training_started",
    "generator_source_commit",
    "path_count",
    "retained_row_count",
    "enabled_event_count",
    "interface_count",
    "seed_range",
    "worker_slots",
    "raw_total_size_bytes",
    "workload_sha256",
    "seed_values_sha256",
    "scientific_result_sha256",
    "graph_context_sha256",
    "calendar_sequence_sha256",
    "raw_run_metadata_sha256",
    "raw_path_tape_manifest_sha256",
    "raw_top_manifest_sha256",
}
_DEVELOPMENT_RAW_FREEZE_V2_FIELDS = {
    *_DEVELOPMENT_RAW_FREEZE_V1_FIELDS,
    "terminal_t",
    "supersedes_raw_freeze_v1_sha256",
}


def _validate_graph_ensemble_schema(value: Any) -> None:
    schema = str(value)
    if schema == LEGACY_GRAPH_ENSEMBLE_SCHEMA:
        raise ValueError(
            "legacy Graph-KBE ensemble v1 cannot satisfy the strict "
            "training-data provenance contract"
        )
    if schema != GRAPH_ENSEMBLE_SCHEMA:
        raise ValueError("unsupported Graph-KBE ensemble schema")


def _validated_development_raw_freeze(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    freeze = dict(protocol.get("development_raw_freeze", {}))
    freeze_schema = str(freeze.get("schema", ""))
    if freeze_schema not in {
        "v15_graph_kbe_development_raw_freeze_v1",
        "v15_graph_kbe_development_raw_freeze_v2",
    }:
        raise ValueError("development raw freeze schema is absent or unsupported")
    expected_fields = (
        _DEVELOPMENT_RAW_FREEZE_V2_FIELDS
        if freeze_schema == "v15_graph_kbe_development_raw_freeze_v2"
        else _DEVELOPMENT_RAW_FREEZE_V1_FIELDS
    )
    if set(freeze) != expected_fields:
        raise ValueError("development raw freeze field set changed")
    if freeze.get("status") != "raw_locked_before_g3_training_amendment":
        raise ValueError("development raw bank is not locked before G3 training")
    if freeze.get("evidence_partition") != "development":
        raise ValueError("development raw freeze has the wrong evidence partition")
    if freeze.get("confirmation_outcomes_used_for_tuning") is not False:
        raise ValueError("development raw freeze does not preserve outcome separation")
    if freeze.get("model_training_started") is not False:
        raise ValueError("development raw freeze was written after model training")
    namespace = dict(dict(protocol.get("seed_namespaces", {})).get("development", {}))
    expected_seed_range = [
        int(namespace.get("first", -1)),
        int(namespace.get("last", -1)),
    ]
    if (
        int(freeze.get("path_count", -1)) != int(namespace.get("count", -2))
        or [int(value) for value in freeze.get("seed_range", [])]
        != expected_seed_range
    ):
        raise ValueError("development raw freeze differs from the seed namespace")
    expected_rows = int(freeze["path_count"]) * int(
        dict(protocol.get("row_sampling", {})).get("rows_per_path", -1)
    )
    if int(freeze.get("retained_row_count", -1)) != expected_rows:
        raise ValueError("development raw freeze retained-row count is inconsistent")
    if int(freeze.get("worker_slots", -1)) != int(
        dict(protocol.get("runtime_pilot", {})).get("selected_worker_slots", -2)
    ):
        raise ValueError("development raw freeze worker budget changed")
    for name in (
        "workload_sha256",
        "seed_values_sha256",
        "scientific_result_sha256",
        "graph_context_sha256",
        "calendar_sequence_sha256",
        "raw_run_metadata_sha256",
        "raw_path_tape_manifest_sha256",
        "raw_top_manifest_sha256",
    ):
        if not _HEX_64.fullmatch(str(freeze.get(name, ""))):
            raise ValueError(f"development raw freeze {name} is invalid")
    if not _HEX_40.fullmatch(str(freeze.get("generator_source_commit", ""))):
        raise ValueError("development raw freeze generator commit is invalid")
    for name in (
        "enabled_event_count",
        "interface_count",
        "raw_total_size_bytes",
    ):
        if int(freeze.get(name, 0)) <= 0:
            raise ValueError(f"development raw freeze {name} must be positive")
    if freeze_schema == "v15_graph_kbe_development_raw_freeze_v2":
        terminal_t_value = freeze.get("terminal_t")
        if isinstance(terminal_t_value, bool) or not isinstance(
            terminal_t_value, (int, float)
        ):
            raise ValueError(
                "development raw freeze terminal_t must be numeric"
            )
        terminal_t = float(terminal_t_value)
        if not math.isfinite(terminal_t) or terminal_t <= 0.0:
            raise ValueError(
                "development raw freeze terminal_t must be positive finite"
            )
        superseded_sha = str(
            freeze.get("supersedes_raw_freeze_v1_sha256", "")
        )
        if not _HEX_64.fullmatch(superseded_sha):
            raise ValueError(
                "development raw freeze v1 bridge SHA is invalid"
            )
        legacy_projection = {
            name: value
            for name, value in freeze.items()
            if name
            not in {
                "terminal_t",
                "supersedes_raw_freeze_v1_sha256",
            }
        }
        legacy_projection["schema"] = (
            "v15_graph_kbe_development_raw_freeze_v1"
        )
        if canonical_sha256(legacy_projection) != superseded_sha:
            raise ValueError(
                "development raw freeze v2 does not supersede the declared v1"
            )
    return freeze


def _validate_development_dataset_provenance(
    dataset: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
) -> dict[str, Any]:
    freeze = _validated_development_raw_freeze(protocol)
    provenance = dataset.get("artifact_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Graph-KBE development dataset provenance is absent")
    provenance_value = dict(provenance)
    expected_freeze_sha = canonical_sha256(freeze)
    if provenance_value.get("raw_freeze_sha256") != expected_freeze_sha:
        raise ValueError("Graph-KBE dataset raw-freeze identity changed")
    for name, expected in freeze.items():
        if provenance_value.get(name) != expected:
            raise ValueError(f"Graph-KBE dataset provenance {name} changed")
    analysis_commit = str(provenance_value.get("analysis_source_commit", ""))
    if (
        not _HEX_40.fullmatch(analysis_commit)
        or analysis_commit != str(git_identity.get("source_commit", ""))
    ):
        raise ValueError("Graph-KBE dataset and analysis source commit differ")
    if str(dataset.get("source_commit", "")) != str(
        freeze["generator_source_commit"]
    ):
        raise ValueError("Graph-KBE dataset generator source commit changed")
    if str(dataset.get("source_data_identity", "")) != str(
        freeze["scientific_result_sha256"]
    ):
        raise ValueError("Graph-KBE dataset scientific source identity changed")
    expected_counts = {
        "path_count": int(freeze["path_count"]),
        "row_count": int(freeze["retained_row_count"]),
        "event_count": int(freeze["enabled_event_count"]),
        "interface_count": int(freeze["interface_count"]),
    }
    for name, expected in expected_counts.items():
        if int(dataset.get(name, -1)) != expected:
            raise ValueError(f"Graph-KBE development dataset {name} changed")
    actual_context_sha = str(dataset.get("graph_context_sha256", ""))
    if actual_context_sha != str(freeze["graph_context_sha256"]):
        raise ValueError("Graph-KBE dataset actual graph context changed")
    calendar_values = [
        str(value)
        for value in np.asarray(
            dataset.get("path_calendar_sha256", ()), dtype=np.str_
        )
        .reshape(-1)
        .tolist()
    ]
    if len(calendar_values) != int(freeze["path_count"]) or any(
        not _HEX_64.fullmatch(value) for value in calendar_values
    ):
        raise ValueError("Graph-KBE dataset actual calendar sequence is invalid")
    actual_calendar_sequence_sha = canonical_sha256(calendar_values)
    if actual_calendar_sequence_sha != str(freeze["calendar_sequence_sha256"]):
        raise ValueError("Graph-KBE dataset actual calendar sequence changed")
    strict_terminal_t: float | None = None
    if freeze["schema"] == "v15_graph_kbe_development_raw_freeze_v2":
        strict_terminal_t = float(freeze["terminal_t"])
        terminal_times = np.asarray(
            dataset.get("terminal_times", ()), dtype=np.float64
        ).reshape(-1)
        if (
            terminal_times.size != int(freeze["retained_row_count"])
            or not np.all(np.isfinite(terminal_times))
            or not np.all(
                np.isclose(
                    terminal_times,
                    strict_terminal_t,
                    rtol=0.0,
                    atol=1e-12,
                )
            )
        ):
            raise ValueError("Graph-KBE dataset actual terminal horizon changed")
    if not _HEX_64.fullmatch(str(dataset.get("dataset_manifest_sha256", ""))):
        raise ValueError("Graph-KBE dataset artifact manifest identity is absent")
    partitions = dict(protocol.get("evidence_partitions", {}))
    development = dict(partitions.get("development", {}))
    validation = dict(partitions.get("validation", {}))
    if (
        development.get("eligible_for_primary_inference") is not False
        or validation.get("eligible_for_model_selection") is not False
    ):
        raise ValueError("Graph-KBE evidence partition firewall is not explicit")
    audit = {
        "analysis_source_commit": analysis_commit,
        "raw_freeze_sha256": expected_freeze_sha,
        "dataset_manifest_sha256": str(dataset["dataset_manifest_sha256"]),
        "graph_context_sha256": actual_context_sha,
        "calendar_sequence_sha256": actual_calendar_sequence_sha,
    }
    if strict_terminal_t is not None:
        audit["terminal_t"] = strict_terminal_t
    return audit


def _load_json_object(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object at {path}")
    return value


def _validate_or_accept_verified_dataset(dataset: Mapping[str, Any]) -> str:
    """Deep-validate in-memory input or accept this process's verified loader token."""

    if (
        dataset.get("_artifact_verification_token")
        is _ARTIFACT_VERIFICATION_TOKEN
    ):
        return "verified_artifact_loader"
    validate_full_state_kbe_dataset(dataset)
    return "validated_in_memory"


def _exclusive_json_bytes(payload: Mapping[str, Any]) -> bytes:
    encoded = json.dumps(
        _jsonable(dict(payload)),
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    return encoded.encode("utf-8")


def _new_exclusive_write_receipt(
    path: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    encoded = _exclusive_json_bytes(payload)
    return {
        "path": str(path.resolve()),
        "expected_sha256": hashlib.sha256(encoded).hexdigest(),
        "fsync_completed": False,
    }


def _receipt_marks_fsync_complete(
    path: Path, receipt: Mapping[str, Any] | None
) -> bool:
    if not isinstance(receipt, Mapping):
        return False
    expected_sha = receipt.get("expected_sha256")
    if (
        receipt.get("fsync_completed") is not True
        or receipt.get("path") != str(path.resolve())
        or not isinstance(expected_sha, str)
        or len(expected_sha) != 64
    ):
        return False
    return True


def _receipt_confirms_durable(
    path: Path, receipt: Mapping[str, Any] | None
) -> bool:
    if not _receipt_marks_fsync_complete(path, receipt):
        return False
    try:
        return path.is_file() and _file_sha256(path) == receipt[
            "expected_sha256"
        ]
    except BaseException:
        return False


def _write_json_exclusive(
    path: Path,
    payload: Mapping[str, Any],
    *,
    receipt: dict[str, Any] | None = None,
) -> None:
    encoded_bytes = _exclusive_json_bytes(payload)
    expected_sha = hashlib.sha256(encoded_bytes).hexdigest()
    if receipt is not None:
        if receipt.get("expected_sha256") != expected_sha or receipt.get(
            "path"
        ) != str(path.resolve()):
            raise ValueError("exclusive write receipt does not bind the payload")
        receipt["fsync_completed"] = False
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded_bytes.decode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
        if receipt is not None:
            receipt["fsync_completed"] = True


def _fsync_tree_files(root: str | Path) -> None:
    directory = Path(root)
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        with path.open("r+b") as handle:
            os.fsync(handle.fileno())


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("JSON artifact contains a nonfinite float")
        return value
    raise TypeError(f"unsupported JSON artifact value: {type(value).__name__}")


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    try:
        normalized = _jsonable(dict(payload))
        json.dumps(normalized, ensure_ascii=False, allow_nan=False)
    except ValueError as error:
        message = str(error).lower()
        if "nonfinite" not in message and "out of range float" not in message:
            raise
        raise FloatingPointError(
            "Graph-KBE JSON evidence contains a nonfinite value"
        ) from error
    _shared_write_json_atomic(Path(path), normalized)


def _strict_json_dumps(value: Any) -> str:
    try:
        return json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
    except ValueError as error:
        message = str(error).lower()
        if "nonfinite" not in message and "out of range float" not in message:
            raise
        raise FloatingPointError(
            "Graph-KBE JSON stdout contains a nonfinite value"
        ) from error


def _validated_training_data_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Graph-KBE training data provenance is absent")
    payload = _jsonable(dict(value))
    expected_fields = {
        "schema",
        "dataset_sha256",
        "dataset_manifest_sha256",
        "graph_context_sha256",
        "calendar_sequence_sha256",
        "terminal_t",
        "raw_freeze_sha256",
    }
    if set(payload) != expected_fields:
        raise ValueError("Graph-KBE training data provenance field set changed")
    if payload["schema"] != GRAPH_TRAINING_DATA_PROVENANCE_SCHEMA:
        raise ValueError("unsupported Graph-KBE training data provenance schema")
    for name in (
        "dataset_sha256",
        "dataset_manifest_sha256",
        "graph_context_sha256",
        "calendar_sequence_sha256",
        "raw_freeze_sha256",
    ):
        if not isinstance(payload[name], str) or not _HEX_64.fullmatch(
            payload[name]
        ):
            raise ValueError(
                f"Graph-KBE training data provenance {name} is invalid"
            )
    terminal_value = payload["terminal_t"]
    if isinstance(terminal_value, bool) or not isinstance(
        terminal_value, (int, float)
    ):
        raise ValueError(
            "Graph-KBE training data provenance terminal_t is invalid"
        )
    terminal_t = float(terminal_value)
    if not math.isfinite(terminal_t) or terminal_t <= 0.0:
        raise ValueError(
            "Graph-KBE training data provenance terminal_t is invalid"
        )
    payload["terminal_t"] = terminal_t
    return payload


def _training_data_provenance_from_dataset(
    dataset: Mapping[str, Any], provenance_audit: Mapping[str, Any]
) -> dict[str, Any]:
    return _validated_training_data_provenance(
        {
            "schema": GRAPH_TRAINING_DATA_PROVENANCE_SCHEMA,
            "dataset_sha256": str(dataset.get("dataset_sha256", "")),
            "dataset_manifest_sha256": str(
                provenance_audit.get("dataset_manifest_sha256", "")
            ),
            "graph_context_sha256": str(
                provenance_audit.get("graph_context_sha256", "")
            ),
            "calendar_sequence_sha256": str(
                provenance_audit.get("calendar_sequence_sha256", "")
            ),
            "terminal_t": provenance_audit.get("terminal_t"),
            "raw_freeze_sha256": str(
                provenance_audit.get("raw_freeze_sha256", "")
            ),
        }
    )


def verify_empty_output_directory(output_dir: str | Path) -> Path:
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"formal evidence output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _validate_ensemble_metadata(
    models: Sequence[FullStateGraphCommittor], metadata: Mapping[str, Any]
) -> dict[str, Any]:
    model_list = list(models)
    if len(model_list) != 3 or not all(
        isinstance(model, FullStateGraphCommittor) for model in model_list
    ):
        raise ValueError("Graph-KBE ensemble requires exactly three graph models")
    payload = _jsonable(dict(metadata))
    _validate_graph_ensemble_schema(payload.get("schema", ""))
    seeds = [int(value) for value in payload.get("model_seeds", [])]
    weights = np.asarray(payload.get("ensemble_weights", []), dtype=np.float64)
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(seed < 0 for seed in seeds):
        raise ValueError("Graph-KBE ensemble metadata requires three unique seeds")
    if weights.shape != (3,) or not np.allclose(
        weights, np.full(3, 1.0 / 3.0), rtol=0.0, atol=1e-15
    ):
        raise ValueError("Graph-KBE ensemble weights must be arithmetic thirds")
    for name in ("context_sha256", "dataset_sha256", "protocol_sha256"):
        if not _HEX_64.fullmatch(str(payload.get(name, ""))):
            raise ValueError(f"Graph-KBE ensemble {name} is invalid")
    if not _HEX_40.fullmatch(str(payload.get("source_commit", ""))):
        raise ValueError("Graph-KBE ensemble source_commit is invalid")
    if not _HEX_40.fullmatch(str(payload.get("generator_source_commit", ""))):
        raise ValueError("Graph-KBE ensemble generator_source_commit is invalid")
    if int(payload.get("epoch_count", 0)) <= 0:
        raise ValueError("Graph-KBE ensemble epoch_count must be positive")
    training_data_provenance = _validated_training_data_provenance(
        payload.get("training_data_provenance")
    )
    if (
        training_data_provenance["dataset_sha256"]
        != str(payload["dataset_sha256"])
        or training_data_provenance["graph_context_sha256"]
        != str(payload["context_sha256"])
    ):
        raise ValueError(
            "Graph-KBE ensemble and training data provenance differ"
        )
    payload["training_data_provenance"] = training_data_provenance
    selected_candidate = str(payload.get("selected_candidate", ""))
    if not selected_candidate:
        raise ValueError("Graph-KBE ensemble selected candidate is absent")
    epoch_count = int(payload["epoch_count"])
    for model, seed in zip(model_list, seeds):
        if int(getattr(model, "graph_kbe_seed", -1)) != seed:
            raise ValueError("Graph-KBE ensemble model seed differs from metadata")
        if (
            str(getattr(model, "graph_kbe_candidate_id", ""))
            != selected_candidate
        ):
            raise ValueError("Graph-KBE ensemble model candidate differs from metadata")
        if int(getattr(model, "graph_kbe_epoch_count", -1)) != epoch_count:
            raise ValueError("Graph-KBE ensemble model epoch differs from metadata")
    return payload


def save_graph_ensemble_atomic(
    output_dir: str | Path,
    models: Sequence[FullStateGraphCommittor],
    metadata: Mapping[str, Any],
) -> dict[str, str]:
    target = Path(output_dir).resolve()
    payload = _validate_ensemble_metadata(models, metadata)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"formal evidence output is not empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.rmdir()
    temporary = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        members: list[dict[str, Any]] = []
        file_hashes: dict[str, str] = {}
        seeds = [int(value) for value in payload["model_seeds"]]
        for index, (model, seed) in enumerate(zip(models, seeds)):
            weights_name = f"member_{index:02d}.weights.pt"
            metadata_name = f"member_{index:02d}.metadata.json"
            checkpoint = save_full_state_graph_checkpoint(
                model,
                temporary / weights_name,
                temporary / metadata_name,
                context_sha256=str(payload["context_sha256"]),
                source_commit=str(payload["source_commit"]),
                seed=seed,
            )
            file_hashes[weights_name] = _file_sha256(temporary / weights_name)
            file_hashes[metadata_name] = _file_sha256(temporary / metadata_name)
            members.append(
                {
                    "member_index": index,
                    "seed": seed,
                    "weight": float(payload["ensemble_weights"][index]),
                    "weights_file": weights_name,
                    "metadata_file": metadata_name,
                    "weights_sha256": file_hashes[weights_name],
                    "metadata_file_sha256": file_hashes[metadata_name],
                    "checkpoint_metadata_sha256": str(
                        checkpoint["metadata_sha256"]
                    ),
                }
            )
        manifest = {
            **payload,
            "members": members,
            "files": dict(sorted(file_hashes.items())),
        }
        _write_json_atomic(temporary / "ensemble_manifest.json", manifest)
        os.replace(temporary, target)
        result = dict(file_hashes)
        result["ensemble_manifest.json"] = _file_sha256(
            target / "ensemble_manifest.json"
        )
        return dict(sorted(result.items()))
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def load_verified_graph_ensemble(
    output_dir: str | Path,
    checkpoint_files: Mapping[str, str],
    *,
    device: str,
    expected_training_data_provenance: Mapping[str, Any],
) -> list[FullStateGraphCommittor]:
    root = Path(output_dir).resolve()
    declared = {str(name): str(digest) for name, digest in checkpoint_files.items()}
    if not declared or "ensemble_manifest.json" not in declared:
        raise ValueError("Graph-KBE ensemble checkpoint manifest is incomplete")
    for relative_name, expected_hash in declared.items():
        path = (root / relative_name).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("Graph-KBE ensemble file escapes output directory") from error
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise ValueError(f"Graph-KBE ensemble file hash mismatch: {relative_name}")
    manifest = _load_json_object(root / "ensemble_manifest.json")
    _validate_graph_ensemble_schema(manifest.get("schema", ""))
    observed_training_data_provenance = _validated_training_data_provenance(
        manifest.get("training_data_provenance")
    )
    expected_provenance = _validated_training_data_provenance(
        expected_training_data_provenance
    )
    if observed_training_data_provenance != expected_provenance:
        raise ValueError("Graph-KBE ensemble training data provenance changed")
    if (
        observed_training_data_provenance["dataset_sha256"]
        != str(manifest.get("dataset_sha256", ""))
        or observed_training_data_provenance["graph_context_sha256"]
        != str(manifest.get("context_sha256", ""))
    ):
        raise ValueError(
            "Graph-KBE ensemble and training data provenance differ"
        )
    for name in ("source_commit", "generator_source_commit"):
        if not _HEX_40.fullmatch(str(manifest.get(name, ""))):
            raise ValueError(f"Graph-KBE ensemble manifest {name} is invalid")
    member_files = {
        str(name): str(digest) for name, digest in manifest.get("files", {}).items()
    }
    if member_files != {
        name: digest
        for name, digest in declared.items()
        if name != "ensemble_manifest.json"
    }:
        raise ValueError("Graph-KBE ensemble manifest file set mismatch")
    members = list(manifest.get("members", []))
    if len(members) != 3:
        raise ValueError("Graph-KBE ensemble manifest must contain three members")
    models: list[FullStateGraphCommittor] = []
    for expected_index, member in enumerate(members):
        if int(member.get("member_index", -1)) != expected_index:
            raise ValueError("Graph-KBE ensemble member order is invalid")
        weights_name = str(member["weights_file"])
        metadata_name = str(member["metadata_file"])
        model, checkpoint_metadata = load_full_state_graph_checkpoint(
            root / weights_name,
            root / metadata_name,
            device=device,
            expected_context_sha256=str(manifest["context_sha256"]),
        )
        if int(checkpoint_metadata["seed"]) != int(member["seed"]):
            raise ValueError("Graph-KBE ensemble seed differs from checkpoint")
        if str(checkpoint_metadata["source_commit"]) != str(
            manifest["source_commit"]
        ):
            raise ValueError("Graph-KBE ensemble source commit differs by member")
        models.append(model)
    weights = np.asarray(
        [float(member["weight"]) for member in members], dtype=np.float64
    )
    if not np.allclose(weights, np.full(3, 1.0 / 3.0), rtol=0.0, atol=1e-15):
        raise ValueError("Graph-KBE ensemble is not an arithmetic mean")
    return models


def _selection_policy(protocol: Mapping[str, Any]) -> dict[str, Any]:
    training_selection = dict(protocol.get("training_selection", {}))
    model = dict(protocol.get("model", {}))
    missing = [
        name
        for name in ("brier_tie_tolerance", "noninferiority_margin")
        if name not in training_selection
    ]
    if missing:
        raise ValueError(f"training_selection is missing frozen fields: {missing}")
    if training_selection.get("final_epoch_rule") != (
        "ceiling_median_one_based_best_epoch_across_selected_folds_and_seeds"
    ):
        raise ValueError("selected Graph-KBE final epoch rule is not frozen")
    if training_selection.get("endpoint_final_epoch_rule") != (
        "ceiling_median_one_based_best_epoch_across_G0_folds_and_seeds"
    ):
        raise ValueError("G0 final epoch rule is not independently frozen")
    return {
        "endpoint_candidate": "G0_ENDPOINT",
        "kbe_candidates": ["G1_KBE_01", "G2_KBE_1"],
        "model_seeds": list(model.get("model_seeds", [])),
        "fold_count": int(model.get("fold_count", 0)),
        "brier_tie_tolerance": float(training_selection["brier_tie_tolerance"]),
        "noninferiority_margin": float(training_selection["noninferiority_margin"]),
        "require_both_endpoint_outcomes": True,
        "require_positive_brier_skill": True,
        "maximum_epochs": int(dict(protocol.get("training", {})).get("maximum_epochs", 0)),
    }


def _serializable_fold_report(report: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {"model", "training", "validation_predictions", "validation_row_indices"}
    return _jsonable({key: value for key, value in report.items() if key not in excluded})


def _aggregate_candidate_reports(
    fold_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = list(fold_reports)
    if not rows:
        raise ValueError("candidate has no fold reports")
    return {
        "mean_brier": float(np.mean([float(row["validation_brier"]) for row in rows])),
        "raw_residual_mse": float(
            np.mean([float(row["raw_residual_mse"]) for row in rows])
        ),
        "mean_brier_skill": float(np.mean([float(row["brier_skill"]) for row in rows])),
        "fold_reports": [_serializable_fold_report(row) for row in rows],
        "exact_oracle_improvement_audit": "not_run_in_candidate_selection",
    }


def _validated_fold_report_row_binding(
    report: Mapping[str, Any],
    *,
    dataset: Mapping[str, Any],
    expected_train_paths: np.ndarray,
    expected_validation_paths: np.ndarray,
    expected_validation_rows: np.ndarray,
) -> np.ndarray:
    raw_rows = np.asarray(report.get("validation_row_indices", ()))
    row_count = int(dataset["row_count"])
    if raw_rows.ndim != 1 or not np.issubdtype(
        raw_rows.dtype, np.integer
    ):
        raise RuntimeError("Graph-KBE fold validation row binding is invalid")
    observed_rows = raw_rows.astype(np.int64, copy=False)
    expected_rows = np.asarray(
        expected_validation_rows, dtype=np.int64
    ).reshape(-1)
    if (
        observed_rows.size != np.unique(observed_rows).size
        or np.any(observed_rows < 0)
        or np.any(observed_rows >= row_count)
        or not np.array_equal(observed_rows, expected_rows)
    ):
        raise RuntimeError("Graph-KBE fold validation row binding changed")
    for name, expected in (
        ("train_paths", expected_train_paths),
        ("validation_paths", expected_validation_paths),
    ):
        raw_paths = np.asarray(report.get(name, ()))
        if raw_paths.ndim != 1 or not np.issubdtype(
            raw_paths.dtype, np.integer
        ):
            raise RuntimeError(f"Graph-KBE fold {name} binding is invalid")
        observed_paths = raw_paths.astype(np.int64, copy=False)
        if not np.array_equal(observed_paths, np.asarray(expected)):
            raise RuntimeError(f"Graph-KBE fold {name} binding changed")
    expected_outcomes = np.unique(
        np.asarray(dataset["outcomes"], dtype=np.float64)[expected_rows]
    )
    observed_outcomes = np.asarray(
        report.get("validation_outcomes", ()), dtype=np.float64
    )
    if not np.array_equal(observed_outcomes, expected_outcomes):
        raise RuntimeError("Graph-KBE fold validation outcome binding changed")
    return observed_rows


def _cross_fit_projected_graph_ridge(
    dataset: Mapping[str, Any],
    row_folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    ridge_penalty: float,
    fit_tracker: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    dataset_path_ids = np.asarray(dataset["path_ids"], dtype=np.int64)
    row_count = int(dataset["row_count"])
    predictions = np.full(row_count, np.nan, dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []
    for fold_index, (train_rows, validation_rows) in enumerate(row_folds):
        train_index = np.asarray(train_rows, dtype=np.int64)
        validation_index = np.asarray(validation_rows, dtype=np.int64)
        train_paths = np.unique(dataset_path_ids[train_index])
        validation_paths = np.unique(dataset_path_ids[validation_index])
        if set(train_paths.tolist()) & set(validation_paths.tolist()):
            raise RuntimeError("projected ridge OOF fold has whole-path leakage")
        fit_id = f"ridge/oof/fold={fold_index}"
        if fit_tracker is not None:
            fit_tracker.start(fit_id)
        try:
            ridge = fit_projected_graph_ridge(
                dataset,
                train_paths=train_paths,
                ridge_penalty=float(ridge_penalty),
                dataset_already_validated=True,
            )
            if fit_tracker is not None:
                fit_tracker.complete(fit_id)
        except Exception as error:
            if fit_tracker is not None:
                fit_tracker.fail(fit_id, error)
            raise
        fold_prediction = _validated_probability_vector(
            predict_projected_graph_ridge(
                ridge, dataset, dataset_already_validated=True
            ),
            name=f"projected ridge OOF fold {fold_index}",
            expected_size=row_count,
        )
        if np.any(np.isfinite(predictions[validation_index])):
            raise RuntimeError("projected ridge OOF validation rows overlap")
        predictions[validation_index] = fold_prediction[validation_index]
        fold_reports.append(
            {
                "fold_index": fold_index,
                "train_paths": train_paths.tolist(),
                "validation_paths": validation_paths.tolist(),
                "validation_row_count": int(validation_index.size),
                "model": ridge["model"].to_payload(),
            }
        )
    if np.any(~np.isfinite(predictions)):
        raise RuntimeError("projected ridge OOF prediction vector is incomplete")
    predictions = _validated_probability_vector(
        predictions,
        name="projected ridge aggregated OOF",
        expected_size=row_count,
    )
    payload = {
        "schema": "v15_projected_graph_ridge_oof_v1",
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "ridge_penalty": float(ridge_penalty),
        "fold_count": len(fold_reports),
        "fold_reports": fold_reports,
    }
    payload["oof_identity_sha256"] = canonical_sha256(payload)
    return predictions, payload


def _audit_fold_endpoint_support(
    dataset: Mapping[str, Any],
    row_folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    path_ids = np.asarray(dataset["path_ids"], dtype=np.int64)
    outcomes = np.asarray(dataset["outcomes"], dtype=np.float64)
    if path_ids.shape != outcomes.shape:
        raise ValueError("Graph-KBE endpoint-support arrays are misaligned")
    path_outcome: dict[int, float] = {}
    for path_id in np.unique(path_ids):
        observed = np.unique(outcomes[path_ids == path_id])
        if observed.size != 1 or observed[0] not in (0.0, 1.0):
            raise ValueError("one Graph-KBE path has an inconsistent endpoint outcome")
        path_outcome[int(path_id)] = float(observed[0])
    reports: list[dict[str, Any]] = []
    passed = True
    for fold_index, (train_rows, validation_rows) in enumerate(row_folds):
        train_paths = np.unique(path_ids[np.asarray(train_rows, dtype=np.int64)])
        validation_paths = np.unique(
            path_ids[np.asarray(validation_rows, dtype=np.int64)]
        )
        train_values = np.asarray(
            [path_outcome[int(value)] for value in train_paths], dtype=np.float64
        )
        validation_values = np.asarray(
            [path_outcome[int(value)] for value in validation_paths],
            dtype=np.float64,
        )
        train_supported = bool(np.unique(train_values).size == 2)
        validation_supported = bool(np.unique(validation_values).size == 2)
        passed = bool(passed and train_supported and validation_supported)
        reports.append(
            {
                "fold_index": fold_index,
                "train_path_count": int(train_paths.size),
                "validation_path_count": int(validation_paths.size),
                "train_failure_count": int(np.sum(train_values == 0.0)),
                "train_success_count": int(np.sum(train_values == 1.0)),
                "validation_failure_count": int(
                    np.sum(validation_values == 0.0)
                ),
                "validation_success_count": int(
                    np.sum(validation_values == 1.0)
                ),
                "train_has_both_outcomes": train_supported,
                "validation_has_both_outcomes": validation_supported,
            }
        )
    payload = {
        "schema": "v15_graph_kbe_fold_endpoint_support_v1",
        "passed": passed,
        "fold_count": len(reports),
        "fold_reports": reports,
    }
    payload["identity_sha256"] = canonical_sha256(payload)
    return payload


def estimate_graph_kbe_development_variance(
    *,
    predictions: Mapping[str, Any],
    outcomes: Any,
    path_ids: Any,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Return conservative candidate-max bootstrap SDs for G5 planning."""

    if policy.get("unit") != "whole_path":
        raise ValueError("Graph-KBE variance estimation unit must be whole_path")
    if policy.get("candidate_selection_robustification") != (
        "maximum_sd_across_both_KBE_candidates_within_each_bootstrap"
    ):
        raise ValueError("Graph-KBE candidate-max variance rule is not frozen")
    if policy.get("planning_sd") != (
        "one_sided_95th_percentile_of_bootstrap_max_sd"
    ):
        raise ValueError("Graph-KBE planning-SD quantile rule is not frozen")
    candidates = [str(value) for value in policy.get("candidate_family", [])]
    if candidates != ["G1_KBE_01", "G2_KBE_1"]:
        raise ValueError("Graph-KBE variance candidate family changed")
    replications = int(policy.get("bootstrap_replications", 0))
    seed = int(policy.get("bootstrap_seed", -1))
    if replications <= 0 or seed < 0:
        raise ValueError("Graph-KBE bootstrap budget and seed must be frozen")
    outcome_values = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    path_values = np.asarray(path_ids)
    if path_values.dtype.kind not in "iu":
        raise ValueError("Graph-KBE variance path IDs must be integers")
    path_values = path_values.astype(np.int64, copy=False).reshape(-1)
    if (
        outcome_values.size == 0
        or outcome_values.shape != path_values.shape
        or np.any(~np.isfinite(outcome_values))
        or np.any((outcome_values != 0.0) & (outcome_values != 1.0))
    ):
        raise ValueError("Graph-KBE variance outcome arrays are invalid")
    required_models = {"G0_ENDPOINT", "PROJECTED_RIDGE", *candidates}
    if set(predictions) != required_models:
        raise ValueError("Graph-KBE variance prediction family changed")
    prediction_values = {
        name: np.asarray(value, dtype=np.float64).reshape(-1)
        for name, value in predictions.items()
    }
    for name, values in prediction_values.items():
        if (
            values.shape != outcome_values.shape
            or np.any(~np.isfinite(values))
            or np.any((values < 0.0) | (values > 1.0))
        ):
            raise ValueError(f"Graph-KBE variance prediction {name} is invalid")
    unique_paths = np.unique(path_values)
    if unique_paths.size < 2:
        raise ValueError("Graph-KBE variance requires at least two whole paths")
    path_losses: dict[str, np.ndarray] = {}
    for name, values in prediction_values.items():
        path_losses[name] = np.asarray(
            [
                float(
                    np.mean(
                        (values[path_values == path_id]
                         - outcome_values[path_values == path_id])
                        ** 2
                    )
                )
                for path_id in unique_paths
            ],
            dtype=np.float64,
        )
    paired: dict[str, dict[str, np.ndarray]] = {}
    candidate_reports: dict[str, dict[str, float]] = {}
    for candidate in candidates:
        g5a = path_losses["PROJECTED_RIDGE"] - path_losses[candidate]
        g5b = path_losses["G0_ENDPOINT"] - path_losses[candidate]
        paired[candidate] = {"g5a": g5a, "g5b": g5b}
        candidate_reports[candidate] = {
            "g5a_observed_sd": float(np.std(g5a, ddof=1)),
            "g5b_observed_sd": float(np.std(g5b, ddof=1)),
        }
    rng = np.random.default_rng(seed)
    g5a_bootstrap_max = np.empty(replications, dtype=np.float64)
    g5b_bootstrap_max = np.empty(replications, dtype=np.float64)
    for index in range(replications):
        sample = rng.integers(0, unique_paths.size, size=unique_paths.size)
        g5a_bootstrap_max[index] = max(
            float(np.std(paired[candidate]["g5a"][sample], ddof=1))
            for candidate in candidates
        )
        g5b_bootstrap_max[index] = max(
            float(np.std(paired[candidate]["g5b"][sample], ddof=1))
            for candidate in candidates
        )
    g5a_planning_sd = float(
        np.quantile(g5a_bootstrap_max, 0.95, method="higher")
    )
    g5b_planning_sd = float(
        np.quantile(g5b_bootstrap_max, 0.95, method="higher")
    )
    if not all(
        math.isfinite(value) and value > 0.0
        for value in (g5a_planning_sd, g5b_planning_sd)
    ):
        raise ValueError("Graph-KBE bootstrap planning SD is not positive finite")
    result = {
        "schema": "v15_graph_kbe_development_variance_v1",
        "path_count": int(unique_paths.size),
        "bootstrap_replications": replications,
        "bootstrap_seed": seed,
        "input_sha256": canonical_sha256(
            {
                "predictions": {
                    name: values.tolist()
                    for name, values in sorted(prediction_values.items())
                },
                "outcomes": outcome_values.tolist(),
                "path_ids": path_values.tolist(),
            }
        ),
        "candidate_reports": candidate_reports,
        "g5a_planning_sd": g5a_planning_sd,
        "g5b_planning_sd": g5b_planning_sd,
        "g5a_bootstrap_max_sha256": canonical_sha256(
            g5a_bootstrap_max.tolist()
        ),
        "g5b_bootstrap_max_sha256": canonical_sha256(
            g5b_bootstrap_max.tolist()
        ),
    }
    result["identity_sha256"] = canonical_sha256(result)
    return result


def _required_one_sided_n(
    *,
    sd: float,
    null_margin: float,
    alternative: float,
    alpha: float,
    power: float,
) -> int:
    values = np.asarray(
        [sd, null_margin, alternative, alpha, power], dtype=np.float64
    )
    gap = float(alternative) - float(null_margin)
    if not np.all(np.isfinite(values)) or float(sd) <= 0.0:
        raise ValueError("validation design requires positive finite sd")
    if gap <= 0.0:
        raise ValueError("validation design requires a positive effect gap")
    if not 0.0 < float(alpha) < 0.5 or not 0.5 < float(power) < 1.0:
        raise ValueError("validation design alpha/power are invalid")
    normal = NormalDist()
    z_alpha = normal.inv_cdf(1.0 - float(alpha))
    z_power = normal.inv_cdf(float(power))
    return int(math.ceil(((z_alpha + z_power) * float(sd) / gap) ** 2))


def plan_graph_kbe_validation_size(
    *,
    g5a_path_sd: float,
    g5b_path_sd: float,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    alpha = float(policy.get("one_sided_alpha", np.nan))
    power = float(policy.get("power", np.nan))
    inflation = float(policy.get("inflation", np.nan))
    minimum_n = int(policy.get("minimum_n", 0))
    maximum_n = int(policy.get("maximum_n", 0))
    round_to = int(policy.get("round_to", 0))
    seed_first = int(policy.get("validation_seed_first", -1))
    if (
        not math.isfinite(inflation)
        or inflation < 1.0
        or minimum_n <= 0
        or maximum_n < minimum_n
        or round_to <= 0
        or seed_first < 0
    ):
        raise ValueError("Graph-KBE validation sizing policy is invalid")
    raw_g5a = _required_one_sided_n(
        sd=float(g5a_path_sd),
        null_margin=float(policy.get("g5a_null_margin", np.nan)),
        alternative=float(policy.get("g5a_design_alternative", np.nan)),
        alpha=alpha,
        power=power,
    )
    raw_g5b = _required_one_sided_n(
        sd=float(g5b_path_sd),
        null_margin=float(policy.get("g5b_null_margin", np.nan)),
        alternative=float(policy.get("g5b_design_alternative", np.nan)),
        alpha=alpha,
        power=power,
    )

    def inflated_rounded(value: int) -> int:
        return int(math.ceil(float(value) * inflation / round_to) * round_to)

    g5a_required = inflated_rounded(raw_g5a)
    g5b_required = inflated_rounded(raw_g5b)
    planned = max(minimum_n, g5a_required, g5b_required)
    base = {
        "schema": "v15_graph_kbe_validation_size_plan_v1",
        "g5a_path_sd": float(g5a_path_sd),
        "g5b_path_sd": float(g5b_path_sd),
        "g5a_raw_required_n": raw_g5a,
        "g5b_raw_required_n": raw_g5b,
        "g5a_required_n": g5a_required,
        "g5b_required_n": g5b_required,
        "inflation": inflation,
        "minimum_n": minimum_n,
        "maximum_n": maximum_n,
        "round_to": round_to,
    }
    if planned > maximum_n:
        result = {
            **base,
            "status": "blocked_validation_precision_infeasible",
            "n_rep": None,
            "seed_range": None,
            "seed_values_sha256": None,
        }
    else:
        seeds = list(range(seed_first, seed_first + planned))
        result = {
            **base,
            "status": "validation_size_feasible",
            "n_rep": planned,
            "seed_range": [seeds[0], seeds[-1]],
            "seed_values_sha256": canonical_sha256(seeds),
        }
    result["identity_sha256"] = canonical_sha256(result)
    return result


def evaluate_graph_kbe_validation_gate(
    observed: Mapping[str, Any],
    *,
    policy: Mapping[str, Any],
) -> dict[str, Any]:
    g5a_numeric_names = (
        "graph_kbe_brier_skill",
        "graph_kbe_ece",
        "graph_kbe_calibration_gap",
        "projected_minus_graph_kbe_ci_lower",
    )
    g5a_numeric = {
        name: float(observed.get(name, np.nan)) for name in g5a_numeric_names
    }
    if not all(math.isfinite(value) for value in g5a_numeric.values()):
        raise ValueError("Graph-KBE validation gate contains a nonfinite metric")
    predicates = {
        "graph_kbe_brier_skill_minimum": (
            g5a_numeric["graph_kbe_brier_skill"]
            >= float(policy["minimum_brier_skill"])
        ),
        "graph_kbe_ece_maximum": (
            g5a_numeric["graph_kbe_ece"] <= float(policy["maximum_ece"])
        ),
        "graph_kbe_calibration_gap_maximum": (
            abs(g5a_numeric["graph_kbe_calibration_gap"])
            <= float(policy["maximum_absolute_calibration_gap"])
        ),
        "projected_minus_graph_kbe_ci_lower_strict": (
            g5a_numeric["projected_minus_graph_kbe_ci_lower"]
            > float(policy["g5a_ci_margin"])
        ),
        "validation_look_count_exact": (
            int(observed.get("validation_look_count", -1))
            == int(policy["required_validation_look_count"])
        ),
        "integrity_error_count_zero": (
            int(observed.get("integrity_error_count", -1)) == 0
        ),
    }
    failed = [name for name, passed in predicates.items() if not passed]
    g5a_passed = not failed
    if not g5a_passed:
        return {
            "schema": "v15_graph_kbe_validation_gate_v1",
            "status": "G5A_failed_G5B_not_tested",
            "g5a_passed": False,
            "g5b_tested": False,
            "g5b_passed": False,
            "failed_predicates": failed,
            "predicate_results": predicates,
        }
    g5b_contrast = float(
        observed.get("endpoint_minus_graph_kbe_ci_lower", np.nan)
    )
    if not math.isfinite(g5b_contrast):
        raise ValueError("Graph-KBE validation gate contains a nonfinite metric")
    g5b_passed = g5b_contrast > float(policy["g5b_ci_margin"])
    if not g5b_passed:
        status = "G5A_passed_G5B_failed"
        failed.append("endpoint_minus_graph_kbe_ci_lower_strict")
    else:
        status = "G5A_and_G5B_passed"
    return {
        "schema": "v15_graph_kbe_validation_gate_v1",
        "status": status,
        "g5a_passed": True,
        "g5b_tested": True,
        "g5b_passed": g5b_passed,
        "failed_predicates": failed,
        "predicate_results": predicates,
    }


def preflight_graph_kbe_validation_bank(
    raw_run_dir: str | Path,
    *,
    validation_freeze: Mapping[str, Any],
    expected_freeze_commit: str,
    expected_worker_slots: int,
) -> dict[str, Any]:
    """Rehash the closed validation bank without parsing any outcome NPZ."""

    root = Path(raw_run_dir).resolve()
    manifest_path = root / "sha256_manifest.json"
    manifest = _load_json_object(manifest_path)
    if (
        str(manifest.get("schema_version", ""))
        != "v15_full_state_graph_bank_manifest_v1"
    ):
        raise ValueError("unsupported Graph-KBE validation bank manifest")
    declared = {
        str(name): str(digest).lower()
        for name, digest in dict(manifest.get("files", {})).items()
    }
    if not declared or any(
        not _HEX_64.fullmatch(digest) for digest in declared.values()
    ):
        raise ValueError("Graph-KBE validation bank declares invalid hashes")
    raw_manifest = _load_json_object(root / "raw_path_tape_manifest.json")
    shard_names = {
        PurePosixPath(str(row["relative_path"])).as_posix()
        for row in raw_manifest.get("shards", [])
    }
    required_names = {
        "performance_measurement.json",
        "raw_path_tape_manifest.json",
        "run_metadata.json",
        "seed_manifest.json",
        *shard_names,
    }
    if set(declared) != required_names:
        raise ValueError("Graph-KBE validation bank closed file set changed")
    actual_names = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if actual_names != {*required_names, "sha256_manifest.json"}:
        raise ValueError("Graph-KBE validation bank closed file set changed")
    for relative_name, expected_hash in declared.items():
        relative = PurePosixPath(relative_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Graph-KBE validation bank path escapes root")
        path = (root / Path(*relative.parts)).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Graph-KBE validation bank path escapes root"
            ) from error
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise ValueError(
                f"Graph-KBE validation bank SHA-256 mismatch: {relative_name}"
            )
    if (
        int(raw_manifest.get("n_paths", -1))
        != int(validation_freeze.get("path_count", -2))
        or int(raw_manifest.get("n_shards", -1)) != len(shard_names)
        or len(shard_names) != len(list(raw_manifest.get("shards", [])))
    ):
        raise ValueError("Graph-KBE validation raw manifest changed")
    for row in raw_manifest.get("shards", []):
        relative_name = PurePosixPath(str(row["relative_path"])).as_posix()
        declared_shard_hash = str(row.get("sha256", "")).lower()
        if declared_shard_hash and declared_shard_hash != declared[relative_name]:
            raise ValueError("Graph-KBE validation shard hash binding changed")
    metadata = _load_json_object(root / "run_metadata.json")
    seed_manifest = _load_json_object(root / "seed_manifest.json")
    expected_range = [
        int(validation_freeze.get("base_seed", -1)),
        int(validation_freeze.get("last_seed", -1)),
    ]
    seeds = [int(value) for value in seed_manifest.get("seed_values", [])]
    if (
        str(metadata.get("phase", "")) != "validation"
        or str(metadata.get("evidence_partition", ""))
        != "independent_validation"
        or metadata.get("confirmation_outcomes_used_for_tuning") is not False
        or metadata.get("source_tree_clean") is not True
        or str(metadata.get("source_commit", "")) != str(expected_freeze_commit)
        or int(metadata.get("path_count", -1))
        != int(validation_freeze.get("path_count", -2))
        or [int(value) for value in metadata.get("seed_range", [])]
        != expected_range
        or int(metadata.get("worker_slots", -1))
        != int(expected_worker_slots)
        or int(metadata.get("integrity_error_count", -1)) != 0
    ):
        raise ValueError("Graph-KBE validation run metadata differs from freeze")
    expected_seeds = list(range(expected_range[0], expected_range[1] + 1))
    expected_seed_hash = str(
        validation_freeze.get("validation_seed_values_sha256", "")
    )
    if (
        seeds != expected_seeds
        or str(seed_manifest.get("seed_values_sha256", ""))
        != expected_seed_hash
        or canonical_sha256(seeds) != expected_seed_hash
        or str(metadata.get("seed_manifest_sha256", ""))
        != expected_seed_hash
    ):
        raise ValueError("Graph-KBE validation seed manifest differs from freeze")
    audit = {
        "schema": "v15_graph_kbe_validation_bank_preflight_v1",
        "status": "validation_bank_hash_preflight_passed",
        "freeze_commit": str(expected_freeze_commit),
        "path_count": int(metadata["path_count"]),
        "seed_range": expected_range,
        "worker_slots": int(metadata["worker_slots"]),
        "integrity_error_count": 0,
        "verified_file_count": len(declared),
        "manifest_sha256": _file_sha256(manifest_path),
        "run_metadata_sha256": declared["run_metadata.json"],
        "raw_path_tape_manifest_sha256": declared[
            "raw_path_tape_manifest.json"
        ],
        "seed_manifest_sha256": declared["seed_manifest.json"],
        "scientific_result_sha256": str(
            metadata.get("scientific_result_sha256", "")
        ),
        "outcome_bytes_parsed": False,
    }
    audit["input_identity_sha256"] = canonical_sha256(audit)
    return audit


def open_graph_kbe_validation_look(
    output_dir: str | Path,
    *,
    validation_freeze: Mapping[str, Any],
    input_audit: Mapping[str, Any],
    source_commit: str,
) -> dict[str, Any]:
    """Durably consume the single validation look before outcome parsing."""

    target = Path(output_dir).resolve()
    if target.exists():
        raise FileExistsError(
            f"Graph-KBE validation look already started: {target}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir()
    ledger_path = target / "validation_look_ledger.json"
    payload = {
        "schema": "v15_graph_kbe_validation_look_ledger_v1",
        "status": "validation_look_started",
        "validation_look_count": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": str(source_commit),
        "validation_path_count": int(validation_freeze["path_count"]),
        "validation_freeze_sha256": canonical_sha256(validation_freeze),
        "input_identity_sha256": str(input_audit["input_identity_sha256"]),
        "fit_or_recalibrate_on_validation": False,
        "rerun_permitted": False,
    }
    receipt = _new_exclusive_write_receipt(ledger_path, payload)
    _write_json_exclusive(ledger_path, payload, receipt=receipt)
    if not _receipt_confirms_durable(ledger_path, receipt):
        raise RuntimeError("Graph-KBE validation look ledger is not durable")
    return {
        **payload,
        "ledger_sha256": _file_sha256(ledger_path),
    }


def _one_sided_paired_path_lower_interval(
    contributions: Any,
    path_ids: Any,
    *,
    confidence_level: float,
) -> dict[str, Any]:
    from scipy.stats import t as student_t

    values = np.asarray(contributions, dtype=np.float64).reshape(-1)
    clusters = np.asarray(path_ids, dtype=np.str_).reshape(-1)
    confidence = float(confidence_level)
    if (
        values.size == 0
        or values.size != clusters.size
        or not np.all(np.isfinite(values))
        or not 0.0 < confidence < 1.0
    ):
        raise ValueError("Graph-KBE paired validation inputs are invalid")
    unique = np.unique(clusters)
    if unique.size <= 1:
        raise ValueError(
            "Graph-KBE paired validation requires independent paths"
        )
    path_means = np.asarray(
        [float(np.mean(values[clusters == cluster])) for cluster in unique],
        dtype=np.float64,
    )
    estimate = float(np.mean(path_means))
    standard_error = float(
        np.std(path_means, ddof=1) / math.sqrt(unique.size)
    )
    critical = float(student_t.ppf(confidence, df=unique.size - 1))
    return {
        "estimate": estimate,
        "cluster_standard_error": standard_error,
        "ci_lower": float(estimate - critical * standard_error),
        "confidence_level": confidence,
        "interval_sides": "lower",
        "n_independent_path_clusters": int(unique.size),
        "cluster_contribution": "mean_paired_brier_difference_within_path",
    }


def evaluate_graph_kbe_validation_predictions(
    *,
    outcomes: Any,
    path_ids: Any,
    graph_kbe_predictions: Any,
    projected_predictions: Any,
    endpoint_predictions: Any,
    training_climatology: float,
    policy: Mapping[str, Any],
    validation_look_count: int,
    integrity_error_count: int,
) -> dict[str, Any]:
    """Evaluate frozen predictions with the preregistered fixed sequence."""

    from .main_strict_state_model import path_balanced_binary_metrics

    targets = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    clusters = np.asarray(path_ids, dtype=np.str_).reshape(-1)
    graph = np.asarray(graph_kbe_predictions, dtype=np.float64).reshape(-1)
    projected = np.asarray(projected_predictions, dtype=np.float64).reshape(-1)
    endpoint = np.asarray(endpoint_predictions, dtype=np.float64).reshape(-1)
    if (
        targets.size == 0
        or any(
            value.size != targets.size
            for value in (clusters, graph, projected, endpoint)
        )
        or not all(
            np.all(np.isfinite(value))
            for value in (targets, graph, projected, endpoint)
        )
        or np.any((targets != 0.0) & (targets != 1.0))
        or any(
            np.any((value < 0.0) | (value > 1.0))
            for value in (graph, projected, endpoint)
        )
    ):
        raise ValueError("Graph-KBE validation predictions are invalid")
    graph_metrics = path_balanced_binary_metrics(
        targets,
        graph,
        clusters,
        reference_probability=float(training_climatology),
    )
    projected_interval = _one_sided_paired_path_lower_interval(
        (targets - projected) ** 2 - (targets - graph) ** 2,
        clusters,
        confidence_level=float(policy["one_sided_confidence_level"]),
    )
    observed = {
        "graph_kbe_brier_skill": graph_metrics["brier_skill_vs_reference"],
        "graph_kbe_ece": graph_metrics["ece"],
        "graph_kbe_calibration_gap": graph_metrics["calibration_gap"],
        "projected_minus_graph_kbe_ci_lower": projected_interval["ci_lower"],
        "validation_look_count": int(validation_look_count),
        "integrity_error_count": int(integrity_error_count),
    }
    g5a_passed = (
        float(observed["graph_kbe_brier_skill"])
        >= float(policy["minimum_brier_skill"])
        and float(observed["graph_kbe_ece"])
        <= float(policy["maximum_ece"])
        and abs(float(observed["graph_kbe_calibration_gap"]))
        <= float(policy["maximum_absolute_calibration_gap"])
        and float(observed["projected_minus_graph_kbe_ci_lower"])
        > float(policy["g5a_ci_margin"])
        and int(observed["validation_look_count"])
        == int(policy["required_validation_look_count"])
        and int(observed["integrity_error_count"]) == 0
    )
    endpoint_interval = None
    if g5a_passed:
        endpoint_interval = _one_sided_paired_path_lower_interval(
            (targets - endpoint) ** 2 - (targets - graph) ** 2,
            clusters,
            confidence_level=float(policy["one_sided_confidence_level"]),
        )
        observed["endpoint_minus_graph_kbe_ci_lower"] = endpoint_interval[
            "ci_lower"
        ]
        gate = evaluate_graph_kbe_validation_gate(observed, policy=policy)
    else:
        gate = evaluate_graph_kbe_validation_gate(observed, policy=policy)
    return {
        "schema": "v15_graph_kbe_validation_evaluation_v1",
        "graph_kbe_metrics": graph_metrics,
        "projected_minus_graph_kbe": projected_interval,
        "endpoint_minus_graph_kbe": endpoint_interval,
        "validation_look_count": int(validation_look_count),
        "integrity_error_count": int(integrity_error_count),
        "gate": gate,
    }


def _independent_path_brier_contrast(
    *,
    outcomes: Any,
    path_ids: Any,
    comparator_predictions: Any,
    candidate_predictions: Any,
    confidence_level: float,
) -> dict[str, Any]:
    """Recompute a path-balanced Brier contrast without the G5 gate helpers."""

    from scipy.stats import t as student_t

    targets = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    clusters = np.asarray(path_ids, dtype=np.str_).reshape(-1)
    comparator = np.asarray(
        comparator_predictions, dtype=np.float64
    ).reshape(-1)
    candidate = np.asarray(candidate_predictions, dtype=np.float64).reshape(-1)
    confidence = float(confidence_level)
    if (
        targets.size == 0
        or any(
            value.size != targets.size
            for value in (clusters, comparator, candidate)
        )
        or not all(
            np.all(np.isfinite(value))
            for value in (targets, comparator, candidate)
        )
        or np.any((targets != 0.0) & (targets != 1.0))
        or any(
            np.any((value < 0.0) | (value > 1.0))
            for value in (comparator, candidate)
        )
        or not 0.0 < confidence < 1.0
    ):
        raise ValueError("Graph-KBE post-G5 diagnostic inputs are invalid")
    unique, inverse = np.unique(clusters, return_inverse=True)
    if unique.size <= 1:
        raise ValueError(
            "Graph-KBE post-G5 diagnostic requires independent paths"
        )
    counts = np.bincount(inverse, minlength=unique.size).astype(np.float64)
    if np.any(counts <= 0.0):
        raise RuntimeError("Graph-KBE post-G5 path aggregation is incomplete")
    comparator_loss = (targets - comparator) ** 2
    candidate_loss = (targets - candidate) ** 2
    comparator_path = (
        np.bincount(
            inverse,
            weights=comparator_loss,
            minlength=unique.size,
        )
        / counts
    )
    candidate_path = (
        np.bincount(
            inverse,
            weights=candidate_loss,
            minlength=unique.size,
        )
        / counts
    )
    contributions = comparator_path - candidate_path
    estimate = float(np.mean(contributions))
    path_sd = float(np.std(contributions, ddof=1))
    standard_error = float(path_sd / math.sqrt(unique.size))
    critical = float(student_t.ppf(confidence, df=unique.size - 1))
    return {
        "estimate": estimate,
        "path_standard_deviation": path_sd,
        "cluster_standard_error": standard_error,
        "ci_lower": float(estimate - critical * standard_error),
        "confidence_level": confidence,
        "n_independent_path_clusters": int(unique.size),
        "comparator_path_balanced_brier": float(np.mean(comparator_path)),
        "candidate_path_balanced_brier": float(np.mean(candidate_path)),
        "positive_path_fraction": float(np.mean(contributions > 0.0)),
        "cluster_contribution": "mean_paired_brier_difference_within_path",
    }


def diagnose_graph_kbe_g5_target_alignment(
    *,
    development_outcomes: Any,
    development_path_ids: Any,
    development_selected_predictions: Any,
    development_projected_predictions: Any,
    validation_outcomes: Any,
    validation_path_ids: Any,
    validation_graph_predictions: Any,
    validation_projected_predictions: Any,
    planning_sd: float,
    design_alternative: float,
    null_margin: float,
    one_sided_confidence_level: float,
) -> dict[str, Any]:
    """Classify a blocked G5A result without fitting or opening G5B."""

    planned = float(planning_sd)
    alternative = float(design_alternative)
    margin = float(null_margin)
    if (
        not all(math.isfinite(value) for value in (planned, alternative, margin))
        or planned <= 0.0
        or alternative <= margin
        or margin < 0.0
    ):
        raise ValueError("Graph-KBE post-G5 design contract is invalid")
    development = _independent_path_brier_contrast(
        outcomes=development_outcomes,
        path_ids=development_path_ids,
        comparator_predictions=development_projected_predictions,
        candidate_predictions=development_selected_predictions,
        confidence_level=one_sided_confidence_level,
    )
    validation = _independent_path_brier_contrast(
        outcomes=validation_outcomes,
        path_ids=validation_path_ids,
        comparator_predictions=validation_projected_predictions,
        candidate_predictions=validation_graph_predictions,
        confidence_level=one_sided_confidence_level,
    )
    alignment_predicates = {
        "point_estimate_positive": development["estimate"] > 0.0,
        "point_estimate_supports_design_alternative": (
            development["estimate"] >= alternative
        ),
        "ci_lower_positive": development["ci_lower"] > 0.0,
    }
    alignment_passed = all(alignment_predicates.values())
    development_gate = {
        "status": (
            "development_target_aligned"
            if alignment_passed
            else "blocked_development_target_misalignment"
        ),
        **alignment_predicates,
        "applies_to_new_preregistration_only": True,
    }
    realized_sd = float(validation["path_standard_deviation"])
    precision_met = realized_sd <= planned
    precision = {
        "status": (
            "precision_met_or_exceeded_plan"
            if precision_met
            else "realized_variance_exceeded_plan"
        ),
        "planning_path_standard_deviation": planned,
        "realized_path_standard_deviation": realized_sd,
        "realized_to_planning_sd_ratio": float(realized_sd / planned),
    }
    validation_failed = float(validation["ci_lower"]) <= margin
    if validation_failed and not alignment_passed:
        status = (
            "target_misalignment_not_precision_failure"
            if precision_met
            else "target_misalignment_with_precision_shortfall"
        )
    elif validation_failed:
        status = "development_aligned_but_validation_failed"
    else:
        status = "validation_target_supported"
    payload = {
        "schema": "v15_graph_kbe_g5_target_alignment_diagnostic_v1",
        "status": status,
        "development": development,
        "validation": validation,
        "development_alignment_gate": development_gate,
        "validation_precision": precision,
        "design_alternative": alternative,
        "null_margin": margin,
        "validation_endpoint_contrast_evaluated": False,
        "fit_reexecution_count": 0,
        "second_look_allowed": False,
        "oa10_open_allowed": False,
        "new_preregistration_required": True,
        "new_validation_seed_namespace_required": True,
    }
    payload["diagnostic_identity_sha256"] = canonical_sha256(payload)
    return payload


def preflight_graph_kbe_development_model(
    development_model_dir: str | Path,
    *,
    validation_freeze: Mapping[str, Any],
) -> dict[str, Any]:
    """Rehash the frozen G3 model set without reading validation outcomes."""

    root = Path(development_model_dir).resolve()
    manifest_path = root / "sha256_manifest.json"
    expected_manifest_sha = str(
        validation_freeze.get("source_final_manifest_sha256", "")
    )
    observed_manifest_sha = _file_sha256(manifest_path)
    if observed_manifest_sha != expected_manifest_sha:
        raise ValueError("Graph-KBE frozen development manifest SHA-256 changed")
    manifest = _load_json_object(manifest_path)
    declared = {
        str(name): str(digest).lower()
        for name, digest in dict(manifest.get("files", {})).items()
    }
    if not declared or any(
        not _HEX_64.fullmatch(value) for value in declared.values()
    ):
        raise ValueError("Graph-KBE frozen development file hashes are invalid")
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if actual != {*declared, "sha256_manifest.json"}:
        raise ValueError("Graph-KBE frozen development closed file set changed")
    for relative_name, expected_hash in declared.items():
        relative = PurePosixPath(relative_name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Graph-KBE frozen development path escapes root")
        path = (root / Path(*relative.parts)).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                "Graph-KBE frozen development path escapes root"
            ) from error
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise ValueError(
                f"Graph-KBE frozen development SHA-256 mismatch: {relative_name}"
            )
    selection = dict(manifest.get("selection", {}))
    if (
        str(manifest.get("status", ""))
        != "development_model_selected_and_fitted"
        or str(selection.get("selected_candidate", ""))
        != str(validation_freeze.get("selected_candidate", ""))
        or selection.get("development_gate_passed") is not True
        or selection.get("validation_bank_allowed") is not True
        or manifest.get("confirmation_outcomes_used") is not False
    ):
        raise ValueError("Graph-KBE frozen development decision changed")
    audit = {
        "schema": "v15_graph_kbe_development_model_preflight_v1",
        "status": "development_model_preflight_passed",
        "manifest_sha256": observed_manifest_sha,
        "verified_file_count": len(declared),
        "selected_candidate": str(selection["selected_candidate"]),
        "training_data_provenance_sha256": canonical_sha256(
            manifest["training_data_provenance"]
        ),
        "validation_outcomes_parsed": False,
    }
    audit["model_identity_sha256"] = canonical_sha256(audit)
    return {**audit, "manifest": manifest}


def _materialize_graph_kbe_validation_dataset(
    *,
    raw_run_dir: str | Path,
    output_dir: str | Path,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    input_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Parse validation outcomes only after the durable look ledger exists."""

    raw_root = Path(raw_run_dir).resolve()
    output = Path(output_dir).resolve()
    if not (output.parent / "validation_look_ledger.json").is_file():
        raise RuntimeError(
            "Graph-KBE validation outcomes cannot precede the look ledger"
        )
    raw_manifest = _load_json_object(raw_root / "raw_path_tape_manifest.json")
    raw_metadata = _load_json_object(raw_root / "run_metadata.json")
    shards = []
    for row in raw_manifest.get("shards", []):
        shard = dict(row)
        shard["path"] = str(
            raw_root / Path(*PurePosixPath(str(shard["relative_path"])).parts)
        )
        shards.append(shard)
    path_tapes = {
        "storage": "npz_shards",
        "shards": shards,
        "n_paths": int(raw_manifest["n_paths"]),
    }
    dataset = materialize_full_state_kbe_dataset(
        path_tapes,
        expected_rows_per_path=int(protocol["row_sampling"]["rows_per_path"]),
        source_commit=str(raw_metadata["source_commit"]),
        source_data_identity=str(raw_metadata["scientific_result_sha256"]),
    )
    freeze = dict(protocol["validation_freeze"])
    if (
        int(dataset.get("path_count", -1)) != int(freeze["path_count"])
        or str(dataset.get("source_commit", ""))
        != str(git_identity["source_commit"])
    ):
        raise ValueError("Graph-KBE validation materialization changed identity")
    materialization = dict(protocol["materialization"])
    manifest = save_full_state_kbe_dataset(
        dataset,
        output,
        graph_shard_size=int(materialization["graph_shard_size"]),
        provenance={
            "analysis_source_commit": str(git_identity["source_commit"]),
            "raw_freeze_sha256": str(input_audit["input_identity_sha256"]),
            "validation_freeze_sha256": canonical_sha256(freeze),
            "raw_manifest_sha256": str(input_audit["manifest_sha256"]),
        },
        dataset_already_validated=True,
        artifact_schema=str(materialization["artifact_schema"]),
    )
    return {"dataset": dataset, "manifest": manifest}


def _load_frozen_projected_ridge(
    development_model_dir: str | Path,
    *,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    from .main_strict_state_model import RidgeProbabilityModel

    root = Path(development_model_dir).resolve()
    relative_name = str(manifest.get("projected_ridge_file", ""))
    declared = dict(manifest.get("files", {}))
    if relative_name not in declared:
        raise ValueError("Graph-KBE frozen projected ridge is undeclared")
    path = root / Path(*PurePosixPath(relative_name).parts)
    if _file_sha256(path) != str(declared[relative_name]):
        raise ValueError("Graph-KBE frozen projected ridge SHA-256 changed")
    payload = _load_json_object(path)
    if (
        str(payload.get("schema", "")) != "v15_projected_graph_ridge_v1"
        or str(payload.get("dataset_sha256", ""))
        != str(dict(manifest["training_data_provenance"])["dataset_sha256"])
    ):
        raise ValueError("Graph-KBE frozen projected ridge identity changed")
    return {
        **payload,
        "model": RidgeProbabilityModel.from_payload(payload["model"]),
    }


def _graph_kbe_validation_policy(
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    gates = dict(protocol["gates"])
    g5a = dict(gates["G5A"])
    g5b = dict(gates["G5B"])
    design = dict(protocol["validation_design"])
    return {
        "minimum_brier_skill": float(g5a["minimum_brier_skill"]),
        "maximum_ece": float(g5a["maximum_ece"]),
        "maximum_absolute_calibration_gap": float(
            g5a["maximum_absolute_calibration_gap"]
        ),
        "g5a_ci_margin": float(
            g5a["projected_minus_graph_kbe_ci_lower_strictly_above"]
        ),
        "g5b_ci_margin": float(
            g5b["endpoint_minus_graph_kbe_ci_lower_strictly_above"]
        ),
        "required_validation_look_count": int(design["outcome_look_count"]),
        "one_sided_confidence_level": float(
            1.0 - float(design["one_sided_alpha"])
        ),
    }


def run_graph_kbe_frozen_validation_one_look(
    *,
    raw_run_dir: str | Path,
    development_model_dir: str | Path,
    output_dir: str | Path,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Consume exactly one validation look with frozen models and no fitting."""

    if (
        git_identity.get("source_tree_clean") is not True
        or not _HEX_40.fullmatch(str(git_identity.get("source_commit", "")))
    ):
        raise ValueError("formal G5 validation requires a clean freeze commit")
    freeze = dict(protocol["validation_freeze"])
    source_commit = str(git_identity["source_commit"])
    input_audit = preflight_graph_kbe_validation_bank(
        raw_run_dir,
        validation_freeze=freeze,
        expected_freeze_commit=source_commit,
        expected_worker_slots=int(
            dict(protocol["runtime_pilot"])["selected_worker_slots"]
        ),
    )
    model_preflight = preflight_graph_kbe_development_model(
        development_model_dir,
        validation_freeze=freeze,
    )
    development_manifest = dict(model_preflight["manifest"])
    target = Path(output_dir).resolve()
    look = open_graph_kbe_validation_look(
        target,
        validation_freeze=freeze,
        input_audit=input_audit,
        source_commit=source_commit,
    )
    try:
        _write_json_atomic(target / "validation_input_preflight.json", input_audit)
        model_audit = {
            name: value
            for name, value in model_preflight.items()
            if name != "manifest"
        }
        _write_json_atomic(
            target / "development_model_preflight.json", model_audit
        )
        materialized = _materialize_graph_kbe_validation_dataset(
            raw_run_dir=raw_run_dir,
            output_dir=target / "materialized_dataset",
            protocol=protocol,
            git_identity=git_identity,
            input_audit=input_audit,
        )
        dataset = materialized["dataset"]
        training_provenance = dict(
            development_manifest["training_data_provenance"]
        )
        selected_models = load_verified_graph_ensemble(
            Path(development_model_dir) / "selected_ensemble",
            development_manifest["selected_ensemble_files"],
            device=str(device),
            expected_training_data_provenance=training_provenance,
        )
        endpoint_models = load_verified_graph_ensemble(
            Path(development_model_dir) / "endpoint_ensemble",
            development_manifest["endpoint_ensemble_files"],
            device=str(device),
            expected_training_data_provenance=training_provenance,
        )
        projected_ridge = _load_frozen_projected_ridge(
            development_model_dir,
            manifest=development_manifest,
        )
        batch_paths = int(dict(protocol["training"])["batch_paths"])
        graph_predictions = predict_graph_ensemble(
            selected_models,
            dataset,
            batch_paths=batch_paths,
            device=str(device),
            dataset_already_validated=True,
        )
        projected_predictions = predict_projected_graph_ridge(
            projected_ridge,
            dataset,
            dataset_already_validated=True,
        )
        endpoint_predictions = predict_graph_ensemble(
            endpoint_models,
            dataset,
            batch_paths=batch_paths,
            device=str(device),
            dataset_already_validated=True,
        )
        outcomes = np.asarray(dataset["outcomes"], dtype=np.float64)
        path_ids = np.asarray(dataset["path_ids"], dtype=np.int64)
        predictions_path = target / "validation_predictions.npz"
        _write_npz_atomic(
            predictions_path,
            outcomes=outcomes,
            path_ids=path_ids,
            graph_kbe_predictions=graph_predictions,
            projected_predictions=projected_predictions,
            endpoint_predictions=endpoint_predictions,
        )
        policy = _graph_kbe_validation_policy(protocol)
        evaluation = evaluate_graph_kbe_validation_predictions(
            outcomes=outcomes,
            path_ids=path_ids,
            graph_kbe_predictions=graph_predictions,
            projected_predictions=projected_predictions,
            endpoint_predictions=endpoint_predictions,
            training_climatology=float(freeze["training_climatology"]),
            policy=policy,
            validation_look_count=int(look["validation_look_count"]),
            integrity_error_count=int(input_audit["integrity_error_count"]),
        )
        _write_json_atomic(target / "validation_evaluation.json", evaluation)
        terminal = {
            "schema": "v15_graph_kbe_validation_terminal_v1",
            "status": "formal_G5_validation_complete",
            "source_commit": source_commit,
            "validation_look_count": 1,
            "fit_reexecution_count": 0,
            "input_identity_sha256": str(
                input_audit["input_identity_sha256"]
            ),
            "model_identity_sha256": str(
                model_preflight["model_identity_sha256"]
            ),
            "dataset_manifest_sha256": str(
                materialized["manifest"]["dataset_manifest_sha256"]
            ),
            "predictions_sha256": _file_sha256(predictions_path),
            "evaluation_sha256": _file_sha256(
                target / "validation_evaluation.json"
            ),
            "gate": evaluation["gate"],
            "confirmation_outcomes_used": False,
            "oa10_open_allowed": bool(
                evaluation["gate"]["status"] == "G5A_and_G5B_passed"
            ),
        }
        _write_json_atomic(target / "validation_terminal.json", terminal)
        evidence_names = (
            "validation_look_ledger.json",
            "validation_input_preflight.json",
            "development_model_preflight.json",
            "validation_predictions.npz",
            "validation_evaluation.json",
            "validation_terminal.json",
        )
        files = {
            name: _file_sha256(target / name) for name in evidence_names
        }
        result = {
            **terminal,
            "files": files,
            "materialized_dataset_manifest_sha256": str(
                materialized["manifest"]["dataset_manifest_sha256"]
            ),
        }
        _write_json_atomic(target / "sha256_manifest.json", result)
        return result
    except Exception as error:
        failure_path = target / "validation_terminal_failure.json"
        if not failure_path.exists():
            _write_json_exclusive(
                failure_path,
                {
                    "schema": "v15_graph_kbe_validation_terminal_failure_v1",
                    "status": "formal_G5_validation_failed_no_rerun",
                    "source_commit": source_commit,
                    "validation_look_count": 1,
                    "fit_reexecution_count": 0,
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "rerun_permitted": False,
                },
            )
        raise


def verify_graph_kbe_frozen_validation_result(
    output_dir: str | Path,
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Independently rehash and recompute G5 without fitting any model."""

    root = Path(output_dir).resolve()
    manifest = _load_json_object(root / "sha256_manifest.json")
    files = {
        str(name): str(digest).lower()
        for name, digest in dict(manifest.get("files", {})).items()
    }
    expected_names = {
        "validation_look_ledger.json",
        "validation_input_preflight.json",
        "development_model_preflight.json",
        "validation_predictions.npz",
        "validation_evaluation.json",
        "validation_terminal.json",
    }
    if set(files) != expected_names:
        raise ValueError("Graph-KBE G5 result closed file set changed")
    for relative_name, expected_hash in files.items():
        path = root / relative_name
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise ValueError(
                f"Graph-KBE G5 result SHA-256 mismatch: {relative_name}"
            )
    look = _load_json_object(root / "validation_look_ledger.json")
    terminal = _load_json_object(root / "validation_terminal.json")
    stored = _load_json_object(root / "validation_evaluation.json")
    if (
        int(look.get("validation_look_count", -1)) != 1
        or int(terminal.get("validation_look_count", -1)) != 1
        or int(terminal.get("fit_reexecution_count", -1)) != 0
        or str(terminal.get("status", ""))
        != "formal_G5_validation_complete"
    ):
        raise ValueError("Graph-KBE G5 terminal contract changed")
    with np.load(
        root / "validation_predictions.npz", allow_pickle=False
    ) as source:
        expected_arrays = {
            "outcomes",
            "path_ids",
            "graph_kbe_predictions",
            "projected_predictions",
            "endpoint_predictions",
        }
        if set(source.files) != expected_arrays:
            raise ValueError("Graph-KBE G5 prediction array set changed")
        arrays = {name: source[name] for name in source.files}
    recomputed = evaluate_graph_kbe_validation_predictions(
        outcomes=arrays["outcomes"],
        path_ids=arrays["path_ids"],
        graph_kbe_predictions=arrays["graph_kbe_predictions"],
        projected_predictions=arrays["projected_predictions"],
        endpoint_predictions=arrays["endpoint_predictions"],
        training_climatology=float(
            dict(protocol["validation_freeze"])["training_climatology"]
        ),
        policy=_graph_kbe_validation_policy(protocol),
        validation_look_count=1,
        integrity_error_count=0,
    )
    if canonical_sha256(recomputed) != canonical_sha256(stored):
        raise ValueError("Graph-KBE G5 independent metric recomputation changed")
    if canonical_sha256(recomputed["gate"]) != canonical_sha256(
        terminal["gate"]
    ):
        raise ValueError("Graph-KBE G5 independent gate recomputation changed")
    return {
        "schema": "v15_graph_kbe_validation_verification_v1",
        "status": "independent_no_fit_verification_passed",
        "validation_look_count": 1,
        "fit_reexecution_count": 0,
        "result_manifest_sha256": _file_sha256(
            root / "sha256_manifest.json"
        ),
        "evaluation_sha256": files["validation_evaluation.json"],
        "gate": recomputed["gate"],
    }


def audit_graph_kbe_g5_post_result(
    output_dir: str | Path,
    development_model_dir: str | Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate and diagnose a terminal blocked G5 result without fitting."""

    evidence = dict(protocol.get("g5_one_look_validation_evidence", {}))
    if (
        str(evidence.get("status", "")) != "G5A_failed_G5B_not_tested"
        or evidence.get("second_look_allowed") is not False
        or evidence.get("oa10_open_allowed") is not False
        or not _HEX_40.fullmatch(str(evidence.get("source_commit", "")))
    ):
        raise ValueError("Graph-KBE post-G5 evidence contract is ineligible")
    root = Path(output_dir).resolve()
    result_manifest_path = root / "sha256_manifest.json"
    if _file_sha256(result_manifest_path) != str(
        evidence.get("result_manifest_sha256", "")
    ):
        raise ValueError("Graph-KBE post-G5 result manifest changed")
    verification = verify_graph_kbe_frozen_validation_result(
        root,
        protocol=protocol,
    )
    if (
        str(verification["status"])
        != "independent_no_fit_verification_passed"
        or str(dict(verification["gate"])["status"])
        != "G5A_failed_G5B_not_tested"
    ):
        raise ValueError("Graph-KBE post-G5 verifier status changed")
    stored_evaluation = _load_json_object(
        root / "validation_evaluation.json"
    )
    if (
        stored_evaluation.get("endpoint_minus_graph_kbe") is not None
        or dict(stored_evaluation.get("gate", {})).get("g5b_tested") is not False
    ):
        raise ValueError("Graph-KBE post-G5 fixed sequence was not preserved")

    g4 = dict(protocol.get("g4_validation_design_evidence", {}))
    freeze = dict(protocol.get("validation_freeze", {}))
    selected_candidate = str(freeze.get("selected_candidate", ""))
    candidate_reports = dict(g4.get("candidate_reports", {}))
    if selected_candidate not in candidate_reports:
        raise ValueError("Graph-KBE post-G5 selected candidate is undeclared")
    oof_relative = PurePosixPath(str(g4.get("source_oof_path", "")))
    if oof_relative.name != "cross_fitted_predictions.npz":
        raise ValueError("Graph-KBE post-G5 OOF path changed")
    oof_path = Path(development_model_dir).resolve() / oof_relative.name
    if _file_sha256(oof_path) != str(g4.get("source_oof_sha256", "")):
        raise ValueError("Graph-KBE post-G5 OOF SHA-256 changed")
    with np.load(oof_path, allow_pickle=False) as source:
        required_development_arrays = {
            "outcomes",
            "path_ids",
            "PROJECTED_RIDGE",
            selected_candidate,
        }
        if not required_development_arrays.issubset(set(source.files)):
            raise ValueError("Graph-KBE post-G5 OOF array set changed")
        development_arrays = {
            "outcomes": source["outcomes"],
            "path_ids": source["path_ids"],
            "projected": source["PROJECTED_RIDGE"],
            "selected": source[selected_candidate],
        }
    with np.load(
        root / "validation_predictions.npz", allow_pickle=False
    ) as source:
        expected_validation_arrays = {
            "outcomes",
            "path_ids",
            "graph_kbe_predictions",
            "projected_predictions",
            "endpoint_predictions",
        }
        if set(source.files) != expected_validation_arrays:
            raise ValueError("Graph-KBE post-G5 prediction array set changed")
        validation_arrays = {
            "outcomes": source["outcomes"],
            "path_ids": source["path_ids"],
            "graph": source["graph_kbe_predictions"],
            "projected": source["projected_predictions"],
        }
    design = dict(protocol.get("validation_design", {}))
    diagnostic = diagnose_graph_kbe_g5_target_alignment(
        development_outcomes=development_arrays["outcomes"],
        development_path_ids=development_arrays["path_ids"],
        development_selected_predictions=development_arrays["selected"],
        development_projected_predictions=development_arrays["projected"],
        validation_outcomes=validation_arrays["outcomes"],
        validation_path_ids=validation_arrays["path_ids"],
        validation_graph_predictions=validation_arrays["graph"],
        validation_projected_predictions=validation_arrays["projected"],
        planning_sd=float(g4["g5a_planning_sd"]),
        design_alternative=float(design["g5a_design_alternative"]),
        null_margin=float(design["g5a_null_margin"]),
        one_sided_confidence_level=float(
            1.0 - float(design["one_sided_alpha"])
        ),
    )
    expected_development_sd = float(
        dict(candidate_reports[selected_candidate])["g5a_observed_sd"]
    )
    stored_contrast = dict(
        stored_evaluation.get("projected_minus_graph_kbe", {})
    )
    numeric_checks = (
        (
            diagnostic["development"]["path_standard_deviation"],
            expected_development_sd,
        ),
        (
            diagnostic["validation"]["estimate"],
            stored_contrast.get("estimate"),
        ),
        (
            diagnostic["validation"]["cluster_standard_error"],
            stored_contrast.get("cluster_standard_error"),
        ),
        (
            diagnostic["validation"]["ci_lower"],
            stored_contrast.get("ci_lower"),
        ),
        (
            diagnostic["validation"]["candidate_path_balanced_brier"],
            dict(stored_evaluation.get("graph_kbe_metrics", {})).get("brier"),
        ),
    )
    if any(
        expected is None
        or not math.isclose(
            float(observed),
            float(expected),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        for observed, expected in numeric_checks
    ):
        raise ValueError("Graph-KBE post-G5 independent recomputation changed")
    result = {
        key: value
        for key, value in diagnostic.items()
        if key != "diagnostic_identity_sha256"
    }
    result.update(
        {
            "source_commit": str(evidence["source_commit"]),
            "selected_candidate": selected_candidate,
            "development_oof_sha256": _file_sha256(oof_path),
            "result_manifest_sha256": _file_sha256(result_manifest_path),
            "evaluation_sha256": str(verification["evaluation_sha256"]),
            "independent_verifier_status": str(verification["status"]),
            "validation_look_count": int(
                verification["validation_look_count"]
            ),
        }
    )
    result["diagnostic_identity_sha256"] = canonical_sha256(result)
    return result


def _write_npz_atomic(path: Path, **arrays: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


_GRAPH_COLLECTIONS = (
    "current_graphs",
    "successor_graphs",
    "interface_pre_graphs",
    "interface_post_graphs",
)


def _pack_graph_chunk(
    graphs: Sequence[FullStateGraph],
    *,
    validate_graphs: bool = True,
) -> dict[str, np.ndarray]:
    values = tuple(graphs)
    if not values:
        raise ValueError("graph artifact chunks must be nonempty")
    if validate_graphs:
        for graph in values:
            validate_full_state_graph(graph)
    node_counts = np.asarray(
        [graph.node_type.size for graph in values], dtype=np.int64
    )
    edge_counts = np.asarray(
        [graph.edge_type.size for graph in values], dtype=np.int64
    )
    node_offsets = np.r_[0, np.cumsum(node_counts, dtype=np.int64)]
    edge_offsets = np.r_[0, np.cumsum(edge_counts, dtype=np.int64)]

    def concat_nodes(name: str) -> np.ndarray:
        return np.concatenate(
            [np.asarray(getattr(graph, name)) for graph in values], axis=0
        )

    def concat_edges(name: str) -> np.ndarray:
        arrays = [np.asarray(getattr(graph, name)) for graph in values]
        axis = 1 if name == "edge_index" else 0
        return np.concatenate(arrays, axis=axis)

    return {
        "node_offsets": node_offsets,
        "edge_offsets": edge_offsets,
        "node_key": np.asarray(
            [key for graph in values for key in graph.node_key], dtype=np.str_
        ),
        "node_type": concat_nodes("node_type"),
        "node_numeric": concat_nodes("node_numeric"),
        "node_categorical": concat_nodes("node_categorical"),
        "edge_type": concat_edges("edge_type"),
        "edge_index": concat_edges("edge_index"),
        "edge_numeric": concat_edges("edge_numeric"),
        "graph_numeric": np.stack(
            [np.asarray(graph.graph_numeric) for graph in values], axis=0
        ),
        "state_t": np.asarray([graph.state_t for graph in values], dtype=np.float64),
        "terminal_t": np.asarray(
            [graph.terminal_t for graph in values], dtype=np.float64
        ),
        "absorbing_failure": np.asarray(
            [graph.absorbing_failure for graph in values], dtype=np.uint8
        ),
        "terminal_processed": np.asarray(
            [graph.terminal_processed for graph in values], dtype=np.uint8
        ),
        "terminal_target": np.asarray(
            [graph.terminal_target for graph in values], dtype=np.float64
        ),
        "context_sha256": np.asarray(
            [graph.context_sha256 for graph in values], dtype=np.str_
        ),
        "calendar_sha256": np.asarray(
            [graph.calendar_sha256 for graph in values], dtype=np.str_
        ),
        "canonical_sha256": np.asarray(
            [graph.canonical_sha256 for graph in values], dtype=np.str_
        ),
    }


def _unpack_graph_chunk(
    path: str | Path,
    *,
    validate_graphs: bool = True,
) -> tuple[FullStateGraph, ...]:
    with np.load(Path(path), allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    node_offsets = np.asarray(arrays["node_offsets"], dtype=np.int64)
    edge_offsets = np.asarray(arrays["edge_offsets"], dtype=np.int64)
    graph_count = int(node_offsets.size - 1)
    if graph_count <= 0 or edge_offsets.size != graph_count + 1:
        raise ValueError("graph artifact offsets are invalid")
    scalar_names = (
        "state_t",
        "terminal_t",
        "absorbing_failure",
        "terminal_processed",
        "terminal_target",
        "context_sha256",
        "calendar_sha256",
        "canonical_sha256",
    )
    if any(np.asarray(arrays[name]).reshape(-1).size != graph_count for name in scalar_names):
        raise ValueError("graph artifact scalar rows are misaligned")
    result: list[FullStateGraph] = []
    for index in range(graph_count):
        node_low, node_high = int(node_offsets[index]), int(node_offsets[index + 1])
        edge_low, edge_high = int(edge_offsets[index]), int(edge_offsets[index + 1])
        graph = FullStateGraph(
            node_key=tuple(
                str(value)
                for value in np.asarray(arrays["node_key"])[node_low:node_high].tolist()
            ),
            node_type=np.asarray(arrays["node_type"])[node_low:node_high].copy(),
            node_numeric=np.asarray(arrays["node_numeric"])[node_low:node_high].copy(),
            node_categorical=np.asarray(arrays["node_categorical"])[
                node_low:node_high
            ].copy(),
            edge_type=np.asarray(arrays["edge_type"])[edge_low:edge_high].copy(),
            edge_index=np.asarray(arrays["edge_index"])[
                :, edge_low:edge_high
            ].copy(),
            edge_numeric=np.asarray(arrays["edge_numeric"])[
                edge_low:edge_high
            ].copy(),
            graph_numeric=np.asarray(arrays["graph_numeric"])[index].copy(),
            state_t=float(np.asarray(arrays["state_t"])[index]),
            terminal_t=float(np.asarray(arrays["terminal_t"])[index]),
            absorbing_failure=bool(np.asarray(arrays["absorbing_failure"])[index]),
            terminal_processed=bool(np.asarray(arrays["terminal_processed"])[index]),
            terminal_target=float(np.asarray(arrays["terminal_target"])[index]),
            context_sha256=str(np.asarray(arrays["context_sha256"])[index]),
            calendar_sha256=str(np.asarray(arrays["calendar_sha256"])[index]),
            canonical_sha256=str(np.asarray(arrays["canonical_sha256"])[index]),
        )
        if validate_graphs:
            validate_full_state_graph(graph)
        result.append(graph)
    return tuple(result)


def _default_graph_load_workers(shard_count: int) -> int:
    """Use spare logical CPUs while reserving headroom for three fit workers."""

    count = int(shard_count)
    if count <= 0:
        raise ValueError("graph shard count must be positive")
    logical_cpus = max(1, int(os.cpu_count() or 1))
    per_loader_budget = max(1, (logical_cpus - 4) // 3)
    return min(count, 8, per_loader_budget)


def _load_graph_shards_ordered(
    root: str | Path,
    shards: Sequence[Mapping[str, Any]],
    *,
    validate_graphs: bool,
    max_workers: int | None = None,
) -> tuple[tuple[Path, tuple[FullStateGraph, ...]], ...]:
    """Load graph shards concurrently and return them in manifest order."""

    root_path = Path(root).resolve()
    rows = tuple(dict(shard) for shard in shards)
    if not rows:
        return ()
    if isinstance(max_workers, bool):
        raise ValueError("graph load worker count must be a positive integer")
    workers = (
        _default_graph_load_workers(len(rows))
        if max_workers is None
        else int(max_workers)
    )
    if workers <= 0 or (max_workers is not None and workers != max_workers):
        raise ValueError("graph load worker count must be a positive integer")
    workers = min(workers, len(rows))
    paths = tuple(root_path / str(shard["file"]) for shard in rows)

    def load(path: Path) -> tuple[Path, tuple[FullStateGraph, ...]]:
        return path, _unpack_graph_chunk(
            path,
            validate_graphs=bool(validate_graphs),
        )

    if workers == 1:
        return tuple(load(path) for path in paths)
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="graph-artifact-load",
    ) as executor:
        return tuple(executor.map(load, paths))


def save_full_state_kbe_dataset(
    dataset: Mapping[str, Any],
    output_dir: str | Path,
    *,
    graph_shard_size: int,
    provenance: Mapping[str, Any],
    dataset_already_validated: bool = False,
    artifact_schema: str = GRAPH_DATASET_ARTIFACT_SCHEMA,
) -> dict[str, Any]:
    """Atomically persist a validated dataset without pickle/object arrays."""

    if not bool(dataset_already_validated):
        validate_full_state_kbe_dataset(dataset)
    elif not _HEX_64.fullmatch(str(dataset.get("dataset_sha256", ""))):
        raise ValueError("prevalidated Graph-KBE dataset identity is invalid")
    provenance_value = _jsonable(dict(provenance))
    if not _HEX_40.fullmatch(str(provenance_value.get("analysis_source_commit", ""))):
        raise ValueError("Graph-KBE dataset analysis source commit is invalid")
    if not _HEX_64.fullmatch(str(provenance_value.get("raw_freeze_sha256", ""))):
        raise ValueError("Graph-KBE dataset raw freeze identity is invalid")
    artifact_schema_value = str(artifact_schema)
    if artifact_schema_value not in {
        GRAPH_DATASET_ARTIFACT_SCHEMA,
        GRAPH_DATASET_ARTIFACT_V3_SCHEMA,
    }:
        raise ValueError("unsupported Graph-KBE dataset artifact schema")
    shard_size = int(graph_shard_size)
    if shard_size <= 0:
        raise ValueError("graph_shard_size must be positive")
    target = Path(output_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"formal evidence output is not empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.rmdir()
    temporary = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        metadata = {
            "schema": str(dataset["schema"]),
            "identity_schema": str(dataset["identity_schema"]),
            "source_commit": str(dataset["source_commit"]),
            "source_data_identity": str(dataset["source_data_identity"]),
            "expected_rows_per_path": int(dataset["expected_rows_per_path"]),
            "graph_context_sha256": str(dataset["graph_context_sha256"]),
            "path_count": int(dataset["path_count"]),
            "row_count": int(dataset["row_count"]),
            "event_count": int(dataset["event_count"]),
            "interface_count": int(dataset["interface_count"]),
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "graph_shard_size": shard_size,
            "provenance": provenance_value,
        }
        _write_json_atomic(temporary / "dataset_metadata.json", metadata)
        _write_npz_atomic(
            temporary / "dataset_arrays.npz",
            **{
                name: np.asarray(dataset[name])
                for name in FULL_STATE_KBE_ARRAY_FIELDS
            },
        )
        collections: dict[str, list[dict[str, Any]]] = {}
        for collection_name in _GRAPH_COLLECTIONS:
            graphs = tuple(dataset[collection_name])
            shards: list[dict[str, Any]] = []
            for shard_index, start in enumerate(range(0, len(graphs), shard_size)):
                stop = min(len(graphs), start + shard_size)
                relative_name = f"{collection_name}_{shard_index:05d}.npz"
                _write_npz_atomic(
                    temporary / relative_name,
                    **_pack_graph_chunk(
                        graphs[start:stop], validate_graphs=False
                    ),
                )
                shards.append(
                    {
                        "shard_index": shard_index,
                        "start": start,
                        "stop": stop,
                        "count": stop - start,
                        "file": relative_name,
                    }
                )
            if not shards:
                raise ValueError(f"formal dataset collection is empty: {collection_name}")
            collections[collection_name] = shards
        files = {
            path.name: _file_sha256(path)
            for path in sorted(temporary.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema": artifact_schema_value,
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "source_commit": str(dataset["source_commit"]),
            "analysis_source_commit": str(
                provenance_value["analysis_source_commit"]
            ),
            "raw_freeze_sha256": str(provenance_value["raw_freeze_sha256"]),
            "graph_shard_size": shard_size,
            "collections": collections,
            "files": files,
        }
        _write_json_atomic(temporary / "dataset_manifest.json", manifest)
        os.replace(temporary, target)
        return {
            **manifest,
            "dataset_manifest_sha256": _file_sha256(
                target / "dataset_manifest.json"
            ),
        }
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def preflight_full_state_kbe_dataset_artifact(
    dataset_dir: str | Path,
) -> dict[str, Any]:
    """Bind manifest and metadata identity without parsing any NPZ outcomes."""

    root = Path(dataset_dir).resolve()
    manifest_path = root / "dataset_manifest.json"
    manifest = _load_json_object(manifest_path)
    artifact_schema = str(manifest.get("schema", ""))
    if artifact_schema not in {
        GRAPH_DATASET_ARTIFACT_SCHEMA,
        GRAPH_DATASET_ARTIFACT_V3_SCHEMA,
    }:
        raise ValueError("unsupported Graph-KBE dataset artifact schema")
    declared_files = {
        str(name): str(digest).lower()
        for name, digest in dict(manifest.get("files", {})).items()
    }
    if not declared_files or "dataset_metadata.json" not in declared_files:
        raise ValueError("Graph-KBE dataset artifact declares no metadata file")
    for relative_name, digest in declared_files.items():
        relative_path = Path(relative_name)
        if (
            relative_path.is_absolute()
            or len(relative_path.parts) != 1
            or relative_path.name != relative_name
        ):
            raise ValueError("Graph-KBE dataset artifact path escapes root")
        if not _HEX_64.fullmatch(digest):
            raise ValueError("Graph-KBE dataset artifact declares an invalid hash")
    actual_entries = list(root.iterdir())
    if any(not path.is_file() for path in actual_entries):
        raise ValueError("Graph-KBE dataset artifact file set contains a directory")
    if {path.name for path in actual_entries} != {
        *declared_files,
        "dataset_manifest.json",
    }:
        raise ValueError("Graph-KBE dataset artifact file set changed")
    metadata_path = root / "dataset_metadata.json"
    if _file_sha256(metadata_path) != declared_files["dataset_metadata.json"]:
        raise ValueError("Graph-KBE dataset metadata hash mismatch")
    metadata = _load_json_object(metadata_path)
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Graph-KBE dataset provenance is absent")
    provenance_value = dict(provenance)
    crosswalk = {
        "dataset_sha256": str(metadata.get("dataset_sha256", "")),
        "generator_source_commit": str(metadata.get("source_commit", "")),
        "analysis_source_commit": str(
            provenance_value.get("analysis_source_commit", "")
        ),
        "raw_freeze_sha256": str(
            provenance_value.get("raw_freeze_sha256", "")
        ),
    }
    if (
        str(manifest.get("dataset_sha256", ""))
        != crosswalk["dataset_sha256"]
        or str(manifest.get("source_commit", ""))
        != crosswalk["generator_source_commit"]
        or str(manifest.get("analysis_source_commit", ""))
        != crosswalk["analysis_source_commit"]
        or str(manifest.get("raw_freeze_sha256", ""))
        != crosswalk["raw_freeze_sha256"]
    ):
        raise ValueError("Graph-KBE dataset manifest provenance changed")
    if (
        not _HEX_64.fullmatch(crosswalk["dataset_sha256"])
        or not _HEX_40.fullmatch(crosswalk["generator_source_commit"])
        or not _HEX_40.fullmatch(crosswalk["analysis_source_commit"])
        or not _HEX_64.fullmatch(crosswalk["raw_freeze_sha256"])
    ):
        raise ValueError("Graph-KBE dataset preflight identity is invalid")
    return {
        "schema": "v15_graph_kbe_dataset_preflight_v1",
        "artifact_schema": artifact_schema,
        "dataset_directory": str(root),
        "dataset_schema": str(metadata.get("schema", "")),
        "dataset_identity_schema": str(
            metadata.get("identity_schema", "")
        ),
        "source_data_identity": str(
            metadata.get("source_data_identity", "")
        ),
        "expected_rows_per_path": int(
            metadata.get("expected_rows_per_path", 0)
        ),
        "dataset_manifest_sha256": _file_sha256(manifest_path),
        "declared_files_sha256": canonical_sha256(declared_files),
        "training_data_provenance_sha256": canonical_sha256(
            provenance_value
        ),
        "artifact_provenance": provenance_value,
        "graph_context_sha256": str(
            metadata.get("graph_context_sha256", "")
        ),
        "path_count": int(metadata.get("path_count", 0)),
        "row_count": int(metadata.get("row_count", 0)),
        "event_count": int(metadata.get("event_count", 0)),
        "interface_count": int(metadata.get("interface_count", 0)),
        **crosswalk,
    }


def verify_full_state_kbe_dataset_artifact_bytes(
    dataset_dir: str | Path,
    expected_preflight: Mapping[str, Any],
) -> dict[str, Any]:
    """Rehash every declared file without parsing arrays, then rebind identity."""

    root = Path(dataset_dir).resolve()
    current = preflight_full_state_kbe_dataset_artifact(root)
    stable_names = (
        "artifact_schema",
        "dataset_directory",
        "dataset_schema",
        "dataset_identity_schema",
        "source_data_identity",
        "expected_rows_per_path",
        "dataset_sha256",
        "dataset_manifest_sha256",
        "declared_files_sha256",
        "training_data_provenance_sha256",
        "artifact_provenance",
        "generator_source_commit",
        "analysis_source_commit",
        "raw_freeze_sha256",
        "graph_context_sha256",
        "path_count",
        "row_count",
        "event_count",
        "interface_count",
    )
    if any(
        current.get(name) != expected_preflight.get(name)
        for name in stable_names
    ):
        raise RuntimeError("Graph-KBE dataset identity drifted during transaction")
    manifest = _load_json_object(root / "dataset_manifest.json")
    for relative_name, expected_hash in dict(manifest["files"]).items():
        path = root / str(relative_name)
        if not path.is_file() or _file_sha256(path) != str(expected_hash):
            raise RuntimeError(
                f"Graph-KBE dataset bytes drifted during transaction: {relative_name}"
            )
    return current


def load_verified_full_state_kbe_dataset(
    dataset_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    graph_load_workers: int | None = None,
) -> dict[str, Any]:
    root = Path(dataset_dir).resolve()
    manifest_path = root / "dataset_manifest.json"
    manifest_sha256 = _file_sha256(manifest_path)
    authenticated_manifest = expected_manifest_sha256 is not None
    if authenticated_manifest:
        expected_manifest = str(expected_manifest_sha256)
        if _HEX_64.fullmatch(expected_manifest) is None:
            raise ValueError("expected dataset manifest sha256 is invalid")
        if manifest_sha256 != expected_manifest:
            raise ValueError("Graph-KBE dataset manifest sha256 mismatch")
    manifest = _load_json_object(manifest_path)
    if str(manifest.get("schema", "")) not in {
        GRAPH_DATASET_ARTIFACT_SCHEMA,
        GRAPH_DATASET_ARTIFACT_V3_SCHEMA,
    }:
        raise ValueError("unsupported Graph-KBE dataset artifact schema")
    declared_files = {
        str(name): str(digest).lower()
        for name, digest in dict(manifest.get("files", {})).items()
    }
    if not declared_files:
        raise ValueError("Graph-KBE dataset artifact declares no files")
    actual_entries = list(root.iterdir())
    if any(not path.is_file() for path in actual_entries):
        raise ValueError("Graph-KBE dataset artifact file set contains a directory")
    actual_files = {path.name for path in actual_entries}
    expected_files = set(declared_files) | {"dataset_manifest.json"}
    if actual_files != expected_files:
        raise ValueError("Graph-KBE dataset artifact file set changed")
    for relative_name, expected_hash in declared_files.items():
        path = (root / relative_name).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("Graph-KBE dataset artifact path escapes root") from error
        if not path.is_file() or _file_sha256(path) != expected_hash:
            raise ValueError(f"Graph-KBE dataset file hash mismatch: {relative_name}")
    metadata = _load_json_object(root / "dataset_metadata.json")
    with np.load(root / "dataset_arrays.npz", allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    if set(arrays) != set(FULL_STATE_KBE_ARRAY_FIELDS):
        raise ValueError("Graph-KBE dataset array field set changed")
    collections: dict[str, tuple[FullStateGraph, ...]] = {}
    raw_collections = dict(manifest.get("collections", {}))
    if set(raw_collections) != set(_GRAPH_COLLECTIONS):
        raise ValueError("Graph-KBE graph collection set changed")
    for collection_name in _GRAPH_COLLECTIONS:
        shards = [dict(value) for value in raw_collections[collection_name]]
        graphs: list[FullStateGraph] = []
        expected_start = 0
        for expected_index, shard in enumerate(shards):
            if (
                int(shard.get("shard_index", -1)) != expected_index
                or int(shard.get("start", -1)) != expected_start
                or int(shard.get("stop", -1)) - expected_start
                != int(shard.get("count", -1))
            ):
                raise ValueError("Graph-KBE graph shard order is invalid")
            expected_start = int(shard["stop"])
        loaded_shards = _load_graph_shards_ordered(
            root,
            shards,
            validate_graphs=not authenticated_manifest,
            max_workers=graph_load_workers,
        )
        for shard, (_path, chunk) in zip(shards, loaded_shards):
            if len(chunk) != int(shard["count"]):
                raise ValueError("Graph-KBE graph shard count changed")
            graphs.extend(chunk)
        collections[collection_name] = tuple(graphs)
    collection_files = {
        str(shard["file"])
        for values in raw_collections.values()
        for shard in values
    }
    if set(declared_files) != {
        "dataset_metadata.json",
        "dataset_arrays.npz",
        *collection_files,
    }:
        raise ValueError("Graph-KBE dataset manifest declared file set is inconsistent")
    provenance = metadata.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Graph-KBE dataset provenance is absent")
    if (
        str(manifest.get("source_commit", ""))
        != str(metadata.get("source_commit", ""))
        or str(manifest.get("analysis_source_commit", ""))
        != str(provenance.get("analysis_source_commit", ""))
        or str(manifest.get("raw_freeze_sha256", ""))
        != str(provenance.get("raw_freeze_sha256", ""))
    ):
        raise ValueError("Graph-KBE dataset manifest provenance changed")
    dataset = {
        "schema": str(metadata["schema"]),
        "identity_schema": str(metadata["identity_schema"]),
        "source_commit": str(metadata["source_commit"]),
        "source_data_identity": str(metadata["source_data_identity"]),
        "expected_rows_per_path": int(metadata["expected_rows_per_path"]),
        "graph_context_sha256": str(metadata["graph_context_sha256"]),
        "path_count": int(metadata["path_count"]),
        "row_count": int(metadata["row_count"]),
        "event_count": int(metadata["event_count"]),
        "interface_count": int(metadata["interface_count"]),
        **arrays,
        **collections,
        "artifact_provenance": dict(provenance),
        "dataset_manifest_sha256": manifest_sha256,
    }
    _validate_dataset_structure(dataset, validate_graphs=False)
    dataset["dataset_sha256"] = canonical_sha256(
        _dataset_hash_payload(dataset, graphs_already_validated=True)
    )
    if dataset["dataset_sha256"] != str(metadata["dataset_sha256"]) or dataset[
        "dataset_sha256"
    ] != str(manifest["dataset_sha256"]):
        raise ValueError("Graph-KBE materialized dataset identity changed")
    verified_scientific_sha256 = str(dataset["dataset_sha256"])
    _attach_verified_loss_batch_index(dataset)
    if canonical_sha256(
        _dataset_hash_payload(dataset, graphs_already_validated=True)
    ) != verified_scientific_sha256:
        raise RuntimeError(
            "Graph-KBE runtime batch index changed scientific identity"
        )
    dataset["_artifact_verification_token"] = _ARTIFACT_VERIFICATION_TOKEN
    return dataset


def materialize_graph_kbe_development(
    *,
    raw_run_dir: str | Path,
    output_dir: str | Path,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
) -> dict[str, Any]:
    from .full_state_graph_bank_runner import verify_graph_kbe_bank_artifacts

    raw_root = Path(raw_run_dir).resolve()
    if protocol.get("schema_version") != (
        "v15-full-state-graph-kbe-preregistration-v2"
    ):
        raise ValueError("formal G3v2 materialization requires protocol v2")
    freeze = _validated_development_raw_freeze(protocol)
    if freeze.get("schema") != (
        "v15_graph_kbe_development_raw_freeze_v2"
    ):
        raise ValueError("formal G3v2 materialization requires raw freeze v2")
    materialization = dict(protocol.get("materialization", {}))
    artifact_schema = str(materialization.get("artifact_schema", ""))
    expected_dataset_sha = str(
        materialization.get("expected_dataset_sha256", "")
    )
    if artifact_schema != GRAPH_DATASET_ARTIFACT_V3_SCHEMA:
        raise ValueError("formal G3v2 materialization requires artifact v3")
    if not _HEX_64.fullmatch(expected_dataset_sha):
        raise ValueError("formal G3v2 expected dataset SHA is absent")
    physical_root_value = str(
        dict(protocol.get("storage", {})).get("physical_run_root", "")
    )
    output_relative = str(materialization.get("output_directory", ""))
    raw_relative = str(
        dict(dict(protocol.get("bank_generation", {})).get("development", {}))
        .get("output_directory", "")
    )
    if not physical_root_value or not output_relative or not raw_relative:
        raise ValueError("formal G3v2 materialization path is absent")
    expected_raw = (Path(physical_root_value) / raw_relative).resolve()
    expected_output = (Path(physical_root_value) / output_relative).resolve()
    if (
        _normal_path(raw_root) != _normal_path(expected_raw)
        or _normal_path(Path(output_dir).resolve())
        != _normal_path(expected_output)
    ):
        raise ValueError("development materialization paths differ from protocol")
    verification = verify_graph_kbe_bank_artifacts(raw_root)
    raw_metadata = _load_json_object(raw_root / "run_metadata.json")
    raw_manifest = _load_json_object(raw_root / "raw_path_tape_manifest.json")
    if str(raw_metadata.get("phase", "")) != "development":
        raise ValueError("Graph-KBE materialization requires the development bank")
    if git_identity.get("source_tree_clean") is not True:
        raise ValueError("Graph-KBE materialization requires a clean analysis source")
    namespace = dict(protocol["seed_namespaces"]["development"])
    if (
        int(raw_metadata.get("path_count", -1)) != int(namespace["count"])
        or list(raw_metadata.get("seed_range", []))
        != [int(namespace["first"]), int(namespace["last"])]
        or int(raw_metadata.get("worker_slots", -1))
        != int(protocol["runtime_pilot"]["selected_worker_slots"])
    ):
        raise ValueError("Graph-KBE development raw bank differs from the freeze")
    raw_audit = dict(raw_metadata.get("raw_audit", {}))
    observed_freeze = {
        "evidence_partition": str(raw_metadata.get("evidence_partition", "")),
        "confirmation_outcomes_used_for_tuning": raw_metadata.get(
            "confirmation_outcomes_used_for_tuning"
        ),
        "generator_source_commit": str(raw_metadata.get("source_commit", "")),
        "path_count": int(raw_metadata.get("path_count", -1)),
        "retained_row_count": int(raw_audit.get("retained_row_count", -1)),
        "enabled_event_count": int(raw_audit.get("enabled_event_count", -1)),
        "interface_count": int(raw_audit.get("interface_count", -1)),
        "seed_range": [int(value) for value in raw_metadata.get("seed_range", [])],
        "worker_slots": int(raw_metadata.get("worker_slots", -1)),
        "raw_total_size_bytes": int(raw_metadata.get("raw_total_size_bytes", -1)),
        "workload_sha256": str(raw_metadata.get("workload_sha256", "")),
        "seed_values_sha256": str(raw_metadata.get("seed_manifest_sha256", "")),
        "scientific_result_sha256": str(
            raw_metadata.get("scientific_result_sha256", "")
        ),
        "graph_context_sha256": str(raw_audit.get("context_sha256", "")),
        "calendar_sequence_sha256": str(
            raw_audit.get("calendar_sequence_sha256", "")
        ),
        "raw_run_metadata_sha256": _file_sha256(raw_root / "run_metadata.json"),
        "raw_path_tape_manifest_sha256": _file_sha256(
            raw_root / "raw_path_tape_manifest.json"
        ),
        "raw_top_manifest_sha256": str(verification["manifest_sha256"]),
    }
    for name, observed in observed_freeze.items():
        if observed != freeze[name]:
            raise ValueError(f"Graph-KBE development raw freeze mismatch: {name}")
    shards = []
    for row in raw_manifest.get("shards", []):
        shard = dict(row)
        shard["path"] = str(raw_root / Path(*Path(shard["relative_path"]).parts))
        shards.append(shard)
    path_tapes = {
        "storage": "npz_shards",
        "shards": shards,
        "n_paths": int(raw_manifest["n_paths"]),
    }
    dataset = materialize_full_state_kbe_dataset(
        path_tapes,
        expected_rows_per_path=int(protocol["row_sampling"]["rows_per_path"]),
        source_commit=str(raw_metadata["source_commit"]),
        source_data_identity=str(raw_metadata["scientific_result_sha256"]),
    )
    if str(dataset.get("dataset_sha256", "")) != expected_dataset_sha:
        raise ValueError("formal G3v2 materialized dataset SHA changed")
    manifest = save_full_state_kbe_dataset(
        dataset,
        output_dir,
        graph_shard_size=int(materialization["graph_shard_size"]),
        provenance={
            **freeze,
            "raw_freeze_sha256": canonical_sha256(freeze),
            "analysis_source_commit": str(git_identity["source_commit"]),
            "raw_verified_file_count": int(verification["verified_file_count"]),
        },
        dataset_already_validated=True,
        artifact_schema=artifact_schema,
    )
    expected_sha = str(dataset["dataset_sha256"])
    expected_counts = {
        "path_count": int(dataset["path_count"]),
        "row_count": int(dataset["row_count"]),
        "event_count": int(dataset["event_count"]),
        "interface_count": int(dataset["interface_count"]),
    }
    del dataset
    gc.collect()
    restored = load_verified_full_state_kbe_dataset(output_dir)
    if str(restored["dataset_sha256"]) != expected_sha:
        raise RuntimeError("Graph-KBE dataset changed after artifact round trip")
    if any(int(restored[name]) != value for name, value in expected_counts.items()):
        raise RuntimeError("Graph-KBE dataset counts changed after artifact round trip")
    provenance_audit = _validate_development_dataset_provenance(
        restored,
        protocol=protocol,
        git_identity=git_identity,
    )
    del restored
    gc.collect()
    return {
        **manifest,
        **expected_counts,
        "dataset_sha256": expected_sha,
        "provenance_audit": provenance_audit,
        "round_trip_verified": True,
    }


def _build_exact_micro_oracle_training_batch() -> tuple[dict[str, Any], Any]:
    from .main_micro_island_oracle import (
        ExactLookupCommittor,
        build_micro_state_graph,
        build_reference_micro_island,
        enumerate_micro_island,
        solve_micro_committor,
    )

    problem = build_reference_micro_island()
    oracle = enumerate_micro_island(problem)
    solution = solve_micro_committor(oracle)
    lookup = ExactLookupCommittor(oracle, solution)
    current_graphs: list[FullStateGraph] = []
    successor_graphs: list[FullStateGraph] = []
    row_times: list[float] = []
    terminal_times: list[float] = []
    event_offsets = [0]
    event_rows: list[int] = []
    rates: list[float] = []
    for interval_index in range(len(oracle.generators)):
        time_value = float(
            (oracle.breakpoints[interval_index]
             + oracle.breakpoints[interval_index + 1])
            / 2.0
        )
        transitions = [
            value
            for value in oracle.transitions
            if value.interval_index == interval_index
        ]
        for state_index in np.flatnonzero(
            oracle.active_masks_by_interval[interval_index]
        ):
            row_index = len(current_graphs)
            current_graphs.append(
                build_micro_state_graph(
                    problem, oracle.states[int(state_index)], time_value
                )
            )
            row_times.append(time_value)
            terminal_times.append(float(oracle.breakpoints[-1]))
            for transition in transitions:
                if int(transition.source_index) != int(state_index):
                    continue
                successor_graphs.append(
                    build_micro_state_graph(
                        problem,
                        oracle.states[int(transition.successor_index)],
                        time_value,
                    )
                )
                event_rows.append(row_index)
                rates.append(float(transition.rate))
            event_offsets.append(len(successor_graphs))

    interface_pre_graphs: list[FullStateGraph] = []
    interface_post_graphs: list[FullStateGraph] = []
    interface_times: list[float] = []
    interface_terminal_mask: list[int] = []
    interface_targets: list[float] = []
    for left_interval, interface_map in enumerate(oracle.interface_maps):
        interface_time = float(oracle.breakpoints[left_interval + 1])
        for source_index in np.flatnonzero(
            oracle.active_masks_by_interval[left_interval]
        ):
            target_index = int(np.argmax(interface_map[int(source_index)]))
            interface_pre_graphs.append(
                build_micro_state_graph(
                    problem, oracle.states[int(source_index)], interface_time
                )
            )
            interface_post_graphs.append(
                build_micro_state_graph(
                    problem, oracle.states[target_index], interface_time
                )
            )
            interface_times.append(interface_time)
            interface_terminal_mask.append(0)
            interface_targets.append(0.0)
    terminal_time = float(oracle.breakpoints[-1])
    final_interval = len(oracle.generators) - 1
    for state_index in np.flatnonzero(
        oracle.active_masks_by_interval[final_interval]
    ):
        source_state = oracle.states[int(state_index)]
        terminal_state = deepcopy(source_state)
        terminal_state["deadline_snapshot"] = np.asarray(
            source_state["deadline_snapshot"], dtype=np.int32
        ).copy()
        terminal_state["deadline_processed"] = np.asarray(
            source_state["deadline_processed"], dtype=np.uint8
        ).copy()
        terminal_state["deadline_snapshot"][1] = int(
            source_state["system"].n_done[1]
        )
        terminal_state["deadline_processed"][1] = 1
        if int(terminal_state["deadline_snapshot"][1]) < 1:
            terminal_state["absorbing_failure"] = True
        interface_pre_graphs.append(
            build_micro_state_graph(problem, source_state, terminal_time)
        )
        interface_post_graphs.append(
            build_micro_state_graph(problem, terminal_state, terminal_time)
        )
        interface_times.append(terminal_time)
        interface_terminal_mask.append(1)
        interface_targets.append(float(oracle.terminal_values[int(state_index)]))
    row_time_array = np.asarray(row_times, dtype=np.float64)
    exact_values = lookup(
        [graph.canonical_sha256 for graph in current_graphs], row_time_array
    )
    batch = {
        "current_graphs": tuple(current_graphs),
        "successor_graphs": tuple(successor_graphs),
        "row_times": row_time_array,
        "terminal_times": np.asarray(terminal_times, dtype=np.float64),
        "path_ids": np.arange(len(current_graphs), dtype=np.int64),
        "outcomes": np.asarray(exact_values, dtype=np.float64),
        "event_offsets": np.asarray(event_offsets, dtype=np.int64),
        "event_row": np.asarray(event_rows, dtype=np.int64),
        "rates": np.asarray(rates, dtype=np.float64),
        "interface_pre_graphs": tuple(interface_pre_graphs),
        "interface_post_graphs": tuple(interface_post_graphs),
        "interface_times": np.asarray(interface_times, dtype=np.float64),
        "interface_path_ids": np.zeros(len(interface_times), dtype=np.int64),
        "interface_terminal_mask": np.asarray(
            interface_terminal_mask, dtype=np.uint8
        ),
        "interface_targets": np.asarray(interface_targets, dtype=np.float64),
    }
    return batch, solution


def _exact_oracle_training_gate(
    *,
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
    endpoint_final: Mapping[str, Any],
    finite: bool,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate every frozen exact-oracle improvement predicate explicitly."""

    minimum_relative = float(
        contract.get("minimum_relative_exact_mse_improvement", np.nan)
    )
    if not math.isfinite(minimum_relative) or not 0.0 < minimum_relative < 1.0:
        raise ValueError("exact-oracle relative-improvement threshold is invalid")
    if contract.get("final_total_loss_must_be_strictly_below_initial") is not True:
        raise ValueError("exact-oracle total-loss improvement predicate is not frozen")
    if contract.get(
        "final_raw_kbe_mse_must_be_strictly_below_endpoint_comparator"
    ) is not True:
        raise ValueError(
            "exact-oracle endpoint residual-comparator predicate is not frozen"
        )
    initial_exact = float(initial.get("exact_value_mse", np.nan))
    final_exact = float(final.get("exact_value_mse", np.nan))
    initial_total = float(initial.get("total", np.nan))
    final_total = float(final.get("total", np.nan))
    initial_raw = float(initial.get("raw_kbe_mse", np.nan))
    final_raw = float(final.get("raw_kbe_mse", np.nan))
    endpoint_final_raw = float(endpoint_final.get("raw_kbe_mse", np.nan))
    numeric = np.asarray(
        [
            initial_exact,
            final_exact,
            initial_total,
            final_total,
            initial_raw,
            final_raw,
            endpoint_final_raw,
        ],
        dtype=np.float64,
    )
    numeric_values_finite = bool(np.all(np.isfinite(numeric)))
    if not numeric_values_finite:
        raise FloatingPointError(
            "exact-oracle training gate contains a nonfinite metric"
        )
    all_finite = bool(finite)
    relative_improvement: float | None = (
        (initial_exact - final_exact) / max(initial_exact, 1e-15)
        if all_finite
        else None
    )
    exact_value_improved = bool(
        all_finite
        and relative_improvement is not None
        and relative_improvement >= minimum_relative
    )
    total_loss_improved = bool(all_finite and final_total < initial_total)
    raw_kbe_mse_below_endpoint = bool(
        all_finite and final_raw < endpoint_final_raw
    )
    return {
        "passed": bool(
            exact_value_improved
            and total_loss_improved
            and raw_kbe_mse_below_endpoint
        ),
        "finite": all_finite,
        "relative_exact_value_mse_improvement": relative_improvement,
        "minimum_required_relative_improvement": minimum_relative,
        "exact_value_mse_improved": exact_value_improved,
        "total_loss_improved": total_loss_improved,
        "raw_kbe_mse_below_endpoint_comparator": raw_kbe_mse_below_endpoint,
        "endpoint_comparator_final_raw_kbe_mse": endpoint_final_raw,
    }


def run_exact_micro_oracle_training_audit(
    *,
    audit_contract: Mapping[str, Any],
    model_contract: Mapping[str, Any],
    device: str,
    fit_tracker: Any | None = None,
) -> dict[str, Any]:
    import torch

    contract = dict(audit_contract)
    if str(contract.get("device", "")) != str(device):
        raise ValueError("exact-oracle audit device differs from its contract")
    if str(contract.get("optimizer", "")).lower() != "adamw":
        raise ValueError("exact-oracle audit requires AdamW")
    seed = int(contract.get("seed", -1))
    epochs = int(contract.get("epochs", 0))
    learning_rate = float(contract.get("learning_rate", np.nan))
    weight_decay = float(contract.get("weight_decay", np.nan))
    gradient_clip = float(contract.get("gradient_clip_norm", np.nan))
    if (
        seed < 0
        or epochs <= 0
        or not math.isfinite(learning_rate)
        or learning_rate <= 0.0
        or not math.isfinite(weight_decay)
        or weight_decay < 0.0
        or not math.isfinite(gradient_clip)
        or gradient_clip <= 0.0
    ):
        raise ValueError("exact-oracle audit hyperparameters are invalid")
    batch, solution = _build_exact_micro_oracle_training_batch()
    endpoint_contract = dict(contract.get("endpoint_comparator", {}))
    if endpoint_contract != {
        "candidate_id": "G0_ENDPOINT",
        "lambda_kbe": 0.0,
        "lambda_interface": 0.0,
        "same_initialization_seed_and_training_budget": True,
    }:
        raise ValueError("exact-oracle endpoint comparator is not frozen")

    def evaluate(
        model: Any, *, lambda_kbe: float, lambda_interface: float
    ) -> dict[str, float]:
        model.eval()
        losses = full_state_graph_kbe_losses(
            model,
            batch,
            lambda_kbe=float(lambda_kbe),
            lambda_interface=float(lambda_interface),
            create_parameter_graph=False,
        )
        return {
            "total": float(losses.total.detach().cpu()),
            "exact_value_mse": float(losses.brier.detach().cpu()),
            "raw_kbe_mse": float(losses.raw_kbe_mse.detach().cpu()),
            "interface_mse": float(losses.interface_mse.detach().cpu()),
            "boundary_mse": float(losses.boundary_mse.detach().cpu()),
        }

    def train_variant_impl(
        *, candidate_id: str, lambda_kbe: float, lambda_interface: float
    ) -> dict[str, Any]:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = FullStateGraphCommittor(dict(model_contract)).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        initial_metrics = evaluate(
            model,
            lambda_kbe=lambda_kbe,
            lambda_interface=lambda_interface,
        )
        epoch_total: list[float] = []
        for _epoch in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = full_state_graph_kbe_losses(
                model,
                batch,
                lambda_kbe=lambda_kbe,
                lambda_interface=lambda_interface,
            )
            if not bool(torch.isfinite(losses.total)):
                raise FloatingPointError(
                    f"exact-oracle {candidate_id} produced a nonfinite loss"
                )
            losses.total.backward()
            _clip_finite_gradients(
                model,
                gradient_clip,
                phase=f"exact-oracle {candidate_id}",
            )
            optimizer.step()
            if fit_tracker is not None:
                fit_tracker.optimizer_step(
                    f"oracle/{candidate_id}",
                    path_exposures=0,
                    row_exposures=0,
                )
            _require_finite_model_state(
                model,
                phase=f"exact-oracle {candidate_id}",
            )
            epoch_total.append(float(losses.total.detach().cpu()))
            if fit_tracker is not None:
                fit_tracker.epoch_complete(f"oracle/{candidate_id}")
        final_metrics = evaluate(
            model,
            lambda_kbe=lambda_kbe,
            lambda_interface=lambda_interface,
        )
        return {
            "candidate_id": candidate_id,
            "lambda_kbe": float(lambda_kbe),
            "lambda_interface": float(lambda_interface),
            "initial": initial_metrics,
            "final": final_metrics,
            "epoch_total": epoch_total,
        }

    def train_variant(
        *, candidate_id: str, lambda_kbe: float, lambda_interface: float
    ) -> dict[str, Any]:
        fit_id = f"oracle/{candidate_id}"
        if fit_tracker is not None:
            fit_tracker.start(fit_id)
        try:
            result = train_variant_impl(
                candidate_id=candidate_id,
                lambda_kbe=lambda_kbe,
                lambda_interface=lambda_interface,
            )
            if fit_tracker is not None:
                fit_tracker.complete(fit_id)
        except Exception as error:
            if fit_tracker is not None:
                fit_tracker.fail(fit_id, error)
            raise
        return result

    endpoint = train_variant(
        candidate_id="G0_ENDPOINT",
        lambda_kbe=0.0,
        lambda_interface=0.0,
    )
    kbe = train_variant(
        candidate_id="G2_KBE_1",
        lambda_kbe=float(contract["lambda_kbe"]),
        lambda_interface=float(contract["lambda_interface"]),
    )
    initial = dict(kbe["initial"])
    final = dict(kbe["final"])
    endpoint_initial = dict(endpoint["initial"])
    endpoint_final = dict(endpoint["final"])
    common_initialization_match = bool(
        math.isclose(
            initial["exact_value_mse"],
            endpoint_initial["exact_value_mse"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        and math.isclose(
            initial["raw_kbe_mse"],
            endpoint_initial["raw_kbe_mse"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    )
    numeric = np.asarray(
        [
            *initial.values(),
            *final.values(),
            *endpoint_initial.values(),
            *endpoint_final.values(),
            *kbe["epoch_total"],
            *endpoint["epoch_total"],
            float(solution.max_kbe_residual),
        ],
        dtype=np.float64,
    )
    numeric_finite = bool(np.all(np.isfinite(numeric)))
    if not numeric_finite:
        raise FloatingPointError(
            "exact-oracle training audit contains a nonfinite metric"
        )
    gate = _exact_oracle_training_gate(
        initial=initial,
        final=final,
        endpoint_final=endpoint_final,
        finite=True,
        contract=contract,
    )
    initialization_contract_passed = bool(common_initialization_match)
    audit_passed = bool(
        gate["passed"] and initialization_contract_passed
    )
    return {
        "schema_version": "v15_graph_kbe_exact_oracle_training_audit_v3",
        "seed": seed,
        "epochs": epochs,
        "device": str(device),
        "oracle_state_count": int(solution.oracle.state_count),
        "oracle_exact_max_kbe_residual": float(solution.max_kbe_residual),
        "initial": initial,
        "final": final,
        "endpoint_comparator": endpoint,
        "common_initialization_value_and_residual_match": (
            common_initialization_match
        ),
        "numeric_finite": numeric_finite,
        "initialization_contract_passed": initialization_contract_passed,
        **gate,
        "audit_passed": audit_passed,
        "training_improved_from_initialization": audit_passed,
        "peak_vram_scope": "reported_by_transaction_runtime_evidence",
        "epoch_total": list(kbe["epoch_total"]),
    }


def _run_graph_kbe_development_in_directory(
    dataset: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    output_dir: str | Path,
    git_identity: Mapping[str, Any],
    device: str,
    fit_tracker: Any | None = None,
) -> dict[str, Any]:
    # The public transaction wrapper validates the full dataset exactly once
    # before creating the no-rerun ledger.  All objects below are immutable
    # slices of that verified dataset, so repeated full graph walks would add
    # cost without strengthening the evidence boundary.
    if git_identity.get("source_tree_clean") is not True:
        raise RuntimeError("Graph-KBE development requires a clean source tree")
    provenance_audit = _validate_development_dataset_provenance(
        dataset,
        protocol=protocol,
        git_identity=git_identity,
    )
    training_data_provenance = _training_data_provenance_from_dataset(
        dataset, provenance_audit
    )
    analysis_source_commit = str(provenance_audit["analysis_source_commit"])
    generator_source_commit = str(dataset["source_commit"])
    output = verify_empty_output_directory(output_dir)

    exact_oracle_audit: dict[str, Any] | None = None
    raw_oracle_contract = protocol.get("exact_oracle_training_audit")
    if raw_oracle_contract is not None:
        exact_oracle_audit = run_exact_micro_oracle_training_audit(
            audit_contract=dict(raw_oracle_contract),
            model_contract=dict(protocol["model"]),
            device=device,
            fit_tracker=fit_tracker,
        )
        _write_json_atomic(
            output / "exact_oracle_training_audit.json", exact_oracle_audit
        )
        if not bool(exact_oracle_audit["audit_passed"]):
            blocked_oracle_status = (
                "blocked_exact_oracle_training_initialization_mismatch"
                if exact_oracle_audit.get(
                    "initialization_contract_passed"
                )
                is False
                else "blocked_exact_oracle_training_no_improvement"
            )
            files = {
                path.name: _file_sha256(path)
                for path in sorted(output.iterdir())
                if path.is_file()
            }
            manifest = {
                "schema": GRAPH_DEVELOPMENT_SCHEMA,
                "status": blocked_oracle_status,
                "dataset_sha256": str(dataset["dataset_sha256"]),
                "source_commit": analysis_source_commit,
                "generator_source_commit": generator_source_commit,
                "provenance_audit": provenance_audit,
                "training_data_provenance": training_data_provenance,
                "protocol_sha256": canonical_sha256(protocol),
                "exact_oracle_training_audit": exact_oracle_audit,
                "files": files,
                "confirmation_outcomes_used": False,
            }
            _write_json_atomic(output / "sha256_manifest.json", manifest)
            return manifest

    candidates = [dict(value) for value in protocol.get("candidates", [])]
    expected_candidates = {
        "G0_ENDPOINT": (0.0, 0.0),
        "G1_KBE_01": (0.1, 1.0),
        "G2_KBE_1": (1.0, 1.0),
    }
    if tuple(str(value.get("id", "")) for value in candidates) != tuple(
        expected_candidates
    ):
        raise ValueError("development protocol contains an undeclared candidate family")
    for candidate in candidates:
        candidate_id = str(candidate["id"])
        observed = (
            float(candidate.get("lambda_kbe", np.nan)),
            float(candidate.get("lambda_interface", np.nan)),
        )
        if observed != expected_candidates[candidate_id]:
            raise ValueError("development candidate weights differ from the frozen family")
    model_contract = dict(protocol.get("model", {}))
    seeds = [int(value) for value in model_contract.get("model_seeds", [])]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("development protocol requires the frozen three model seeds")
    fold_count = int(model_contract.get("fold_count", 0))
    fold_seed = int(model_contract.get("fold_seed", -1))
    seed_namespaces = dict(protocol.get("seed_namespaces", {}))
    if [int(value) for value in seed_namespaces.get("model_seeds", [])] != seeds:
        raise ValueError("development model seed is outside the frozen seed namespace")
    if int(seed_namespaces.get("fold_seed", -1)) != fold_seed:
        raise ValueError("development fold seed differs from the frozen seed namespace")
    training = dict(protocol.get("training", {}))
    if not training:
        raise ValueError("development protocol must freeze explicit training hyperparameters")
    required_training_contract = {
        "validation_frequency_epochs": 1,
        "shuffle_rule": "deterministic_seed_plus_epoch_whole_paths",
        "checkpoint_metric": "held_out_path_balanced_brier",
        "mixed_precision": False,
        "pilot_may_change_scientific_hyperparameters": False,
    }
    for name, expected in required_training_contract.items():
        if training.get(name) != expected:
            raise ValueError(
                f"development training contract {name} differs from the frozen value"
            )
    training["model_config"] = {
        name: model_contract[name]
        for name in (
            "hidden_dim",
            "message_blocks",
            "mlp_layers",
            "activation",
            "dropout",
        )
    }
    row_folds = whole_path_folds(
        dataset["path_ids"], fold_count=fold_count, seed=fold_seed
    )
    fold_assignment = np.full(int(dataset["row_count"]), -1, dtype=np.int16)
    for fold_index, (_train_rows, validation_rows) in enumerate(row_folds):
        if np.any(fold_assignment[validation_rows] != -1):
            raise RuntimeError("whole-path fold assignment overlaps validation rows")
        fold_assignment[validation_rows] = fold_index
    if np.any(fold_assignment < 0):
        raise RuntimeError("whole-path fold assignment is incomplete")
    path_fold: dict[str, int] = {}
    dataset_path_ids = np.asarray(dataset["path_ids"], dtype=np.int64)
    for path_id in np.unique(dataset_path_ids):
        observed = np.unique(fold_assignment[dataset_path_ids == path_id])
        if observed.size != 1:
            raise RuntimeError("whole-path fold assignment splits one path")
        path_fold[str(int(path_id))] = int(observed[0])
    fold_payload = {
        "fold_count": fold_count,
        "fold_seed": fold_seed,
        "path_fold": path_fold,
        "row_folds": fold_assignment.tolist(),
    }
    fold_payload["fold_assignment_sha256"] = canonical_sha256(fold_payload)
    _write_json_atomic(output / "fold_assignment.json", fold_payload)
    endpoint_support = _audit_fold_endpoint_support(dataset, row_folds)
    _write_json_atomic(output / "fold_endpoint_support.json", endpoint_support)
    if not bool(endpoint_support["passed"]):
        files = {
            path.name: _file_sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema": GRAPH_DEVELOPMENT_SCHEMA,
            "status": "blocked_development_endpoint_support",
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "source_commit": analysis_source_commit,
            "generator_source_commit": generator_source_commit,
            "protocol_sha256": canonical_sha256(protocol),
            "provenance_audit": provenance_audit,
            "training_data_provenance": training_data_provenance,
            "exact_oracle_training_audit": exact_oracle_audit,
            "fold_assignment_sha256": str(
                fold_payload["fold_assignment_sha256"]
            ),
            "endpoint_support": endpoint_support,
            "files": files,
            "confirmation_outcomes_used": False,
        }
        _write_json_atomic(output / "sha256_manifest.json", manifest)
        return manifest
    all_candidate_reports: dict[str, list[dict[str, Any]]] = {
        str(candidate["id"]): [] for candidate in candidates
    }
    prediction_arrays: dict[str, np.ndarray] = {
        str(candidate["id"]): np.zeros(
            int(dataset["row_count"]), dtype=np.float64
        )
        for candidate in candidates
    }
    prediction_contributions: dict[str, np.ndarray] = {
        str(candidate["id"]): np.zeros(
            int(dataset["row_count"]), dtype=np.uint16
        )
        for candidate in candidates
    }
    for candidate in candidates:
        candidate_id = str(candidate["id"])
        for fold_index, (train_rows, validation_rows) in enumerate(row_folds):
            train_paths = np.unique(np.asarray(dataset["path_ids"])[train_rows])
            validation_paths = np.unique(
                np.asarray(dataset["path_ids"])[validation_rows]
            )
            for seed in seeds:
                fit_kwargs: dict[str, Any] = {}
                if fit_tracker is not None:
                    fit_kwargs = {
                        "fit_tracker": fit_tracker,
                        "fit_id": (
                            f"cv/{candidate_id}/fold={fold_index}/seed={seed}"
                        ),
                    }
                report = fit_graph_candidate_fold(
                    dataset,
                    train_paths=train_paths,
                    validation_paths=validation_paths,
                    candidate=candidate,
                    model_seed=seed,
                    training=training,
                    device=device,
                    dataset_already_validated=True,
                    **fit_kwargs,
                )
                if (
                    str(report.get("candidate_id", "")) != candidate_id
                    or int(report.get("model_seed", -1)) != int(seed)
                ):
                    raise RuntimeError(
                        "Graph-KBE fold report candidate or seed binding changed"
                    )
                validation_row_indices = (
                    _validated_fold_report_row_binding(
                        report,
                        dataset=dataset,
                        expected_train_paths=train_paths,
                        expected_validation_paths=validation_paths,
                        expected_validation_rows=np.asarray(
                            validation_rows, dtype=np.int64
                        ),
                    )
                )
                report.pop("model", None)
                report["fold_index"] = fold_index
                all_candidate_reports[candidate_id].append(report)
                validation_predictions = _validated_probability_vector(
                    report["validation_predictions"],
                    name=(
                        f"Graph-KBE {candidate_id} fold {fold_index} "
                        f"seed {seed} OOF"
                    ),
                    expected_size=validation_row_indices.size,
                )
                prediction_arrays[candidate_id][validation_row_indices] += (
                    validation_predictions / float(len(seeds))
                )
                prediction_contributions[candidate_id][
                    validation_row_indices
                ] += 1
    if any(
        np.any(value != len(seeds))
        for value in prediction_contributions.values()
    ):
        raise RuntimeError("development OOF prediction vectors are incomplete")
    for candidate_id, values in prediction_arrays.items():
        prediction_arrays[candidate_id] = _validated_probability_vector(
            values,
            name=f"Graph-KBE {candidate_id} aggregated OOF",
            expected_size=int(dataset["row_count"]),
        )
    candidate_reports = {
        candidate_id: _aggregate_candidate_reports(reports)
        for candidate_id, reports in all_candidate_reports.items()
    }
    selection = select_graph_kbe_candidate(
        candidate_reports, _selection_policy(protocol)
    )
    _write_json_atomic(output / "candidate_reports.json", candidate_reports)
    _write_json_atomic(output / "selection_report.json", selection)
    _write_npz_atomic(
        output / "cross_fitted_predictions.npz",
        **prediction_arrays,
        outcomes=np.asarray(dataset["outcomes"], dtype=np.float64),
        path_ids=np.asarray(dataset["path_ids"], dtype=np.int64),
    )
    if not selection["development_gate_passed"]:
        files = {
            path.name: _file_sha256(path)
            for path in sorted(output.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema": GRAPH_DEVELOPMENT_SCHEMA,
            "status": selection["status"],
            "dataset_sha256": str(dataset["dataset_sha256"]),
            "source_data_identity": str(dataset.get("source_data_identity", "")),
            "source_commit": analysis_source_commit,
            "generator_source_commit": generator_source_commit,
            "provenance_audit": provenance_audit,
            "training_data_provenance": training_data_provenance,
            "protocol_sha256": canonical_sha256(protocol),
            "selection": selection,
            "exact_oracle_training_audit": exact_oracle_audit,
            "fold_assignment_sha256": str(fold_payload["fold_assignment_sha256"]),
            "files": files,
            "confirmation_outcomes_used": False,
        }
        _write_json_atomic(output / "sha256_manifest.json", manifest)
        return manifest

    projected_penalty = float(
        dict(protocol["training_selection"])["projected_comparator"]["penalty"]
    )
    projected_oof, projected_oof_payload = _cross_fit_projected_graph_ridge(
        dataset,
        row_folds,
        ridge_penalty=projected_penalty,
        fit_tracker=fit_tracker,
    )
    prediction_arrays["PROJECTED_RIDGE"] = projected_oof
    _write_json_atomic(
        output / "projected_ridge_oof_folds.json", projected_oof_payload
    )
    _write_npz_atomic(
        output / "cross_fitted_predictions.npz",
        **prediction_arrays,
        outcomes=np.asarray(dataset["outcomes"], dtype=np.float64),
        path_ids=np.asarray(dataset["path_ids"], dtype=np.int64),
    )

    all_paths = np.unique(np.asarray(dataset["path_ids"], dtype=np.int64))
    ridge_fit_id = "ridge/full"
    if fit_tracker is not None:
        fit_tracker.start(ridge_fit_id)
    try:
        ridge = fit_projected_graph_ridge(
            dataset,
            train_paths=all_paths,
            ridge_penalty=projected_penalty,
            dataset_already_validated=True,
        )
        if fit_tracker is not None:
            fit_tracker.complete(ridge_fit_id)
    except Exception as error:
        if fit_tracker is not None:
            fit_tracker.fail(ridge_fit_id, error)
        raise
    ridge_payload = {
        "schema": str(ridge["schema"]),
        "feature_names": list(ridge["feature_names"]),
        "train_paths": ridge["train_paths"].tolist(),
        "train_row_count": int(ridge["train_row_count"]),
        "dataset_sha256": str(ridge["dataset_sha256"]),
        "model": ridge["model"].to_payload(),
    }
    _write_json_atomic(output / "projected_ridge.json", ridge_payload)
    projected_predictions = _validated_probability_vector(
        predict_projected_graph_ridge(
            ridge, dataset, dataset_already_validated=True
        ),
        name="projected ridge full-refit",
        expected_size=int(dataset["row_count"]),
    )
    _write_npz_atomic(
        output / "projected_ridge_predictions.npz",
        predictions=projected_predictions,
        outcomes=np.asarray(dataset["outcomes"], dtype=np.float64),
        path_ids=np.asarray(dataset["path_ids"], dtype=np.int64),
    )

    candidate_by_id = {str(value["id"]): value for value in candidates}
    selected_candidate = {
        **candidate_by_id[str(selection["selected_candidate"])],
        "training": training,
    }
    endpoint_candidate = {
        **candidate_by_id["G0_ENDPOINT"],
        "training": training,
    }
    selected_fit_kwargs = (
        {
            "fit_tracker": fit_tracker,
            "fit_id_prefix": "final/selected",
        }
        if fit_tracker is not None
        else {}
    )
    selected_models = fit_graph_ensemble_full(
        dataset,
        candidate=selected_candidate,
        model_seeds=seeds,
        epoch_count=int(selection["final_epoch_count"]),
        device=device,
        dataset_already_validated=True,
        **selected_fit_kwargs,
    )
    endpoint_fit_kwargs = (
        {
            "fit_tracker": fit_tracker,
            "fit_id_prefix": "final/endpoint",
        }
        if fit_tracker is not None
        else {}
    )
    endpoint_models = fit_graph_ensemble_full(
        dataset,
        candidate=endpoint_candidate,
        model_seeds=seeds,
        epoch_count=int(selection["endpoint_final_epoch_count"]),
        device=device,
        dataset_already_validated=True,
        **endpoint_fit_kwargs,
    )
    protocol_sha = canonical_sha256(protocol)
    ensemble_base = {
        "schema": GRAPH_ENSEMBLE_SCHEMA,
        "model_seeds": seeds,
        "context_sha256": str(dataset["graph_context_sha256"]),
        "source_commit": analysis_source_commit,
        "generator_source_commit": generator_source_commit,
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "source_data_identity": str(dataset.get("source_data_identity", "")),
        "protocol_sha256": protocol_sha,
        "epoch_count": int(selection["final_epoch_count"]),
        "ensemble_weights": [1.0 / 3.0] * 3,
        "training_data_provenance": training_data_provenance,
    }
    selected_prediction = _validated_probability_vector(
        predict_graph_ensemble(
            selected_models,
            dataset,
            batch_paths=int(training["batch_paths"]),
            device=device,
            dataset_already_validated=True,
        ),
        name="selected Graph-KBE full-refit",
        expected_size=int(dataset["row_count"]),
    )
    endpoint_prediction = _validated_probability_vector(
        predict_graph_ensemble(
            endpoint_models,
            dataset,
            batch_paths=int(training["batch_paths"]),
            device=device,
            dataset_already_validated=True,
        ),
        name="endpoint Graph-KBE full-refit",
        expected_size=int(dataset["row_count"]),
    )
    selected_files = save_graph_ensemble_atomic(
        output / "selected_ensemble",
        selected_models,
        {
            **ensemble_base,
            "selected_candidate": str(selection["selected_candidate"]),
        },
    )
    endpoint_files = save_graph_ensemble_atomic(
        output / "endpoint_ensemble",
        endpoint_models,
        {
            **ensemble_base,
            "selected_candidate": "G0_ENDPOINT",
            "epoch_count": int(selection["endpoint_final_epoch_count"]),
        },
    )
    _write_npz_atomic(
        output / "full_refit_predictions.npz",
        selected=selected_prediction,
        endpoint=endpoint_prediction,
        projected=projected_predictions,
        outcomes=np.asarray(dataset["outcomes"], dtype=np.float64),
        path_ids=np.asarray(dataset["path_ids"], dtype=np.int64),
    )
    files = {
        path.relative_to(output).as_posix(): _file_sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "sha256_manifest.json"
    }
    manifest = {
        "schema": GRAPH_DEVELOPMENT_SCHEMA,
        "status": "development_model_selected_and_fitted",
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "source_commit": analysis_source_commit,
        "generator_source_commit": generator_source_commit,
        "protocol_sha256": protocol_sha,
        "context_sha256": str(dataset["graph_context_sha256"]),
        "calendar_sha256": np.asarray(dataset["path_calendar_sha256"]).tolist(),
        "training_data_provenance": training_data_provenance,
        "fold_seed": fold_seed,
        "fold_count": fold_count,
        "fold_assignment_sha256": str(fold_payload["fold_assignment_sha256"]),
        "model_seeds": seeds,
        "selection": selection,
        "selected_ensemble_files": selected_files,
        "endpoint_ensemble_files": endpoint_files,
        "projected_ridge_file": "projected_ridge.json",
        "exact_oracle_training_audit": exact_oracle_audit,
        "provenance_audit": provenance_audit,
        "git_identity": _jsonable(git_identity),
        "files": files,
        "confirmation_outcomes_used": False,
    }
    _write_json_atomic(output / "sha256_manifest.json", manifest)
    return manifest


def _utc_now_z() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _create_runtime_evidence_session(
    *,
    device: str,
    runtime_identity: Mapping[str, Any],
    expected_fit_schedule: Sequence[Mapping[str, Any]],
) -> RuntimeEvidenceSession:
    import torch

    return RuntimeEvidenceSession(
        device=device,
        runtime_identity=runtime_identity,
        expected_fit_schedule=expected_fit_schedule,
        cuda_api=torch.cuda,
        memory_sampler=PeakProcessTreeMemorySampler(interval_seconds=0.05),
        perf_counter_ns=time.perf_counter_ns,
        utc_now=_utc_now_z,
    )


def _development_exception_classification(
    error: BaseException,
) -> tuple[str, str]:
    error_text = str(error).lower()
    if "dataset" in error_text and (
        "drift" in error_text or "hash mismatch" in error_text
    ):
        return (
            "blocked_development_dataset_identity_drift",
            "dataset_identity_drift",
        )
    if isinstance(error, FloatingPointError):
        return "blocked_development_nonfinite_training", "numerical_nonfinite"
    if isinstance(error, RuntimeError) and "out of memory" in error_text:
        return (
            "blocked_development_resource_exhausted",
            "device_out_of_memory",
        )
    if isinstance(error, ValueError):
        return "blocked_development_contract_error", "contract_violation"
    return "blocked_development_execution_error", "unexpected_execution_error"


def _write_post_ledger_emergency_recovery(
    *,
    state: dict[str, Any],
    error: BaseException,
) -> None:
    """Best-effort terminalization for an uncaught post-ledger failure."""

    if "run_start_ledger" not in state:
        return
    run_start_ledger = Path(state["run_start_ledger"])
    if _receipt_confirms_durable(
        run_start_ledger, state.get("run_start_ledger_receipt")
    ):
        state["start_ledger_durable"] = True
        state["run_start_ledger_sha256"] = state[
            "run_start_ledger_receipt"
        ]["expected_sha256"]
    if state.get("start_ledger_durable") is not True:
        return
    terminal_failure_ledger = Path(state["terminal_failure_ledger"])
    run_terminal_ledger = Path(state["run_terminal_ledger"])
    if _receipt_confirms_durable(
        run_terminal_ledger, state.get("run_terminal_ledger_receipt")
    ):
        state["run_terminal_ledger_durable"] = True
    if _receipt_confirms_durable(
        terminal_failure_ledger,
        state.get("terminal_failure_ledger_receipt"),
    ):
        state["terminal_failure_ledger_durable"] = True
    if (
        state.get("terminal_failure_ledger_durable") is True
        or state.get("run_terminal_ledger_durable") is True
    ):
        return
    recovery_ledger = terminal_failure_ledger
    if terminal_failure_ledger.exists():
        recovery_ledger = Path(state["emergency_failure_ledger"])

    runtime_identity = dict(state["runtime_identity"])
    expected_schedule = tuple(state["expected_schedule"])
    fit_tracker = state["fit_tracker"]
    device = str(state["device"])
    is_interruption = isinstance(
        error, (KeyboardInterrupt, SystemExit, GeneratorExit)
    )
    status = (
        "formal_G3v2_post_ledger_interruption_no_rerun"
        if is_interruption
        else "formal_G3v2_post_ledger_unhandled_failure_no_rerun"
    )
    evidence_errors = [
        (
            "post_ledger_interruption:"
            if is_interruption
            else "post_ledger_unhandled_failure:"
        )
        + type(error).__name__
    ]

    run_start_ledger_sha = state.get("run_start_ledger_sha256")
    if not isinstance(run_start_ledger_sha, str):
        try:
            run_start_ledger_sha = _file_sha256(run_start_ledger)
        except BaseException as hash_error:
            run_start_ledger_sha = None
            evidence_errors.append(
                "emergency_start_ledger_rehash_failure:"
                f"{type(hash_error).__name__}"
            )

    process_lifetime_memory = {
        "process_lifetime_peak_working_set_bytes": 0,
        "process_lifetime_peak_commit_bytes": 0,
    }
    try:
        process_lifetime_memory = collect_process_lifetime_peak_memory()
    except BaseException as memory_error:
        evidence_errors.append(
            f"emergency_process_memory_failure:{type(memory_error).__name__}"
        )
    final_runtime_identity: Mapping[str, Any] | None = runtime_identity
    final_runtime_identity_observed = True
    try:
        final_runtime_identity = collect_runtime_identity(device)
    except BaseException as identity_error:
        final_runtime_identity = None
        final_runtime_identity_observed = False
        evidence_errors.append(
            "emergency_runtime_identity_failure:"
            f"{type(identity_error).__name__}"
        )

    saved_runtime_evidence = state.get("runtime_evidence")
    runtime_evidence: dict[str, Any] | None = (
        dict(saved_runtime_evidence)
        if isinstance(saved_runtime_evidence, Mapping)
        else None
    )
    runtime_session = state.get("runtime_session")
    emergency_sampler_snapshot: Mapping[str, Any] | None = None
    if (
        runtime_evidence is None
        and state.get("runtime_session_start_attempted") is True
        and runtime_session
    ):
        try:
            abort_runtime = getattr(runtime_session, "abort", None)
            if callable(abort_runtime):
                candidate_evidence = abort_runtime(
                    tracker=fit_tracker,
                    terminal_status=status,
                    measurement_errors=evidence_errors,
                    final_runtime_identity=(
                        final_runtime_identity
                        if final_runtime_identity_observed
                        else None
                    ),
                    process_lifetime_memory=process_lifetime_memory,
                )
            else:
                candidate_evidence = runtime_session.finalize(
                    tracker=fit_tracker,
                    terminal_status=status,
                    final_runtime_identity=(
                        final_runtime_identity
                        if final_runtime_identity_observed
                        else runtime_identity
                    ),
                    process_lifetime_memory=process_lifetime_memory,
                )
            if not isinstance(candidate_evidence, Mapping):
                raise TypeError(
                    "runtime emergency finalization must return a mapping"
                )
            runtime_evidence = dict(candidate_evidence)
        except BaseException as finalize_error:
            evidence_errors.append(
                "emergency_runtime_finalize_failure:"
                f"{type(finalize_error).__name__}"
            )
            memory_sampler = getattr(runtime_session, "memory_sampler", None)
            if memory_sampler is not None:
                try:
                    emergency_sampler_snapshot = memory_sampler.stop()
                except BaseException as sampler_stop_error:
                    evidence_errors.append(
                        "emergency_sampler_stop_failure:"
                        f"{type(sampler_stop_error).__name__}"
                    )
                    try:
                        emergency_sampler_snapshot = memory_sampler.snapshot()
                    except BaseException as sampler_snapshot_error:
                        evidence_errors.append(
                            "emergency_sampler_snapshot_failure:"
                            f"{type(sampler_snapshot_error).__name__}"
                        )

    if runtime_evidence is None:
        runtime_evidence = build_invalid_runtime_evidence(
            runtime_identity=runtime_identity,
            expected_fit_schedule=expected_schedule,
            tracker=fit_tracker,
            terminal_status=status,
            measurement_scope=(
                "post-ledger dataset verification, load, and scientific "
                "computation through pre-publication runtime finalization"
            ),
            measurement_errors=evidence_errors,
        )
        runtime_evidence["memory"].update(process_lifetime_memory)
        if isinstance(emergency_sampler_snapshot, Mapping):
            runtime_evidence["memory"].update(emergency_sampler_snapshot)
        runtime_evidence["cuda"]["peak_reset_count"] = int(
            getattr(runtime_session, "peak_reset_count", 0)
            if runtime_session is not None
            else 0
        )
    else:
        prior_errors = runtime_evidence.get("measurement_errors", [])
        if not isinstance(prior_errors, list):
            prior_errors = ["malformed_runtime_measurement_errors"]
        runtime_evidence = {
            **runtime_evidence,
            "runtime_identity_unchanged": (
                runtime_evidence.get("runtime_identity_unchanged", False)
                if final_runtime_identity_observed
                else False
            ),
            "runtime_identity_recheck_status": (
                runtime_evidence.get(
                    "runtime_identity_recheck_status", "matched"
                )
                if final_runtime_identity_observed
                else "not_observed"
            ),
            "terminal_status": status,
            "measurement_valid": False,
            "measurement_errors": list(
                dict.fromkeys(
                    [str(value) for value in prior_errors]
                    + evidence_errors
                )
            ),
        }
    runtime_evidence.update(
        {
            "run_identity_sha256": state["run_identity_sha256"],
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
        }
    )

    temporary_value = state.get("temporary_directory")
    temporary = Path(temporary_value) if temporary_value else None
    temporary_exists = temporary is not None and temporary.exists()
    target = Path(state["target_directory"])
    recovery = {
        "schema": "v15_graph_kbe_terminal_failure_v2",
        "status": status,
        "exception_type": type(error).__name__,
        "exception_message": str(error),
        "original_exception_reraised": True,
        "run_terminal_ledger_durable": bool(
            state.get("run_terminal_ledger_durable", False)
        ),
        "observed_run_terminal_ledger_exists": run_terminal_ledger.exists(),
        "target_directory": str(target),
        "target_exists": target.exists(),
        "temporary_directory": temporary.name if temporary else None,
        "temporary_directory_existed": temporary_exists,
        "temporary_directory_removed": False,
        "temporary_directory_preserved": temporary_exists,
        "cleanup_attempted": False,
        "cleanup_exception_type": None,
        "cleanup_exception_message": None,
        "run_start_ledger": run_start_ledger.name,
        "run_start_ledger_sha256": run_start_ledger_sha,
        "attempted_output_manifest_sha256": None,
        "runtime_evidence": runtime_evidence,
        "runtime_evidence_canonical_sha256": canonical_sha256(
            runtime_evidence
        ),
        "runtime_evidence_file_sha256": None,
        "recovery_ledger": recovery_ledger.name,
        "confirmation_outcomes_used": False,
    }
    recovery_receipt = _new_exclusive_write_receipt(
        recovery_ledger, recovery
    )
    receipt_key = (
        "terminal_failure_ledger_receipt"
        if recovery_ledger == terminal_failure_ledger
        else "emergency_failure_ledger_receipt"
    )
    state[receipt_key] = recovery_receipt
    _write_json_exclusive(
        recovery_ledger, recovery, receipt=recovery_receipt
    )
    if not _receipt_confirms_durable(recovery_ledger, recovery_receipt):
        raise OSError("emergency recovery ledger durability is unconfirmed")
    if recovery_ledger == terminal_failure_ledger:
        state["terminal_failure_ledger_durable"] = True
    else:
        state["emergency_failure_ledger_durable"] = True


def _validate_formal_runtime_activation_contract(
    contract: Mapping[str, Any],
    *,
    runtime_identity: Mapping[str, Any],
    expected_schedule: Sequence[Mapping[str, Any]],
) -> str:
    """Bind the exact G3v2 schedule, runtime, and measurement contract."""

    value = dict(contract)
    expected_fields = {
        "schema",
        "measurement_schema",
        "fit_schedule_schema",
        "expected_fit_schedule_sha256",
        "expected_total_fit_count",
        "expected_neural_fit_count",
        "expected_ridge_fit_count",
        "memory_sample_interval_seconds",
        "runtime_identity",
        "runtime_identity_sha256",
        "required_environment",
        "torch_configuration",
        "one_attempt_per_run_identity",
        "confirmation_outcomes_used",
    }
    if set(value) != expected_fields:
        raise ValueError("formal runtime contract field set changed")
    if value.get("schema") != "v15_graph_kbe_formal_runtime_contract_v2":
        raise ValueError("formal runtime contract v2 is required")
    if value.get("measurement_schema") != (
        "v15_graph_kbe_runtime_evidence_v2"
    ):
        raise ValueError("formal runtime measurement schema changed")
    if value.get("fit_schedule_schema") != (
        "v15_graph_kbe_fit_schedule_v1"
    ):
        raise ValueError("formal runtime fit-schedule schema changed")
    schedule = tuple(dict(entry) for entry in expected_schedule)
    expected_schedule_sha = expected_fit_schedule_sha256(schedule)
    if value.get("expected_fit_schedule_sha256") != expected_schedule_sha:
        raise ValueError("formal runtime expected schedule SHA changed")
    neural_count = sum(entry.get("kind") == "neural" for entry in schedule)
    ridge_count = sum(entry.get("kind") == "ridge" for entry in schedule)
    expected_counts = {
        "expected_total_fit_count": len(schedule),
        "expected_neural_fit_count": neural_count,
        "expected_ridge_fit_count": ridge_count,
    }
    if any(
        isinstance(value.get(name), bool)
        or not isinstance(value.get(name), int)
        or int(value[name]) != count
        for name, count in expected_counts.items()
    ):
        raise ValueError("formal runtime expected fit counts changed")
    interval = value.get("memory_sample_interval_seconds")
    if (
        isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or float(interval) != 0.05
    ):
        raise ValueError("formal runtime memory sample interval changed")
    if value.get("one_attempt_per_run_identity") is not True:
        raise ValueError("formal runtime one-attempt rule changed")
    if value.get("confirmation_outcomes_used") is not False:
        raise ValueError("formal runtime confirmation firewall changed")
    expected_identity = value.get("runtime_identity")
    if not isinstance(expected_identity, Mapping):
        raise ValueError("formal runtime identity is absent")
    declared_identity_sha = str(value.get("runtime_identity_sha256", ""))
    if (
        not _HEX_64.fullmatch(declared_identity_sha)
        or runtime_identity_sha256(expected_identity) != declared_identity_sha
    ):
        raise ValueError("formal runtime declared identity SHA changed")
    required_environment = value.get("required_environment")
    torch_configuration = value.get("torch_configuration")
    if not isinstance(required_environment, Mapping) or not isinstance(
        torch_configuration, Mapping
    ):
        raise ValueError("formal runtime determinism contract is absent")
    expected_threads = dict(expected_identity).get("threads")
    expected_determinism = dict(expected_identity).get("determinism")
    if isinstance(expected_threads, Mapping):
        expected_thread_values = dict(expected_threads)
        if expected_thread_values != {
            "torch_num_threads": torch_configuration.get(
                "torch_num_threads"
            ),
            "torch_num_interop_threads": torch_configuration.get(
                "torch_num_interop_threads"
            ),
            "environment": dict(required_environment),
        }:
            raise ValueError("formal runtime identity thread contract changed")
    if isinstance(expected_determinism, Mapping) and dict(
        expected_determinism
    ) != {
        name: setting
        for name, setting in dict(torch_configuration).items()
        if name not in {"torch_num_threads", "torch_num_interop_threads"}
    }:
        raise ValueError("formal runtime identity determinism changed")
    return validate_runtime_identity_contract(
        runtime_identity, expected_identity
    )


def _validate_formal_artifact_activation_preflight(
    preflight: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    git_identity: Mapping[str, Any],
    dataset_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Reject protocol, path, or raw-bank drift before ledger/CUDA access."""

    if protocol.get("schema_version") != (
        "v15-full-state-graph-kbe-preregistration-v2"
    ):
        raise ValueError("formal G3v2 requires preregistration protocol v2")
    freeze = _validated_development_raw_freeze(protocol)
    if freeze.get("schema") != (
        "v15_graph_kbe_development_raw_freeze_v2"
    ):
        raise ValueError("formal G3v2 requires development raw freeze v2")
    materialization = dict(protocol.get("materialization", {}))
    selection = dict(protocol.get("development_selection", {}))
    if materialization.get("artifact_schema") != (
        GRAPH_DATASET_ARTIFACT_V3_SCHEMA
    ):
        raise ValueError("formal G3v2 requires materialization artifact v3")
    if materialization.get("dataset_schema") != FULL_STATE_KBE_DATASET_SCHEMA:
        raise ValueError("formal G3v2 dataset schema changed")
    if materialization.get("dataset_identity_schema") != (
        FULL_STATE_KBE_IDENTITY_SCHEMA
    ):
        raise ValueError("formal G3v2 dataset identity schema changed")
    expected_dataset_sha = str(
        materialization.get("expected_dataset_sha256", "")
    )
    if not _HEX_64.fullmatch(expected_dataset_sha):
        raise ValueError("formal G3v2 expected dataset SHA is absent")
    if set(selection) != {
        "output_directory",
        "entry_point",
        "legacy_v2_entry_authority",
        "one_attempt_per_run_identity",
    } or (
        not str(selection.get("output_directory", ""))
        or selection.get("entry_point")
        != "artifact_owned_g3v2_transaction"
        or selection.get("legacy_v2_entry_authority") is not False
        or selection.get("one_attempt_per_run_identity") is not True
    ):
        raise ValueError("formal G3v2 development-selection contract changed")
    storage = dict(protocol.get("storage", {}))
    physical_root_value = str(storage.get("physical_run_root", ""))
    dataset_relative = str(materialization.get("output_directory", ""))
    output_relative = str(selection.get("output_directory", ""))
    if not physical_root_value or not dataset_relative or not output_relative:
        raise ValueError("formal G3v2 physical artifact paths are absent")
    physical_root = Path(physical_root_value)
    expected_dataset_path = (physical_root / dataset_relative).resolve()
    expected_output_path = (physical_root / output_relative).resolve()
    actual_dataset_path = Path(dataset_dir).resolve()
    actual_output_path = Path(output_dir).resolve()
    if (
        _normal_path(actual_dataset_path)
        != _normal_path(expected_dataset_path)
        or _normal_path(actual_output_path)
        != _normal_path(expected_output_path)
    ):
        raise ValueError("formal G3v2 artifact paths differ from protocol")
    value = dict(preflight)
    if value.get("artifact_schema") != GRAPH_DATASET_ARTIFACT_V3_SCHEMA:
        raise ValueError("formal G3v2 requires the v3 materialized dataset artifact")
    if _normal_path(str(value.get("dataset_directory", ""))) != _normal_path(
        actual_dataset_path
    ):
        raise ValueError("formal G3v2 preflight dataset path changed")
    if value.get("dataset_schema") != FULL_STATE_KBE_DATASET_SCHEMA:
        raise ValueError("formal G3v2 artifact dataset schema changed")
    if value.get("dataset_identity_schema") != FULL_STATE_KBE_IDENTITY_SCHEMA:
        raise ValueError("formal G3v2 artifact identity schema changed")
    if value.get("dataset_sha256") != expected_dataset_sha:
        raise ValueError("formal G3v2 materialized dataset SHA changed")
    if git_identity.get("source_tree_clean") is not True:
        raise RuntimeError("Graph-KBE development requires a clean source tree")
    analysis_commit = str(git_identity.get("source_commit", ""))
    if (
        not _HEX_40.fullmatch(analysis_commit)
        or str(value.get("analysis_source_commit", "")) != analysis_commit
    ):
        raise ValueError("Graph-KBE dataset and analysis source commit differ")
    freeze_sha = canonical_sha256(freeze)
    provenance = value.get("artifact_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Graph-KBE dataset preflight provenance is absent")
    provenance_value = dict(provenance)
    expected_provenance_fields = {
        *freeze.keys(),
        "raw_freeze_sha256",
        "analysis_source_commit",
        "raw_verified_file_count",
    }
    if set(provenance_value) != expected_provenance_fields:
        raise ValueError("Graph-KBE dataset preflight provenance field set changed")
    for name, expected in freeze.items():
        if provenance_value.get(name) != expected:
            raise ValueError(f"Graph-KBE dataset preflight provenance {name} changed")
    verified_file_count = provenance_value.get("raw_verified_file_count")
    if (
        isinstance(verified_file_count, bool)
        or not isinstance(verified_file_count, int)
        or verified_file_count <= 0
    ):
        raise ValueError("Graph-KBE raw verified file count is invalid")
    if (
        provenance_value.get("raw_freeze_sha256") != freeze_sha
        or value.get("raw_freeze_sha256") != freeze_sha
        or provenance_value.get("analysis_source_commit") != analysis_commit
        or value.get("training_data_provenance_sha256")
        != canonical_sha256(provenance_value)
    ):
        raise ValueError("Graph-KBE dataset preflight provenance identity changed")
    expected_values = {
        "generator_source_commit": freeze["generator_source_commit"],
        "source_data_identity": freeze["scientific_result_sha256"],
        "graph_context_sha256": freeze["graph_context_sha256"],
        "path_count": freeze["path_count"],
        "row_count": freeze["retained_row_count"],
        "event_count": freeze["enabled_event_count"],
        "interface_count": freeze["interface_count"],
        "expected_rows_per_path": int(protocol["row_sampling"]["rows_per_path"]),
    }
    for name, expected in expected_values.items():
        if value.get(name) != expected:
            raise ValueError(f"Graph-KBE dataset preflight {name} changed")
    return {
        "raw_freeze_sha256": freeze_sha,
        "training_data_provenance_sha256": canonical_sha256(
            provenance_value
        ),
        "dataset_path": str(actual_dataset_path),
        "output_path": str(actual_output_path),
    }


def _run_graph_kbe_development_from_artifact_impl(
    *,
    dataset_dir: str | Path,
    protocol: Mapping[str, Any],
    output_dir: str | Path,
    git_identity: Mapping[str, Any],
    device: str,
    emergency_state: dict[str, Any],
) -> dict[str, Any]:
    """Run one G3v2 transaction whose durable ledger precedes outcome parsing."""

    preflight = preflight_full_state_kbe_dataset_artifact(dataset_dir)
    activation_preflight = _validate_formal_artifact_activation_preflight(
        preflight,
        protocol=protocol,
        git_identity=git_identity,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
    )

    target = Path(output_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    run_start_ledger = target.parent / f".{target.name}.run_started.json"
    run_terminal_ledger = target.parent / f".{target.name}.run_terminal.json"
    terminal_failure_ledger = (
        target.parent / f".{target.name}.terminal_failure.json"
    )
    emergency_failure_ledger = (
        target.parent / f".{target.name}.emergency_failure.json"
    )
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"formal evidence output is not empty: {target}")
    if any(
        path.exists()
        for path in (
            run_start_ledger,
            run_terminal_ledger,
            terminal_failure_ledger,
            emergency_failure_ledger,
        )
    ):
        raise FileExistsError(
            "formal Graph-KBE G3v2 run already started for this target"
        )
    if target.exists():
        target.rmdir()

    runtime_contract = dict(protocol.get("formal_runtime_evidence", {}))
    expected_runtime_identity = runtime_contract.get("runtime_identity")
    if not isinstance(expected_runtime_identity, Mapping):
        raise ValueError("formal Graph-KBE runtime identity is absent")
    expected_schedule = build_expected_fit_schedule(protocol)
    _validate_formal_runtime_activation_contract(
        runtime_contract,
        runtime_identity=expected_runtime_identity,
        expected_schedule=expected_schedule,
    )
    configure_formal_torch_runtime(runtime_contract)
    runtime_identity = collect_runtime_identity(device)
    runtime_identity_sha = _validate_formal_runtime_activation_contract(
        runtime_contract,
        runtime_identity=runtime_identity,
        expected_schedule=expected_schedule,
    )
    fit_tracker = FitExecutionTracker(expected_schedule)
    protocol_sha = canonical_sha256(protocol)
    comparability = build_runtime_comparability_key(
        protocol_sha256=protocol_sha,
        dataset_sha256=str(preflight["dataset_sha256"]),
        dataset_manifest_sha256=str(preflight["dataset_manifest_sha256"]),
        runtime_identity=runtime_identity,
        expected_fit_schedule_sha256=fit_tracker.expected_schedule_sha256,
    )
    run_identity = {
        "stage": "G3v2",
        "target_directory": str(target),
        "dataset_sha256": str(preflight["dataset_sha256"]),
        "dataset_manifest_sha256": str(preflight["dataset_manifest_sha256"]),
        "protocol_sha256": protocol_sha,
        "source_commit": str(git_identity["source_commit"]),
        "generator_source_commit": str(
            preflight["generator_source_commit"]
        ),
        "raw_freeze_sha256": str(preflight["raw_freeze_sha256"]),
        "training_data_provenance_sha256": str(
            preflight["training_data_provenance_sha256"]
        ),
        "activation_preflight_sha256": canonical_sha256(
            activation_preflight
        ),
        "device": str(device),
        "runtime_identity_sha256": runtime_identity_sha,
        "expected_fit_schedule_sha256": (
            fit_tracker.expected_schedule_sha256
        ),
        "runtime_comparability_key_sha256": comparability[
            "runtime_comparability_key_sha256"
        ],
    }
    run_identity_sha = canonical_sha256(run_identity)
    ledger_started_at_utc = _utc_now_z()
    ledger_started_perf_counter_ns = time.perf_counter_ns()
    run_start_payload = {
        "schema": "v15_graph_kbe_development_run_start_v2",
        "status": "formal_G3v2_started_no_rerun_same_identity",
        "stage": "G3v2",
        "run_identity": run_identity,
        "run_identity_sha256": run_identity_sha,
        "runtime_identity": runtime_identity,
        "runtime_identity_sha256": runtime_identity_sha,
        "runtime_comparability": comparability,
        "expected_fit_schedule": list(expected_schedule),
        "expected_fit_schedule_sha256": (
            fit_tracker.expected_schedule_sha256
        ),
        "runtime_evidence_schema": "v15_graph_kbe_runtime_evidence_v2",
        "measurement_scope": (
            "post-ledger dataset verification, load, and scientific "
            "computation through pre-publication runtime finalization"
        ),
        "target_directory": str(target),
        "terminal_manifest": "sha256_manifest.json",
        "terminal_ledger": run_terminal_ledger.name,
        "ledger_started_at_utc": ledger_started_at_utc,
        "ledger_started_perf_counter_ns": ledger_started_perf_counter_ns,
        "process_id": os.getpid(),
        "confirmation_outcomes_used": False,
    }
    run_start_receipt = _new_exclusive_write_receipt(
        run_start_ledger, run_start_payload
    )
    emergency_state.update(
        {
            "start_ledger_durable": False,
            "run_start_ledger": run_start_ledger,
            "run_start_ledger_receipt": run_start_receipt,
            "run_terminal_ledger": run_terminal_ledger,
            "terminal_failure_ledger": terminal_failure_ledger,
            "emergency_failure_ledger": emergency_failure_ledger,
            "run_terminal_ledger_durable": False,
            "terminal_failure_ledger_durable": False,
            "emergency_failure_ledger_durable": False,
            "target_directory": target,
            "runtime_identity": runtime_identity,
            "expected_schedule": expected_schedule,
            "fit_tracker": fit_tracker,
            "run_identity_sha256": run_identity_sha,
            "device": str(device),
        }
    )
    try:
        _write_json_exclusive(
            run_start_ledger,
            run_start_payload,
            receipt=run_start_receipt,
        )
        if not _receipt_marks_fsync_complete(
            run_start_ledger, run_start_receipt
        ):
            raise OSError("start ledger durability receipt is invalid")
        emergency_state["start_ledger_durable"] = True
    except FileExistsError as error:
        raise FileExistsError(
            "formal Graph-KBE G3v2 run already started for this target"
        ) from error
    except BaseException as error:
        if _receipt_confirms_durable(
            run_start_ledger, run_start_receipt
        ):
            emergency_state["start_ledger_durable"] = True
            emergency_state["run_start_ledger_sha256"] = (
                run_start_receipt["expected_sha256"]
            )
            raise
        control_exit = isinstance(
            error, (KeyboardInterrupt, SystemExit, GeneratorExit)
        )
        partial_start_hash_error: BaseException | None = None
        try:
            partial_start_sha = (
                _file_sha256(run_start_ledger)
                if run_start_ledger.is_file()
                else None
            )
        except BaseException as hash_error:
            partial_start_hash_error = hash_error
            partial_start_sha = None
        runtime_evidence = {
            **build_invalid_runtime_evidence(
                runtime_identity=runtime_identity,
                expected_fit_schedule=expected_schedule,
                tracker=fit_tracker,
                terminal_status=(
                    "formal_G3v2_start_ledger_durability_failure_no_rerun"
                ),
                measurement_scope="runtime measurement not started",
                measurement_errors=["start_ledger_durability_failure"],
            ),
            "run_identity_sha256": run_identity_sha,
        }
        recovery = {
            "schema": "v15_graph_kbe_terminal_failure_v2",
            "status": (
                "formal_G3v2_start_ledger_durability_failure_no_rerun"
            ),
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "original_exception_reraised": control_exit,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_exists": run_start_ledger.exists(),
            "run_start_ledger_sha256": partial_start_sha,
            "partial_start_ledger_rehash_error_type": (
                type(partial_start_hash_error).__name__
                if partial_start_hash_error
                else None
            ),
            "partial_start_ledger_rehash_error_message": (
                str(partial_start_hash_error)
                if partial_start_hash_error
                else None
            ),
            "runtime_evidence": runtime_evidence,
            "runtime_evidence_canonical_sha256": canonical_sha256(
                runtime_evidence
            ),
            "confirmation_outcomes_used": False,
        }
        recovery_receipt = _new_exclusive_write_receipt(
            terminal_failure_ledger, recovery
        )
        emergency_state["terminal_failure_ledger_receipt"] = (
            recovery_receipt
        )
        _write_json_exclusive(
            terminal_failure_ledger,
            recovery,
            receipt=recovery_receipt,
        )
        emergency_state["terminal_failure_ledger_durable"] = (
            _receipt_confirms_durable(
                terminal_failure_ledger, recovery_receipt
            )
        )
        if control_exit:
            raise
        raise RuntimeError(
            "formal Graph-KBE G3v2 start ledger durability failure; "
            "no rerun is permitted"
        ) from error
    try:
        run_start_ledger_sha = _file_sha256(run_start_ledger)
        if run_start_ledger_sha != run_start_receipt["expected_sha256"]:
            raise RuntimeError("start ledger bytes differ from its receipt")
    except Exception as error:
        runtime_evidence = {
            **build_invalid_runtime_evidence(
                runtime_identity=runtime_identity,
                expected_fit_schedule=expected_schedule,
                tracker=fit_tracker,
                terminal_status=(
                    "formal_G3v2_start_ledger_rehash_failure_no_rerun"
                ),
                measurement_scope="runtime measurement not started",
                measurement_errors=["start_ledger_rehash_failure"],
            ),
            "run_identity_sha256": run_identity_sha,
            "run_start_ledger": run_start_ledger.name,
        }
        recovery = {
            "schema": "v15_graph_kbe_terminal_failure_v2",
            "status": "formal_G3v2_start_ledger_rehash_failure_no_rerun",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_exists": run_start_ledger.exists(),
            "run_start_ledger_sha256": None,
            "runtime_evidence": runtime_evidence,
            "runtime_evidence_canonical_sha256": canonical_sha256(
                runtime_evidence
            ),
            "confirmation_outcomes_used": False,
        }
        recovery_receipt = _new_exclusive_write_receipt(
            terminal_failure_ledger, recovery
        )
        emergency_state["terminal_failure_ledger_receipt"] = (
            recovery_receipt
        )
        _write_json_exclusive(
            terminal_failure_ledger,
            recovery,
            receipt=recovery_receipt,
        )
        emergency_state["terminal_failure_ledger_durable"] = (
            _receipt_confirms_durable(
                terminal_failure_ledger, recovery_receipt
            )
        )
        raise RuntimeError(
            "formal Graph-KBE G3v2 start ledger rehash failure; "
            "no rerun is permitted"
        ) from error
    emergency_state["run_start_ledger_sha256"] = run_start_ledger_sha
    try:
        runtime_session = _create_runtime_evidence_session(
            device=device,
            runtime_identity=runtime_identity,
            expected_fit_schedule=expected_schedule,
        )
        emergency_state["runtime_session"] = runtime_session
        emergency_state["runtime_session_start_attempted"] = True
        runtime_session.start()
        emergency_state["runtime_session_started"] = True
    except Exception as error:
        runtime_start_errors = [
            f"runtime_start_failure:{type(error).__name__}"
        ]
        abort_runtime_identity: Mapping[str, Any] | None = None
        try:
            abort_runtime_identity = collect_runtime_identity(device)
        except Exception as identity_error:
            runtime_start_errors.append(
                "runtime_start_identity_recheck_failure:"
                f"{type(identity_error).__name__}"
            )
        abort_process_memory = {
            "process_lifetime_peak_working_set_bytes": 0,
            "process_lifetime_peak_commit_bytes": 0,
        }
        try:
            abort_process_memory = collect_process_lifetime_peak_memory()
        except Exception as memory_error:
            runtime_start_errors.append(
                "runtime_start_process_memory_failure:"
                f"{type(memory_error).__name__}"
            )
        runtime_evidence: dict[str, Any] | None = None
        if "runtime_session" in locals():
            try:
                runtime_evidence = runtime_session.abort(
                    tracker=fit_tracker,
                    terminal_status=(
                        "formal_G3v2_runtime_start_failure_no_rerun"
                    ),
                    measurement_errors=runtime_start_errors,
                    final_runtime_identity=abort_runtime_identity,
                    process_lifetime_memory=abort_process_memory,
                )
            except Exception as abort_error:
                runtime_start_errors.append(
                    "runtime_start_abort_failure:"
                    f"{type(abort_error).__name__}"
                )
        if runtime_evidence is None:
            runtime_evidence = build_invalid_runtime_evidence(
                runtime_identity=runtime_identity,
                expected_fit_schedule=expected_schedule,
                tracker=fit_tracker,
                terminal_status=(
                    "formal_G3v2_runtime_start_failure_no_rerun"
                ),
                measurement_scope="runtime measurement failed to start",
                measurement_errors=runtime_start_errors,
            )
            runtime_evidence["memory"].update(abort_process_memory)
            if "runtime_session" in locals():
                runtime_evidence["cuda"]["peak_reset_count"] = int(
                    getattr(runtime_session, "peak_reset_count", 0)
                )
        runtime_evidence = {
            **runtime_evidence,
            "run_identity_sha256": run_identity_sha,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
        }
        emergency_state["runtime_evidence"] = runtime_evidence
        recovery = {
            "schema": "v15_graph_kbe_terminal_failure_v2",
            "status": "formal_G3v2_runtime_start_failure_no_rerun",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
            "runtime_evidence": runtime_evidence,
            "runtime_evidence_canonical_sha256": canonical_sha256(
                runtime_evidence
            ),
            "confirmation_outcomes_used": False,
        }
        recovery_receipt = _new_exclusive_write_receipt(
            terminal_failure_ledger, recovery
        )
        emergency_state["terminal_failure_ledger_receipt"] = (
            recovery_receipt
        )
        _write_json_exclusive(
            terminal_failure_ledger,
            recovery,
            receipt=recovery_receipt,
        )
        emergency_state["terminal_failure_ledger_durable"] = (
            _receipt_confirms_durable(
                terminal_failure_ledger, recovery_receipt
            )
        )
        raise RuntimeError(
            "formal Graph-KBE G3v2 runtime measurement failed to start; "
            "no rerun is permitted"
        ) from error

    temporary = target.parent / (
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.g3v2.tmp"
    )
    emergency_state["temporary_directory"] = temporary
    dataset: dict[str, Any] | None = None
    execution_failure_artifact_pending = False
    temporary_creation_error: Exception | None = None
    try:
        dataset = load_verified_full_state_kbe_dataset(
            dataset_dir,
            expected_manifest_sha256=str(preflight["dataset_manifest_sha256"]),
        )
        if (
            str(dataset.get("dataset_sha256", ""))
            != str(preflight["dataset_sha256"])
            or str(dataset.get("dataset_manifest_sha256", ""))
            != str(preflight["dataset_manifest_sha256"])
            or str(dataset.get("source_commit", ""))
            != str(preflight["generator_source_commit"])
        ):
            raise RuntimeError(
                "Graph-KBE dataset identity drifted after the run ledger"
            )
        result = _run_graph_kbe_development_in_directory(
            dataset,
            protocol=protocol,
            output_dir=temporary,
            git_identity=git_identity,
            device=device,
            fit_tracker=fit_tracker,
        )
        if not isinstance(result, Mapping):
            raise ValueError(
                "formal Graph-KBE scientific runner must return a mapping"
            )
        result = dict(result)
        if not isinstance(result.get("status"), str) or not result["status"]:
            raise ValueError(
                "formal Graph-KBE scientific result requires a status"
            )
    except Exception as error:
        try:
            temporary.mkdir(parents=True, exist_ok=True)
        except Exception as mkdir_error:
            temporary_creation_error = mkdir_error
        blocked_status, failure_class = _development_exception_classification(
            error
        )
        result = {
            "schema": "v15_graph_kbe_development_execution_failure_v2",
            "status": blocked_status,
            "failure_class": failure_class,
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "dataset_sha256": str(preflight.get("dataset_sha256", "")),
            "dataset_manifest_sha256": str(
                preflight.get("dataset_manifest_sha256", "")
            ),
            "protocol_sha256": protocol_sha,
            "source_commit": str(git_identity.get("source_commit", "")),
            "confirmation_outcomes_used": False,
        }
        execution_failure_artifact_pending = True

    scientific_status = str(result["status"])
    failure_artifact_write_error: Exception | None = None
    if execution_failure_artifact_pending and temporary_creation_error is None:
        try:
            _write_json_atomic(temporary / "execution_failure.json", result)
        except Exception as error:
            failure_artifact_write_error = error
    artifact_reverify_error: Exception | None = None
    try:
        verify_full_state_kbe_dataset_artifact_bytes(dataset_dir, preflight)
    except Exception as error:
        artifact_reverify_error = error
    final_runtime_error: Exception | None = None
    try:
        final_runtime_identity = collect_runtime_identity(device)
    except Exception as error:
        final_runtime_error = error
        final_runtime_identity = runtime_identity
    process_memory_error: Exception | None = None
    try:
        process_lifetime_memory = collect_process_lifetime_peak_memory()
    except Exception as error:
        process_memory_error = error
        process_lifetime_memory = {
            "process_lifetime_peak_working_set_bytes": 0,
            "process_lifetime_peak_commit_bytes": 0,
        }
    run_start_ledger_rehash_error: Exception | None = None
    try:
        run_start_ledger_unchanged = (
            run_start_ledger.is_file()
            and _file_sha256(run_start_ledger) == run_start_ledger_sha
        )
    except Exception as error:
        run_start_ledger_rehash_error = error
        run_start_ledger_unchanged = False
    try:
        runtime_evidence = runtime_session.finalize(
            tracker=fit_tracker,
            terminal_status=scientific_status,
            final_runtime_identity=final_runtime_identity,
            process_lifetime_memory=process_lifetime_memory,
        )
    except Exception as error:
        finalize_errors = [
            f"runtime_finalize_failure:{type(error).__name__}"
        ]
        try:
            runtime_evidence = runtime_session.abort(
                tracker=fit_tracker,
                terminal_status=scientific_status,
                measurement_errors=finalize_errors,
                final_runtime_identity=(
                    final_runtime_identity
                    if final_runtime_error is None
                    else None
                ),
                process_lifetime_memory=process_lifetime_memory,
            )
        except Exception as abort_error:
            finalize_errors.append(
                f"runtime_abort_failure:{type(abort_error).__name__}"
            )
            runtime_evidence = build_invalid_runtime_evidence(
                runtime_identity=runtime_identity,
                expected_fit_schedule=expected_schedule,
                tracker=fit_tracker,
                terminal_status=scientific_status,
                measurement_scope=(
                    "post-ledger dataset verification, load, and scientific "
                    "computation through pre-publication runtime finalization"
                ),
                measurement_errors=finalize_errors,
            )
            runtime_evidence["memory"].update(process_lifetime_memory)
    if final_runtime_error is not None:
        runtime_evidence = {
            **runtime_evidence,
            "runtime_identity_unchanged": False,
            "runtime_identity_recheck_status": "not_observed",
        }
    emergency_state["runtime_evidence"] = runtime_evidence
    scientific_payload_error: Exception | None = None
    try:
        scientific_files = {
            path.relative_to(temporary).as_posix(): _file_sha256(path)
            for path in sorted(temporary.rglob("*"))
            if path.is_file()
            and path.name
            not in {"sha256_manifest.json", "runtime_evidence.json"}
        }
        scientific_payload_sha: str | None = canonical_sha256(
            {
                "result": _jsonable(
                    {
                        key: value
                        for key, value in result.items()
                        if key != "files"
                    }
                ),
                "files": scientific_files,
            }
        )
    except Exception as error:
        scientific_payload_error = error
        scientific_payload_sha = None
    evidence_errors = list(runtime_evidence.get("measurement_errors", []))
    noninvalidating_diagnostics = list(
        runtime_evidence.get("noninvalidating_measurement_diagnostics", [])
    )
    if temporary_creation_error is not None:
        evidence_errors.append(
            f"temporary_directory_creation_failure:{type(temporary_creation_error).__name__}"
        )
    if failure_artifact_write_error is not None:
        evidence_errors.append(
            f"scientific_failure_artifact_write_failure:{type(failure_artifact_write_error).__name__}"
        )
    if scientific_payload_error is not None:
        evidence_errors.append(
            f"scientific_payload_hash_failure:{type(scientific_payload_error).__name__}"
        )
    if artifact_reverify_error is not None:
        evidence_errors.append(
            f"dataset_reverification_failure:{type(artifact_reverify_error).__name__}"
        )
    if final_runtime_error is not None:
        evidence_errors.append(
            f"runtime_identity_recheck_failure:{type(final_runtime_error).__name__}"
        )
    if (
        process_memory_error is not None
        and scientific_status == "development_model_selected_and_fitted"
    ):
        evidence_errors.append(
            f"process_memory_probe_failure:{type(process_memory_error).__name__}"
        )
    elif process_memory_error is not None:
        noninvalidating_diagnostics.append(
            "process_memory_probe_not_required_after_scientific_failure:"
            f"{type(process_memory_error).__name__}"
        )
    if run_start_ledger_rehash_error is not None:
        evidence_errors.append(
            "run_start_ledger_rehash_failure:"
            f"{type(run_start_ledger_rehash_error).__name__}"
        )
    if not run_start_ledger_unchanged:
        evidence_errors.append("run_start_ledger_drift")
    runtime_evidence = {
        **runtime_evidence,
        "run_identity_sha256": run_identity_sha,
        "run_start_ledger": run_start_ledger.name,
        "run_start_ledger_sha256": run_start_ledger_sha,
        "scientific_terminal_status": scientific_status,
        "scientific_payload_sha256": scientific_payload_sha,
        "runtime_comparability": comparability,
        "noninvalidating_measurement_diagnostics": noninvalidating_diagnostics,
        "measurement_errors": evidence_errors,
        "measurement_valid": not evidence_errors
        and runtime_evidence.get("measurement_valid") is True,
    }
    emergency_state["runtime_evidence"] = runtime_evidence
    runtime_evidence_file_sha: str | None = None
    output_manifest_sha: str | None = None
    try:
        temporary.mkdir(parents=True, exist_ok=True)
        if runtime_evidence["measurement_valid"] is not True:
            result = {
                "schema": "v15_graph_kbe_development_execution_failure_v2",
                "status": "blocked_development_runtime_evidence_failure",
                "failure_class": "runtime_evidence_invalid",
                "scientific_terminal_status": scientific_status,
                "runtime_measurement_errors": evidence_errors,
                "dataset_sha256": str(preflight["dataset_sha256"]),
                "dataset_manifest_sha256": str(
                    preflight["dataset_manifest_sha256"]
                ),
                "protocol_sha256": protocol_sha,
                "source_commit": str(git_identity["source_commit"]),
                "confirmation_outcomes_used": False,
            }
            runtime_evidence["terminal_status"] = result["status"]
            _write_json_atomic(
                temporary / "runtime_evidence_failure.json", result
            )
        _write_json_atomic(
            temporary / "runtime_evidence.json", runtime_evidence
        )
        runtime_evidence_file_sha = _file_sha256(
            temporary / "runtime_evidence.json"
        )
        files = {
            path.relative_to(temporary).as_posix(): _file_sha256(path)
            for path in sorted(temporary.rglob("*"))
            if path.is_file() and path.name != "sha256_manifest.json"
        }
        result = {
            **result,
            "run_identity_sha256": run_identity_sha,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
            "runtime_evidence_file": "runtime_evidence.json",
            "runtime_evidence_sha256": runtime_evidence_file_sha,
            "runtime_comparability": comparability,
            "files": files,
        }
        stale_manifest = temporary / "sha256_manifest.json"
        _write_json_atomic(stale_manifest, result)
        output_manifest_sha = _file_sha256(stale_manifest)
        finished_at_utc = runtime_evidence.get("finished_at_utc")
        if not isinstance(finished_at_utc, str) or not finished_at_utc:
            finished_at_utc = _utc_now_z()
        terminal_payload = {
            "schema": "v15_graph_kbe_development_run_terminal_v1",
            "status": str(result["status"]),
            "run_identity_sha256": run_identity_sha,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
            "target_directory": str(target),
            "output_manifest": "sha256_manifest.json",
            "output_manifest_sha256": output_manifest_sha,
            "runtime_evidence": "runtime_evidence.json",
            "runtime_evidence_sha256": runtime_evidence_file_sha,
            "finished_at_utc": finished_at_utc,
            "confirmation_outcomes_used": False,
        }
        run_terminal_receipt = _new_exclusive_write_receipt(
            run_terminal_ledger, terminal_payload
        )
        emergency_state["run_terminal_ledger_receipt"] = (
            run_terminal_receipt
        )
        _fsync_tree_files(temporary)
        os.replace(temporary, target)
        _write_json_exclusive(
            run_terminal_ledger,
            terminal_payload,
            receipt=run_terminal_receipt,
        )
        if not _receipt_marks_fsync_complete(
            run_terminal_ledger, run_terminal_receipt
        ):
            raise OSError("terminal ledger durability receipt is invalid")
        emergency_state["run_terminal_ledger_durable"] = True
        run_terminal_ledger_sha = _file_sha256(run_terminal_ledger)
        if run_terminal_ledger_sha != run_terminal_receipt["expected_sha256"]:
            raise RuntimeError("terminal ledger bytes differ from its receipt")
    except Exception as finalization_error:
        if _receipt_confirms_durable(
            run_terminal_ledger,
            emergency_state.get("run_terminal_ledger_receipt"),
        ):
            emergency_state["run_terminal_ledger_durable"] = True
            raise
        recovery = {
            "schema": "v15_graph_kbe_terminal_failure_v2",
            "status": (
                "formal_G3v2_post_ledger_finalization_failure_no_rerun"
            ),
            "exception_type": type(finalization_error).__name__,
            "exception_message": str(finalization_error),
            "target_directory": str(target),
            "target_exists": target.exists(),
            "temporary_directory": temporary.name,
            "temporary_directory_existed": temporary.exists(),
            "temporary_directory_removed": False,
            "temporary_directory_preserved": temporary.exists(),
            "cleanup_attempted": False,
            "cleanup_exception_type": None,
            "cleanup_exception_message": None,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha,
            "attempted_output_manifest_sha256": output_manifest_sha,
            "runtime_evidence": runtime_evidence,
            "runtime_evidence_canonical_sha256": canonical_sha256(
                runtime_evidence
            ),
            "runtime_evidence_file_sha256": runtime_evidence_file_sha,
            "confirmation_outcomes_used": False,
        }
        try:
            recovery_receipt = _new_exclusive_write_receipt(
                terminal_failure_ledger, recovery
            )
            emergency_state["terminal_failure_ledger_receipt"] = (
                recovery_receipt
            )
            _write_json_exclusive(
                terminal_failure_ledger,
                recovery,
                receipt=recovery_receipt,
            )
            emergency_state["terminal_failure_ledger_durable"] = (
                _receipt_confirms_durable(
                    terminal_failure_ledger, recovery_receipt
                )
            )
        except Exception as recovery_error:
            raise RuntimeError(
                "formal Graph-KBE G3v2 finalization and recovery-ledger failure"
            ) from recovery_error
        raise RuntimeError(
            "formal Graph-KBE G3v2 post-ledger finalization failure; "
            "no rerun is permitted"
        ) from finalization_error
    return {
        **result,
        "run_terminal_ledger": run_terminal_ledger.name,
        "run_terminal_ledger_sha256": run_terminal_ledger_sha,
    }


def run_graph_kbe_development_from_artifact(
    *,
    dataset_dir: str | Path,
    protocol: Mapping[str, Any],
    output_dir: str | Path,
    git_identity: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    """Run G3v2 and terminalize every uncaught post-ledger exit."""

    emergency_state: dict[str, Any] = {}
    try:
        return _run_graph_kbe_development_from_artifact_impl(
            dataset_dir=dataset_dir,
            protocol=protocol,
            output_dir=output_dir,
            git_identity=git_identity,
            device=device,
            emergency_state=emergency_state,
        )
    except BaseException as error:
        try:
            _write_post_ledger_emergency_recovery(
                state=emergency_state,
                error=error,
            )
        except BaseException as recovery_error:
            if hasattr(error, "add_note"):
                error.add_note(
                    "post-ledger emergency recovery also failed: "
                    f"{type(recovery_error).__name__}: {recovery_error}"
                )
        raise


def run_graph_kbe_development_from_dataset(
    dataset: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    output_dir: str | Path,
    git_identity: Mapping[str, Any],
    device: str,
    fit_tracker: Any | None = None,
) -> dict[str, Any]:
    """Run G3 as one atomic success-or-blocked evidence transaction."""

    dataset_validation_source = _validate_or_accept_verified_dataset(dataset)
    if git_identity.get("source_tree_clean") is not True:
        raise RuntimeError("Graph-KBE development requires a clean source tree")
    provenance_audit = {
        **_validate_development_dataset_provenance(
            dataset,
            protocol=protocol,
            git_identity=git_identity,
        ),
        "dataset_validation_source": dataset_validation_source,
    }
    training_data_provenance = _training_data_provenance_from_dataset(
        dataset, provenance_audit
    )
    target = Path(output_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"formal evidence output is not empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.rmdir()
    run_start_ledger = target.parent / f".{target.name}.run_started.json"
    run_start_payload = {
        "schema": "v15_graph_kbe_development_run_start_v1",
        "status": "formal_G3_started_no_rerun_same_identity",
        "target_directory": target.name,
        "dataset_sha256": str(dataset["dataset_sha256"]),
        "dataset_manifest_sha256": str(
            provenance_audit["dataset_manifest_sha256"]
        ),
        "protocol_sha256": canonical_sha256(protocol),
        "source_commit": str(git_identity["source_commit"]),
        "generator_source_commit": str(dataset["source_commit"]),
        "raw_freeze_sha256": str(provenance_audit["raw_freeze_sha256"]),
        "device": str(device),
        "confirmation_outcomes_used": False,
    }
    try:
        _write_json_exclusive(run_start_ledger, run_start_payload)
    except FileExistsError as error:
        raise FileExistsError(
            "formal Graph-KBE G3 run already started for this target"
        ) from error
    run_start_ledger_sha256 = _file_sha256(run_start_ledger)
    temporary = target.parent / (
        f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.g3.tmp"
    )
    terminal_failure_ledger = (
        target.parent / f".{target.name}.terminal_failure.json"
    )
    try:
        try:
            result = _run_graph_kbe_development_in_directory(
                dataset,
                protocol=protocol,
                output_dir=temporary,
                git_identity=git_identity,
                device=device,
                fit_tracker=fit_tracker,
            )
        except Exception as error:
            temporary.mkdir(parents=True, exist_ok=True)
            error_text = str(error).lower()
            if isinstance(error, FloatingPointError):
                blocked_status = "blocked_development_nonfinite_training"
                failure_class = "numerical_nonfinite"
            elif (
                isinstance(error, RuntimeError)
                and "out of memory" in error_text
            ):
                blocked_status = "blocked_development_resource_exhausted"
                failure_class = "device_out_of_memory"
            elif isinstance(error, ValueError):
                blocked_status = "blocked_development_contract_error"
                failure_class = "contract_violation"
            else:
                blocked_status = "blocked_development_execution_error"
                failure_class = "unexpected_execution_error"
            failure = {
                "schema": "v15_graph_kbe_development_execution_failure_v1",
                "status": blocked_status,
                "failure_class": failure_class,
                "exception_type": type(error).__name__,
                "exception_message": str(error),
                "dataset_sha256": str(dataset.get("dataset_sha256", "")),
                "dataset_manifest_sha256": str(
                    dataset.get("dataset_manifest_sha256", "")
                ),
                "protocol_sha256": canonical_sha256(protocol),
                "source_commit": str(
                    git_identity.get("source_commit", "")
                ),
                "generator_source_commit": str(
                    dataset.get("source_commit", "")
                ),
                "provenance_audit": provenance_audit,
                "training_data_provenance": training_data_provenance,
                "run_start_ledger": run_start_ledger.name,
                "run_start_ledger_sha256": run_start_ledger_sha256,
                "confirmation_outcomes_used": False,
            }
            _write_json_atomic(
                temporary / "execution_failure.json", failure
            )
            files = {
                path.relative_to(temporary).as_posix(): _file_sha256(path)
                for path in sorted(temporary.rglob("*"))
                if path.is_file() and path.name != "sha256_manifest.json"
            }
            result = {**failure, "files": files}
        result = {
            **result,
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha256,
        }
        _write_json_atomic(temporary / "sha256_manifest.json", result)
        os.replace(temporary, target)
        return result
    except Exception as publish_error:
        temporary_existed = temporary.exists()
        temporary_removed = not temporary_existed
        cleanup_error: Exception | None = None
        if temporary_existed:
            try:
                shutil.rmtree(temporary)
                temporary_removed = True
            except Exception as error:
                cleanup_error = error
        recovery = {
            "schema": "v15_graph_kbe_terminal_failure_v1",
            "status": "formal_G3_terminal_publish_failure_no_rerun",
            "target_directory": target.name,
            "target_exists": target.exists(),
            "temporary_directory": temporary.name,
            "temporary_directory_existed": temporary_existed,
            "temporary_directory_removed": temporary_removed,
            "temporary_directory_preserved": temporary.exists(),
            "cleanup_exception_type": (
                type(cleanup_error).__name__ if cleanup_error else None
            ),
            "cleanup_exception_message": (
                str(cleanup_error) if cleanup_error else None
            ),
            "exception_type": type(publish_error).__name__,
            "exception_message": str(publish_error),
            "run_start_ledger": run_start_ledger.name,
            "run_start_ledger_sha256": run_start_ledger_sha256,
            "dataset_sha256": str(dataset.get("dataset_sha256", "")),
            "protocol_sha256": canonical_sha256(protocol),
            "source_commit": str(git_identity.get("source_commit", "")),
            "confirmation_outcomes_used": False,
        }
        try:
            _write_json_exclusive(terminal_failure_ledger, recovery)
        except Exception as recovery_error:
            raise RuntimeError(
                "formal Graph-KBE terminal publish failure and recovery "
                "ledger write failure"
            ) from recovery_error
        raise RuntimeError(
            "formal Graph-KBE terminal publish failure; no rerun is "
            f"permitted; recovery ledger: {terminal_failure_ledger.name}"
        ) from publish_error


def _normal_path(value: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(value))))


def _expected_development_paths(
    repo_root: Path, protocol: Mapping[str, Any]
) -> dict[str, Path]:
    logical = Path(str(protocol["storage"]["logical_run_root"]))
    development = dict(protocol["bank_generation"]["development"])
    materialization = dict(protocol["materialization"])
    selection = dict(protocol["development_selection"])
    return {
        "raw": repo_root / logical / str(development["output_directory"]),
        "dataset": repo_root
        / logical
        / str(materialization["output_directory"]),
        "selection": repo_root
        / logical
        / str(selection["output_directory"]),
    }


def _expected_validation_paths(
    repo_root: Path, protocol: Mapping[str, Any]
) -> dict[str, Path]:
    freeze = dict(protocol["validation_freeze"])
    return {
        "raw": repo_root
        / Path(*PurePosixPath(str(freeze["output_directory"])).parts),
        "development_model": repo_root
        / Path(
            *PurePosixPath(
                str(freeze["development_model_directory"])
            ).parts
        ),
        "output": repo_root
        / Path(
            *PurePosixPath(
                str(freeze["evaluation_output_directory"])
            ).parts
        ),
    }


def _validate_formal_device(
    protocol: Mapping[str, Any],
    *,
    mode: str,
    supplied_device: str,
) -> str:
    if str(mode) not in {
        "development-selection",
        "exact-oracle-audit",
        "frozen-validation-one-look",
    }:
        raise ValueError("formal GPU device validation received a non-GPU mode")
    runtime_device = str(dict(protocol.get("runtime", {})).get("gpu_device", ""))
    oracle_device = str(
        dict(protocol.get("exact_oracle_training_audit", {})).get("device", "")
    )
    if (
        not runtime_device.startswith("cuda:")
        or oracle_device != runtime_device
    ):
        raise ValueError("Graph-KBE protocol device contracts differ")
    supplied = str(supplied_device)
    if supplied != runtime_device:
        raise ValueError("formal device differs from the Graph-KBE protocol")
    return runtime_device


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/full_state_graph_kbe_preregistration.json"),
    )
    parser.add_argument(
        "--mode",
        choices=(
            "materialize-development",
            "development-selection",
            "exact-oracle-audit",
            "validation-hash-preflight",
            "frozen-validation-one-look",
            "independent-no-fit-verifier",
            "post-g5-no-fit-diagnostic",
        ),
        required=True,
    )
    parser.add_argument("--raw-run-dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from .full_state_graph_bank_runner import (
        resolve_git_identity,
        validate_current_graph_kbe_validation_freeze,
    )

    args = _build_parser().parse_args(argv)
    root = args.repo_root.resolve()
    protocol_path = (
        args.protocol if args.protocol.is_absolute() else root / args.protocol
    )
    canonical_protocol_path = (
        root / "configs" / "v15_full_state_graph_kbe_preregistration.json"
    ).resolve()
    if protocol_path.resolve() != canonical_protocol_path:
        raise ValueError("formal Graph-KBE CLI protocol path is not canonical")
    protocol = _load_json_object(protocol_path)
    gpu_modes = {
        "development-selection",
        "exact-oracle-audit",
        "frozen-validation-one-look",
    }
    formal_device = (
        _validate_formal_device(
            protocol,
            mode=str(args.mode),
            supplied_device=str(args.device),
        )
        if args.mode in gpu_modes
        else None
    )
    identity = resolve_git_identity(root, require_clean=True)
    if args.mode == "post-g5-no-fit-diagnostic":
        expected_validation = _expected_validation_paths(root, protocol)
        if args.output_dir is None:
            raise ValueError(
                "post-g5-no-fit-diagnostic requires --output-dir"
            )
        supplied_output = (
            args.output_dir
            if args.output_dir.is_absolute()
            else root / args.output_dir
        )
        if _normal_path(supplied_output) != _normal_path(
            expected_validation["output"]
        ):
            raise ValueError(
                "validation result path differs from the freeze"
            )
        result = audit_graph_kbe_g5_post_result(
            supplied_output,
            expected_validation["development_model"],
            protocol,
        )
        print(_strict_json_dumps(result))
        return 0
    if args.mode == "exact-oracle-audit":
        result = run_exact_micro_oracle_training_audit(
            audit_contract=dict(protocol["exact_oracle_training_audit"]),
            model_contract=dict(protocol["model"]),
            device=str(formal_device),
        )
        print(_strict_json_dumps(result))
        return 0 if result["audit_passed"] else 2
    if args.mode in {
        "validation-hash-preflight",
        "frozen-validation-one-look",
        "independent-no-fit-verifier",
    }:
        validated_freeze = validate_current_graph_kbe_validation_freeze(
            root,
            protocol,
            current_commit=str(identity["source_commit"]),
        )
        expected_validation = _expected_validation_paths(root, protocol)
        if args.mode == "independent-no-fit-verifier":
            if args.output_dir is None:
                raise ValueError(
                    "independent-no-fit-verifier requires --output-dir"
                )
            supplied_output = (
                args.output_dir
                if args.output_dir.is_absolute()
                else root / args.output_dir
            )
            if _normal_path(supplied_output) != _normal_path(
                expected_validation["output"]
            ):
                raise ValueError(
                    "validation result path differs from the freeze"
                )
            result = verify_graph_kbe_frozen_validation_result(
                supplied_output,
                protocol=protocol,
            )
            print(_strict_json_dumps(result))
            return 0
        if args.raw_run_dir is None:
            raise ValueError(f"{args.mode} requires --raw-run-dir")
        supplied_raw = (
            args.raw_run_dir
            if args.raw_run_dir.is_absolute()
            else root / args.raw_run_dir
        )
        if _normal_path(supplied_raw) != _normal_path(
            expected_validation["raw"]
        ):
            raise ValueError("validation bank path differs from the freeze")
        if args.mode == "validation-hash-preflight":
            result = preflight_graph_kbe_validation_bank(
                supplied_raw,
                validation_freeze=validated_freeze,
                expected_freeze_commit=str(identity["source_commit"]),
                expected_worker_slots=int(
                    dict(protocol["runtime_pilot"])[
                        "selected_worker_slots"
                    ]
                ),
            )
            print(_strict_json_dumps(result))
            return 0
        if args.output_dir is None:
            raise ValueError(
                "frozen-validation-one-look requires --output-dir"
            )
        supplied_output = (
            args.output_dir
            if args.output_dir.is_absolute()
            else root / args.output_dir
        )
        if _normal_path(supplied_output) != _normal_path(
            expected_validation["output"]
        ):
            raise ValueError(
                "validation result path differs from the freeze"
            )
        result = run_graph_kbe_frozen_validation_one_look(
            raw_run_dir=supplied_raw,
            development_model_dir=expected_validation["development_model"],
            output_dir=supplied_output,
            protocol=protocol,
            git_identity=identity,
            device=str(formal_device),
        )
        print(_strict_json_dumps(result))
        return (
            0
            if str(result["gate"]["status"])
            == "G5A_and_G5B_passed"
            else 2
        )
    expected = _expected_development_paths(root, protocol)
    if args.output_dir is None:
        raise ValueError("formal Graph-KBE mode requires --output-dir")
    supplied_output = (
        args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    )
    if args.mode == "materialize-development":
        if args.raw_run_dir is None:
            raise ValueError("materialize-development requires --raw-run-dir")
        supplied_raw = (
            args.raw_run_dir
            if args.raw_run_dir.is_absolute()
            else root / args.raw_run_dir
        )
        if (
            _normal_path(supplied_raw) != _normal_path(expected["raw"])
            or _normal_path(supplied_output) != _normal_path(expected["dataset"])
        ):
            raise ValueError("development materialization paths differ from protocol")
        result = materialize_graph_kbe_development(
            raw_run_dir=supplied_raw,
            output_dir=supplied_output,
            protocol=protocol,
            git_identity=identity,
        )
        print(_strict_json_dumps(result))
        return 0
    if args.dataset_dir is None:
        raise ValueError("development-selection requires --dataset-dir")
    supplied_dataset = (
        args.dataset_dir if args.dataset_dir.is_absolute() else root / args.dataset_dir
    )
    if (
        _normal_path(supplied_dataset) != _normal_path(expected["dataset"])
        or _normal_path(supplied_output) != _normal_path(expected["selection"])
    ):
        raise ValueError("development selection paths differ from protocol")
    result = run_graph_kbe_development_from_artifact(
        dataset_dir=supplied_dataset,
        protocol=protocol,
        output_dir=supplied_output,
        git_identity=identity,
        device=str(formal_device),
    )
    print(_strict_json_dumps(result))
    return 0 if str(result.get("status", "")).endswith("fitted") else 2


if __name__ == "__main__":
    raise SystemExit(main())
