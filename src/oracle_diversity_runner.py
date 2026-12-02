"""Authenticated, resumable runners for oracle-diversity."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .budgeted_action_ranking_runner import run_paired_action_matrix
from .engineering_action_catalog import canonical_sha256
from .oracle_diversity import (
    action_resource_signature,
    assess_candidate_context,
    build_candidate_contexts,
    build_confirmation_intervals,
    build_context_freeze,
    build_method_freeze,
    build_oracle_physical_cells,
    build_oracle_ranking_candidates,
    build_seed_registry,
    build_seeded_random_oracle_distribution,
    compile_primary_action_support,
    evaluate_confirmation_publication_gate,
    evaluate_oracle_method,
    file_sha256,
    load_oracle_protocol,
    select_oracle_worker_plan,
    select_oracle_diverse_contexts,
    select_qualification_shortlist,
    validate_attempt_ledger,
    validate_context_freeze,
    validate_diagnosis_bound_grid_revision,
    validate_method_freeze,
    validate_method_iteration_ledger,
    validate_seed_registry,
)

NATIVE_THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_SIMULATION_CHUNK_SIZE = 8
oracle_STAGE_IDS = (
    "preflight",
    "scout",
    "qualify",
    "freeze-contexts",
    "method-proposals",
    "method-truth",
    "evaluate-method",
    "freeze-method",
    "confirmation-proposals",
    "confirmation-truth",
    "confirmation-analysis",
)

_PROPOSAL_FORBIDDEN_FRAGMENTS = (
    "outcome",
    "truth",
    "uplift",
    "success",
    "regret",
    "oracle",
    "paired_delta",
)
_oracle_METHOD_IDS = (
    "G2_KBE_1",
    "RA_G2_025_fixed_weight_no_retune",
    "projected_ridge",
    "structural_bottleneck",
    "G2_score_per_cost",
    "seeded_random",
    "G2_KBE_1_mechanism_stratified_epsilon_cost",
)


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError(f"JSON object required: {path}")
    return deepcopy(dict(value))


def initialize_stage_run(
    stage_root: str | Path,
    *,
    command: Mapping[str, Any],
) -> dict[str, Any]:
    """Write or authenticate the command manifest before stage work starts."""

    root = Path(stage_root)
    manifest_path = root / "command_manifest.json"
    command_value = deepcopy(dict(command))
    expected = {
        "schema_version": "oracle-diversity-command-manifest-v1",
        "command": command_value,
    }
    expected["command_manifest_sha256"] = canonical_sha256(expected)
    if root.exists() and any(root.iterdir()):
        if not manifest_path.is_file():
            raise RuntimeError("oracle stage directory is nonempty without a manifest")
        observed = _load_json(manifest_path)
        observed_identity = str(observed.pop("command_manifest_sha256", ""))
        if canonical_sha256(observed) != observed_identity:
            raise ValueError("oracle command manifest identity differs")
        observed["command_manifest_sha256"] = observed_identity
        if observed != expected:
            raise ValueError("oracle command manifest differs from the requested stage")
        return {**observed, "resumed": True}
    root.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(manifest_path, expected)
    return {**expected, "resumed": False}


def append_stage_event(
    stage_root: str | Path,
    event: Mapping[str, Any],
) -> dict[str, Any]:
    """Append one human-visible, non-scientific stage progress event."""

    root = Path(stage_root)
    manifest = _load_json(root / "command_manifest.json")
    manifest_identity = str(manifest.get("command_manifest_sha256", ""))
    events_path = root / "events.jsonl"
    event_index = 1
    if events_path.is_file():
        event_index += sum(
            1
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    row = {
        "schema_version": "oracle-stage-event-v1",
        "event_index": event_index,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "command_manifest_sha256": manifest_identity,
        **deepcopy(dict(event)),
    }
    with events_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True)
        )
        handle.write("\n")
    return row


def build_runtime_environment_manifest(
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Authenticate the one-native-thread worker environment."""

    source = os.environ if environment is None else environment
    values = {key: str(source.get(key, "")) for key in NATIVE_THREAD_ENVIRONMENT_KEYS}
    for key, value in values.items():
        if value != "1":
            raise RuntimeError(f"oracle CPU truth requires {key}=1")
    return {
        "schema_version": "oracle-diversity-runtime-environment-v1",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "native_threads_per_worker": 1,
        "native_thread_environment": values,
        "gpu_owned_by_cpu_truth": False,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the frozen single-parser oracle stage CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=oracle_STAGE_IDS)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--grid-version", type=int, default=1)
    parser.add_argument("--iteration-id")
    parser.add_argument("--development-model-dir")
    parser.add_argument("--device", default="cuda:0")
    return parser


def _identified_payload(
    payload: Mapping[str, Any],
    *,
    identity_field: str,
) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value[identity_field] = canonical_sha256(value)
    return value


def _load_identified_payload(
    path: Path,
    *,
    identity_field: str,
) -> dict[str, Any]:
    value = _load_json(path)
    observed = str(value.pop(identity_field, "")).lower()
    if canonical_sha256(value) != observed:
        raise ValueError(f"oracle artifact identity differs: {path}")
    value[identity_field] = observed
    return value


def _require_sha256(value: Any, *, name: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return digest


def _require_git_commit(value: Any, *, name: str) -> str:
    commit = str(value).lower()
    if len(commit) != 40 or any(
        character not in "0123456789abcdef" for character in commit
    ):
        raise ValueError(f"{name} must be a full Git commit")
    return commit


def _reject_proposal_outcome_fields(value: Any, *, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, nested in value.items():
            key = str(raw_key).lower()
            if any(fragment in key for fragment in _PROPOSAL_FORBIDDEN_FRAGMENTS):
                raise ValueError(
                    f"oracle proposal contains outcome-dependent field {path}.{raw_key}"
                )
            _reject_proposal_outcome_fields(nested, path=f"{path}.{raw_key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, nested in enumerate(value):
            _reject_proposal_outcome_fields(nested, path=f"{path}[{index}]")


def validate_oracle_proposal_artifact(
    artifact: Mapping[str, Any],
    *,
    expected_partition_id: str,
    expected_iteration_id: str,
    expected_action_ids: Sequence[str],
    expected_context_ids: Sequence[str],
    expected_protocol_sha256: str,
    expected_context_freeze_identity_sha256: str,
    expected_source_commit: str | None = None,
    expected_method_freeze_identity_sha256: str | None = None,
) -> dict[str, Any]:
    """Authenticate a complete outcome-free eight-context proposal artifact."""

    value = deepcopy(dict(artifact))
    if value.get("schema_version") != "oracle-proposal-artifact-v1":
        raise ValueError("oracle proposal artifact schema differs")
    identity = _require_sha256(
        value.pop("proposal_artifact_identity_sha256", None),
        name="oracle proposal artifact identity",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("oracle proposal artifact identity differs")
    if value.get("status") != "all_52_action_proposals_frozen_before_truth":
        raise ValueError("oracle proposal chronology differs")
    partition_id = str(expected_partition_id)
    iteration_id = str(expected_iteration_id)
    if value.get("partition_id") != partition_id:
        raise ValueError("oracle proposal partition differs")
    if value.get("iteration_id") != iteration_id:
        raise ValueError("oracle proposal iteration differs")
    observed_protocol = _require_sha256(
        value.get("protocol_sha256"),
        name="oracle proposal protocol",
    )
    if observed_protocol != _require_sha256(
        expected_protocol_sha256,
        name="expected oracle proposal protocol",
    ):
        raise ValueError("oracle proposal protocol differs")
    observed_context_freeze = _require_sha256(
        value.get("context_freeze_identity_sha256"),
        name="oracle proposal context freeze",
    )
    if observed_context_freeze != _require_sha256(
        expected_context_freeze_identity_sha256,
        name="expected oracle proposal context freeze",
    ):
        raise ValueError("oracle proposal context freeze differs")
    source_commit = _require_git_commit(
        value.get("source_commit"),
        name="oracle proposal source commit",
    )
    if expected_source_commit is not None and source_commit != _require_git_commit(
        expected_source_commit,
        name="expected oracle proposal source commit",
    ):
        raise ValueError("oracle proposal source commit differs")
    action_ids = [str(action_id) for action_id in expected_action_ids]
    context_ids = [str(context_id) for context_id in expected_context_ids]
    if (
        len(action_ids) != 52
        or len(set(action_ids)) != 52
        or "no_action" not in action_ids
        or value.get("action_ids") != action_ids
        or int(value.get("action_count", 0)) != 52
    ):
        raise ValueError("oracle proposal action support differs")
    if len(context_ids) != 8 or len(set(context_ids)) != 8:
        raise ValueError("oracle expected proposal contexts differ")
    contexts = [deepcopy(dict(row)) for row in value.get("contexts", ())]
    if (
        int(value.get("analysis_context_count", 0)) != 8
        or [str(row.get("analysis_context_id", "")) for row in contexts] != context_ids
    ):
        raise ValueError("oracle proposal context support differs")
    for context in contexts:
        context_id = str(context["analysis_context_id"])
        for field in (
            "proposal_config_sha256",
            "proposal_seed_vector_sha256",
            "proposal_state_bank_manifest_sha256",
        ):
            _require_sha256(context.get(field), name=f"oracle proposal {field}")
        proposal_rows = [
            deepcopy(dict(row)) for row in context.get("proposal_rows", ())
        ]
        _reject_proposal_outcome_fields(
            proposal_rows,
            path=f"contexts[{context_id}].proposal_rows",
        )
        if [str(row.get("action_id", "")) for row in proposal_rows] != action_ids:
            raise ValueError("oracle proposal row action support differs")
        for row in proposal_rows:
            scores = row.get("proposal_scores")
            if not isinstance(scores, Mapping) or set(scores) != {
                "G2_KBE_1",
                "projected_ridge",
                "RA_G2_025",
            }:
                raise ValueError("oracle proposal score support differs")
            if not all(math.isfinite(float(score)) for score in scores.values()):
                raise ValueError("oracle proposal scores must be finite")
        ranking = dict(context.get("ranking_candidates", {}))
        if (
            ranking.get("schema_version") != "oracle-diversity-ranking-candidates-v1"
            or ranking.get("analysis_context_id") != context_id
            or ranking.get("iteration_id") != iteration_id
            or int(ranking.get("truth_outcome_read_count", -1)) != 0
            or int(ranking.get("training_fit_count", -1)) != 0
        ):
            raise ValueError("oracle proposal ranking chronology differs")
        full_rankings = dict(ranking.get("full_support_rankings", {}))
        if set(full_rankings) != set(_oracle_METHOD_IDS):
            raise ValueError("oracle proposal method support differs")
        budget_rankings = dict(ranking.get("budget_rankings", {}))
        if set(budget_rankings) != {"0.5", "1", "1.5", "2", "2.5"}:
            raise ValueError("oracle proposal budget support differs")
        for methods in [full_rankings, *budget_rankings.values()]:
            if set(methods) != set(_oracle_METHOD_IDS) or any(
                len(order) != 52 or set(order) != set(action_ids)
                for order in methods.values()
            ):
                raise ValueError("oracle proposal ranking action support differs")
    for key, digest in dict(value.get("model_and_predictor_sha256", {})).items():
        _require_sha256(digest, name=f"oracle proposal model {key}")
    if not value.get("model_and_predictor_sha256"):
        raise ValueError("oracle proposal model hashes are absent")
    if (
        int(value.get("fit_reexecution_count", -1)) != 0
        or int(value.get("weight_retune_count", -1)) != 0
        or int(value.get("truth_outcome_read_count", -1)) != 0
    ):
        raise ValueError("oracle proposal opened truth or refit a model")
    observed_method_freeze = value.get("method_freeze_identity_sha256")
    if expected_method_freeze_identity_sha256 is None:
        if observed_method_freeze is not None:
            raise ValueError("oracle development proposal cannot bind a method freeze")
    elif _require_sha256(
        observed_method_freeze,
        name="oracle proposal method freeze",
    ) != _require_sha256(
        expected_method_freeze_identity_sha256,
        name="expected oracle proposal method freeze",
    ):
        raise ValueError("oracle proposal method freeze differs")
    return {
        "schema_version": "oracle-proposal-artifact-audit-v1",
        "valid": True,
        "proposal_artifact_identity_sha256": identity,
        "partition_id": partition_id,
        "iteration_id": iteration_id,
        "source_commit": source_commit,
        "truth_outcome_read_count": 0,
    }


def authorize_one_look_confirmation(
    *,
    protocol: Mapping[str, Any],
    method_freeze: Mapping[str, Any],
    proposal: Mapping[str, Any],
    terminal_artifact_path: str | Path,
) -> dict[str, Any]:
    """Fail closed before the only frozen confirmation truth look."""

    terminal = Path(terminal_artifact_path)
    if terminal.exists():
        raise RuntimeError("oracle confirmation already has a terminal artifact")
    n_pairs = int(protocol["sampling"]["confirmation_pairs_per_action_cell"])
    look_count = int(protocol["confirmation"]["fixed_look_count"])
    if n_pairs != 1024:
        raise ValueError("oracle confirmation requires exactly 1024 pairs")
    if look_count != 1:
        raise ValueError("oracle confirmation requires exactly one fixed look")
    freeze_audit = validate_method_freeze(method_freeze, protocol=protocol)
    method_identity = _require_sha256(
        freeze_audit["method_freeze_identity_sha256"],
        name="oracle authorized method freeze",
    )
    if (
        _require_sha256(
            proposal.get("method_freeze_identity_sha256"),
            name="oracle confirmation proposal method freeze",
        )
        != method_identity
    ):
        raise ValueError("oracle confirmation proposal method freeze differs")
    return {
        "schema_version": "oracle-confirmation-authorization-v1",
        "authorized": True,
        "n_pairs_per_action_cell": n_pairs,
        "fixed_look_count": look_count,
        "method_freeze_identity_sha256": method_identity,
    }


def _stage_roots(
    *,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> dict[str, Path]:
    version = int(grid_version)
    if version <= 0:
        raise ValueError("oracle grid version must be positive")
    result_base = Path(results_root)
    runtime_base = Path(runtime_root)
    grid_name = f"grid_r{version:03d}"
    preflight_result_base = result_base / "preflight"
    preflight_runtime_base = runtime_base / "preflight"
    preflight_result = (
        preflight_result_base if version == 1 else preflight_result_base / grid_name
    )
    preflight_runtime = (
        preflight_runtime_base if version == 1 else preflight_runtime_base / grid_name
    )
    return {
        "preflight_result": preflight_result,
        "preflight_runtime": preflight_runtime,
        "grid_result": result_base / "context_freeze" / grid_name,
        "grid_runtime": runtime_base / "context_development" / grid_name,
        "ledger": result_base / "context_freeze" / "attempt_ledger.json",
        "context_freeze": (
            result_base
            / "context_freeze"
            / grid_name
            / "freeze"
            / "context_freeze.json"
        ),
        "method_result": result_base / "method_dev_method_development",
        "method_runtime": runtime_base / "method_development",
        "method_freeze_result": result_base / "method_freeze_proposal_freeze",
        "confirmation_runtime": runtime_base / "confirmation",
        "confirmation_result": result_base / "confirmation_confirmation",
    }


def derive_effective_truth_worker_plan(
    selected_plan: Mapping[str, Any],
    *,
    n_pairs: int,
    action_count: int,
) -> dict[str, int]:
    """Redistribute a frozen worker budget when a short scout has few chunks."""

    plan = {
        "worker_slots": int(selected_plan.get("worker_slots", 0)),
        "outer_action_units": int(selected_plan.get("outer_action_units", 0)),
        "inner_workers_per_unit": int(selected_plan.get("inner_workers_per_unit", 0)),
    }
    if (
        min(plan.values()) <= 0
        or plan["outer_action_units"] * plan["inner_workers_per_unit"]
        != plan["worker_slots"]
    ):
        raise ValueError("oracle selected worker plan is inconsistent")
    pairs = int(n_pairs)
    actions = int(action_count)
    if pairs <= 0 or actions <= 0:
        raise ValueError("oracle effective worker plan requires positive work")
    available_chunks = math.ceil(pairs / _SIMULATION_CHUNK_SIZE)
    if available_chunks >= plan["inner_workers_per_unit"]:
        return plan
    inner_workers = max(1, available_chunks)
    outer_units = min(actions, plan["worker_slots"] // inner_workers)
    if outer_units <= 0:
        raise RuntimeError("oracle worker budget cannot schedule one action")
    return {
        "worker_slots": outer_units * inner_workers,
        "outer_action_units": outer_units,
        "inner_workers_per_unit": inner_workers,
    }


def _resolve_protocol_path(repo_root: Path, protocol_path: str | Path) -> Path:
    path = Path(protocol_path)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _resolve_source_identity(
    repo_root: Path,
    *,
    require_clean: bool,
) -> dict[str, Any]:
    from .full_state_graph_bank_runner import resolve_git_identity

    return resolve_git_identity(repo_root, require_clean=require_clean)


def _protocol_at_commit(repo_root: Path, source_commit: str) -> dict[str, Any]:
    commit = _require_git_commit(source_commit, name="oracle prior grid source commit")
    completed = subprocess.run(
        [
            "git",
            "show",
            f"{commit}:configs/oracle_diversity.json",
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    value = json.loads(completed.stdout)
    if not isinstance(value, Mapping):
        raise TypeError("oracle prior grid protocol must be a mapping")
    return deepcopy(dict(value))


def _preflight_grid_revision_audit(
    *,
    repo_root: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
    grid_version: int,
) -> dict[str, Any] | None:
    version = int(grid_version)
    protocol_version = int(protocol["context_development"]["grid_version"])
    if protocol_version != version:
        raise ValueError("oracle CLI and protocol grid versions differ")
    if version == 1:
        return None
    ledger = _load_identified_payload(
        paths["ledger"],
        identity_field="ledger_identity_sha256",
    )
    validate_attempt_ledger(ledger)
    attempts = [deepcopy(dict(row)) for row in ledger.get("attempts", ())]
    if len(attempts) != version - 1:
        raise ValueError("oracle revised grid lacks the complete prior attempt chain")
    previous_attempt = attempts[-1]
    terminal = dict(previous_attempt.get("terminal", {}))
    if (
        previous_attempt.get("stage_id")
        != f"context_r{version - 1:03d}_context_development"
        or terminal.get("status") != "failed"
        or not terminal.get("failure_category")
    ):
        raise ValueError("oracle revised grid requires a closed failed predecessor")
    previous_source = str(
        dict(previous_attempt.get("source_hashes", {})).get("source_commit", "")
    )
    previous_protocol = _protocol_at_commit(repo_root, previous_source)
    audit = validate_diagnosis_bound_grid_revision(
        protocol,
        previous_protocol,
        previous_failure_category=str(terminal["failure_category"]),
        expected_grid_version=version,
    )
    return _identified_payload(
        {
            **audit,
            "ledger_identity_sha256": str(ledger["ledger_identity_sha256"]),
            "previous_attempt_identity_sha256": str(
                previous_attempt["attempt_identity_sha256"]
            ),
            "previous_source_commit": previous_source,
        },
        identity_field="grid_revision_audit_sha256",
    )


def _total_ram_gib() -> float:
    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return float(status.total_physical) / (1024.0**3)
    pages = int(os.sysconf("SC_PHYS_PAGES"))
    page_size = int(os.sysconf("SC_PAGE_SIZE"))
    return float(pages * page_size) / (1024.0**3)


def _write_environment_manifest(stage_root: Path) -> dict[str, Any]:
    manifest = _identified_payload(
        build_runtime_environment_manifest(),
        identity_field="environment_manifest_sha256",
    )
    _write_json_atomic(stage_root / "environment_manifest.json", manifest)
    return manifest


def _write_stage_summary(
    stage_root: Path,
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    command = _load_identified_payload(
        stage_root / "command_manifest.json",
        identity_field="command_manifest_sha256",
    )
    payload = _identified_payload(
        {
            "schema_version": "oracle-stage-summary-v1",
            "command_manifest_sha256": command["command_manifest_sha256"],
            **deepcopy(dict(summary)),
        },
        identity_field="stage_summary_sha256",
    )
    _write_json_atomic(stage_root / "stage_summary.json", payload)
    return payload


def _load_preflight_freeze(paths: Mapping[str, Path]) -> dict[str, Any]:
    return _load_identified_payload(
        paths["preflight_result"] / "protocol_freeze.json",
        identity_field="protocol_freeze_identity_sha256",
    )


def _load_selected_profile(paths: Mapping[str, Path]) -> dict[str, Any]:
    return _load_identified_payload(
        paths["preflight_result"] / "selected_cpu_profile.json",
        identity_field="selected_cpu_profile_sha256",
    )


def _load_pilot_summary(paths: Mapping[str, Path]) -> dict[str, Any]:
    return _load_identified_payload(
        paths["preflight_result"] / "pilot_summary.json",
        identity_field="pilot_summary_sha256",
    )


def _assert_preflight_binding(
    *,
    repo_root: Path,
    protocol: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    freeze: Mapping[str, Any],
    profile: Mapping[str, Any],
    pilot_summary: Mapping[str, Any],
) -> None:
    frozen_source = dict(freeze.get("source_identity", {}))
    frozen_commit = str(frozen_source.get("source_commit", ""))
    current_commit = str(source_identity.get("source_commit", ""))
    if frozen_commit != current_commit:
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", frozen_commit, current_commit],
            cwd=repo_root,
            check=False,
            capture_output=True,
        )
        if ancestor.returncode != 0:
            raise ValueError("oracle preflight source is not an ancestor of HEAD")
        changed_paths = subprocess.run(
            ["git", "diff", "--name-only", frozen_commit, current_commit],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        allowed_config = "configs/oracle_diversity.json"
        allowed_prefix = (
            "artifacts/results/current/oracle_diversity/preflight/"
        )
        if not changed_paths or any(
            path != allowed_config and not path.startswith(allowed_prefix)
            for path in changed_paths
        ):
            raise ValueError("oracle source changed outside the preflight data freeze")
    frozen_protocol_sha256 = str(freeze.get("protocol_sha256", ""))
    if frozen_protocol_sha256 != canonical_sha256(protocol):
        preselection = deepcopy(dict(protocol))
        runtime = dict(preselection.get("runtime", {}))
        selected_plan = runtime.pop("selected_plan", None)
        evidence = runtime.pop("selection_evidence", None)
        preselection["runtime"] = runtime
        if canonical_sha256(preselection) != frozen_protocol_sha256:
            raise ValueError("oracle preflight protocol identity differs")
        expected_evidence = {
            "selected_cpu_profile_sha256": str(profile["selected_cpu_profile_sha256"]),
            "pilot_summary_sha256": str(pilot_summary["pilot_summary_sha256"]),
            "workload_sha256": str(pilot_summary["workload_sha256"]),
            "seed_manifest_sha256": str(pilot_summary["seed_manifest_sha256"]),
        }
        if (
            selected_plan != profile.get("selected_plan")
            or evidence != expected_evidence
        ):
            raise ValueError("oracle selected runtime protocol amendment differs")


def _write_sha256_manifest(
    directory: Path,
    filenames: Sequence[str],
) -> dict[str, Any]:
    files = []
    for filename in filenames:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(
            {
                "path": filename,
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    payload = _identified_payload(
        {
            "schema_version": "oracle-sha256-manifest-v1",
            "files": files,
        },
        identity_field="manifest_identity_sha256",
    )
    _write_json_atomic(directory / "sha256_manifest.json", payload)
    return payload


def _default_simulation(
    config: Mapping[str, Any],
    *,
    base_seed: int,
    n_pairs: int,
    worker_slots: int,
    section_name: str,
) -> dict[str, Any]:
    from .production_design_runner import _simulation_arrays

    return _simulation_arrays(
        config,
        base_seed=int(base_seed),
        n_pairs=int(n_pairs),
        worker_slots=int(worker_slots),
        section_name=str(section_name),
    )


def run_context_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    stage_id: str,
    physical_cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    seed_root: int,
    n_pairs: int,
    worker_plan: Mapping[str, Any],
    raw_root: str | Path,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    """Run or authenticate one oracle paired physical-truth matrix."""

    resolved_stage_id = str(stage_id).strip()
    if not resolved_stage_id:
        raise ValueError("oracle stage ID must be nonempty")
    cells = [deepcopy(dict(row)) for row in physical_cells]
    action_rows = [deepcopy(dict(row)) for row in actions]
    if not cells or not action_rows:
        raise ValueError("oracle truth matrix requires cells and actions")
    for cell in cells:
        observed = canonical_sha256(cell.get("config"))
        if observed != str(cell.get("config_sha256", "")).lower():
            raise ValueError("oracle physical-cell config hash differs")
    stride = int(dict(protocol.get("sampling", {})).get("seed_stride", 0))
    if stride <= 0 or int(n_pairs) <= 0 or int(n_pairs) > stride:
        raise ValueError("oracle pair count must fit the positive seed stride")
    base_seed_by_cell = {
        str(row["physical_cell_id"]): int(seed_root) + index * stride
        for index, row in enumerate(cells)
    }
    protocol_sha256 = canonical_sha256(protocol)
    identity = canonical_sha256(
        {
            "schema_version": "oracle-context-truth-matrix-identity-v1",
            "stage_id": resolved_stage_id,
            "protocol_sha256": protocol_sha256,
            "physical_cells": [
                {
                    "physical_cell_id": str(row["physical_cell_id"]),
                    "config_sha256": str(row["config_sha256"]),
                    "base_seed": base_seed_by_cell[str(row["physical_cell_id"])],
                }
                for row in cells
            ],
            "actions": [
                {
                    "action_id": str(row["action_id"]),
                    "cost": float(row.get("cost", 0.0)),
                    "apply": deepcopy(dict(row.get("apply", {}))),
                }
                for row in action_rows
            ],
            "n_pairs": int(n_pairs),
        }
    )
    matrix = run_paired_action_matrix(
        physical_cells=cells,
        actions=action_rows,
        base_seed_by_cell=base_seed_by_cell,
        n_pairs=int(n_pairs),
        worker_plan=deepcopy(dict(worker_plan)),
        raw_root=raw_root,
        matrix_identity_sha256=identity,
        simulation_fn=simulation_fn,
    )
    matrix["stage_id"] = resolved_stage_id
    matrix["protocol_sha256"] = protocol_sha256
    matrix["base_seed_by_cell"] = base_seed_by_cell
    return matrix


def assess_context_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Re-censor saved physical traces into method-blind context truth."""

    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle matrix arrays_by_cell must be a mapping")
    assessments = []
    for raw_context in sorted(
        contexts,
        key=lambda value: str(value["analysis_context_id"]),
    ):
        context = deepcopy(dict(raw_context))
        cell_id = str(context["physical_cell_id"])
        arrays_by_action = arrays_by_cell.get(cell_id)
        if not isinstance(arrays_by_action, Mapping):
            raise TypeError("oracle context lacks its physical truth arrays")
        baseline = arrays_by_action.get("no_action")
        if not isinstance(baseline, Mapping):
            raise TypeError("oracle physical truth lacks no_action")
        seeds = np.asarray(baseline.get("seeds"), dtype=np.int64).reshape(-1)
        seed_hash = hashlib.sha256(seeds.tobytes()).hexdigest()
        assessments.append(
            assess_candidate_context(
                context=context,
                arrays_by_action=arrays_by_action,
                actions=actions,
                gate=protocol["context_gate"],
                seed_vector_sha256=seed_hash,
            )
        )
    return assessments


def matrix_json_summary(matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Return the authenticated matrix metadata without in-memory raw arrays."""

    return {
        str(key): deepcopy(value)
        for key, value in matrix.items()
        if key != "arrays_by_cell"
    }


_PILOT_ACTION_IDS = (
    "no_action",
    "g_input_buffer_plus_3",
    "d_output_buffer_plus_2",
    "agv_plus_1",
    "g_machine_plus_1_and_agv_plus_1",
    "g_machine_plus_1_and_agv_plus_1_and_g_input_buffer_plus_4",
)


def run_preflight_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    """Authenticate oracle and select a reproducible CPU truth profile."""

    from .full_state_graph_bank_runner import inspect_formal_process_exclusivity
    from .main_aliasing_runner import _PeakProcessTreeMemory

    root = Path(repo_root).resolve()
    resolved_protocol_path = _resolve_protocol_path(root, protocol_path)
    protocol = load_oracle_protocol(resolved_protocol_path, repo_root=root)
    source_identity = _resolve_source_identity(root, require_clean=True)
    environment = build_runtime_environment_manifest()
    process_audit = inspect_formal_process_exclusivity(root)
    if process_audit.get("exclusive") is not True:
        raise RuntimeError("oracle worker pilot requires exclusive formal execution")
    paths = _stage_roots(
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    grid_revision_audit = _preflight_grid_revision_audit(
        repo_root=root,
        protocol=protocol,
        paths=paths,
        grid_version=grid_version,
    )
    stage_root = paths["preflight_result"]
    command = {
        "stage": "preflight",
        "source_commit": source_identity["source_commit"],
        "protocol_path": str(resolved_protocol_path),
        "protocol_file_sha256": file_sha256(resolved_protocol_path),
        "protocol_sha256": canonical_sha256(protocol),
        "runtime_root": str(Path(runtime_root).resolve()),
        "results_root": str(Path(results_root).resolve()),
        "grid_version": int(grid_version),
        "grid_revision_audit_sha256": (
            None
            if grid_revision_audit is None
            else grid_revision_audit["grid_revision_audit_sha256"]
        ),
    }
    initialize_stage_run(stage_root, command=command)
    environment = _identified_payload(
        environment,
        identity_field="environment_manifest_sha256",
    )
    _write_json_atomic(stage_root / "environment_manifest.json", environment)
    if grid_revision_audit is not None:
        _write_json_atomic(
            stage_root / "grid_revision_audit.json",
            grid_revision_audit,
        )
    append_stage_event(stage_root, {"event": "preflight_started"})

    support = compile_primary_action_support(protocol, repo_root=root)
    cells = build_oracle_physical_cells(protocol)
    contexts = build_candidate_contexts(protocol, physical_cells=cells)
    registry = build_seed_registry(protocol, grid_version=int(grid_version))
    seed_audit = validate_seed_registry(registry)
    seed_audit_payload = _identified_payload(
        {
            **seed_audit,
            "seed_registry": registry,
        },
        identity_field="seed_collision_audit_sha256",
    )
    _write_json_atomic(stage_root / "seed_collision_audit.json", seed_audit_payload)

    no_action = next(
        row for row in support["primary_actions"] if row["action_id"] == "no_action"
    )
    smoke = run_context_truth_matrix(
        protocol=protocol,
        stage_id=f"preflight_r{int(grid_version):03d}_smoke",
        physical_cells=[cells[0]],
        actions=[no_action],
        seed_root=int(registry["ranges"]["context_scout"]["start"]),
        n_pairs=8,
        worker_plan={
            "worker_slots": 1,
            "outer_action_units": 1,
            "inner_workers_per_unit": 1,
        },
        raw_root=paths["preflight_runtime"] / "smoke" / "raw_action_matrix",
        simulation_fn=simulation_fn,
    )
    append_stage_event(
        stage_root,
        {
            "event": "smoke_complete",
            "scientific_result_sha256": smoke["scientific_result_sha256"],
        },
    )

    action_by_id = {
        str(row["action_id"]): deepcopy(dict(row)) for row in support["full_actions"]
    }
    if any(action_id not in action_by_id for action_id in _PILOT_ACTION_IDS):
        raise ValueError("oracle pilot action support differs")
    pilot_actions = [action_by_id[action_id] for action_id in _PILOT_ACTION_IDS]
    pilot_seed_root = 202_629_000_001
    pilot_pairs = 128
    pilot_seeds = np.arange(
        pilot_seed_root,
        pilot_seed_root + pilot_pairs,
        dtype=np.int64,
    )
    seed_manifest_sha256 = hashlib.sha256(pilot_seeds.tobytes()).hexdigest()
    workload = {
        "schema_version": "oracle-runtime-pilot-workload-v1",
        "evidence_partition": "calibration_only",
        "confirmation_outcomes_used": False,
        "physical_cell_id": str(cells[0]["physical_cell_id"]),
        "config_sha256": str(cells[0]["config_sha256"]),
        "actions": [
            {
                "action_id": str(row["action_id"]),
                "cost": float(row["cost"]),
                "apply": deepcopy(dict(row["apply"])),
            }
            for row in pilot_actions
        ],
        "base_seed": pilot_seed_root,
        "n_pairs_per_action": pilot_pairs,
    }
    workload_sha256 = canonical_sha256(workload)
    plans = {
        42: {
            "worker_slots": 42,
            "outer_action_units": 3,
            "inner_workers_per_unit": 14,
        },
        48: {
            "worker_slots": 48,
            "outer_action_units": 3,
            "inner_workers_per_unit": 16,
        },
        52: {
            "worker_slots": 52,
            "outer_action_units": 4,
            "inner_workers_per_unit": 13,
        },
    }
    measurements = []
    run_rows = []
    for worker_slots in protocol["runtime"]["candidate_worker_slots"]:
        plan = plans[int(worker_slots)]
        schedule = [
            ("warmup", 0),
            *(("measured", repeat_index) for repeat_index in range(3)),
        ]
        for role, repeat_index in schedule:
            run_root = (
                paths["preflight_runtime"]
                / "worker_pilot"
                / f"workers_{int(worker_slots)}"
                / f"{role}_{repeat_index}"
            )
            result_path = run_root / "run_result.json"
            if result_path.is_file():
                run_result = _load_identified_payload(
                    result_path,
                    identity_field="pilot_run_identity_sha256",
                )
            else:
                if run_root.exists() and any(run_root.iterdir()):
                    raise RuntimeError(
                        "partial oracle pilot run lacks an authenticated terminal result"
                    )
                run_root.mkdir(parents=True, exist_ok=True)
                with _PeakProcessTreeMemory() as memory:
                    matrix = run_context_truth_matrix(
                        protocol=protocol,
                        stage_id=f"preflight_r{int(grid_version):03d}_worker_pilot",
                        physical_cells=[cells[0]],
                        actions=pilot_actions,
                        seed_root=pilot_seed_root,
                        n_pairs=pilot_pairs,
                        worker_plan=plan,
                        raw_root=run_root / "raw_action_matrix",
                        simulation_fn=simulation_fn,
                    )
                measurement = None
                if role == "measured":
                    measurement = {
                        "worker_slots": int(worker_slots),
                        "repeat_index": int(repeat_index),
                        "completed_replications": int(matrix["completed_replications"]),
                        "elapsed_seconds": float(matrix["wall_seconds"]),
                        "peak_ram_gib": float(memory.peak_gib),
                        "worker_failures": 0,
                        "fallback_to_serial": False,
                        "workload_sha256": workload_sha256,
                        "seed_manifest_sha256": seed_manifest_sha256,
                        "result_sha256": str(matrix["scientific_result_sha256"]),
                    }
                run_result = _identified_payload(
                    {
                        "schema_version": "oracle-runtime-pilot-run-v1",
                        "role": role,
                        "repeat_index": int(repeat_index),
                        "source_identity": source_identity,
                        "workload_sha256": workload_sha256,
                        "seed_manifest_sha256": seed_manifest_sha256,
                        "worker_plan": deepcopy(plan),
                        "matrix": matrix_json_summary(matrix),
                        "measurement": measurement,
                    },
                    identity_field="pilot_run_identity_sha256",
                )
                _write_json_atomic(result_path, run_result)
            if role == "measured":
                measurement = run_result.get("measurement")
                if not isinstance(measurement, Mapping):
                    raise ValueError("oracle measured pilot run lacks measurement")
                measurements.append(deepcopy(dict(measurement)))
            run_rows.append(run_result)
            append_stage_event(
                stage_root,
                {
                    "event": "pilot_run_complete",
                    "worker_slots": int(worker_slots),
                    "role": role,
                    "repeat_index": int(repeat_index),
                },
            )
    logical_cpu_count = int(os.cpu_count() or 0)
    ram_total_gib = _total_ram_gib()
    selection = select_oracle_worker_plan(
        measurements,
        protocol,
        logical_cpu_count=logical_cpu_count,
        ram_total_gib=ram_total_gib,
    )
    selected_profile = _identified_payload(
        {
            "schema_version": "oracle-selected-cpu-profile-v1",
            "status": "selected_before_context_truth",
            "source_identity": source_identity,
            "logical_cpu_count": logical_cpu_count,
            "ram_total_gib": ram_total_gib,
            "environment_manifest_sha256": environment["environment_manifest_sha256"],
            **selection,
        },
        identity_field="selected_cpu_profile_sha256",
    )
    _write_json_atomic(stage_root / "selected_cpu_profile.json", selected_profile)
    pilot_summary = _identified_payload(
        {
            "schema_version": "oracle-runtime-pilot-summary-v1",
            "status": "selected_before_context_truth",
            "source_identity": source_identity,
            "process_exclusivity_audit": process_audit,
            "workload": workload,
            "workload_sha256": workload_sha256,
            "seed_manifest_sha256": seed_manifest_sha256,
            "candidate_run_count": len(run_rows),
            "measured_run_count": len(measurements),
            "warmup_run_count": len(run_rows) - len(measurements),
            "all_result_identities_equal": (
                len({row["result_sha256"] for row in measurements}) == 1
            ),
            "selected_cpu_profile_sha256": selected_profile[
                "selected_cpu_profile_sha256"
            ],
            "confirmation_outcomes_used": False,
        },
        identity_field="pilot_summary_sha256",
    )
    _write_json_atomic(stage_root / "pilot_summary.json", pilot_summary)
    protocol_freeze = _identified_payload(
        {
            "schema_version": "oracle-protocol-freeze-v1",
            "status": "frozen_before_context_truth",
            "source_identity": source_identity,
            "protocol_path": str(resolved_protocol_path),
            "protocol_file_sha256": file_sha256(resolved_protocol_path),
            "protocol_sha256": canonical_sha256(protocol),
            "catalog_sha256": support["catalog_sha256"],
            "catalog_source_file_sha256": support["catalog_source_file_sha256"],
            "full_action_count": len(support["full_actions"]),
            "primary_action_count": len(support["primary_actions"]),
            "maximal_action_ids": support["maximal_action_ids"],
            "physical_grid_count": len(cells),
            "physical_grid_sha256": canonical_sha256(cells),
            "candidate_context_count": len(contexts),
            "candidate_context_sha256": canonical_sha256(contexts),
            "seed_registry_sha256": registry["seed_registry_sha256"],
            "seed_collision_audit_sha256": seed_audit_payload[
                "seed_collision_audit_sha256"
            ],
            "smoke_scientific_result_sha256": smoke["scientific_result_sha256"],
            "pilot_summary_sha256": pilot_summary["pilot_summary_sha256"],
            "selected_cpu_profile_sha256": selected_profile[
                "selected_cpu_profile_sha256"
            ],
            "grid_revision_audit_sha256": (
                None
                if grid_revision_audit is None
                else grid_revision_audit["grid_revision_audit_sha256"]
            ),
            "historical_renderer_refactored": False,
            "confirmation_truth_opened": False,
        },
        identity_field="protocol_freeze_identity_sha256",
    )
    _write_json_atomic(stage_root / "protocol_freeze.json", protocol_freeze)
    protocol_amendment = _identified_payload(
        {
            "schema_version": "oracle-selected-runtime-protocol-amendment-v1",
            "base_protocol_sha256": canonical_sha256(protocol),
            "runtime": {
                "selected_plan": deepcopy(selected_profile["selected_plan"]),
                "selection_evidence": {
                    "selected_cpu_profile_sha256": selected_profile[
                        "selected_cpu_profile_sha256"
                    ],
                    "pilot_summary_sha256": pilot_summary["pilot_summary_sha256"],
                    "workload_sha256": pilot_summary["workload_sha256"],
                    "seed_manifest_sha256": pilot_summary["seed_manifest_sha256"],
                },
            },
            "truth_outcomes_used": False,
        },
        identity_field="protocol_amendment_sha256",
    )
    _write_json_atomic(
        stage_root / "protocol_amendment.json",
        protocol_amendment,
    )
    manifest_files = [
        "command_manifest.json",
        "environment_manifest.json",
        "seed_collision_audit.json",
        "selected_cpu_profile.json",
        "pilot_summary.json",
        "protocol_freeze.json",
        "protocol_amendment.json",
    ]
    if grid_revision_audit is not None:
        manifest_files.append("grid_revision_audit.json")
    manifest = _write_sha256_manifest(stage_root, manifest_files)
    summary = _write_stage_summary(
        stage_root,
        {
            "stage": "preflight",
            "status": "complete",
            "protocol_freeze_identity_sha256": protocol_freeze[
                "protocol_freeze_identity_sha256"
            ],
            "selected_cpu_profile_sha256": selected_profile[
                "selected_cpu_profile_sha256"
            ],
            "protocol_amendment_sha256": protocol_amendment[
                "protocol_amendment_sha256"
            ],
            "grid_revision_audit_sha256": (
                None
                if grid_revision_audit is None
                else grid_revision_audit["grid_revision_audit_sha256"]
            ),
            "manifest_identity_sha256": manifest["manifest_identity_sha256"],
        },
    )
    append_stage_event(stage_root, {"event": "preflight_complete"})
    return summary


def _append_matrix_completion_events(
    stage_root: Path,
    matrix: Mapping[str, Any],
) -> None:
    observed: set[tuple[str, str]] = set()
    events_path = stage_root / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "action_complete":
                observed.add(
                    (
                        str(row.get("physical_cell_id", "")),
                        str(row.get("action_id", "")),
                    )
                )
    for raw in matrix.get("action_results", ()):
        row = dict(raw)
        key = (str(row["physical_cell_id"]), str(row["action_id"]))
        if key in observed:
            continue
        append_stage_event(
            stage_root,
            {
                "event": "action_complete",
                "physical_cell_id": key[0],
                "action_id": key[1],
                "resumed": bool(row.get("resumed", False)),
                "elapsed_seconds": float(row["elapsed_seconds"]),
                "metrics_sha256": str(row["metrics_sha256"]),
            },
        )


def _discovery_stage_context(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> tuple[
    Path,
    dict[str, Any],
    dict[str, Any],
    dict[str, Path],
    dict[str, Any],
    dict[str, Any],
]:
    root = Path(repo_root).resolve()
    resolved_protocol = _resolve_protocol_path(root, protocol_path)
    protocol = load_oracle_protocol(resolved_protocol, repo_root=root)
    source_identity = _resolve_source_identity(root, require_clean=False)
    paths = _stage_roots(
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    freeze = _load_preflight_freeze(paths)
    profile = _load_selected_profile(paths)
    pilot_summary = _load_pilot_summary(paths)
    _assert_preflight_binding(
        repo_root=root,
        protocol=protocol,
        source_identity=source_identity,
        freeze=freeze,
        profile=profile,
        pilot_summary=pilot_summary,
    )
    profile_source = dict(profile.get("source_identity", {}))
    if profile_source.get("source_commit") != dict(
        freeze.get("source_identity", {})
    ).get("source_commit"):
        raise ValueError("oracle selected CPU profile source commit differs")
    if profile.get("selected_cpu_profile_sha256") != freeze.get(
        "selected_cpu_profile_sha256"
    ):
        raise ValueError("oracle selected CPU profile binding differs")
    return root, protocol, source_identity, paths, freeze, profile


def run_scout_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    """Run the 48-cell, 18-action scout and freeze a method-blind shortlist."""

    root, protocol, source_identity, paths, freeze, profile = _discovery_stage_context(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    stage_root = paths["grid_result"] / "scout"
    raw_root = paths["grid_runtime"] / "scout" / "raw_action_matrix"
    n_pairs = int(protocol["context_development"]["scout_pairs_per_action_cell"])
    effective_worker_plan = derive_effective_truth_worker_plan(
        profile["selected_plan"],
        n_pairs=n_pairs,
        action_count=int(protocol["primary_estimand"]["expected_action_count"]),
    )
    command = {
        "stage": "scout",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_identity_sha256": freeze["protocol_freeze_identity_sha256"],
        "selected_cpu_profile_sha256": profile["selected_cpu_profile_sha256"],
        "effective_worker_plan": deepcopy(effective_worker_plan),
        "grid_version": int(grid_version),
        "raw_root": str(raw_root.resolve()),
    }
    initialize_stage_run(stage_root, command=command)
    _write_environment_manifest(stage_root)
    append_stage_event(stage_root, {"event": "scout_started"})
    support = compile_primary_action_support(protocol, repo_root=root)
    cells = build_oracle_physical_cells(protocol)
    contexts = build_candidate_contexts(protocol, physical_cells=cells)
    registry = build_seed_registry(protocol, grid_version=int(grid_version))
    matrix = run_context_truth_matrix(
        protocol=protocol,
        stage_id=f"contextA_r{int(grid_version):03d}_scout",
        physical_cells=cells,
        actions=support["primary_actions"],
        seed_root=int(registry["ranges"]["context_scout"]["start"]),
        n_pairs=n_pairs,
        worker_plan=effective_worker_plan,
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )
    _append_matrix_completion_events(stage_root, matrix)
    matrix_summary = _identified_payload(
        matrix_json_summary(matrix),
        identity_field="matrix_summary_sha256",
    )
    _write_json_atomic(stage_root / "scout_matrix_summary.json", matrix_summary)
    assessments = assess_context_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=support["primary_actions"],
        matrix=matrix,
    )
    assessment_artifact = _identified_payload(
        {
            "schema_version": "oracle-scout-assessments-v1",
            "source_commit": source_identity["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "grid_version": int(grid_version),
            "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
            "physical_cell_count": len(cells),
            "analysis_context_count": len(assessments),
            "assessments": assessments,
            "proposal_fields_read": [],
        },
        identity_field="scout_assessments_sha256",
    )
    _write_json_atomic(stage_root / "scout_assessments.json", assessment_artifact)
    shortlist = select_qualification_shortlist(assessments, protocol=protocol)
    shortlist_artifact = _identified_payload(
        {
            **shortlist,
            "source_commit": source_identity["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "grid_version": int(grid_version),
            "scout_matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
        },
        identity_field="qualification_shortlist_sha256",
    )
    _write_json_atomic(
        stage_root / "qualification_shortlist.json",
        shortlist_artifact,
    )
    summary = _write_stage_summary(
        stage_root,
        {
            "stage": "scout",
            "status": "complete",
            "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
            "analysis_context_count": len(assessments),
            "eligible_context_count": sum(int(row["eligible"]) for row in assessments),
            "qualification_physical_cell_count": shortlist["physical_cell_count"],
            "qualification_shortlist_sha256": shortlist_artifact[
                "qualification_shortlist_sha256"
            ],
        },
    )
    append_stage_event(stage_root, {"event": "scout_complete"})
    return summary


def run_qualification_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    """Extend shortlisted physical cells to 256 paired development seeds."""

    root, protocol, source_identity, paths, freeze, profile = _discovery_stage_context(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    scout_root = paths["grid_result"] / "scout"
    shortlist = _load_identified_payload(
        scout_root / "qualification_shortlist.json",
        identity_field="qualification_shortlist_sha256",
    )
    if (
        shortlist.get("source_commit") != source_identity["source_commit"]
        or shortlist.get("protocol_sha256") != canonical_sha256(protocol)
        or int(shortlist.get("grid_version", 0)) != int(grid_version)
    ):
        raise ValueError("oracle qualification shortlist binding differs")
    stage_root = paths["grid_result"] / "qualification"
    raw_root = paths["grid_runtime"] / "qualification" / "raw_action_matrix"
    command = {
        "stage": "qualify",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_identity_sha256": freeze["protocol_freeze_identity_sha256"],
        "selected_cpu_profile_sha256": profile["selected_cpu_profile_sha256"],
        "qualification_shortlist_sha256": shortlist["qualification_shortlist_sha256"],
        "grid_version": int(grid_version),
        "raw_root": str(raw_root.resolve()),
    }
    initialize_stage_run(stage_root, command=command)
    _write_environment_manifest(stage_root)
    append_stage_event(stage_root, {"event": "qualification_started"})
    support = compile_primary_action_support(protocol, repo_root=root)
    all_cells = build_oracle_physical_cells(protocol)
    cell_by_id = {str(row["physical_cell_id"]): row for row in all_cells}
    shortlisted_ids = [str(value) for value in shortlist["physical_cell_ids"]]
    if len(shortlisted_ids) != len(set(shortlisted_ids)) or any(
        cell_id not in cell_by_id for cell_id in shortlisted_ids
    ):
        raise ValueError("oracle qualification cell identities differ")
    cells = [deepcopy(cell_by_id[cell_id]) for cell_id in shortlisted_ids]
    contexts = build_candidate_contexts(protocol, physical_cells=cells)
    registry = build_seed_registry(protocol, grid_version=int(grid_version))
    n_pairs = int(
        protocol["context_development"]["qualification_pairs_per_action_cell"]
    )
    matrix = run_context_truth_matrix(
        protocol=protocol,
        stage_id=f"contextB_r{int(grid_version):03d}_qualify",
        physical_cells=cells,
        actions=support["primary_actions"],
        seed_root=int(registry["ranges"]["context_qualification"]["start"]),
        n_pairs=n_pairs,
        worker_plan=profile["selected_plan"],
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )
    _append_matrix_completion_events(stage_root, matrix)
    matrix_summary = _identified_payload(
        matrix_json_summary(matrix),
        identity_field="matrix_summary_sha256",
    )
    _write_json_atomic(
        stage_root / "qualification_matrix_summary.json",
        matrix_summary,
    )
    assessments = assess_context_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=support["primary_actions"],
        matrix=matrix,
    )
    assessment_artifact = _identified_payload(
        {
            "schema_version": "oracle-qualification-assessments-v1",
            "source_commit": source_identity["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "grid_version": int(grid_version),
            "qualification_shortlist_sha256": shortlist[
                "qualification_shortlist_sha256"
            ],
            "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
            "physical_cell_count": len(cells),
            "analysis_context_count": len(assessments),
            "eligible_context_count": sum(int(row["eligible"]) for row in assessments),
            "assessments": assessments,
            "proposal_fields_read": [],
        },
        identity_field="qualification_assessments_sha256",
    )
    _write_json_atomic(
        stage_root / "qualification_assessments.json",
        assessment_artifact,
    )
    try:
        selection_preview = select_oracle_diverse_contexts(
            assessments,
            gate=protocol["context_gate"],
        )
        verdict_status = "PASS"
        failure_category = None
        selection_preview_sha256 = canonical_sha256(selection_preview)
    except ValueError:
        selection_preview = None
        verdict_status = "FAIL"
        failure_category = _context_failure_category(assessments, protocol)
        selection_preview_sha256 = None
    source_hashes = {
        "source_commit": str(source_identity["source_commit"]),
        "protocol_sha256": canonical_sha256(protocol),
        "configuration_sha256": canonical_sha256(protocol["context_development"]),
        "seed_manifest_sha256": str(registry["seed_registry_sha256"]),
        "result_manifest_sha256": str(
            assessment_artifact["qualification_assessments_sha256"]
        ),
    }
    ledger = _record_context_attempt(
        ledger_path=paths["ledger"],
        grid_version=int(grid_version),
        source_hashes=source_hashes,
        terminal_status="passed" if verdict_status == "PASS" else "failed",
        failure_category=failure_category,
    )
    verdict = _identified_payload(
        {
            "schema_version": "oracle-grid-verdict-v1",
            "status": verdict_status,
            "grid_version": int(grid_version),
            "failure_category": failure_category,
            "diagnostic_branch": (
                "continue_to_context_freeze"
                if verdict_status == "PASS"
                else failure_category
            ),
            "eligible_context_count": assessment_artifact["eligible_context_count"],
            "selection_preview_sha256": selection_preview_sha256,
            "oracle_action_frequencies": (
                None
                if selection_preview is None
                else selection_preview["oracle_action_frequencies"]
            ),
            "same_trace_oracle_switch_count": (
                None
                if selection_preview is None
                else selection_preview["same_trace_oracle_switch_count"]
            ),
            "qualification_assessments_sha256": assessment_artifact[
                "qualification_assessments_sha256"
            ],
            "ledger_identity_sha256": ledger["ledger_identity_sha256"],
            "confirmation_truth_used": False,
        },
        identity_field="grid_verdict_sha256",
    )
    _write_json_atomic(stage_root / "grid_verdict.json", verdict)
    _write_json_atomic(paths["grid_result"] / "grid_verdict.json", verdict)
    latest_verdict_path = (
        Path(results_root) / "context_development" / "grid_verdict.json"
    )
    _write_json_atomic(latest_verdict_path, verdict)
    summary = _write_stage_summary(
        stage_root,
        {
            "stage": "qualify",
            "status": "complete",
            "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
            "analysis_context_count": len(assessments),
            "eligible_context_count": assessment_artifact["eligible_context_count"],
            "qualification_assessments_sha256": assessment_artifact[
                "qualification_assessments_sha256"
            ],
            "grid_verdict": verdict_status,
            "failure_category": failure_category,
            "grid_verdict_sha256": verdict["grid_verdict_sha256"],
            "ledger_identity_sha256": ledger["ledger_identity_sha256"],
        },
    )
    append_stage_event(stage_root, {"event": "qualification_complete"})
    return summary


def _context_failure_category(
    assessments: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> str:
    required = [
        str(value) for value in protocol["context_gate"]["required_oracle_action_ids"]
    ]
    eligible_oracles = {
        str(row["oracle_action_id"])
        for row in assessments
        if row.get("eligible") is True
    }
    missing_categories = {
        "g_machine_plus_1": "missing_machine_package",
        "g_input_buffer_plus_4_and_d_output_buffer_plus_2": ("missing_buffer_package"),
        "agv_plus_1_and_g_input_buffer_plus_1": "missing_agv_package",
    }
    priority = (
        "agv_plus_1_and_g_input_buffer_plus_1",
        "g_input_buffer_plus_4_and_d_output_buffer_plus_2",
        "g_machine_plus_1",
    )
    for oracle_id in priority:
        if oracle_id not in required:
            continue
        if oracle_id not in eligible_oracles:
            return missing_categories.get(oracle_id, "missing_required_oracle")
    rejection_reasons = [
        str(reason)
        for row in assessments
        for reason in row.get("rejection_reasons", ())
    ]
    if rejection_reasons and all(
        "saturation" in reason for reason in rejection_reasons
    ):
        return "baseline_saturation"
    if "split_oracle_instability" in rejection_reasons:
        return "paired_variance_or_insufficient_precision"
    return "insufficient_diversity_gate"


def _record_context_attempt(
    *,
    ledger_path: Path,
    grid_version: int,
    source_hashes: Mapping[str, str],
    terminal_status: str,
    failure_category: str | None,
) -> dict[str, Any]:
    attempts = []
    if ledger_path.is_file():
        existing = _load_identified_payload(
            ledger_path,
            identity_field="ledger_identity_sha256",
        )
        attempts = [deepcopy(dict(row)) for row in existing.get("attempts", ())]
        stage_id = f"context_r{int(grid_version):03d}_context_development"
        if attempts and attempts[-1].get("stage_id") == stage_id:
            last = attempts[-1]
            if last.get("source_hashes") != dict(source_hashes) or last.get(
                "terminal"
            ) != {
                "status": terminal_status,
                "failure_category": failure_category,
            }:
                raise ValueError("oracle completed context attempt differs on resume")
            return existing
    attempt_index = len(attempts) + 1
    previous_identity = (
        None if not attempts else str(attempts[-1]["attempt_identity_sha256"])
    )
    attempt = {
        "attempt_id": f"attempt-{attempt_index:04d}",
        "attempt_index": attempt_index,
        "stage_id": f"context_r{int(grid_version):03d}_context_development",
        "evidence_partition": "development",
        "source_hashes": deepcopy(dict(source_hashes)),
        "confirmation_truth_used": False,
        "terminal": {
            "status": terminal_status,
            "failure_category": failure_category,
        },
        "previous_attempt_identity_sha256": previous_identity,
    }
    attempt["attempt_identity_sha256"] = canonical_sha256(attempt)
    attempts.append(attempt)
    ledger = _identified_payload(
        {
            "schema_version": "oracle-attempt-ledger-v1",
            "attempts": attempts,
        },
        identity_field="ledger_identity_sha256",
    )
    from .oracle_diversity import validate_attempt_ledger

    validate_attempt_ledger(ledger)
    _write_json_atomic(ledger_path, ledger)
    return ledger


def run_context_freeze_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> dict[str, Any]:
    """Select and write the eight-context freeze, or close the attempt."""

    _root, protocol, source_identity, paths, freeze, _profile = (
        _discovery_stage_context(
            repo_root=repo_root,
            protocol_path=protocol_path,
            runtime_root=runtime_root,
            results_root=results_root,
            grid_version=grid_version,
        )
    )
    scout_root = paths["grid_result"] / "scout"
    qualification_root = paths["grid_result"] / "qualification"
    scout_summary = _load_identified_payload(
        scout_root / "scout_matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    qualification = _load_identified_payload(
        qualification_root / "qualification_assessments.json",
        identity_field="qualification_assessments_sha256",
    )
    if (
        qualification.get("source_commit") != source_identity["source_commit"]
        or qualification.get("protocol_sha256") != canonical_sha256(protocol)
        or int(qualification.get("grid_version", 0)) != int(grid_version)
    ):
        raise ValueError("oracle qualification assessment binding differs")
    verdict = _load_identified_payload(
        paths["grid_result"] / "grid_verdict.json",
        identity_field="grid_verdict_sha256",
    )
    if (
        verdict.get("status") != "PASS"
        or int(verdict.get("grid_version", 0)) != int(grid_version)
        or verdict.get("qualification_assessments_sha256")
        != qualification["qualification_assessments_sha256"]
    ):
        raise RuntimeError("oracle context freeze requires an authenticated PASS verdict")
    stage_root = paths["grid_result"] / "freeze"
    command = {
        "stage": "freeze-contexts",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_identity_sha256": freeze["protocol_freeze_identity_sha256"],
        "grid_version": int(grid_version),
        "scout_matrix_sha256": scout_summary["scientific_result_sha256"],
        "qualification_matrix_sha256": qualification["matrix_scientific_result_sha256"],
        "qualification_assessments_sha256": qualification[
            "qualification_assessments_sha256"
        ],
        "grid_verdict_sha256": verdict["grid_verdict_sha256"],
    }
    initialize_stage_run(stage_root, command=command)
    append_stage_event(stage_root, {"event": "context_selection_started"})
    assessments = [deepcopy(dict(row)) for row in qualification["assessments"]]
    registry = build_seed_registry(protocol, grid_version=int(grid_version))
    source_hashes = {
        "source_commit": str(source_identity["source_commit"]),
        "protocol_sha256": canonical_sha256(protocol),
        "configuration_sha256": canonical_sha256(protocol["context_development"]),
        "seed_manifest_sha256": str(registry["seed_registry_sha256"]),
        "result_manifest_sha256": str(
            qualification["qualification_assessments_sha256"]
        ),
    }
    selection = select_oracle_diverse_contexts(
        assessments,
        gate=protocol["context_gate"],
    )
    if canonical_sha256(selection) != verdict.get("selection_preview_sha256"):
        raise ValueError("oracle frozen selection differs from the PASS preview")
    all_physical_cells = build_oracle_physical_cells(protocol)
    all_contexts = build_candidate_contexts(
        protocol,
        physical_cells=all_physical_cells,
    )
    selected_context_ids = set(selection["selected_context_ids"])
    selected_physical_ids = {
        str(row["physical_cell_id"]) for row in selection["selected_contexts"]
    }
    context_by_id = {str(row["analysis_context_id"]): row for row in all_contexts}
    physical_by_id = {str(row["physical_cell_id"]): row for row in all_physical_cells}
    if any(context_id not in context_by_id for context_id in selected_context_ids):
        raise ValueError("oracle selected context config is absent from the frozen grid")
    frozen_context_configs = [
        {
            "analysis_context_id": context_id,
            "physical_cell_id": str(context_by_id[context_id]["physical_cell_id"]),
            "proposal_config": deepcopy(context_by_id[context_id]["proposal_config"]),
            "proposal_config_sha256": str(
                context_by_id[context_id]["proposal_config_sha256"]
            ),
        }
        for context_id in sorted(selected_context_ids)
    ]
    frozen_physical_cells = [
        deepcopy(physical_by_id[cell_id]) for cell_id in sorted(selected_physical_ids)
    ]
    context_freeze = build_context_freeze(
        protocol,
        selection,
        source_commit=str(source_identity["source_commit"]),
        scout_matrix_sha256=str(scout_summary["scientific_result_sha256"]),
        qualification_matrix_sha256=str(
            qualification["matrix_scientific_result_sha256"]
        ),
        frozen_context_configs=frozen_context_configs,
        frozen_physical_cells=frozen_physical_cells,
    )
    validate_context_freeze(
        context_freeze,
        protocol=protocol,
        source_commit=str(source_identity["source_commit"]),
        scout_matrix_sha256=str(scout_summary["scientific_result_sha256"]),
        qualification_matrix_sha256=str(
            qualification["matrix_scientific_result_sha256"]
        ),
    )
    context_freeze_path = stage_root / "context_freeze.json"
    _write_json_atomic(context_freeze_path, context_freeze)
    rejection_artifact = _identified_payload(
        {
            "schema_version": "oracle-context-rejection-ledger-v1",
            "context_freeze_identity_sha256": context_freeze[
                "context_freeze_identity_sha256"
            ],
            "rejections": selection["rejection_ledger"],
        },
        identity_field="rejection_ledger_sha256",
    )
    _write_json_atomic(stage_root / "rejection_ledger.json", rejection_artifact)
    ledger = _record_context_attempt(
        ledger_path=paths["ledger"],
        grid_version=int(grid_version),
        source_hashes=source_hashes,
        terminal_status="passed",
        failure_category=None,
    )
    summary = _write_stage_summary(
        stage_root,
        {
            "stage": "freeze-contexts",
            "status": "complete_pending_commit",
            "analysis_context_count": selection["analysis_context_count"],
            "physical_cell_count": selection["physical_cell_count"],
            "oracle_action_frequencies": selection["oracle_action_frequencies"],
            "same_trace_oracle_switch_count": selection[
                "same_trace_oracle_switch_count"
            ],
            "context_freeze_identity_sha256": context_freeze[
                "context_freeze_identity_sha256"
            ],
            "rejection_ledger_sha256": rejection_artifact["rejection_ledger_sha256"],
            "ledger_identity_sha256": ledger["ledger_identity_sha256"],
            "tracked_head_verification_required_before_later_stages": True,
        },
    )
    append_stage_event(stage_root, {"event": "context_freeze_written"})
    return summary


def _load_ranking_protocol(repo_root: Path) -> tuple[dict[str, Any], Path]:
    from .budgeted_action_ranking import validate_budgeted_ranking_protocol

    path = repo_root / "configs" / "budgeted_action_ranking.json"
    protocol = validate_budgeted_ranking_protocol(
        _load_json(path),
        repo_root=repo_root,
    )
    return protocol, path


def _load_frozen_oracle_inputs(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> tuple[
    Path,
    dict[str, Any],
    dict[str, Path],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    root = Path(repo_root).resolve()
    resolved_protocol_path = _resolve_protocol_path(root, protocol_path)
    protocol = load_oracle_protocol(resolved_protocol_path, repo_root=root)
    paths = _stage_roots(
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    verify_tracked_file_at_head(root, paths["context_freeze"])
    context_freeze = _load_identified_payload(
        paths["context_freeze"],
        identity_field="context_freeze_identity_sha256",
    )
    validate_context_freeze(context_freeze, protocol=protocol)
    if (
        len(context_freeze.get("frozen_context_configs", ())) != 8
        or len(context_freeze.get("frozen_physical_cells", ())) != 4
    ):
        raise ValueError("oracle context freeze lacks the eight-by-four frozen configs")
    support = compile_primary_action_support(protocol, repo_root=root)
    registry = build_seed_registry(protocol, grid_version=int(grid_version))
    validate_seed_registry(registry)
    return root, protocol, paths, context_freeze, support, registry


def _frozen_context_rows(context_freeze: Mapping[str, Any]) -> list[dict[str, Any]]:
    selected = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in context_freeze["selection"]["selected_contexts"]
    }
    configs = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in context_freeze["frozen_context_configs"]
    }
    if set(selected) != set(configs) or len(selected) != 8:
        raise ValueError("oracle frozen context config binding differs")
    rows = []
    for context_id in sorted(selected):
        selection_row = selected[context_id]
        config_row = configs[context_id]
        if str(selection_row["physical_cell_id"]) != str(
            config_row["physical_cell_id"]
        ):
            raise ValueError("oracle frozen context physical-cell binding differs")
        rows.append(
            {
                **selection_row,
                "proposal_config": deepcopy(config_row["proposal_config"]),
                "proposal_config_sha256": str(config_row["proposal_config_sha256"]),
                "frozen_oracle_action_id": str(selection_row["oracle_action_id"]),
                "frozen_oracle_signature": str(selection_row["oracle_signature"]),
            }
        )
    return rows


def _seed_vector_manifest(
    *,
    stage_id: str,
    unit_ids: Sequence[str],
    seed_root: int,
    seed_stride: int,
    n_values: int,
) -> dict[str, Any]:
    rows = []
    for index, unit_id in enumerate(unit_ids):
        base_seed = int(seed_root) + index * int(seed_stride)
        seeds = np.arange(base_seed, base_seed + int(n_values), dtype="<i8")
        rows.append(
            {
                "unit_id": str(unit_id),
                "unit_index": index,
                "base_seed": base_seed,
                "n_values": int(n_values),
                "seed_vector_sha256": hashlib.sha256(seeds.tobytes()).hexdigest(),
            }
        )
    payload = {
        "schema_version": "oracle-seed-vector-manifest-v1",
        "stage_id": str(stage_id),
        "seed_root": int(seed_root),
        "seed_stride": int(seed_stride),
        "unit_count": len(rows),
        "n_values_per_unit": int(n_values),
        "rows": rows,
    }
    payload["seed_manifest_sha256"] = canonical_sha256(payload)
    return payload


def _model_and_predictor_hashes(
    ranking_protocol: Mapping[str, Any],
) -> dict[str, str]:
    frozen = dict(ranking_protocol["frozen_predictor"])
    hashes = {
        "model_identity": _require_sha256(
            frozen["model_identity_sha256"],
            name="oracle frozen model identity",
        ),
        "development_manifest": _require_sha256(
            frozen["development_manifest_sha256"],
            name="oracle frozen development manifest",
        ),
        "training_data_provenance": _require_sha256(
            frozen["training_data_provenance_sha256"],
            name="oracle frozen training provenance",
        ),
    }
    for key, identity in dict(frozen["predictor_identities"]).items():
        hashes[str(key)] = _require_sha256(
            str(identity).rsplit(":", 1)[-1],
            name=f"oracle frozen predictor {key}",
        )
    return hashes


def score_oracle_proposal_contexts(
    *,
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    ranking_protocol: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    seed_manifest: Mapping[str, Any],
    runtime_root: str | Path,
    development_model_dir: str | Path,
    device: str,
    partition_id: str,
    iteration_id: str,
    source_commit: str,
    require_clean_wt: bool = True,
    exact_closure_worker_slots: int = 1,
) -> dict[str, Any]:
    """Generate eight frozen state banks and score all 52 actions outcome-free."""

    from .budgeted_action_ranking import build_budgeted_runtime_row
    from .full_state_graph_bank_runner import (
        generate_graph_kbe_bank,
        verify_graph_kbe_bank_artifacts,
    )
    from .production_design_bridge import (
        build_exact_action_graph_state_bank,
        score_actions_with_frozen_predictors,
    )
    from .production_design_runner import (
        _build_params_from_frozen_config,
        _load_graph_bank_path_tapes,
        _load_risk_action_bridge_frozen_predictors,
    )
    from .prospective_design_runner import _validate_predictor_audit

    root = Path(repo_root).resolve()
    context_rows = [deepcopy(dict(row)) for row in contexts]
    action_rows = [deepcopy(dict(row)) for row in actions]
    if len(context_rows) != 8 or len(action_rows) != 52:
        raise ValueError("oracle proposal scoring requires eight contexts and 52 actions")
    if str(partition_id) not in {"development", "confirmation"}:
        raise ValueError("oracle proposal partition differs")
    if str(iteration_id) not in {"i0", "i1"}:
        raise ValueError("oracle proposal iteration differs")
    rows_by_unit = {
        str(row["unit_id"]): deepcopy(dict(row))
        for row in seed_manifest.get("rows", ())
    }
    if set(rows_by_unit) != {str(row["analysis_context_id"]) for row in context_rows}:
        raise ValueError("oracle proposal seed manifest context support differs")
    proposal_count = int(protocol["sampling"]["proposal_paths_per_context"])
    if proposal_count != int(seed_manifest.get("n_values_per_unit", 0)):
        raise ValueError("oracle proposal path count differs")
    closure_workers = int(exact_closure_worker_slots)
    if closure_workers <= 0:
        raise ValueError("oracle exact-closure worker slots must be positive")
    state_bank_workers = 42
    graph_protocol_path = root / protocol["sources"]["graph_protocol_path"]
    predictors, model_audit = _load_risk_action_bridge_frozen_predictors(
        development_model_dir=Path(development_model_dir),
        graph_protocol_path=graph_protocol_path,
        device=str(device),
    )
    _validate_predictor_audit(model_audit, ranking_protocol["frozen_predictor"])
    budget_levels = [
        float(value) for value in ranking_protocol["catalog"]["budget_levels"]
    ]
    if budget_levels != [0.5, 1.0, 1.5, 2.0, 2.5]:
        raise ValueError("oracle ranking budget levels differ")
    runtime_rows = []
    results = []
    for context in sorted(
        context_rows,
        key=lambda row: str(row["analysis_context_id"]),
    ):
        context_id = str(context["analysis_context_id"])
        seeds = rows_by_unit[context_id]
        if int(seeds["n_values"]) != proposal_count:
            raise ValueError("oracle proposal seed-vector length differs")
        bank_dir = Path(runtime_root) / "state_banks" / context_id
        started = time.perf_counter()
        if (bank_dir / "sha256_manifest.json").is_file():
            bank_verification = verify_graph_kbe_bank_artifacts(bank_dir)
            metadata = _load_json(bank_dir / "run_metadata.json")
        else:
            generated = generate_graph_kbe_bank(
                repo_root=root,
                output_dir=bank_dir,
                case_id=context_id,
                replicate=-1,
                n_rep=proposal_count,
                base_seed=int(seeds["base_seed"]),
                worker_slots=state_bank_workers,
                target_fractions=(0.2, 0.5, 0.8),
                block_length=4,
                require_clean_wt=bool(require_clean_wt),
                phase=f"oracle_{partition_id}_proposal",
                evidence_partition=f"{partition_id}_proposal_before_truth",
                tau_min=0.0,
                doob_successor_mode="exact_event_csr",
                config_override=context["proposal_config"],
            )
            bank_verification = dict(generated["verification"])
            metadata = dict(generated["metadata"])
        bank_seconds = time.perf_counter() - started
        if (
            int(metadata["path_count"]) != proposal_count
            or int(metadata["worker_slots"]) != state_bank_workers
            or str(metadata["source_commit"]) != str(source_commit)
            or str(dict(metadata["workload_contract"])["source_config_sha256"])
            != str(context["proposal_config_sha256"])
            or int(metadata["seed_range"][0]) != int(seeds["base_seed"])
        ):
            raise ValueError("oracle proposal state-bank identity differs")
        scoring_started = time.perf_counter()
        params = _build_params_from_frozen_config(
            context["proposal_config"],
            source_commit=str(source_commit),
        )
        state_bank = build_exact_action_graph_state_bank(
            _load_graph_bank_path_tapes(bank_dir),
            params=params,
            actions=action_rows,
            max_paths=proposal_count,
            max_states_per_path=12,
            worker_slots=closure_workers,
        )
        proposal = score_actions_with_frozen_predictors(
            state_bank,
            action_rows,
            predictors,
        )
        scoring_seconds = time.perf_counter() - scoring_started
        if proposal.get("exact_successor_gate_passed") is not True:
            raise RuntimeError("oracle exact-successor proposal gate failed")
        proposal_rows = [
            {
                key: deepcopy(value)
                for key, value in row.items()
                if key
                not in {
                    "exact_successor_valid",
                    "invalid_successor_state_ids",
                }
            }
            for row in proposal["actions"]
        ]
        _reject_proposal_outcome_fields(
            proposal_rows,
            path=f"contexts[{context_id}].proposal_rows",
        )
        ranking = build_oracle_ranking_candidates(
            context=context,
            actions=action_rows,
            proposal_rows=proposal_rows,
            ranking_protocol=ranking_protocol,
            budget_levels=budget_levels,
            random_seed=int(protocol["sampling"]["seed_roots"]["seeded_random"]),
            epsilon_fraction=0.25,
            iteration_id=str(iteration_id),
        )
        action_state_count = int(state_bank["state_count"]) * len(action_rows)
        runtime_rows.extend(
            (
                build_budgeted_runtime_row(
                    stage_id="state_bank",
                    partition_id=str(partition_id),
                    context_id=context_id,
                    budget_level=1.0,
                    catalog_action_count=52,
                    evaluated_action_count=52,
                    proposal_path_count=proposal_count,
                    truth_pair_count=0,
                    action_state_count=0,
                    worker_contract={
                        "worker_slots": state_bank_workers,
                        "native_threads_per_worker": 1,
                    },
                    wall_seconds=bank_seconds,
                ),
                build_budgeted_runtime_row(
                    stage_id="action_scoring",
                    partition_id=str(partition_id),
                    context_id=context_id,
                    budget_level=1.0,
                    catalog_action_count=52,
                    evaluated_action_count=52,
                    proposal_path_count=proposal_count,
                    truth_pair_count=0,
                    action_state_count=action_state_count,
                    worker_contract={
                        "worker_slots": closure_workers,
                        "gpu_owner_process_count": 1,
                        "gpu_device": str(device),
                    },
                    wall_seconds=scoring_seconds,
                ),
            )
        )
        results.append(
            {
                **{
                    key: deepcopy(context[key])
                    for key in (
                        "analysis_context_id",
                        "physical_cell_id",
                        "g_process_time_multiplier",
                        "transport_time_multiplier",
                        "g_input_buffer_capacity",
                        "d_output_buffer_capacity",
                        "due_shift_min",
                        "proposal_config_sha256",
                    )
                },
                "proposal_seed_vector_sha256": str(seeds["seed_vector_sha256"]),
                "proposal_state_bank_manifest_sha256": str(
                    bank_verification["manifest_sha256"]
                ),
                "proposal_rows": proposal_rows,
                "proposal_diagnostics": {
                    "schema_version": str(proposal["schema_version"]),
                    "status": str(proposal["status"]),
                    "score_semantics": str(proposal["score_semantics"]),
                    "state_bank_identity_sha256": str(
                        proposal["state_bank_identity_sha256"]
                    ),
                    "predictor_identities": deepcopy(proposal["predictor_identities"]),
                    "fit_reexecution_count": int(proposal["fit_reexecution_count"]),
                    "statistical_unit": str(proposal["statistical_unit"]),
                    "path_count": int(proposal["path_count"]),
                    "state_count": int(proposal["state_count"]),
                    "exact_transition_gate_passed": bool(
                        proposal["exact_successor_gate_passed"]
                    ),
                    "baseline_identity_valid": bool(
                        proposal["no_action_identity_valid"]
                    ),
                    "selected_proposals": deepcopy(proposal["selected_proposals"]),
                },
                "ranking_candidates": ranking,
                "timing": {
                    "state_bank_generation_seconds": bank_seconds,
                    "action_state_scoring_seconds": scoring_seconds,
                },
            }
        )
    return {
        "contexts": results,
        "model_preflight": model_audit,
        "model_and_predictor_sha256": _model_and_predictor_hashes(ranking_protocol),
        "runtime_rows": runtime_rows,
        "state_bank_worker_slots": state_bank_workers,
        "exact_closure_worker_slots": closure_workers,
        "gpu_device": str(device),
    }


def build_oracle_context_truth_rows(
    *,
    protocol: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Re-censor four physical matrices into eight full and B=1.0 truth rows."""

    from .prospective_design_runner import (
        build_paired_truth_rows,
        recensor_action_success,
    )

    context_rows = sorted(
        (deepcopy(dict(row)) for row in contexts),
        key=lambda row: str(row["analysis_context_id"]),
    )
    action_rows = [deepcopy(dict(row)) for row in actions]
    action_by_id = {str(row["action_id"]): row for row in action_rows}
    if len(action_by_id) != 52 or "no_action" not in action_by_id:
        raise ValueError("oracle formal truth requires the full 52-action support")
    primary_budget = float(protocol["primary_estimand"]["budget_level"])
    primary_actions = [
        row for row in action_rows if float(row["cost"]) <= primary_budget + 1e-12
    ]
    if len(primary_actions) != int(
        protocol["primary_estimand"]["expected_action_count"]
    ):
        raise ValueError("oracle primary truth action support differs")
    primary_ids = {str(row["action_id"]) for row in primary_actions}
    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle formal truth matrix lacks raw arrays")
    rows = []
    for context in context_rows:
        cell_id = str(context["physical_cell_id"])
        arrays = arrays_by_cell.get(cell_id)
        if not isinstance(arrays, Mapping) or set(arrays) != set(action_by_id):
            raise ValueError("oracle formal truth action-cell support differs")
        baseline = dict(arrays["no_action"])
        seeds = np.asarray(baseline.get("seeds"), dtype=np.int64).reshape(-1)
        seed_hash = hashlib.sha256(seeds.tobytes()).hexdigest()
        success = recensor_action_success(
            arrays,
            due_shift_min=float(context["due_shift_min"]),
        )
        full_truth = build_paired_truth_rows(
            success,
            actions=action_rows,
            seed_vector_sha256=seed_hash,
        )
        for truth in full_truth:
            truth["action_signature"] = action_resource_signature(
                action_by_id[str(truth["action_id"])]
            )
        primary_arrays = {
            action_id: arrays[action_id] for action_id in sorted(primary_ids)
        }
        assessment = assess_candidate_context(
            context=context,
            arrays_by_action=primary_arrays,
            actions=primary_actions,
            gate=protocol["context_gate"],
            seed_vector_sha256=seed_hash,
        )
        primary_truth = [
            deepcopy(row) for row in full_truth if str(row["action_id"]) in primary_ids
        ]
        truth_by_id = {str(row["action_id"]): row for row in primary_truth}
        if str(assessment["oracle_action_id"]) not in truth_by_id:
            raise RuntimeError("oracle assessed oracle is absent from primary truth")
        rows.append(
            {
                **{
                    key: deepcopy(value)
                    for key, value in assessment.items()
                    if key != "action_rows"
                },
                "frozen_oracle_action_id": str(
                    context.get("frozen_oracle_action_id", "")
                ),
                "frozen_oracle_signature": str(
                    context.get("frozen_oracle_signature", "")
                ),
                "frozen_oracle_replicated": (
                    not context.get("frozen_oracle_action_id")
                    or str(assessment["oracle_action_id"])
                    == str(context["frozen_oracle_action_id"])
                ),
                "truth_seed_vector_sha256": seed_hash,
                "full_truth_rows": full_truth,
                "truth_rows": primary_truth,
                "full_action_count": len(full_truth),
                "primary_action_count": len(primary_truth),
            }
        )
    return rows


def _build_oracle_proposal_artifact(
    *,
    protocol: Mapping[str, Any],
    context_freeze: Mapping[str, Any],
    context_freeze_file_sha256: str,
    ranking_protocol_file_sha256: str,
    source_commit: str,
    partition_id: str,
    iteration_id: str,
    action_ids: Sequence[str],
    scored: Mapping[str, Any],
    seed_manifest: Mapping[str, Any],
    environment_manifest: Mapping[str, Any],
    method_freeze_identity_sha256: str | None = None,
    parent_proposal_sha256: str | None = None,
    scoring_reexecution_count: int = 1,
) -> dict[str, Any]:
    payload = {
        "schema_version": "oracle-proposal-artifact-v1",
        "status": "all_52_action_proposals_frozen_before_truth",
        "partition_id": str(partition_id),
        "iteration_id": str(iteration_id),
        "source_commit": _require_git_commit(
            source_commit,
            name="oracle proposal source commit",
        ),
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_file_sha256": _require_sha256(
            context_freeze_file_sha256,
            name="oracle proposal context-freeze file",
        ),
        "context_freeze_identity_sha256": str(
            context_freeze["context_freeze_identity_sha256"]
        ),
        "ranking_protocol_file_sha256": _require_sha256(
            ranking_protocol_file_sha256,
            name="oracle ranking protocol file",
        ),
        "action_count": len(action_ids),
        "action_ids": [str(value) for value in action_ids],
        "analysis_context_count": len(scored["contexts"]),
        "contexts": deepcopy(scored["contexts"]),
        "proposal_seed_manifest": deepcopy(dict(seed_manifest)),
        "proposal_seed_manifest_sha256": str(seed_manifest["seed_manifest_sha256"]),
        "model_preflight": deepcopy(scored["model_preflight"]),
        "model_and_predictor_sha256": deepcopy(
            dict(scored["model_and_predictor_sha256"])
        ),
        "environment_manifest": deepcopy(dict(environment_manifest)),
        "runtime_rows": deepcopy(scored["runtime_rows"]),
        "runtime_contract": {
            "state_bank_worker_slots": int(scored["state_bank_worker_slots"]),
            "gpu_owner_process_count": 1,
            "gpu_device": str(scored["gpu_device"]),
            "cpu_truth_concurrency_allowed": False,
        },
        "proposal_scoring_reexecution_count": int(scoring_reexecution_count),
        "fit_reexecution_count": 0,
        "weight_retune_count": 0,
        "truth_outcome_read_count": 0,
    }
    if method_freeze_identity_sha256 is not None:
        payload["method_freeze_identity_sha256"] = _require_sha256(
            method_freeze_identity_sha256,
            name="oracle proposal method freeze",
        )
    if parent_proposal_sha256 is not None:
        payload["parent_proposal_sha256"] = _require_sha256(
            parent_proposal_sha256,
            name="oracle parent proposal",
        )
    payload["proposal_artifact_identity_sha256"] = canonical_sha256(payload)
    return payload


def _derive_oracle_proposal_iteration(
    *,
    parent: Mapping[str, Any],
    iteration_id: str,
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    ranking_protocol: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    parent_by_id = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in parent["contexts"]
    }
    context_by_id = {
        str(row["analysis_context_id"]): deepcopy(dict(row)) for row in contexts
    }
    if set(parent_by_id) != set(context_by_id):
        raise ValueError("oracle derived proposal context support differs")
    budget_levels = [
        float(value) for value in ranking_protocol["catalog"]["budget_levels"]
    ]
    derived_contexts = []
    for context_id in sorted(context_by_id):
        parent_row = parent_by_id[context_id]
        ranking = build_oracle_ranking_candidates(
            context=context_by_id[context_id],
            actions=actions,
            proposal_rows=parent_row["proposal_rows"],
            ranking_protocol=ranking_protocol,
            budget_levels=budget_levels,
            random_seed=int(protocol["sampling"]["seed_roots"]["seeded_random"]),
            epsilon_fraction=0.25,
            iteration_id=str(iteration_id),
        )
        parent_row["ranking_candidates"] = ranking
        derived_contexts.append(parent_row)
    return {
        "contexts": derived_contexts,
        "model_preflight": deepcopy(parent["model_preflight"]),
        "model_and_predictor_sha256": deepcopy(parent["model_and_predictor_sha256"]),
        "runtime_rows": deepcopy(parent["runtime_rows"]),
        "state_bank_worker_slots": int(
            parent["runtime_contract"]["state_bank_worker_slots"]
        ),
        "gpu_device": str(parent["runtime_contract"]["gpu_device"]),
    }


def run_method_proposals_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    iteration_id: str,
    development_model_dir: str | Path | None,
    device: str,
) -> dict[str, Any]:
    """Generate or derive an immutable development proposal before truth."""

    from .full_state_graph_bank_runner import inspect_formal_process_exclusivity

    (
        root,
        protocol,
        paths,
        context_freeze,
        support,
        registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    iteration = str(iteration_id)
    if iteration not in {"i0", "i1"}:
        raise ValueError("oracle development proposal iteration must be i0 or i1")
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    ranking_protocol, ranking_protocol_path = _load_ranking_protocol(root)
    if (
        dict(ranking_protocol["sources"])["catalog_spec_file_sha256"]
        != protocol["sources"]["catalog_spec_file_sha256"]
    ):
        raise ValueError("oracle and ranking catalog source hashes differ")
    seed_manifest = _seed_vector_manifest(
        stage_id="method_proposal",
        unit_ids=[str(row["analysis_context_id"]) for row in contexts],
        seed_root=int(registry["ranges"]["method_proposal"]["start"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(protocol["sampling"]["proposal_paths_per_context"]),
    )
    stage_runtime = paths["method_runtime"] / "proposals" / iteration
    stage_result = paths["method_result"] / "proposals" / iteration
    output_path = stage_result / "proposal_artifact.json"
    if output_path.is_file():
        artifact = _load_identified_payload(
            output_path,
            identity_field="proposal_artifact_identity_sha256",
        )
        validate_oracle_proposal_artifact(
            artifact,
            expected_partition_id="development",
            expected_iteration_id=iteration,
            expected_action_ids=action_ids,
            expected_context_ids=[row["analysis_context_id"] for row in contexts],
            expected_protocol_sha256=canonical_sha256(protocol),
            expected_context_freeze_identity_sha256=context_freeze[
                "context_freeze_identity_sha256"
            ],
            expected_source_commit=str(artifact["source_commit"]),
        )
        return artifact
    if iteration == "i0":
        if development_model_dir is None:
            raise ValueError("oracle i0 proposal requires the development model directory")
        source_identity = _resolve_source_identity(root, require_clean=True)
    else:
        parent_path = (
            paths["method_result"] / "proposals" / "i0" / "proposal_artifact.json"
        )
        parent = _load_identified_payload(
            parent_path,
            identity_field="proposal_artifact_identity_sha256",
        )
        validate_oracle_proposal_artifact(
            parent,
            expected_partition_id="development",
            expected_iteration_id="i0",
            expected_action_ids=action_ids,
            expected_context_ids=[row["analysis_context_id"] for row in contexts],
            expected_protocol_sha256=canonical_sha256(protocol),
            expected_context_freeze_identity_sha256=context_freeze[
                "context_freeze_identity_sha256"
            ],
            expected_source_commit=str(parent["source_commit"]),
        )
        source_identity = {"source_commit": str(parent["source_commit"])}
    command = {
        "stage": "method-proposals",
        "iteration_id": iteration,
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "seed_manifest_sha256": seed_manifest["seed_manifest_sha256"],
        "development_model_dir": (
            None if development_model_dir is None else str(Path(development_model_dir))
        ),
        "device": str(device),
    }
    initialize_stage_run(stage_runtime / "stage", command=command)
    environment = _write_environment_manifest(stage_runtime / "stage")
    append_stage_event(stage_runtime / "stage", {"event": "proposal_started"})
    if iteration == "i0":
        process = inspect_formal_process_exclusivity(root)
        if process.get("exclusive") is not True:
            raise RuntimeError("oracle proposal generation requires exclusive execution")
        scored = score_oracle_proposal_contexts(
            repo_root=root,
            protocol=protocol,
            ranking_protocol=ranking_protocol,
            contexts=contexts,
            actions=action_rows,
            seed_manifest=seed_manifest,
            runtime_root=stage_runtime,
            development_model_dir=Path(development_model_dir),
            device=str(device),
            partition_id="development",
            iteration_id=iteration,
            source_commit=str(source_identity["source_commit"]),
        )
        parent_sha = None
        scoring_count = 1
    else:
        scored = _derive_oracle_proposal_iteration(
            parent=parent,
            iteration_id=iteration,
            contexts=contexts,
            actions=action_rows,
            ranking_protocol=ranking_protocol,
            protocol=protocol,
        )
        parent_sha = file_sha256(parent_path)
        scoring_count = 0
    artifact = _build_oracle_proposal_artifact(
        protocol=protocol,
        context_freeze=context_freeze,
        context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
        ranking_protocol_file_sha256=file_sha256(ranking_protocol_path),
        source_commit=str(source_identity["source_commit"]),
        partition_id="development",
        iteration_id=iteration,
        action_ids=action_ids,
        scored=scored,
        seed_manifest=seed_manifest,
        environment_manifest=environment,
        parent_proposal_sha256=parent_sha,
        scoring_reexecution_count=scoring_count,
    )
    validate_oracle_proposal_artifact(
        artifact,
        expected_partition_id="development",
        expected_iteration_id=iteration,
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_source_commit=str(source_identity["source_commit"]),
    )
    _write_json_atomic(output_path, artifact)
    append_stage_event(
        stage_runtime / "stage",
        {
            "event": "proposal_complete",
            "proposal_artifact_identity_sha256": artifact[
                "proposal_artifact_identity_sha256"
            ],
        },
    )
    return artifact


def validate_oracle_truth_artifact(
    artifact: Mapping[str, Any],
    *,
    expected_partition_id: str,
    expected_action_ids: Sequence[str],
    expected_context_ids: Sequence[str],
    expected_n_pairs: int,
    expected_protocol_sha256: str,
    expected_context_freeze_identity_sha256: str,
    expected_proposal_file_sha256: str,
) -> dict[str, Any]:
    """Authenticate a complete oracle 52-action truth artifact."""

    value = deepcopy(dict(artifact))
    if value.get("schema_version") != "oracle-truth-artifact-v1":
        raise ValueError("oracle truth artifact schema differs")
    identity = _require_sha256(
        value.pop("truth_artifact_identity_sha256", None),
        name="oracle truth artifact identity",
    )
    if canonical_sha256(value) != identity:
        raise ValueError("oracle truth artifact identity differs")
    partition = str(expected_partition_id)
    if value.get("partition_id") != partition:
        raise ValueError("oracle truth partition differs")
    expected_status = (
        "development_52_action_truth_complete"
        if partition == "development"
        else "confirmation_one_look_52_action_truth_complete"
    )
    if value.get("status") != expected_status:
        raise ValueError("oracle truth status differs")
    _require_git_commit(value.get("source_commit"), name="oracle truth source commit")
    if _require_sha256(
        value.get("protocol_sha256"),
        name="oracle truth protocol",
    ) != _require_sha256(
        expected_protocol_sha256,
        name="expected oracle truth protocol",
    ):
        raise ValueError("oracle truth protocol differs")
    if _require_sha256(
        value.get("context_freeze_identity_sha256"),
        name="oracle truth context freeze",
    ) != _require_sha256(
        expected_context_freeze_identity_sha256,
        name="expected oracle truth context freeze",
    ):
        raise ValueError("oracle truth context freeze differs")
    if _require_sha256(
        value.get("proposal_file_sha256"),
        name="oracle truth proposal file",
    ) != _require_sha256(
        expected_proposal_file_sha256,
        name="expected oracle truth proposal file",
    ):
        raise ValueError("oracle truth proposal differs")
    action_ids = [str(value) for value in expected_action_ids]
    context_ids = [str(value) for value in expected_context_ids]
    if (
        value.get("action_ids") != action_ids
        or int(value.get("action_count", 0)) != 52
        or len(action_ids) != 52
        or len(set(action_ids)) != 52
    ):
        raise ValueError("oracle truth action support differs")
    if (
        int(value.get("n_pairs_per_action_cell", 0)) != int(expected_n_pairs)
        or int(value.get("physical_cell_count", 0)) != 4
        or int(value.get("analysis_context_count", 0)) != 8
    ):
        raise ValueError("oracle truth sample or context scope differs")
    contexts = [deepcopy(dict(row)) for row in value.get("contexts", ())]
    if [str(row.get("analysis_context_id", "")) for row in contexts] != context_ids:
        raise ValueError("oracle truth context support differs")
    for context in contexts:
        full_rows = [deepcopy(dict(row)) for row in context.get("full_truth_rows", ())]
        primary_rows = [deepcopy(dict(row)) for row in context.get("truth_rows", ())]
        if (
            len(full_rows) != 52
            or {str(row.get("action_id", "")) for row in full_rows} != set(action_ids)
            or len(primary_rows) != 18
            or str(context.get("oracle_action_id", ""))
            not in {str(row.get("action_id", "")) for row in primary_rows}
        ):
            raise ValueError("oracle truth context rows differ")
    matrix = dict(value.get("matrix", {}))
    if (
        matrix.get("status") != "complete"
        or int(matrix.get("action_count", 0)) != 52
        or int(matrix.get("physical_cell_count", 0)) != 4
        or int(matrix.get("n_pairs_per_action_cell", 0)) != int(expected_n_pairs)
    ):
        raise ValueError("oracle truth matrix is incomplete")
    if (
        int(value.get("fit_reexecution_count", -1)) != 0
        or int(value.get("adaptive_sample_size_count", -1)) != 0
        or int(value.get("cell_replacement_count", -1)) != 0
    ):
        raise ValueError("oracle truth chronology differs")
    if (
        partition == "confirmation"
        and int(value.get("confirmation_fixed_look_count", 0)) != 1
    ):
        raise ValueError("oracle confirmation look count differs")
    return {
        "schema_version": "oracle-truth-artifact-audit-v1",
        "valid": True,
        "truth_artifact_identity_sha256": identity,
        "partition_id": partition,
        "n_pairs_per_action_cell": int(expected_n_pairs),
    }


def run_method_truth_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    iteration_id: str,
) -> dict[str, Any]:
    """Run the disjoint 512-pair full-catalog method-development truth."""

    from .budgeted_action_ranking import build_budgeted_runtime_row
    from .full_state_graph_bank_runner import inspect_formal_process_exclusivity

    if str(iteration_id) != "i0":
        raise ValueError("oracle method truth is generated once under i0")
    (
        root,
        protocol,
        paths,
        context_freeze,
        support,
        registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    proposal_path = (
        paths["method_result"] / "proposals" / "i0" / "proposal_artifact.json"
    )
    verify_tracked_file_at_head(root, proposal_path)
    proposal = _load_identified_payload(
        proposal_path,
        identity_field="proposal_artifact_identity_sha256",
    )
    validate_oracle_proposal_artifact(
        proposal,
        expected_partition_id="development",
        expected_iteration_id="i0",
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_source_commit=str(proposal["source_commit"]),
    )
    output_path = paths["method_result"] / "method_truth" / "development_truth.json"
    pair_count = int(protocol["sampling"]["method_development_pairs_per_action_cell"])
    if output_path.is_file():
        artifact = _load_identified_payload(
            output_path,
            identity_field="truth_artifact_identity_sha256",
        )
        validate_oracle_truth_artifact(
            artifact,
            expected_partition_id="development",
            expected_action_ids=action_ids,
            expected_context_ids=[row["analysis_context_id"] for row in contexts],
            expected_n_pairs=pair_count,
            expected_protocol_sha256=canonical_sha256(protocol),
            expected_context_freeze_identity_sha256=context_freeze[
                "context_freeze_identity_sha256"
            ],
            expected_proposal_file_sha256=file_sha256(proposal_path),
        )
        return artifact
    source_identity = _resolve_source_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("oracle method truth requires exclusive execution")
    profile_path = paths["preflight_result"] / "selected_cpu_profile.json"
    verify_tracked_file_at_head(root, profile_path)
    profile = _load_selected_profile(paths)
    cells = [
        deepcopy(dict(row))
        for row in sorted(
            context_freeze["frozen_physical_cells"],
            key=lambda row: str(row["physical_cell_id"]),
        )
    ]
    stage_root = paths["method_runtime"] / "truth"
    command = {
        "stage": "method-truth",
        "iteration_id": "i0",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "proposal_file_sha256": file_sha256(proposal_path),
        "worker_plan": deepcopy(profile["selected_plan"]),
        "n_pairs_per_action_cell": pair_count,
    }
    initialize_stage_run(stage_root / "stage", command=command)
    environment = _write_environment_manifest(stage_root / "stage")
    append_stage_event(stage_root / "stage", {"event": "method_truth_started"})
    matrix = run_context_truth_matrix(
        protocol=protocol,
        stage_id="method_dev_method_truth",
        physical_cells=cells,
        actions=action_rows,
        seed_root=int(registry["ranges"]["method_truth"]["start"]),
        n_pairs=pair_count,
        worker_plan=profile["selected_plan"],
        raw_root=stage_root / "raw_action_matrix",
    )
    truth_rows = build_oracle_context_truth_rows(
        protocol=protocol,
        contexts=contexts,
        actions=action_rows,
        matrix=matrix,
    )
    matrix_summary = matrix_json_summary(matrix)
    runtime_rows = [
        build_budgeted_runtime_row(
            stage_id="paired_truth",
            partition_id="development",
            context_id="all_frozen_physical_cells",
            budget_level=1.0,
            catalog_action_count=52,
            evaluated_action_count=52,
            proposal_path_count=0,
            truth_pair_count=pair_count,
            action_state_count=0,
            worker_contract=profile["selected_plan"],
            wall_seconds=float(matrix["wall_seconds"]),
        )
    ]
    payload = {
        "schema_version": "oracle-truth-artifact-v1",
        "status": "development_52_action_truth_complete",
        "partition_id": "development",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_file_sha256": file_sha256(paths["context_freeze"]),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "proposal_file_sha256": file_sha256(proposal_path),
        "proposal_artifact_identity_sha256": proposal[
            "proposal_artifact_identity_sha256"
        ],
        "action_count": 52,
        "action_ids": action_ids,
        "physical_cell_count": 4,
        "analysis_context_count": 8,
        "n_pairs_per_action_cell": pair_count,
        "truth_action_path_count": 4 * 52 * pair_count,
        "matrix": matrix_summary,
        "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
        "contexts": truth_rows,
        "frozen_context_oracles_replicated": all(
            bool(row["frozen_oracle_replicated"]) for row in truth_rows
        ),
        "selected_truth_worker_plan": deepcopy(profile["selected_plan"]),
        "environment_manifest": environment,
        "runtime_rows": runtime_rows,
        "fit_reexecution_count": 0,
        "adaptive_sample_size_count": 0,
        "cell_replacement_count": 0,
        "confirmation_fixed_look_count": 0,
        "all_negative_and_unresolved_results_retained": True,
    }
    payload["truth_artifact_identity_sha256"] = canonical_sha256(payload)
    validate_oracle_truth_artifact(
        payload,
        expected_partition_id="development",
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_n_pairs=pair_count,
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_proposal_file_sha256=file_sha256(proposal_path),
    )
    _write_json_atomic(output_path, payload)
    append_stage_event(
        stage_root / "stage",
        {
            "event": "method_truth_complete",
            "truth_artifact_identity_sha256": payload["truth_artifact_identity_sha256"],
        },
    )
    return payload


def _method_evaluation_contexts(
    *,
    proposal: Mapping[str, Any],
    truth: Mapping[str, Any],
) -> list[dict[str, Any]]:
    proposals = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in proposal["contexts"]
    }
    truth_rows = {
        str(row["analysis_context_id"]): deepcopy(dict(row))
        for row in truth["contexts"]
    }
    if set(proposals) != set(truth_rows) or len(proposals) != 8:
        raise ValueError("oracle method proposal and truth contexts differ")
    contexts = []
    for context_id in sorted(proposals):
        proposal_row = proposals[context_id]
        truth_row = truth_rows[context_id]
        rankings = dict(proposal_row["ranking_candidates"])["budget_rankings"]["1"]
        contexts.append(
            {
                "analysis_context_id": context_id,
                "oracle_action_id": str(truth_row["oracle_action_id"]),
                "oracle_signature": str(truth_row["oracle_signature"]),
                "truth_rows": deepcopy(truth_row["truth_rows"]),
                "rankings": deepcopy(rankings),
            }
        )
    return contexts


def _method_failure_evidence(
    *,
    evaluation: Mapping[str, Any],
    frozen_oracles_replicated: bool,
    parent_failed_checks: Sequence[str] | None,
) -> dict[str, Any]:
    failed = [
        str(key)
        for key, passed in dict(evaluation["gate"]["checks"]).items()
        if passed is not True
    ]
    if not frozen_oracles_replicated:
        failed.append("frozen_context_oracles_replicated")
    payload: dict[str, Any] = {"failed_checks": sorted(failed)}
    if parent_failed_checks is not None:
        payload["parent_failed_checks"] = sorted(
            str(value) for value in parent_failed_checks
        )
    if any(
        key
        in {
            "minimum_exact_top1_matches",
            "minimum_signature_matches",
            "maximum_mean_uplift_regret",
            "maximum_context_uplift_regret",
        }
        for key in failed
    ):
        payload["diagnostic_category"] = "context_priority_calibration"
    elif failed:
        payload["diagnostic_category"] = "ranking_quality_or_comparator_gap"
    return payload


def run_evaluate_method_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    iteration_id: str,
) -> dict[str, Any]:
    """Evaluate one immutable proposal iteration on saved development truth."""

    (
        _root,
        protocol,
        paths,
        context_freeze,
        support,
        _registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    iteration = str(iteration_id)
    if iteration not in {"i0", "i1"}:
        raise ValueError("oracle method evaluation iteration must be i0 or i1")
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    proposal_path = (
        paths["method_result"] / "proposals" / iteration / "proposal_artifact.json"
    )
    proposal = _load_identified_payload(
        proposal_path,
        identity_field="proposal_artifact_identity_sha256",
    )
    validate_oracle_proposal_artifact(
        proposal,
        expected_partition_id="development",
        expected_iteration_id=iteration,
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_source_commit=str(proposal["source_commit"]),
    )
    truth_path = paths["method_result"] / "method_truth" / "development_truth.json"
    truth = _load_identified_payload(
        truth_path,
        identity_field="truth_artifact_identity_sha256",
    )
    validate_oracle_truth_artifact(
        truth,
        expected_partition_id="development",
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_n_pairs=int(
            protocol["sampling"]["method_development_pairs_per_action_cell"]
        ),
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_proposal_file_sha256=file_sha256(
            paths["method_result"] / "proposals" / "i0" / "proposal_artifact.json"
        ),
    )
    output_path = (
        paths["method_result"] / "evaluations" / iteration / "method_evaluation.json"
    )
    ledger_path = paths["method_result"] / "method_iteration_ledger.json"
    if output_path.is_file() and ledger_path.is_file():
        return _load_identified_payload(
            output_path,
            identity_field="method_evaluation_identity_sha256",
        )
    evaluation_contexts = _method_evaluation_contexts(
        proposal=proposal,
        truth=truth,
    )
    random_distribution = build_seeded_random_oracle_distribution(
        contexts=evaluation_contexts,
        actions=action_rows,
        seed_root=int(protocol["sampling"]["seed_roots"]["seeded_random"]),
        replicate_count=int(protocol["method_gate"]["random_permutation_replicates"]),
    )
    primary_id = str(proposal["contexts"][0]["ranking_candidates"]["primary_method_id"])
    deterministic = [
        method_id
        for method_id in _oracle_METHOD_IDS
        if method_id not in {primary_id, "seeded_random"}
        and not (
            iteration == "i0"
            and method_id == "G2_KBE_1_mechanism_stratified_epsilon_cost"
        )
    ]
    evaluation = evaluate_oracle_method(
        contexts=evaluation_contexts,
        primary_method_id=primary_id,
        deterministic_comparator_ids=deterministic,
        gate=protocol["method_gate"],
        seeded_random_distribution=random_distribution,
    )
    frozen_oracles_replicated = bool(truth["frozen_context_oracles_replicated"])
    combined_pass = bool(evaluation["gate"]["passed"] and frozen_oracles_replicated)
    payload = {
        "schema_version": "oracle-method-evaluation-artifact-v1",
        "status": "pass" if combined_pass else "fail",
        "iteration_id": iteration,
        "method_id": primary_id,
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "proposal_file_sha256": file_sha256(proposal_path),
        "proposal_artifact_identity_sha256": proposal[
            "proposal_artifact_identity_sha256"
        ],
        "truth_file_sha256": file_sha256(truth_path),
        "truth_artifact_identity_sha256": truth["truth_artifact_identity_sha256"],
        "method_evaluation": evaluation,
        "seeded_random_distribution": random_distribution,
        "frozen_context_oracles_replicated": frozen_oracles_replicated,
        "combined_development_gate_passed": combined_pass,
        "confirmation_truth_used": False,
        "new_truth_simulation_count": 0,
    }
    payload["method_evaluation_identity_sha256"] = canonical_sha256(payload)
    _write_json_atomic(output_path, payload)
    evaluation_file_sha = file_sha256(output_path)
    if ledger_path.is_file():
        ledger = _load_identified_payload(
            ledger_path,
            identity_field="ledger_identity_sha256",
        )
        validate_method_iteration_ledger(ledger, gate=protocol["method_gate"])
        iterations = [deepcopy(dict(row)) for row in ledger["iterations"]]
    else:
        iterations = []
    expected_index = int(iteration[1:])
    if len(iterations) != expected_index:
        raise ValueError("oracle method iterations must be evaluated consecutively")
    previous = None if not iterations else iterations[-1]
    parent_failed = (
        None
        if previous is None
        else previous["failure_evidence"].get("failed_checks", ())
    )
    failure_evidence = (
        {}
        if combined_pass and previous is None
        else _method_failure_evidence(
            evaluation=evaluation,
            frozen_oracles_replicated=frozen_oracles_replicated,
            parent_failed_checks=parent_failed,
        )
    )
    iteration_row = {
        "iteration_id": iteration,
        "iteration_index": expected_index,
        "method_id": primary_id,
        "changed_axes": [] if expected_index == 0 else ["ranking_policy"],
        "proposal_sha256": file_sha256(proposal_path),
        "evaluation_sha256": evaluation_file_sha,
        "gate_passed": combined_pass,
        "failure_evidence": failure_evidence,
        "confirmation_truth_used": False,
        "gate_thresholds": deepcopy(protocol["method_gate"]),
        "parent_proposal_sha256": (
            None if previous is None else str(previous["proposal_sha256"])
        ),
        "previous_iteration_identity_sha256": (
            None if previous is None else str(previous["iteration_identity_sha256"])
        ),
    }
    iteration_row["iteration_identity_sha256"] = canonical_sha256(iteration_row)
    iterations.append(iteration_row)
    ledger = {
        "schema_version": "oracle-method-iteration-ledger-v1",
        "iterations": iterations,
    }
    ledger["ledger_identity_sha256"] = canonical_sha256(ledger)
    validate_method_iteration_ledger(ledger, gate=protocol["method_gate"])
    _write_json_atomic(ledger_path, ledger)
    if combined_pass:
        selected = _identified_payload(
            {
                "schema_version": "oracle-selected-method-iteration-v1",
                "iteration_id": iteration,
                "method_id": primary_id,
                "method_iteration_ledger_identity_sha256": ledger[
                    "ledger_identity_sha256"
                ],
                "proposal_file_sha256": file_sha256(proposal_path),
                "evaluation_file_sha256": evaluation_file_sha,
            },
            identity_field="selected_iteration_sha256",
        )
        selected_path = paths["method_result"] / "selected_iteration.json"
        if selected_path.exists():
            observed = _load_identified_payload(
                selected_path,
                identity_field="selected_iteration_sha256",
            )
            if observed != selected:
                raise ValueError("oracle selected method iteration differs")
        else:
            _write_json_atomic(selected_path, selected)
    return payload


def run_method_freeze_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    iteration_id: str,
) -> dict[str, Any]:
    """Freeze the first passing method and both untouched confirmation seeds."""

    (
        root,
        protocol,
        paths,
        context_freeze,
        _support,
        registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    selected_path = paths["method_result"] / "selected_iteration.json"
    selected = _load_identified_payload(
        selected_path,
        identity_field="selected_iteration_sha256",
    )
    iteration = str(iteration_id)
    if selected.get("iteration_id") != iteration:
        raise ValueError("oracle requested method freeze is not the selected iteration")
    ledger_path = paths["method_result"] / "method_iteration_ledger.json"
    ledger = _load_identified_payload(
        ledger_path,
        identity_field="ledger_identity_sha256",
    )
    validate_method_iteration_ledger(ledger, gate=protocol["method_gate"])
    proposal_path = (
        paths["method_result"] / "proposals" / iteration / "proposal_artifact.json"
    )
    proposal = _load_identified_payload(
        proposal_path,
        identity_field="proposal_artifact_identity_sha256",
    )
    truth_path = paths["method_result"] / "method_truth" / "development_truth.json"
    evaluation_path = (
        paths["method_result"] / "evaluations" / iteration / "method_evaluation.json"
    )
    evaluation = _load_identified_payload(
        evaluation_path,
        identity_field="method_evaluation_identity_sha256",
    )
    if evaluation.get("combined_development_gate_passed") is not True:
        raise ValueError("oracle method freeze requires a passing development gate")
    contexts = _frozen_context_rows(context_freeze)
    cells = sorted(
        context_freeze["frozen_physical_cells"],
        key=lambda row: str(row["physical_cell_id"]),
    )
    proposal_seed_manifest = _seed_vector_manifest(
        stage_id="confirmation_proposal",
        unit_ids=[str(row["analysis_context_id"]) for row in contexts],
        seed_root=int(registry["ranges"]["confirmation_proposal"]["start"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(protocol["sampling"]["proposal_paths_per_context"]),
    )
    truth_seed_manifest = _seed_vector_manifest(
        stage_id="confirmation_truth",
        unit_ids=[str(row["physical_cell_id"]) for row in cells],
        seed_root=int(registry["ranges"]["confirmation_truth"]["start"]),
        seed_stride=int(protocol["sampling"]["seed_stride"]),
        n_values=int(protocol["sampling"]["confirmation_pairs_per_action_cell"]),
    )
    output_root = paths["method_freeze_result"]
    output_path = output_root / "method_freeze.json"
    if output_path.is_file():
        freeze = _load_identified_payload(
            output_path,
            identity_field="method_freeze_identity_sha256",
        )
        validate_method_freeze(
            freeze,
            protocol=protocol,
            context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
        )
        return freeze
    source_commit = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .lower()
    )
    freeze = build_method_freeze(
        protocol,
        ledger,
        source_commit=source_commit,
        context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
        context_freeze_identity_sha256=context_freeze["context_freeze_identity_sha256"],
        selected_iteration_id=iteration,
        model_and_predictor_sha256=proposal["model_and_predictor_sha256"],
        development_proposal_sha256=file_sha256(proposal_path),
        development_truth_sha256=file_sha256(truth_path),
        development_evaluation_sha256=file_sha256(evaluation_path),
        confirmation_proposal_seed_manifest_sha256=proposal_seed_manifest[
            "seed_manifest_sha256"
        ],
        confirmation_truth_seed_manifest_sha256=truth_seed_manifest[
            "seed_manifest_sha256"
        ],
    )
    validate_method_freeze(
        freeze,
        protocol=protocol,
        source_commit=source_commit,
        context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
    )
    _write_json_atomic(
        output_root / "confirmation_proposal_seed_manifest.json",
        proposal_seed_manifest,
    )
    _write_json_atomic(
        output_root / "confirmation_truth_seed_manifest.json",
        truth_seed_manifest,
    )
    _write_json_atomic(output_path, freeze)
    return freeze


def run_confirmation_proposals_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
    development_model_dir: str | Path,
    device: str,
) -> dict[str, Any]:
    """Regenerate and freeze the selected method before confirmation truth."""

    from .full_state_graph_bank_runner import inspect_formal_process_exclusivity

    (
        root,
        protocol,
        paths,
        context_freeze,
        support,
        _registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    method_freeze_path = paths["method_freeze_result"] / "method_freeze.json"
    seed_manifest_path = (
        paths["method_freeze_result"] / "confirmation_proposal_seed_manifest.json"
    )
    verify_tracked_file_at_head(root, method_freeze_path)
    verify_tracked_file_at_head(root, seed_manifest_path)
    method_freeze = _load_identified_payload(
        method_freeze_path,
        identity_field="method_freeze_identity_sha256",
    )
    validate_method_freeze(
        method_freeze,
        protocol=protocol,
        context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
    )
    seed_manifest = _load_identified_payload(
        seed_manifest_path,
        identity_field="seed_manifest_sha256",
    )
    if (
        seed_manifest["seed_manifest_sha256"]
        != method_freeze["confirmation_proposal_seed_manifest_sha256"]
    ):
        raise ValueError("oracle confirmation proposal seed freeze differs")
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    iteration = str(method_freeze["selected_iteration_id"])
    output_path = paths["method_freeze_result"] / "confirmation_proposal.json"
    if output_path.is_file():
        artifact = _load_identified_payload(
            output_path,
            identity_field="proposal_artifact_identity_sha256",
        )
        validate_oracle_proposal_artifact(
            artifact,
            expected_partition_id="confirmation",
            expected_iteration_id=iteration,
            expected_action_ids=action_ids,
            expected_context_ids=[row["analysis_context_id"] for row in contexts],
            expected_protocol_sha256=canonical_sha256(protocol),
            expected_context_freeze_identity_sha256=context_freeze[
                "context_freeze_identity_sha256"
            ],
            expected_source_commit=str(artifact["source_commit"]),
            expected_method_freeze_identity_sha256=method_freeze[
                "method_freeze_identity_sha256"
            ],
        )
        return artifact
    source_identity = _resolve_source_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("oracle confirmation proposals require exclusive execution")
    ranking_protocol, ranking_protocol_path = _load_ranking_protocol(root)
    stage_root = paths["confirmation_runtime"] / "proposals"
    command = {
        "stage": "confirmation-proposals",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "method_freeze_identity_sha256": method_freeze["method_freeze_identity_sha256"],
        "seed_manifest_sha256": seed_manifest["seed_manifest_sha256"],
        "development_model_dir": str(Path(development_model_dir)),
        "device": str(device),
    }
    initialize_stage_run(stage_root / "stage", command=command)
    environment = _write_environment_manifest(stage_root / "stage")
    append_stage_event(
        stage_root / "stage",
        {"event": "confirmation_proposal_started"},
    )
    scored = score_oracle_proposal_contexts(
        repo_root=root,
        protocol=protocol,
        ranking_protocol=ranking_protocol,
        contexts=contexts,
        actions=action_rows,
        seed_manifest=seed_manifest,
        runtime_root=stage_root,
        development_model_dir=development_model_dir,
        device=str(device),
        partition_id="confirmation",
        iteration_id=iteration,
        source_commit=str(source_identity["source_commit"]),
    )
    if dict(scored["model_and_predictor_sha256"]) != dict(
        method_freeze["model_and_predictor_sha256"]
    ):
        raise ValueError("oracle confirmation proposal model hashes differ")
    artifact = _build_oracle_proposal_artifact(
        protocol=protocol,
        context_freeze=context_freeze,
        context_freeze_file_sha256=file_sha256(paths["context_freeze"]),
        ranking_protocol_file_sha256=file_sha256(ranking_protocol_path),
        source_commit=str(source_identity["source_commit"]),
        partition_id="confirmation",
        iteration_id=iteration,
        action_ids=action_ids,
        scored=scored,
        seed_manifest=seed_manifest,
        environment_manifest=environment,
        method_freeze_identity_sha256=method_freeze["method_freeze_identity_sha256"],
        scoring_reexecution_count=1,
    )
    validate_oracle_proposal_artifact(
        artifact,
        expected_partition_id="confirmation",
        expected_iteration_id=iteration,
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_source_commit=str(source_identity["source_commit"]),
        expected_method_freeze_identity_sha256=method_freeze[
            "method_freeze_identity_sha256"
        ],
    )
    _write_json_atomic(output_path, artifact)
    append_stage_event(
        stage_root / "stage",
        {
            "event": "confirmation_proposal_complete",
            "proposal_artifact_identity_sha256": artifact[
                "proposal_artifact_identity_sha256"
            ],
        },
    )
    return artifact


def run_confirmation_truth_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> dict[str, Any]:
    """Run the only authorized 1,024-pair confirmation truth look."""

    from .budgeted_action_ranking import build_budgeted_runtime_row
    from .full_state_graph_bank_runner import inspect_formal_process_exclusivity

    (
        root,
        protocol,
        paths,
        context_freeze,
        support,
        registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    method_freeze_path = paths["method_freeze_result"] / "method_freeze.json"
    proposal_path = paths["method_freeze_result"] / "confirmation_proposal.json"
    verify_tracked_file_at_head(root, method_freeze_path)
    verify_tracked_file_at_head(root, proposal_path)
    method_freeze = _load_identified_payload(
        method_freeze_path,
        identity_field="method_freeze_identity_sha256",
    )
    proposal = _load_identified_payload(
        proposal_path,
        identity_field="proposal_artifact_identity_sha256",
    )
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    iteration = str(method_freeze["selected_iteration_id"])
    validate_oracle_proposal_artifact(
        proposal,
        expected_partition_id="confirmation",
        expected_iteration_id=iteration,
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_source_commit=str(proposal["source_commit"]),
        expected_method_freeze_identity_sha256=method_freeze[
            "method_freeze_identity_sha256"
        ],
    )
    output_path = paths["confirmation_result"] / "confirmation_truth.json"
    authorization = authorize_one_look_confirmation(
        protocol=protocol,
        method_freeze=method_freeze,
        proposal=proposal,
        terminal_artifact_path=output_path,
    )
    source_identity = _resolve_source_identity(root, require_clean=True)
    process = inspect_formal_process_exclusivity(root)
    if process.get("exclusive") is not True:
        raise RuntimeError("oracle confirmation truth requires exclusive execution")
    profile_path = paths["preflight_result"] / "selected_cpu_profile.json"
    verify_tracked_file_at_head(root, profile_path)
    profile = _load_selected_profile(paths)
    cells = [
        deepcopy(dict(row))
        for row in sorted(
            context_freeze["frozen_physical_cells"],
            key=lambda row: str(row["physical_cell_id"]),
        )
    ]
    pair_count = int(authorization["n_pairs_per_action_cell"])
    stage_root = paths["confirmation_runtime"] / "truth"
    command = {
        "stage": "confirmation-truth",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "method_freeze_file_sha256": file_sha256(method_freeze_path),
        "method_freeze_identity_sha256": method_freeze["method_freeze_identity_sha256"],
        "proposal_file_sha256": file_sha256(proposal_path),
        "proposal_artifact_identity_sha256": proposal[
            "proposal_artifact_identity_sha256"
        ],
        "worker_plan": deepcopy(profile["selected_plan"]),
        "n_pairs_per_action_cell": pair_count,
        "fixed_look_count": 1,
    }
    initialize_stage_run(stage_root / "stage", command=command)
    environment = _write_environment_manifest(stage_root / "stage")
    append_stage_event(
        stage_root / "stage",
        {"event": "confirmation_truth_started", "fixed_look_count": 1},
    )
    matrix = run_context_truth_matrix(
        protocol=protocol,
        stage_id="confirmation_confirmation_truth_look1",
        physical_cells=cells,
        actions=action_rows,
        seed_root=int(registry["ranges"]["confirmation_truth"]["start"]),
        n_pairs=pair_count,
        worker_plan=profile["selected_plan"],
        raw_root=stage_root / "raw_action_matrix",
    )
    truth_rows = build_oracle_context_truth_rows(
        protocol=protocol,
        contexts=contexts,
        actions=action_rows,
        matrix=matrix,
    )
    runtime_rows = [
        build_budgeted_runtime_row(
            stage_id="paired_truth",
            partition_id="confirmation",
            context_id="all_frozen_physical_cells",
            budget_level=1.0,
            catalog_action_count=52,
            evaluated_action_count=52,
            proposal_path_count=0,
            truth_pair_count=pair_count,
            action_state_count=0,
            worker_contract=profile["selected_plan"],
            wall_seconds=float(matrix["wall_seconds"]),
        )
    ]
    payload = {
        "schema_version": "oracle-truth-artifact-v1",
        "status": "confirmation_one_look_52_action_truth_complete",
        "partition_id": "confirmation",
        "source_commit": source_identity["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_file_sha256": file_sha256(paths["context_freeze"]),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "method_freeze_file_sha256": file_sha256(method_freeze_path),
        "method_freeze_identity_sha256": method_freeze["method_freeze_identity_sha256"],
        "proposal_file_sha256": file_sha256(proposal_path),
        "proposal_artifact_identity_sha256": proposal[
            "proposal_artifact_identity_sha256"
        ],
        "action_count": 52,
        "action_ids": action_ids,
        "physical_cell_count": 4,
        "analysis_context_count": 8,
        "n_pairs_per_action_cell": pair_count,
        "truth_action_path_count": 4 * 52 * pair_count,
        "matrix": matrix_json_summary(matrix),
        "matrix_scientific_result_sha256": matrix["scientific_result_sha256"],
        "contexts": truth_rows,
        "frozen_context_oracles_replicated": all(
            bool(row["frozen_oracle_replicated"]) for row in truth_rows
        ),
        "selected_truth_worker_plan": deepcopy(profile["selected_plan"]),
        "environment_manifest": environment,
        "runtime_rows": runtime_rows,
        "fit_reexecution_count": 0,
        "adaptive_sample_size_count": 0,
        "cell_replacement_count": 0,
        "confirmation_fixed_look_count": 1,
        "post_truth_retuning_allowed": False,
        "all_negative_and_unresolved_results_retained": True,
    }
    payload["truth_artifact_identity_sha256"] = canonical_sha256(payload)
    validate_oracle_truth_artifact(
        payload,
        expected_partition_id="confirmation",
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_n_pairs=pair_count,
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_proposal_file_sha256=file_sha256(proposal_path),
    )
    _write_json_atomic(output_path, payload)
    append_stage_event(
        stage_root / "stage",
        {
            "event": "confirmation_truth_terminal_written",
            "truth_artifact_identity_sha256": payload["truth_artifact_identity_sha256"],
        },
    )
    return payload


def _confirmation_contrast_vectors(
    *,
    contexts: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
) -> list[dict[str, Any]]:
    from .prospective_design_runner import recensor_action_success

    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle confirmation matrix lacks arrays")
    rows = []
    for raw in sorted(
        contexts,
        key=lambda row: str(row["analysis_context_id"]),
    ):
        context = deepcopy(dict(raw))
        cell_id = str(context["physical_cell_id"])
        success = recensor_action_success(
            arrays_by_cell[cell_id],
            due_shift_min=float(context["due_shift_min"]),
        )
        oracle_id = str(context["oracle_action_id"])
        runner_id = str(context["runner_up_action_id"])
        oracle = np.asarray(success[oracle_id], dtype=float)
        baseline = np.asarray(success["no_action"], dtype=float)
        runner = np.asarray(success[runner_id], dtype=float)
        rows.append(
            {
                "analysis_context_id": str(context["analysis_context_id"]),
                "physical_cell_id": cell_id,
                "oracle_action_id": oracle_id,
                "runner_up_action_id": runner_id,
                "oracle_minus_baseline": oracle - baseline,
                "oracle_minus_runner_up": oracle - runner,
            }
        )
    return rows


def run_confirmation_analysis_stage(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    runtime_root: str | Path,
    results_root: str | Path,
    grid_version: int,
) -> dict[str, Any]:
    """Analyze the saved one-look confirmation without permitting recomputation."""

    (
        _root,
        protocol,
        paths,
        context_freeze,
        support,
        registry,
    ) = _load_frozen_oracle_inputs(
        repo_root=repo_root,
        protocol_path=protocol_path,
        runtime_root=runtime_root,
        results_root=results_root,
        grid_version=grid_version,
    )
    method_freeze_path = paths["method_freeze_result"] / "method_freeze.json"
    proposal_path = paths["method_freeze_result"] / "confirmation_proposal.json"
    truth_path = paths["confirmation_result"] / "confirmation_truth.json"
    method_freeze = _load_identified_payload(
        method_freeze_path,
        identity_field="method_freeze_identity_sha256",
    )
    proposal = _load_identified_payload(
        proposal_path,
        identity_field="proposal_artifact_identity_sha256",
    )
    truth = _load_identified_payload(
        truth_path,
        identity_field="truth_artifact_identity_sha256",
    )
    contexts = _frozen_context_rows(context_freeze)
    action_rows = [deepcopy(dict(row)) for row in support["full_actions"]]
    action_ids = [str(row["action_id"]) for row in action_rows]
    pair_count = int(protocol["sampling"]["confirmation_pairs_per_action_cell"])
    validate_oracle_truth_artifact(
        truth,
        expected_partition_id="confirmation",
        expected_action_ids=action_ids,
        expected_context_ids=[row["analysis_context_id"] for row in contexts],
        expected_n_pairs=pair_count,
        expected_protocol_sha256=canonical_sha256(protocol),
        expected_context_freeze_identity_sha256=context_freeze[
            "context_freeze_identity_sha256"
        ],
        expected_proposal_file_sha256=file_sha256(proposal_path),
    )
    output_path = paths["confirmation_result"] / "confirmation_analysis.json"
    if output_path.is_file():
        return _load_identified_payload(
            output_path,
            identity_field="confirmation_analysis_identity_sha256",
        )

    def forbidden_simulation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        raise RuntimeError("oracle confirmation analysis cannot regenerate truth")

    cells = [
        deepcopy(dict(row))
        for row in sorted(
            context_freeze["frozen_physical_cells"],
            key=lambda row: str(row["physical_cell_id"]),
        )
    ]
    matrix = run_context_truth_matrix(
        protocol=protocol,
        stage_id="confirmation_confirmation_truth_look1",
        physical_cells=cells,
        actions=action_rows,
        seed_root=int(registry["ranges"]["confirmation_truth"]["start"]),
        n_pairs=pair_count,
        worker_plan=truth["selected_truth_worker_plan"],
        raw_root=paths["confirmation_runtime"] / "truth" / "raw_action_matrix",
        simulation_fn=forbidden_simulation,
    )
    recomputed_truth_rows = build_oracle_context_truth_rows(
        protocol=protocol,
        contexts=contexts,
        actions=action_rows,
        matrix=matrix,
    )
    if canonical_sha256(recomputed_truth_rows) != canonical_sha256(truth["contexts"]):
        raise ValueError("oracle saved confirmation truth differs from raw evidence")
    evaluation_contexts = _method_evaluation_contexts(
        proposal=proposal,
        truth=truth,
    )
    random_distribution = build_seeded_random_oracle_distribution(
        contexts=evaluation_contexts,
        actions=action_rows,
        seed_root=int(protocol["sampling"]["seed_roots"]["seeded_random"]),
        replicate_count=int(protocol["method_gate"]["random_permutation_replicates"]),
    )
    primary_id = str(method_freeze["method_id"])
    deterministic = [
        method_id
        for method_id in _oracle_METHOD_IDS
        if method_id not in {primary_id, "seeded_random"}
        and not (
            primary_id == "G2_KBE_1"
            and method_id == "G2_KBE_1_mechanism_stratified_epsilon_cost"
        )
    ]
    method_evaluation = evaluate_oracle_method(
        contexts=evaluation_contexts,
        primary_method_id=primary_id,
        deterministic_comparator_ids=deterministic,
        gate=protocol["method_gate"],
        seeded_random_distribution=random_distribution,
    )
    intervals = build_confirmation_intervals(
        contexts=_confirmation_contrast_vectors(
            contexts=truth["contexts"],
            matrix=matrix,
        ),
        resamples=int(protocol["confirmation"]["bootstrap_resamples"]),
        family_alpha=float(protocol["confirmation"]["family_alpha"]),
        bootstrap_seed=int(registry["ranges"]["bootstrap"]["start"]),
    )
    matrix_contract = {
        "authenticated": (
            str(matrix["scientific_result_sha256"])
            == str(truth["matrix_scientific_result_sha256"])
        ),
        "complete": matrix.get("status") == "complete",
        "action_count": int(matrix["action_count"]),
        "physical_cell_count": int(matrix["physical_cell_count"]),
        "n_pairs_per_action_cell": int(matrix["n_pairs_per_action_cell"]),
    }
    publication_gate = evaluate_confirmation_publication_gate(
        development_selection=context_freeze["selection"],
        confirmation_assessments=truth["contexts"],
        method_evaluation=method_evaluation,
        intervals=intervals,
        matrix_contract=matrix_contract,
        protocol=protocol,
    )
    intervals_artifact = _identified_payload(
        intervals,
        identity_field="confirmation_intervals_identity_sha256",
    )
    method_artifact = _identified_payload(
        {
            "schema_version": "oracle-confirmation-method-evaluation-v1",
            "method_freeze_identity_sha256": method_freeze[
                "method_freeze_identity_sha256"
            ],
            "truth_artifact_identity_sha256": truth["truth_artifact_identity_sha256"],
            "evaluation": method_evaluation,
            "seeded_random_distribution": random_distribution,
        },
        identity_field="confirmation_method_evaluation_identity_sha256",
    )
    gate_artifact = _identified_payload(
        publication_gate,
        identity_field="publication_gate_identity_sha256",
    )
    _write_json_atomic(
        paths["confirmation_result"] / "confirmation_intervals.json",
        intervals_artifact,
    )
    _write_json_atomic(
        paths["confirmation_result"] / "method_evaluation.json",
        method_artifact,
    )
    _write_json_atomic(
        paths["confirmation_result"] / "publication_gate.json",
        gate_artifact,
    )
    payload = {
        "schema_version": "oracle-confirmation-analysis-v1",
        "status": "pass" if publication_gate["passed"] else "fail",
        "protocol_sha256": canonical_sha256(protocol),
        "context_freeze_identity_sha256": context_freeze[
            "context_freeze_identity_sha256"
        ],
        "method_freeze_identity_sha256": method_freeze["method_freeze_identity_sha256"],
        "proposal_artifact_identity_sha256": proposal[
            "proposal_artifact_identity_sha256"
        ],
        "truth_artifact_identity_sha256": truth["truth_artifact_identity_sha256"],
        "confirmation_intervals_identity_sha256": intervals_artifact[
            "confirmation_intervals_identity_sha256"
        ],
        "confirmation_method_evaluation_identity_sha256": method_artifact[
            "confirmation_method_evaluation_identity_sha256"
        ],
        "publication_gate_identity_sha256": gate_artifact[
            "publication_gate_identity_sha256"
        ],
        "publication_replacement_authorized": publication_gate[
            "publication_replacement_authorized"
        ],
        "fixed_look_count": 1,
        "new_truth_simulation_count": 0,
        "post_truth_retuning_used": False,
        "bounded_claim": (
            "Evidence is limited to the frozen oracle-diverse synthetic "
            "B=1.0 challenge set."
        ),
    }
    payload["confirmation_analysis_identity_sha256"] = canonical_sha256(payload)
    _write_json_atomic(output_path, payload)
    return payload


def verify_tracked_file_at_head(
    repo_root: str | Path,
    path: str | Path,
) -> dict[str, Any]:
    """Require one generated freeze to be tracked and byte-identical to HEAD."""

    root = Path(repo_root).resolve()
    target = Path(path).resolve()
    try:
        relative = target.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("oracle tracked freeze must stay inside the repository") from exc
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", relative],
        cwd=root,
        check=False,
        capture_output=True,
    )
    if tracked.returncode != 0:
        raise ValueError(f"oracle artifact is not committed at HEAD: {relative}")
    committed_oid = (
        subprocess.run(
            ["git", "rev-parse", f"HEAD:{relative}"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .lower()
    )
    working_oid = (
        subprocess.run(
            ["git", "hash-object", "--path", relative, str(target)],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .lower()
    )
    if committed_oid != working_oid:
        raise ValueError("oracle tracked freeze differs from HEAD")
    return {
        "tracked": True,
        "byte_identical_to_head": True,
        "path": relative,
        "sha256": file_sha256(target),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common = {
        "repo_root": args.repo_root,
        "protocol_path": args.protocol,
        "runtime_root": args.runtime_root,
        "results_root": args.results_root,
        "grid_version": args.grid_version,
    }
    if args.stage == "preflight":
        result = run_preflight_stage(**common)
    elif args.stage == "scout":
        result = run_scout_stage(**common)
    elif args.stage == "qualify":
        result = run_qualification_stage(**common)
    elif args.stage == "freeze-contexts":
        result = run_context_freeze_stage(**common)
    elif args.stage == "method-proposals":
        if args.iteration_id is None:
            raise ValueError("oracle method-proposals requires --iteration-id")
        result = run_method_proposals_stage(
            **common,
            iteration_id=args.iteration_id,
            development_model_dir=args.development_model_dir,
            device=args.device,
        )
    elif args.stage == "method-truth":
        if args.iteration_id is None:
            raise ValueError("oracle method-truth requires --iteration-id")
        result = run_method_truth_stage(
            **common,
            iteration_id=args.iteration_id,
        )
    elif args.stage == "evaluate-method":
        if args.iteration_id is None:
            raise ValueError("oracle evaluate-method requires --iteration-id")
        result = run_evaluate_method_stage(
            **common,
            iteration_id=args.iteration_id,
        )
    elif args.stage == "freeze-method":
        if args.iteration_id is None:
            raise ValueError("oracle freeze-method requires --iteration-id")
        result = run_method_freeze_stage(
            **common,
            iteration_id=args.iteration_id,
        )
    elif args.stage == "confirmation-proposals":
        if args.development_model_dir is None:
            raise ValueError(
                "oracle confirmation-proposals requires --development-model-dir"
            )
        result = run_confirmation_proposals_stage(
            **common,
            development_model_dir=args.development_model_dir,
            device=args.device,
        )
    elif args.stage == "confirmation-truth":
        result = run_confirmation_truth_stage(**common)
    elif args.stage == "confirmation-analysis":
        result = run_confirmation_analysis_stage(**common)
    else:
        raise RuntimeError(f"oracle stage is not implemented yet: {args.stage}")
    summary_keys = {
        "schema_version",
        "status",
        "stage",
        "partition_id",
        "iteration_id",
        "method_id",
        "publication_replacement_authorized",
        "stage_summary_sha256",
        "proposal_artifact_identity_sha256",
        "truth_artifact_identity_sha256",
        "method_evaluation_identity_sha256",
        "method_freeze_identity_sha256",
        "confirmation_analysis_identity_sha256",
    }
    print(
        json.dumps(
            {key: value for key, value in result.items() if key in summary_keys},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
