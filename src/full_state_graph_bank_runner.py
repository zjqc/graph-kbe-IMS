"""Torch-free generation and audit runner for full-state Graph-KBE banks."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import ntpath
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .case_3x4_delta5 import build_case_from_config
from .doob_tape import DOOB_GRAPH_KBE_STATE_SCHEMA, DOOB_GRAPH_KBE_TAPE_SCHEMA
from .path_tape import iter_path_tape_records
from .unified_path_bank import collect_unified_path_bank
from .compute_profile import select_cpu_worker_budget
from .full_state_graph_contract import (
    GRAPH_CONTEXT_SCHEMA,
    PATH_CALENDAR_SCHEMA,
    canonical_sha256,
)
from .main_strict_state_contract import resolve_freeze_commit_marker

GRAPH_BANK_SCHEMA = "full_state_graph_bank_v1"
GRAPH_BANK_MANIFEST_SCHEMA = "full_state_graph_bank_manifest_v1"
GRAPH_RAW_AUDIT_SCHEMA = "full_state_graph_raw_audit_v1"
GRAPH_STORAGE_AUDIT_SCHEMA = "full_state_graph_storage_audit_v1"
GRAPH_PROCESS_AUDIT_SCHEMA = "full_state_graph_process_audit_v1"
_HEX_64 = set("0123456789abcdef")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def resolve_git_identity(
    repo_root: str | Path,
    *,
    require_clean: bool,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status_lines = [
        line
        for line in subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if line
    ]
    if require_clean and status_lines:
        raise RuntimeError(
            "source wt must be clean before evidence run: "
            + "; ".join(status_lines[:5])
        )
    return {
        "source_commit": head,
        "source_tree_clean": not status_lines,
        "source_status_entry_count": len(status_lines),
        "source_status_sha256": canonical_sha256(status_lines),
    }


def validate_graph_kbe_validation_freeze(
    protocol: Mapping[str, Any],
    *,
    current_commit: str,
    parent_commit: str,
    commit_subject: str,
) -> dict[str, Any]:
    """Validate the exact clean commit that owns G5 generation authority."""

    freeze = dict(protocol.get("validation_freeze", {}))
    g4 = dict(protocol.get("g4_validation_design_evidence", {}))
    if freeze.get("schema") != "graph_kbe_validation_freeze_v1":
        raise ValueError("Graph-KBE validation freeze schema changed")
    if freeze.get("status") != "development_model_frozen":
        raise ValueError("Graph-KBE development model is not frozen")
    resolved_commit = resolve_freeze_commit_marker(
        freeze,
        current_commit=str(current_commit),
        parent_commit=str(parent_commit),
        commit_subject=str(commit_subject),
    )
    required_hashes = (
        "analysis_source_canonical_lf_sha256",
        "validation_runner_canonical_lf_sha256",
        "source_oof_sha256",
        "source_final_manifest_sha256",
        "variance_identity_sha256",
        "validation_seed_values_sha256",
        "validation_size_plan_identity_sha256",
        "audit_canonical_lf_sha256",
    )
    if not all(_is_sha256(freeze.get(name)) for name in required_hashes):
        raise ValueError("Graph-KBE validation freeze hash binding is invalid")
    generation = dict(protocol.get("bank_generation", {}))
    phase = dict(generation.get("validation", {}))
    storage = dict(protocol.get("storage", {}))
    seeds = dict(protocol.get("seed_namespaces", {})).get(
        "validation_reserved", {}
    )
    expected_count = int(g4.get("validation_path_count", 0))
    expected_first = int(dict(seeds).get("first", -1))
    expected_last = expected_first + expected_count - 1
    expected_suffix = str(phase.get("output_pattern", "")).format(
        path_count=expected_count,
        base_seed=expected_first,
    )
    expected_output = (
        PurePosixPath(str(storage.get("logical_run_root", "")))
        / PurePosixPath(expected_suffix)
    ).as_posix()
    logical_root = PurePosixPath(str(storage.get("logical_run_root", "")))
    development_model_directory = (
        logical_root
        / PurePosixPath(
            str(
                dict(protocol.get("development_selection", {})).get(
                    "output_directory", ""
                )
            )
        )
    ).as_posix()
    evaluation_output_directory = (
        logical_root / "validation" / "one_look"
    ).as_posix()
    exact_bindings = {
        "generation_contract_commit": str(parent_commit),
        "analysis_source_path": g4.get("analysis_source_path"),
        "analysis_source_canonical_lf_sha256": g4.get(
            "analysis_source_canonical_lf_sha256"
        ),
        "source_oof_path": g4.get("source_oof_path"),
        "source_oof_sha256": g4.get("source_oof_sha256"),
        "source_final_manifest_sha256": g4.get(
            "source_final_manifest_sha256"
        ),
        "selected_candidate": g4.get("selected_candidate"),
        "model_seeds": g4.get("model_seeds"),
        "variance_identity_sha256": g4.get("variance_identity_sha256"),
        "validation_size_plan_identity_sha256": g4.get(
            "validation_size_plan_identity_sha256"
        ),
        "path_count": expected_count,
        "base_seed": expected_first,
        "last_seed": expected_last,
        "seed_range": [expected_first, expected_last],
        "validation_seed_values_sha256": g4.get(
            "validation_seed_values_sha256"
        ),
        "output_directory": expected_output,
        "validation_runner_source_path": (
            "src/full_state_graph_runner.py"
        ),
        "development_model_directory": development_model_directory,
        "evaluation_output_directory": evaluation_output_directory,
        "training_climatology": 0.8,
    }
    for name, expected in exact_bindings.items():
        if freeze.get(name) != expected:
            raise ValueError(
                f"Graph-KBE validation freeze {name} differs from G4"
            )
    if (
        not _is_git_commit(freeze.get("g4_design_commit"))
        or freeze.get("g4_design_commit")
        != "ca36438fcdfd2cd869c44d31275b2335d31c551d"
        or
        freeze.get("g3_evidence_commit")
        != g4.get("source_g3_evidence_commit")
        or freeze.get("validation_bank_generated") is not False
        or int(freeze.get("validation_look_count", -1)) != 0
        or freeze.get("validation_outcomes_used") is not False
        or freeze.get("confirmation_outcomes_used") is not False
    ):
        raise ValueError("Graph-KBE validation freeze information boundary changed")
    return {
        **freeze,
        "resolved_freeze_commit": resolved_commit,
        "validated_output_directory": expected_output,
    }


def validate_current_graph_kbe_validation_freeze(
    repo_root: str | Path,
    protocol: Mapping[str, Any],
    *,
    current_commit: str,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    parent = subprocess.run(
        ["git", "rev-parse", "HEAD^"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subject = subprocess.run(
        ["git", "log", "-1", "--pretty=%s"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    validated = validate_graph_kbe_validation_freeze(
        protocol,
        current_commit=str(current_commit),
        parent_commit=parent,
        commit_subject=subject,
    )
    source_path = (
        root
        / Path(
            *PurePosixPath(
                str(validated["validation_runner_source_path"])
            ).parts
        )
    )
    canonical_lf = source_path.read_bytes().replace(b"\r\n", b"\n").replace(
        b"\r", b"\n"
    )
    if (
        hashlib.sha256(canonical_lf).hexdigest()
        != str(validated["validation_runner_canonical_lf_sha256"])
    ):
        raise ValueError("Graph-KBE validation runner source hash changed")
    return validated


def _is_sha256(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 64 and all(char in _HEX_64 for char in text)


def _is_git_commit(value: Any) -> bool:
    text = str(value).lower()
    return len(text) == 40 and all(char in _HEX_64 for char in text)


def _scalar_text(value: Any) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError("schema metadata must be scalar")
    return str(array.reshape(()).item())


def _scalar_int(value: Any, *, label: str) -> int:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{label} must be scalar")
    return int(array.reshape(()).item())


def _normal_path(value: str | Path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(value))))


def _seed_range(spec: Mapping[str, Any]) -> tuple[int, int]:
    first = int(spec["first"])
    last = int(spec["last"])
    count = int(spec["count"])
    if first <= 0 or last < first or last - first + 1 != count:
        raise ValueError("invalid preregistered seed namespace")
    return first, last


def resolve_graph_kbe_phase_contract(
    protocol: Mapping[str, Any],
    *,
    phase: str,
    worker_slots: int | None = None,
    repeat: int | None = None,
) -> dict[str, Any]:
    """Resolve one bank phase entirely from the standalone preregistration."""

    resolved_phase = str(phase).strip().lower()
    if resolved_phase not in {"pilot", "development", "validation"}:
        raise ValueError("Graph-KBE bank phase must be pilot, development, or validation")
    generation = dict(protocol.get("bank_generation", {}))
    if not generation:
        raise ValueError("protocol is missing the frozen bank_generation contract")
    phase_spec = dict(generation.get(resolved_phase, {}))
    if not phase_spec:
        raise ValueError(f"protocol is missing the {resolved_phase} bank contract")
    namespaces = dict(protocol.get("seed_namespaces", {}))
    namespace_key = "validation_reserved" if resolved_phase == "validation" else resolved_phase
    namespace = dict(namespaces.get(namespace_key, {}))
    namespace_first, namespace_last = _seed_range(namespace)

    if resolved_phase == "validation":
        raw_count = phase_spec.get("path_count")
        if raw_count is None:
            raw_count = dict(protocol.get("validation_freeze", {})).get("path_count")
        if raw_count is None:
            raise ValueError("validation path_count is not frozen")
        path_count = int(raw_count)
        if path_count <= 0 or path_count > int(phase_spec["maximum_path_count"]):
            raise ValueError("validation path_count lies outside the reserved prefix")
        base_seed = int(phase_spec["base_seed"])
        seed_range = [base_seed, base_seed + path_count - 1]
        if seed_range[0] != namespace_first or seed_range[1] > namespace_last:
            raise ValueError("validation seeds are not a prefix of the reserved namespace")
    else:
        path_count = int(phase_spec["path_count"])
        base_seed = int(phase_spec["base_seed"])
        seed_range = [int(value) for value in phase_spec["seed_range"]]
        if seed_range != [namespace_first, namespace_last]:
            raise ValueError(f"{resolved_phase} bank seed range differs from its namespace")

    runtime = dict(protocol.get("runtime", {}))
    candidates = [int(value) for value in runtime.get("cpu_worker_slot_candidates", [])]
    if resolved_phase == "pilot":
        if worker_slots is None or repeat is None:
            raise ValueError("pilot resolution requires worker_slots and repeat")
        resolved_workers = int(worker_slots)
        allowed = [int(value) for value in phase_spec.get("allowed_worker_slots", [])]
        if resolved_workers not in allowed or allowed != candidates:
            raise ValueError("pilot worker_slots is not a frozen candidate")
        resolved_repeat = int(repeat)
        repeats = [
            *[int(value) for value in phase_spec.get("warmup_repeats", [])],
            *[int(value) for value in phase_spec.get("measured_repeats", [])],
        ]
        if resolved_repeat not in repeats:
            raise ValueError("pilot repeat is not preregistered")
        output_suffix = str(phase_spec["output_pattern"]).format(
            worker_slots=resolved_workers,
            repeat=resolved_repeat,
        )
    else:
        selected = dict(protocol.get("runtime_pilot", {})).get(
            "selected_worker_slots",
            runtime.get("selected_worker_slots"),
        )
        if worker_slots is None:
            if selected is None:
                raise ValueError("formal bank worker_slots is not frozen by G2")
            resolved_workers = int(selected)
        else:
            resolved_workers = int(worker_slots)
        if selected is not None and resolved_workers != int(selected):
            raise ValueError("formal bank worker_slots differs from the G2 freeze")
        if resolved_workers not in candidates:
            raise ValueError("formal bank worker_slots is not a preregistered candidate")
        resolved_repeat = None
        if resolved_phase == "development":
            output_suffix = str(phase_spec["output_directory"])
        else:
            output_suffix = str(phase_spec["output_pattern"]).format(
                path_count=path_count,
                base_seed=base_seed,
            )

    forbidden: list[list[int]] = []
    for name in (
        "pilot",
        "development",
        "validation_reserved",
        "sealed_strict_validation",
    ):
        if name == namespace_key:
            continue
        first, last = _seed_range(dict(namespaces[name]))
        forbidden.append([first, last])
    for seed in namespaces.get("model_seeds", []):
        forbidden.append([int(seed), int(seed)])
    forbidden.append([int(namespaces["fold_seed"]), int(namespaces["fold_seed"])])
    if "exact_oracle_audit_seed" in namespaces:
        oracle_seed = int(namespaces["exact_oracle_audit_seed"])
        forbidden.append([oracle_seed, oracle_seed])

    return {
        "phase": resolved_phase,
        "case_id": str(generation["case_id"]),
        "replicate": int(generation["replicate"]),
        "tau_min": float(generation["tau_min"]),
        "path_count": path_count,
        "base_seed": base_seed,
        "seed_range": seed_range,
        "forbidden_seed_ranges": forbidden,
        "worker_slots": resolved_workers,
        "repeat": resolved_repeat,
        "rows_per_path": int(generation["rows_per_path"]),
        "block_length": int(generation["block_length"]),
        "target_terminal_fractions": [
            float(value) for value in generation["target_terminal_fractions"]
        ],
        "record_doob_successors": bool(generation["record_doob_successors"]),
        "record_doob_transition_tape": bool(
            generation["record_doob_transition_tape"]
        ),
        "record_doob_compact_action_state": bool(
            generation["record_doob_compact_action_state"]
        ),
        "record_doob_short_trajectory_state": bool(
            generation["record_doob_short_trajectory_state"]
        ),
        "doob_successors_on_short_trajectory_state": bool(
            generation["doob_successors_on_short_trajectory_state"]
        ),
        "doob_max_successor_slices_per_path": int(
            generation["doob_max_successor_slices_per_path"]
        ),
        "doob_successor_mode": str(generation["doob_successor_mode"]),
        "full_successors_on_every_row": bool(
            generation["full_successors_on_every_row"]
        ),
        "partial_row_action": str(generation["partial_row_action"]),
        "information_structure": str(generation["information_structure"]),
        "external_release_state_contract": dict(
            generation["external_release_state_contract"]
        ),
        "evidence_partition": str(phase_spec["evidence_partition"]),
        "output_suffix": PurePosixPath(output_suffix).as_posix(),
    }


def validate_graph_kbe_bank_contract(bank: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the exact scientific workload before touching simulation data."""

    result = dict(bank)
    path_count = int(result.get("path_count", 0))
    base_seed = int(result.get("base_seed", 0))
    seed_range = [int(value) for value in result.get("seed_range", [])]
    if path_count <= 0 or base_seed <= 0:
        raise ValueError("Graph-KBE path_count and base_seed must be positive")
    if seed_range != [base_seed, base_seed + path_count - 1]:
        raise ValueError("Graph-KBE seed range does not match path_count")
    for raw_interval in result.get("forbidden_seed_ranges", []):
        low, high = [int(value) for value in raw_interval]
        if low > high:
            raise ValueError("forbidden seed range is reversed")
        if max(seed_range[0], low) <= min(seed_range[1], high):
            raise ValueError("Graph-KBE seed overlap detected before bank generation")
    if int(result.get("rows_per_path", 0)) != 12:
        raise ValueError("Graph-KBE banks require exactly 12 rows per path")
    if int(result.get("block_length", 0)) != 4:
        raise ValueError("Graph-KBE short-trajectory block length must be 4")
    if [float(value) for value in result.get("target_terminal_fractions", [])] != [
        0.2,
        0.5,
        0.8,
    ]:
        raise ValueError("Graph-KBE target terminal fractions changed")
    required_true = {
        "record_doob_successors": "Doob successor recording",
        "record_doob_transition_tape": "transition tape",
        "record_doob_compact_action_state": "compact state",
        "record_doob_short_trajectory_state": "short trajectory",
        "doob_successors_on_short_trajectory_state": "short-row successor",
        "full_successors_on_every_row": "full successor",
    }
    for field, label in required_true.items():
        if result.get(field) is not True:
            raise ValueError(f"Graph-KBE {label} contract must be true")
    if int(result.get("doob_max_successor_slices_per_path", 0)) != 12:
        raise ValueError("Graph-KBE successor row cap must equal 12")
    if str(result.get("doob_successor_mode", "")) not in {
        "exact_event_csr",
        "exact_event_csr_debug",
        "exact_generator",
    }:
        raise ValueError("Graph-KBE requires exact enabled-event enumeration")
    if str(result.get("partial_row_action", "")) != "reject_entire_row":
        raise ValueError("Graph-KBE partial row action must reject the entire row")
    if str(result.get("information_structure", "")) != "conditioned_calendar":
        raise ValueError("Graph-KBE requires conditioned_calendar")
    if dict(result.get("external_release_state_contract", {})) != {
        "location_kind": 0,
        "pending_release_flag": 0,
        "released_waiting_admission_flag": 1,
        "admission_rule": "finite_input_capacity_fcfs",
        "inbound_agv_reservations_precede_external_admission": True,
        "input_buffer_capacity_may_be_exceeded": False,
    }:
        raise ValueError("Graph-KBE external release/admission semantics changed")
    if int(result.get("worker_slots", 0)) <= 0:
        raise ValueError("Graph-KBE worker_slots must be positive")
    output = PurePosixPath(str(result.get("output_suffix", "")))
    if output.is_absolute() or ".." in output.parts or not output.parts:
        raise ValueError("Graph-KBE output suffix must be repository-relative")
    result["expected_row_count"] = path_count * 12
    result["seed_range"] = seed_range
    result["contract_sha256"] = canonical_sha256(
        {key: value for key, value in result.items() if key != "contract_sha256"}
    )
    return result


def audit_graph_kbe_storage_contract(
    repo_root: str | Path,
    *,
    raw_storage: Mapping[str, Any],
    projected_run_bytes: int,
    free_bytes: int | None = None,
    total_bytes: int | None = None,
    resolver: Callable[[str], str] = os.path.realpath,
    disk_usage: Callable[[str | Path], Any] = shutil.disk_usage,
    perform_write_probe: bool = True,
) -> dict[str, Any]:
    """Prove that logical artifacts resolve to non-C storage below 70% use."""

    root = Path(repo_root).resolve()
    logical = root / str(raw_storage["logical_run_root"])
    physical_text = str(raw_storage["physical_run_root"])
    configured_drive = str(raw_storage.get("physical_drive", "")).upper()
    detected_drive = ntpath.splitdrive(physical_text)[0].upper()
    physical_drive = configured_drive or detected_drive
    if physical_drive == "C:":
        raise ValueError("Graph-KBE raw evidence may not target the C drive")
    if physical_drive not in {"D:", "E:"}:
        raise ValueError("Graph-KBE raw evidence requires an audited D or E drive")

    resolved_logical = str(resolver(str(logical)))
    resolved_physical = str(resolver(physical_text))
    if _normal_path(resolved_logical) != _normal_path(resolved_physical):
        raise ValueError("Graph-KBE logical artifact junction targets the wrong root")
    projected = int(projected_run_bytes)
    if projected <= 0:
        raise ValueError("projected_run_bytes must be positive")
    if free_bytes is None or total_bytes is None:
        usage = disk_usage(physical_text)
        observed_total = int(getattr(usage, "total", usage[0]))
        observed_free = int(getattr(usage, "free", usage[2]))
    else:
        observed_total = int(total_bytes)
        observed_free = int(free_bytes)
    if observed_total <= 0 or observed_free < 0 or observed_free > observed_total:
        raise ValueError("storage capacity values are invalid")
    if projected > observed_free:
        raise RuntimeError("Graph-KBE projected run exceeds current free capacity")
    maximum_fraction = float(raw_storage["maximum_projected_disk_fraction"])
    if not 0.0 < maximum_fraction < 1.0:
        raise ValueError("maximum projected disk fraction must lie in (0, 1)")
    projected_fraction = projected / observed_total
    post_run_used_fraction = (observed_total - observed_free + projected) / observed_total
    if projected_fraction >= maximum_fraction or post_run_used_fraction >= maximum_fraction:
        raise RuntimeError("Graph-KBE projected storage reaches or exceeds the 70% guard")

    write_probe_verified = False
    if perform_write_probe:
        probe_name = f".graph_kbe_storage_probe_{os.getpid()}.bin"
        logical_probe = logical / probe_name
        physical_probe = Path(physical_text) / probe_name
        payload = b"full-state-graph-kbe-storage-probe\x00\xa5"
        if logical_probe.exists() or physical_probe.exists():
            raise FileExistsError("Graph-KBE storage write probe already exists")
        try:
            logical_probe.write_bytes(payload)
            if not physical_probe.is_file() or physical_probe.read_bytes() != payload:
                raise RuntimeError("Graph-KBE junction write probe was not byte-identical")
            write_probe_verified = True
        finally:
            if logical_probe.exists():
                logical_probe.unlink()
            if physical_probe.exists():
                physical_probe.unlink()

    return {
        "schema_version": GRAPH_STORAGE_AUDIT_SCHEMA,
        "logical_root": str(logical),
        "physical_root": physical_text,
        "resolved_logical_target": resolved_logical,
        "resolved_physical_root": resolved_physical,
        "physical_drive": physical_drive,
        "junction_target_verified": True,
        "write_probe_verified": write_probe_verified,
        "total_bytes": observed_total,
        "free_bytes": observed_free,
        "projected_run_bytes": projected,
        "projected_fraction_of_total": projected_fraction,
        "post_run_used_fraction": post_run_used_fraction,
        "maximum_fraction": maximum_fraction,
        "capacity_verified": True,
    }


def audit_formal_process_exclusivity(
    process_rows: Sequence[Mapping[str, Any]],
    *,
    current_pid: int,
    wt_marker: str,
) -> dict[str, Any]:
    marker = str(wt_marker).lower()
    competing: list[dict[str, Any]] = []
    formal_markers = (
        "full_state_graph",
        "main",
        "case10",
        "production_design_runner",
        "scoped_applicability_verification",
    )
    for raw in process_rows:
        row = dict(raw)
        pid = int(row.get("pid", -1))
        if pid == int(current_pid):
            continue
        raw_command = row.get("cmdline", [])
        if raw_command is None:
            command = ""
        elif isinstance(raw_command, str):
            command = raw_command
        else:
            command = " ".join(str(value) for value in raw_command)
        name = Path(str(row.get("name") or "")).name.lower()
        process_text = " ".join([name, command, str(row.get("cwd", ""))]).lower()
        if (
            name.startswith(("python", "pypy"))
            and any(value in process_text for value in formal_markers)
            and (not marker or marker in process_text)
        ):
            competing.append(
                {
                    "pid": pid,
                    "name": str(row.get("name", "")),
                    "cmdline": command,
                    "cwd": str(row.get("cwd", "")),
                }
            )
    if competing:
        raise RuntimeError(
            "competing formal Python process is active: "
            + "; ".join(str(row["pid"]) for row in competing)
        )
    return {
        "schema_version": GRAPH_PROCESS_AUDIT_SCHEMA,
        "current_pid": int(current_pid),
        "scanned_process_count": len(process_rows),
        "competing_process_count": 0,
        "exclusive": True,
    }


def inspect_formal_process_exclusivity(repo_root: str | Path) -> dict[str, Any]:
    import psutil

    rows: list[dict[str, Any]] = []
    for process in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
        try:
            rows.append(dict(process.info))
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return audit_formal_process_exclusivity(
        rows,
        current_pid=os.getpid(),
        wt_marker=Path(repo_root).name,
    )


def _load_hashed_json(raw_json: Any, raw_sha: Any, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(_scalar_text(raw_json))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid {label} JSON") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    declared = str(raw_sha).lower()
    embedded = str(payload.pop("sha256", "")).lower()
    observed = canonical_sha256(payload)
    if not _is_sha256(declared) or embedded != declared or observed != declared:
        raise ValueError(f"{label} SHA-256 mismatch")
    return {**payload, "sha256": declared}


def _validate_offsets(raw: Any, *, size: int, label: str) -> np.ndarray:
    values = np.asarray(raw, dtype=np.int64).reshape(-1)
    if values.size != int(size) or (values.size and values[0] != 0):
        raise ValueError(f"{label} offsets are absent or misaligned")
    if np.any(np.diff(values) < 0):
        raise ValueError(f"{label} offsets move backwards")
    return values


def _update_scientific_hash(digest: Any, value: Any) -> None:
    if isinstance(value, Mapping):
        digest.update(b"M")
        for key in sorted(str(raw_key) for raw_key in value):
            _update_scientific_hash(digest, key)
            _update_scientific_hash(digest, value[key])
        digest.update(b"m")
        return
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"A")
        _update_scientific_hash(digest, array.dtype.str)
        _update_scientific_hash(digest, list(array.shape))
        digest.update(array.tobytes(order="C"))
        return
    if isinstance(value, np.generic):
        _update_scientific_hash(digest, value.item())
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"L")
        for child in value:
            _update_scientific_hash(digest, child)
        digest.update(b"l")
        return
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        digest.update(b"S" + len(encoded).to_bytes(8, "big") + encoded)
        return
    if isinstance(value, bool):
        digest.update(b"B1" if value else b"B0")
        return
    if isinstance(value, int):
        digest.update(b"I" + str(value).encode("ascii") + b";")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("scientific result contains a nonfinite float")
        digest.update(b"F" + struct.pack(">d", 0.0 if value == 0.0 else value))
        return
    if value is None:
        digest.update(b"N")
        return
    raise TypeError(f"unsupported scientific hash value: {type(value).__name__}")


def audit_graph_kbe_raw_tapes(
    path_tapes: Any,
    *,
    expected_rows_per_path: int,
) -> dict[str, Any]:
    """Outcome-blind structural audit plus canonical same-seed result hash."""

    expected_rows = int(expected_rows_per_path)
    if expected_rows != 12:
        raise ValueError("formal Graph-KBE raw audit requires 12 rows per path")
    scientific = hashlib.sha256()
    context_sha: str | None = None
    calendar_hashes: list[str] = []
    path_count = 0
    retained_rows = 0
    enabled_events = 0
    interface_count_total = 0

    for emitted_path_id, raw_tape in iter_path_tape_records(path_tapes):
        if int(emitted_path_id) != path_count or not isinstance(raw_tape, Mapping):
            raise ValueError("path tapes are not in canonical path order")
        tape = dict(raw_tape)
        _update_scientific_hash(scientific, int(emitted_path_id))
        _update_scientific_hash(scientific, tape)
        if str(tape.get("doob_schema", "")) != DOOB_GRAPH_KBE_TAPE_SCHEMA:
            raise ValueError("Graph-KBE raw bank requires v4 transition tapes")
        if _scalar_text(tape.get("doob_state_encoding", "")) != DOOB_GRAPH_KBE_STATE_SCHEMA:
            raise ValueError("Graph-KBE raw bank requires full v3 current states")
        if _scalar_text(tape.get("doob_successor_state_encoding", "")) != DOOB_GRAPH_KBE_STATE_SCHEMA:
            raise ValueError("Graph-KBE raw bank requires full v3 successor states")
        if _scalar_int(tape.get("doob_state_partial", 1), label="current state partial") != 0:
            raise ValueError("Graph-KBE current rows may not be partial")
        if _scalar_int(
            tape.get("doob_successor_state_partial", 1),
            label="successor state partial",
        ) != 0:
            raise ValueError("Graph-KBE partial successor state is forbidden")

        context = _load_hashed_json(
            tape.get("doob_graph_context_json", ""),
            tape.get("doob_graph_context_sha256", ""),
            label="graph context",
        )
        calendar = _load_hashed_json(
            tape.get("doob_path_calendar_json", ""),
            tape.get("doob_path_calendar_sha256", ""),
            label="path calendar",
        )
        if context.get("schema_version") != GRAPH_CONTEXT_SCHEMA:
            raise ValueError("Graph-KBE context schema changed")
        if context.get("information_structure") != "conditioned_calendar":
            raise ValueError("Graph-KBE context is not conditioned_calendar")
        if calendar.get("schema_version") != PATH_CALENDAR_SCHEMA:
            raise ValueError("Graph-KBE path calendar schema changed")
        if context_sha is None:
            context_sha = str(context["sha256"])
        elif context_sha != str(context["sha256"]):
            raise ValueError("one Graph-KBE raw bank cannot mix static contexts")
        calendar_hashes.append(str(calendar["sha256"]))

        slice_count = int(tape.get("slice_count", -1))
        slice_times = np.asarray(tape.get("doob_slice_t", []))
        retained = np.asarray(tape.get("doob_recorded_mask", []), dtype=np.uint8).reshape(-1)
        state_mask = np.asarray(
            tape.get("doob_state_recorded_mask", []), dtype=np.uint8
        ).reshape(-1)
        if (
            slice_count < 0
            or slice_times.dtype != np.float64
            or slice_times.size != slice_count
            or retained.size != slice_count
            or state_mask.size != slice_count
        ):
            raise ValueError("Graph-KBE slice metadata is absent or misaligned")
        if not np.all(np.isfinite(slice_times)):
            raise ValueError("Graph-KBE slice times must be finite")
        if np.any((retained != 0) & (retained != 1)):
            raise ValueError("Graph-KBE retained mask must contain zero or one")
        if int(retained.sum()) != expected_rows:
            raise ValueError("Graph-KBE path does not contain exactly 12 retained rows")
        if not np.array_equal(retained, state_mask):
            raise ValueError("Graph-KBE current-state mask differs from retained rows")

        offsets = _validate_offsets(
            tape.get("doob_enabled_offsets", []),
            size=slice_count + 1,
            label="enabled-event",
        )
        event_count = int(offsets[-1])
        rates = np.asarray(tape.get("doob_enabled_rate", []), dtype=np.float64).reshape(-1)
        if rates.size != event_count or not np.all(np.isfinite(rates)) or np.any(rates <= 0.0):
            raise ValueError("Graph-KBE enabled rates must be finite and positive")
        if np.any(np.diff(offsets)[retained == 0] != 0):
            raise ValueError("Graph-KBE sparse carrier row retained enabled events")
        successor_offsets = _validate_offsets(
            tape.get("doob_successor_state_offsets", []),
            size=event_count + 1,
            label="successor-state",
        )
        successor_mask = np.asarray(
            tape.get("doob_successor_state_recorded_mask", []), dtype=np.uint8
        ).reshape(-1)
        if successor_mask.size != event_count or not np.all(successor_mask == 1):
            raise ValueError("Graph-KBE full successor is missing for an enabled event")
        if successor_offsets.size != event_count + 1:
            raise ValueError("Graph-KBE successor-state offsets are incomplete")

        kinds = np.asarray(tape.get("doob_interface_kind", []), dtype=np.int8).reshape(-1)
        times = np.asarray(tape.get("doob_interface_t", []))
        metadata_raw = np.asarray(
            tape.get("doob_interface_mapping_metadata", []), dtype=np.str_
        ).reshape(-1)
        if (
            kinds.size == 0
            or times.dtype != np.float64
            or times.size != kinds.size
            or metadata_raw.size != kinds.size
        ):
            raise ValueError("Graph-KBE deterministic interfaces are incomplete")
        metadata: list[dict[str, Any]] = []
        for value in metadata_raw.tolist():
            try:
                decoded = json.loads(str(value) or "{}")
            except json.JSONDecodeError as error:
                raise ValueError("invalid Graph-KBE interface metadata JSON") from error
            if not isinstance(decoded, dict):
                raise ValueError("Graph-KBE interface metadata must be an object")
            metadata.append(decoded)
        terminal_indices = [
            index
            for index, value in enumerate(metadata)
            if bool(value.get("terminal_interface", False))
        ]
        if terminal_indices != [kinds.size - 1] or int(kinds[-1]) != 2:
            raise ValueError("Graph-KBE path requires one final deadline interface")
        success = float(tape.get("success", np.nan))
        if success not in (0.0, 1.0) or bool(metadata[-1].get("terminal_success")) != bool(success):
            raise ValueError("Graph-KBE terminal interface disagrees with path outcome")
        if not math.isclose(
            float(times[-1]),
            float(context["terminal_time"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("Graph-KBE terminal interface differs from context")
        if np.any(slice_times[retained == 1] >= float(times[-1]) - 1e-12):
            raise ValueError(
                "Graph-KBE retained stochastic row occurs at or after terminal time"
            )

        path_count += 1
        retained_rows += int(retained.sum())
        enabled_events += event_count
        interface_count_total += int(kinds.size)

    if path_count == 0 or context_sha is None:
        raise ValueError("Graph-KBE raw bank contains no paths")
    return {
        "schema_version": GRAPH_RAW_AUDIT_SCHEMA,
        "path_count": path_count,
        "retained_row_count": retained_rows,
        "enabled_event_count": enabled_events,
        "interface_count": interface_count_total,
        "partial_row_count": 0,
        "missing_successor_event_count": 0,
        "integrity_error_count": 0,
        "context_sha256": context_sha,
        "calendar_sequence_sha256": canonical_sha256(calendar_hashes),
        "scientific_result_sha256": scientific.hexdigest(),
        "information_structure": "conditioned_calendar",
    }


def select_graph_kbe_worker_budget(
    measurements: Iterable[Mapping[str, Any]],
    *,
    candidate_worker_slots: Sequence[int],
    near_optimal_fraction: float,
    logical_cpu_count: int,
    ram_total_gib: float,
    maximum_peak_ram_fraction: float,
    require_every_candidate_eligible: bool = False,
) -> dict[str, Any]:
    candidates = [int(value) for value in candidate_worker_slots]
    policy = {
        "status": "pilot_pending",
        "cpu": {
            "pilot_worker_slot_candidates": candidates,
            "logical_cpu_reserve": int(logical_cpu_count) - max(candidates),
            "native_threads_per_worker": 1,
            "pilot_repeats_per_candidate": 3,
            "near_optimal_fraction": float(near_optimal_fraction),
            "maximum_ram_fraction": float(maximum_peak_ram_fraction),
            "selection_metric": "median_completed_replications_per_second",
            "result_identity_required": True,
        },
        "gpu": {
            "device": "cuda:0",
            "single_training_process": True,
            "phase_separated_from_saturated_cpu_simulation": True,
        },
        "pilot": {
            "evidence_partition": "calibration_only",
            "confirmation_outcomes_forbidden": True,
            "fixed_seed_manifest_required": True,
        },
    }
    result = select_cpu_worker_budget(
        list(measurements),
        policy,
        logical_cpu_count=int(logical_cpu_count),
        ram_total_gib=float(ram_total_gib),
    )
    if require_every_candidate_eligible:
        failed = [
            int(summary["worker_slots"])
            for summary in result["candidate_summaries"].values()
            if not bool(summary["eligible"])
        ]
        if failed:
            raise ValueError(f"candidate {failed[0]} failed the runtime/resource guards")
    return result


def verify_graph_kbe_bank_artifacts(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir).resolve()
    manifest_path = root / "sha256_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != GRAPH_BANK_MANIFEST_SCHEMA:
        raise ValueError("unsupported Graph-KBE bank manifest schema")
    files = dict(manifest.get("files", {}))
    if not files:
        raise ValueError("Graph-KBE bank manifest contains no files")
    for relative_text, expected in files.items():
        relative = PurePosixPath(str(relative_text))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Graph-KBE bank manifest path escapes its root")
        path = (root / Path(*relative.parts)).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError("Graph-KBE bank manifest path escapes its root") from error
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = _file_sha256(path)
        if observed != str(expected).lower():
            raise ValueError(f"Graph-KBE bank SHA-256 mismatch: {relative.as_posix()}")
    return {
        "schema_version": "full_state_graph_bank_verification_v1",
        "verified_file_count": len(files),
        "manifest_sha256": _file_sha256(manifest_path),
    }


def _empty_output_directory(output_dir: str | Path) -> Path:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Graph-KBE bank output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _manifest_files(output: Path, raw_manifest: Mapping[str, Any]) -> dict[str, str]:
    paths = [
        output / "seed_manifest.json",
        output / "raw_path_tape_manifest.json",
        output / "run_metadata.json",
        output / "performance_measurement.json",
    ]
    for shard in raw_manifest["shards"]:
        paths.append(output / Path(*PurePosixPath(shard["relative_path"]).parts))
    files: dict[str, str] = {}
    root = output.resolve()
    for path in paths:
        relative = path.resolve().relative_to(root).as_posix()
        files[relative] = _file_sha256(path)
    return dict(sorted(files.items()))


def generate_graph_kbe_bank(
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    case_id: str,
    replicate: int,
    n_rep: int,
    base_seed: int,
    worker_slots: int,
    target_fractions: Sequence[float],
    block_length: int,
    require_clean_wt: bool = True,
    phase: str = "development",
    repeat: int | None = None,
    evidence_partition: str = "development",
    tau_min: float = 0.0,
    doob_successor_mode: str = "exact_event_csr",
    config_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate one deterministic v4/v3 raw bank and its complete audit trail."""

    from configs.small_case_common import build_small_case
    from .main_aliasing_runner import (
        _PeakProcessTreeMemory,
        build_raw_path_tape_manifest,
        build_seed_manifest,
    )

    if int(n_rep) <= 0 or int(worker_slots) <= 0:
        raise ValueError("n_rep and worker_slots must be positive")
    fractions = [float(value) for value in target_fractions]
    if int(block_length) != 4 or fractions != [0.2, 0.5, 0.8]:
        raise ValueError("Graph-KBE bank requires the frozen 3x4 row sampler")
    root = Path(repo_root).resolve()
    identity = resolve_git_identity(root, require_clean=bool(require_clean_wt))
    output = _empty_output_directory(output_dir)
    config = (
        build_small_case(
            str(case_id),
            profile="validation",
            replicate=int(replicate),
        )
        if config_override is None
        else deepcopy(dict(config_override))
    )
    if str(config.get("case_id", "")).strip() != str(case_id):
        raise ValueError("Graph-KBE config override case_id differs from bank")
    config_sha256 = canonical_sha256(config)
    params = build_case_from_config(config)
    params.execution["source_config_sha256"] = config_sha256
    params.execution["source_commit"] = str(identity["source_commit"])
    pathspace = deepcopy(config["pathspace_variational"])
    pathspace.update(
        {
            "seed": int(base_seed),
            "record_doob_successors": True,
            "record_doob_transition_tape": True,
            "record_doob_compact_action_state": True,
            "record_doob_short_trajectory_state": True,
            "doob_short_trajectory_block_length": 4,
            "doob_short_trajectory_target_fractions": fractions,
            "doob_successors_on_short_trajectory_state": True,
            "doob_max_successor_slices_per_path": 12,
            "doob_information_structure": "conditioned_calendar",
            "require_full_successor_state": True,
            "doob_successor_mode": str(doob_successor_mode),
            "doob_successor_record_prob": 0.0,
            "doob_successor_stride": 2_000_000_000,
        }
    )
    execution = {
        **dict(params.execution),
        "n_jobs": int(worker_slots),
        "chunk_size": 1,
        "path_tape_max_workers": int(worker_slots),
        "path_tape_chunk_size": 1,
        "path_tape_max_inflight_rep": int(worker_slots) * 2,
        "max_pending_chunks": int(worker_slots) * 2,
        "offload_path_tapes_to_disk": True,
        "path_tape_temp_dir": str(output / "raw_tapes"),
        "fallback_to_serial": False,
        "show_progress": True,
    }
    seed_manifest = build_seed_manifest(
        output,
        case_id=str(case_id),
        replicate=int(replicate),
        base_seed=int(base_seed),
        n_rep=int(n_rep),
    )
    workload = {
        "schema_version": "full_state_graph_workload_v1",
        "source_commit": str(identity["source_commit"]),
        "source_config_sha256": config_sha256,
        "config_source": (
            "small_case_builder"
            if config_override is None
            else "authenticated_config_override"
        ),
        "case_id": str(case_id),
        "replicate": int(replicate),
        "n_rep": int(n_rep),
        "base_seed": int(base_seed),
        "tau_min": float(tau_min),
        "state_schema": DOOB_GRAPH_KBE_STATE_SCHEMA,
        "tape_schema": DOOB_GRAPH_KBE_TAPE_SCHEMA,
        "doob_successor_mode": str(doob_successor_mode),
        "record_doob_transition_tape": True,
        "record_doob_compact_action_state": True,
        "record_doob_short_trajectory_state": True,
        "doob_short_trajectory_block_length": 4,
        "doob_short_trajectory_target_fractions": fractions,
        "doob_successors_on_short_trajectory_state": True,
        "doob_max_successor_slices_per_path": 12,
        "require_full_successor_state": True,
        "doob_information_structure": "conditioned_calendar",
        "external_release_state_contract": {
            "location_kind": 0,
            "pending_release_flag": 0,
            "released_waiting_admission_flag": 1,
            "admission_rule": "finite_input_capacity_fcfs",
            "inbound_agv_reservations_precede_external_admission": True,
            "input_buffer_capacity_may_be_exceeded": False,
        },
    }
    with _PeakProcessTreeMemory() as memory:
        import time

        started = time.perf_counter()
        bank = collect_unified_path_bank(
            params,
            pathspace,
            n_rep=int(n_rep),
            tau_min=float(tau_min),
            seed=int(base_seed),
            execution_cfg=execution,
            section_name=(
                f"Graph-KBE {phase} {case_id} workers={int(worker_slots)}"
                + ("" if repeat is None else f" repeat={int(repeat)}")
            ),
        )
        elapsed = float(time.perf_counter() - started)
    if int(np.asarray(bank.get("succ", [])).size) != int(n_rep):
        raise RuntimeError("Graph-KBE bank did not complete every path")
    timing = dict(bank.get("timing", {}))
    if int(timing.get("n_jobs", -1)) != int(worker_slots):
        raise RuntimeError("Graph-KBE bank silently changed the worker-slot budget")
    path_tapes = bank.get("path_tapes")
    if not isinstance(path_tapes, dict) or path_tapes.get("storage") != "npz_shards":
        raise RuntimeError("Graph-KBE bank did not emit ordered NPZ shards")
    raw_manifest = build_raw_path_tape_manifest(path_tapes, output)
    raw_audit = audit_graph_kbe_raw_tapes(
        path_tapes,
        expected_rows_per_path=12,
    )
    if raw_audit["path_count"] != int(n_rep):
        raise RuntimeError("Graph-KBE raw audit path count differs from the workload")
    import psutil

    ram_total_gib = float(psutil.virtual_memory().total / (1024.0**3))
    peak_ram_fraction = float(memory.peak_gib / max(ram_total_gib, 1e-12))
    measured = str(phase) == "pilot" and repeat is not None and int(repeat) > 0
    measurement = {
        "schema_version": "full_state_graph_performance_measurement_v1",
        "measured": measured,
        "pilot_repeat": None if repeat is None else int(repeat),
        "repeat_index": int(repeat) - 1 if measured else None,
        "worker_slots": int(worker_slots),
        "completed_replications": int(n_rep),
        "elapsed_seconds": elapsed,
        "peak_ram_gib": float(memory.peak_gib),
        "peak_ram_fraction": peak_ram_fraction,
        "worker_failures": 0,
        "fallback_to_serial": False,
        "workload_sha256": canonical_sha256(workload),
        "seed_manifest_sha256": str(seed_manifest["seed_values_sha256"]),
        "result_sha256": str(raw_audit["scientific_result_sha256"]),
        "raw_total_size_bytes": int(raw_manifest["total_size_bytes"]),
        "retained_row_count": int(raw_audit["retained_row_count"]),
    }
    _write_json_atomic(output / "performance_measurement.json", measurement)
    metadata = {
        "schema_version": GRAPH_BANK_SCHEMA,
        **identity,
        "phase": str(phase),
        "repeat": None if repeat is None else int(repeat),
        "evidence_partition": str(evidence_partition),
        "confirmation_outcomes_used_for_tuning": False,
        "case_id": str(case_id),
        "replicate": int(replicate),
        "path_count": int(n_rep),
        "seed_range": [int(base_seed), int(base_seed) + int(n_rep) - 1],
        "worker_slots": int(worker_slots),
        "native_threads_per_worker": 1,
        "worker_failures": 0,
        "fallback_to_serial": False,
        "workload_contract": workload,
        "workload_sha256": measurement["workload_sha256"],
        "seed_manifest_sha256": measurement["seed_manifest_sha256"],
        "scientific_result_sha256": measurement["result_sha256"],
        "raw_path_tape_manifest_sha256": _file_sha256(
            output / "raw_path_tape_manifest.json"
        ),
        "raw_path_tape_shard_count": int(raw_manifest["n_shards"]),
        "raw_total_size_bytes": int(raw_manifest["total_size_bytes"]),
        "elapsed_seconds": elapsed,
        "completed_replications_per_second": float(int(n_rep) / max(elapsed, 1e-12)),
        "peak_process_tree_ram_gib": float(memory.peak_gib),
        "ram_total_gib": ram_total_gib,
        "peak_process_tree_ram_fraction": peak_ram_fraction,
        "path_bank_timing": timing,
        "raw_audit": raw_audit,
        "integrity_error_count": 0,
    }
    _write_json_atomic(output / "run_metadata.json", metadata)
    manifest = {
        "schema_version": GRAPH_BANK_MANIFEST_SCHEMA,
        "workload_sha256": measurement["workload_sha256"],
        "seed_manifest_sha256": measurement["seed_manifest_sha256"],
        "scientific_result_sha256": measurement["result_sha256"],
        "files": _manifest_files(output, raw_manifest),
    }
    _write_json_atomic(output / "sha256_manifest.json", manifest)
    verification = verify_graph_kbe_bank_artifacts(output)
    return {
        "output_dir": str(output),
        "metadata": metadata,
        "measurement": measurement,
        "raw_manifest": raw_manifest,
        "raw_audit": raw_audit,
        "manifest": manifest,
        "verification": verification,
    }


def _expected_output_relative(protocol: Mapping[str, Any], bank: Mapping[str, Any]) -> str:
    root = PurePosixPath(str(dict(protocol["storage"])["logical_run_root"]))
    return (root / PurePosixPath(str(bank["output_suffix"]))).as_posix()


def _load_measurements(pilot_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(pilot_root.rglob("performance_measurement.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if bool(row.get("measured", False)):
            rows.append(row)
    if not rows:
        raise FileNotFoundError("no measured Graph-KBE pilot rows found")
    return rows


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/full_state_graph_kbe_preregistration.json"),
    )
    parser.add_argument(
        "--phase",
        choices=("audit-only", "pilot", "development", "validation", "select-pilot"),
        default="audit-only",
    )
    parser.add_argument("--worker-slots", type=int)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--selection-output", type=Path)
    parser.add_argument("--print-validation-output", action="store_true")
    parser.add_argument("--allow-dirty-source", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = args.repo_root.resolve()
    protocol_path = args.protocol if args.protocol.is_absolute() else root / args.protocol
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if args.print_validation_output:
        identity = resolve_git_identity(root, require_clean=True)
        validate_current_graph_kbe_validation_freeze(
            root,
            protocol,
            current_commit=str(identity["source_commit"]),
        )
        bank = validate_graph_kbe_bank_contract(
            resolve_graph_kbe_phase_contract(protocol, phase="validation")
        )
        print(_expected_output_relative(protocol, bank))
        return 0
    if args.phase == "select-pilot":
        pilot_root = args.pilot_root or (
            root / str(protocol["storage"]["logical_run_root"]) / "pilot"
        )
        import psutil

        result = select_graph_kbe_worker_budget(
            _load_measurements(pilot_root),
            candidate_worker_slots=protocol["runtime"]["cpu_worker_slot_candidates"],
            near_optimal_fraction=float(
                protocol["runtime"]["near_optimal_throughput_fraction"]
            ),
            logical_cpu_count=int(psutil.cpu_count(logical=True) or 0),
            ram_total_gib=float(psutil.virtual_memory().total / (1024.0**3)),
            maximum_peak_ram_fraction=float(
                protocol["storage"]["maximum_peak_ram_fraction"]
            ),
            require_every_candidate_eligible=True,
        )
        if args.selection_output is not None:
            _write_json_atomic(args.selection_output, result)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0

    process_audit = inspect_formal_process_exclusivity(root)
    identity = resolve_git_identity(root, require_clean=not args.allow_dirty_source)
    if args.phase == "validation":
        if args.allow_dirty_source:
            raise ValueError("validation generation requires a clean freeze commit")
        validate_current_graph_kbe_validation_freeze(
            root,
            protocol,
            current_commit=str(identity["source_commit"]),
        )
    storage = dict(protocol["storage"])
    storage_audit = audit_graph_kbe_storage_contract(
        root,
        raw_storage=storage,
        projected_run_bytes=max(1, int(storage.get("projected_next_run_bytes", 1))),
    )
    if args.phase == "audit-only":
        pilot = validate_graph_kbe_bank_contract(
            resolve_graph_kbe_phase_contract(
                protocol,
                phase="pilot",
                worker_slots=int(protocol["runtime"]["cpu_worker_slot_candidates"][0]),
                repeat=0,
            )
        )
        print(
            json.dumps(
                {
                    "source": identity,
                    "process": process_audit,
                    "storage": storage_audit,
                    "pilot_contract": pilot,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0

    bank = validate_graph_kbe_bank_contract(
        resolve_graph_kbe_phase_contract(
            protocol,
            phase=args.phase,
            worker_slots=args.worker_slots,
            repeat=args.repeat,
        )
    )
    if args.output_dir is None:
        raise ValueError("bank generation requires --output-dir")
    expected_relative = _expected_output_relative(protocol, bank)
    expected_output = root / Path(*PurePosixPath(expected_relative).parts)
    supplied_output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    if _normal_path(supplied_output) != _normal_path(expected_output):
        raise ValueError("bank output directory differs from the validated protocol")
    result = generate_graph_kbe_bank(
        repo_root=root,
        output_dir=supplied_output,
        case_id=bank["case_id"],
        replicate=bank["replicate"],
        n_rep=bank["path_count"],
        base_seed=bank["base_seed"],
        worker_slots=bank["worker_slots"],
        target_fractions=bank["target_terminal_fractions"],
        block_length=bank["block_length"],
        require_clean_wt=not args.allow_dirty_source,
        phase=bank["phase"],
        repeat=bank["repeat"],
        evidence_partition=bank["evidence_partition"],
        tau_min=bank["tau_min"],
        doob_successor_mode=bank["doob_successor_mode"],
    )
    print(json.dumps(result["metadata"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
