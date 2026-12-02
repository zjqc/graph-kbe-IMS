"""Authenticated Stage A/B runner for oracle-diversity round2.

The module deliberately reuses the v1 simulation and assessment machinery.  It
only adds the round2 namespace, source-at-HEAD gate, exact-ID buffer branch, and the
mechanical deadline-breakpoint/context-freeze orchestration.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime
import json
import math
import os
import subprocess
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from . import oracle_diversity as oracle_round1
from . import oracle_diversity_runner as runner_v1
from .budgeted_action_ranking_runner import load_action_matrix
from .engineering_action_catalog import canonical_sha256
from .full_state_graph_bank_runner import inspect_formal_process_exclusivity
from .oracle_diversity_round2 import (
    RESULT_NAMESPACE,
    apply_round2_candidate_gate,
    build_round2_candidate_contexts,
    build_round2_physical_cells,
    build_round2_seed_registry,
    derive_round2_deadline_contexts_from_lateness,
    load_oracle_round2_protocol,
    select_round2_oracle_diverse_contexts,
)


ROUND2_STAGE_IDS = (
    "preflight-round2",
    "stage-a-truth",
    "stage-a-assess",
    "stage-b-qualify",
    "freeze-contexts-round2",
    "method-proposals-round2",
    "method-truth-round2",
    "confirmation-proposals-round2",
    "confirmation-truth-round2",
    "confirmation-analysis-round2",
    "publish-round2",
)

run_context_truth_matrix = runner_v1.run_context_truth_matrix
assess_context_truth_matrix = runner_v1.assess_context_truth_matrix
matrix_json_summary = runner_v1.matrix_json_summary
verify_tracked_file_at_head = runner_v1.verify_tracked_file_at_head
initialize_stage_run = runner_v1.initialize_stage_run
append_stage_event = runner_v1.append_stage_event
build_runtime_environment_manifest = runner_v1.build_runtime_environment_manifest
_default_simulation = runner_v1._default_simulation
_write_json_atomic = runner_v1._write_json_atomic
_load_identified_payload = runner_v1._load_identified_payload
NATIVE_THREAD_ENVIRONMENT_KEYS = runner_v1.NATIVE_THREAD_ENVIRONMENT_KEYS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=ROUND2_STAGE_IDS)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument(
        "--protocol",
        default="configs/oracle_diversity_round2.json",
    )
    return parser


def _repo_path(repo_root: Path, value: str | Path, *, name: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = repo_root / path
    path = path.resolve()
    try:
        path.relative_to(repo_root)
    except ValueError as exc:
        raise ValueError(f"oracle round2 {name} must stay inside the repository") from exc
    return path


def round2_stage_roots(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Path]:
    """Resolve the frozen round2-only run/result namespace."""

    root = Path(repo_root).resolve()
    if str(protocol.get("result_namespace")) != RESULT_NAMESPACE:
        raise ValueError("oracle round2 result namespace differs")
    configured = dict(protocol.get("result_roots", {}))
    expected_run = f"artifacts/runs/{RESULT_NAMESPACE}"
    expected_current = f"artifacts/results/current/{RESULT_NAMESPACE}"
    if (
        configured.get("run_root") != expected_run
        or configured.get("current_root") != expected_current
    ):
        raise ValueError("oracle round2 frozen result roots differ")
    runtime_base = _repo_path(root, expected_run, name="run root")
    result_base = _repo_path(root, expected_current, name="result root")
    context_result = result_base / "context_freeze"
    context_runtime = runtime_base / "context_development"
    return {
        "runtime_base": runtime_base,
        "result_base": result_base,
        "preflight_result": result_base / "preflight_round2_preflight",
        "stage_a_truth_result": context_result / "stage_a_truth",
        "stage_a_assess_result": context_result / "stage_a_assess",
        "stage_a_runtime": context_runtime / "stage_a" / "raw_action_matrix",
        "stage_b_result": context_result / "stage_b_qualification",
        "stage_b_runtime": context_runtime / "stage_b" / "raw_action_matrix",
        "freeze_result": context_result / "freeze",
        "context_freeze": context_result / "freeze" / "context_freeze.json",
    }


def _frozen_worker_plan(protocol: Mapping[str, Any]) -> dict[str, int]:
    runtime = dict(protocol.get("runtime", {}))
    raw = runtime.get("truth_worker_plan")
    if not isinstance(raw, Mapping):
        raise ValueError("oracle round2 protocol must freeze one truth worker plan")
    plan = {
        "worker_slots": int(raw.get("worker_slots", 0)),
        "outer_action_units": int(raw.get("outer_action_units", 0)),
        "inner_workers_per_unit": int(raw.get("inner_workers_per_unit", 0)),
        "native_threads_per_worker": int(raw.get("native_threads_per_worker", 0)),
    }
    if (
        min(plan.values()) <= 0
        or plan["outer_action_units"] * plan["inner_workers_per_unit"]
        != plan["worker_slots"]
        or plan["native_threads_per_worker"] != 1
    ):
        raise ValueError("oracle round2 frozen truth worker plan is inconsistent")
    return plan


_FORMAL_PROCESS_MARKERS = (
    "oracle_diversity_round5_runner",
    "oracle_diversity_round4_runner",
    "oracle_diversity_round3_runner",
    "oracle_diversity_round2_runner",
    "oracle_diversity_runner",
    "full_state_graph_bank_runner",
    "full_state_graph_runner",
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _current_process_create_time(pid: int) -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process(int(pid)).create_time())
    except Exception:
        return None


def _pid_is_alive(pid: int) -> bool:
    try:
        import psutil  # type: ignore[import-not-found]

        return bool(psutil.pid_exists(int(pid)))
    except Exception:
        if os.name == "nt":
            completed = subprocess.run(
                ["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"],
                check=False,
                capture_output=True,
                text=True,
            )
            return str(int(pid)) in completed.stdout
        try:
            os.kill(int(pid), 0)
        except OSError:
            return False
        return True


def _list_host_python_processes() -> list[dict[str, Any]]:
    if os.name == "nt":
        script = (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.Name -match '^python(w)?(\\.exe)?$' } | "
            "Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress"
        )
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return []
        payload = json.loads(completed.stdout)
        rows = payload if isinstance(payload, list) else [payload]
        return [
            {
                "pid": int(row.get("ProcessId", 0)),
                "create_time": row.get("CreationDate"),
                "command_line": str(row.get("CommandLine") or ""),
            }
            for row in rows
        ]
    completed = subprocess.run(
        ["ps", "-axo", "pid=,command="],
        check=False,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            continue
        command = parts[1]
        if "python" not in command.lower():
            continue
        rows.append({"pid": int(parts[0]), "create_time": None, "command_line": command})
    return rows


def audit_host_formal_python_processes(
    repo_root: str | Path,
    *,
    process_rows: Sequence[Mapping[str, Any]] | None = None,
    current_pid: int | None = None,
) -> dict[str, Any]:
    rows = list(process_rows) if process_rows is not None else _list_host_python_processes()
    own_pid = os.getpid() if current_pid is None else int(current_pid)
    conflicts = []
    for raw in rows:
        pid = int(raw.get("pid", raw.get("ProcessId", 0)) or 0)
        command = str(raw.get("command_line", raw.get("CommandLine", "")) or "")
        if pid <= 0 or pid == own_pid:
            continue
        lowered = command.lower()
        if any(marker in lowered for marker in _FORMAL_PROCESS_MARKERS):
            conflicts.append(
                {
                    "pid": pid,
                    "create_time": raw.get("create_time", raw.get("CreationDate")),
                    "command_line": command,
                }
            )
    return {
        "schema_version": "oracle-diversity-round2-host-formal-process-audit-v1",
        "repo_root": str(Path(repo_root).resolve()),
        "current_pid": own_pid,
        "exclusive": not conflicts,
        "conflicting_processes": conflicts,
    }


def assert_round2_truth_launch_environment(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    plan = _frozen_worker_plan(protocol)
    native = {key: os.environ.get(key) for key in NATIVE_THREAD_ENVIRONMENT_KEYS}
    if any(value != "1" for value in native.values()):
        raise RuntimeError("oracle round2 truth requires native thread environment set to 1")
    process = audit_host_formal_python_processes(repo_root)
    if process.get("exclusive") is not True:
        raise RuntimeError("oracle round2 truth requires host-wide formal process exclusivity")
    return {
        "schema_version": "oracle-round2-truth-launch-environment-v1",
        "native_threads_per_worker": plan["native_threads_per_worker"],
        "native_thread_environment": native,
        "host_formal_process_audit": process,
    }


def _truth_lease_path() -> Path:
    root = Path(
        os.environ.get(
            "IMS_ORACLE_ROUND2_TRUTH_LEASE_DIR",
            str(Path(tempfile.gettempdir()) / "formal_truth_lease"),
        )
    )
    root.mkdir(parents=True, exist_ok=True)
    return root / "host_truth.lock.json"


def _lease_payload_is_active(payload: Mapping[str, Any]) -> bool:
    pid = int(payload.get("pid", 0) or 0)
    if pid <= 0 or not _pid_is_alive(pid):
        return False
    expected = payload.get("process_create_time")
    observed = _current_process_create_time(pid)
    if expected is not None and observed is not None:
        return abs(float(expected) - float(observed)) < 1.0
    return True


def acquire_round2_truth_host_lease(
    *,
    repo_root: str | Path,
    stage_id: str,
) -> dict[str, Any]:
    path = _truth_lease_path()
    token = uuid.uuid4().hex
    payload = {
        "schema_version": "oracle-round2-host-truth-lease-v1",
        "token": token,
        "stage_id": str(stage_id),
        "repo_root": str(Path(repo_root).resolve()),
        "pid": os.getpid(),
        "process_create_time": _current_process_create_time(os.getpid()),
        "acquired_at_utc": _utc_now_iso(),
        "lease_path": str(path),
    }
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
            return payload
        except FileExistsError:
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError("oracle round2 truth host lease is unreadable") from exc
            if _lease_payload_is_active(existing):
                raise RuntimeError("oracle round2 truth host lease is already active")
            stale = deepcopy(dict(existing))
            raise RuntimeError(
                "oracle round2 truth host lease is stale; manual removal required "
                "after auditing token/pid/process_create_time/stage_id: "
                + json.dumps(
                    {
                        "token": stale.get("token"),
                        "pid": stale.get("pid"),
                        "process_create_time": stale.get("process_create_time"),
                        "stage_id": stale.get("stage_id"),
                        "lease_path": str(path),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )


def release_round2_truth_host_lease(lease: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(lease.get("lease_path", _truth_lease_path())))
    released = False
    if path.is_file():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed.get("token") == lease.get("token"):
            path.unlink()
            released = True
    return {
        "schema_version": "oracle-round2-host-truth-lease-release-v1",
        "token": lease.get("token"),
        "released": released,
        "released_at_utc": _utc_now_iso(),
    }


@contextmanager
def round2_truth_host_lease(*, repo_root: str | Path, stage_id: str):
    lease = acquire_round2_truth_host_lease(repo_root=repo_root, stage_id=stage_id)
    try:
        yield lease
    finally:
        release_round2_truth_host_lease(lease)


def build_round2_preflight_runtime_audit(
    repo_root: str | Path,
    *,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate exclusive execution and host capacity before formal truth."""

    root = Path(repo_root).resolve()
    legacy_process = inspect_formal_process_exclusivity(root)
    process = audit_host_formal_python_processes(root)
    if legacy_process.get("exclusive") is not True or process.get("exclusive") is not True:
        raise RuntimeError("oracle round2 truth requires exclusive formal execution")
    plan = _frozen_worker_plan(protocol)
    logical_cpu_count = int(os.cpu_count() or 0)
    if logical_cpu_count < plan["worker_slots"]:
        raise RuntimeError("oracle round2 host logical CPU capacity is below frozen slots")
    return {
        "schema_version": "oracle-round2-preflight-runtime-audit-v1",
        "process_exclusivity_audit": deepcopy(dict(process)),
        "legacy_process_exclusivity_audit": deepcopy(dict(legacy_process)),
        "logical_cpu_count": logical_cpu_count,
        "frozen_worker_slots": plan["worker_slots"],
        "host_capacity_sufficient": True,
        "performance_tuned_from_outcomes": False,
    }


def compile_round2_primary_action_support(
    protocol: Mapping[str, Any],
    *,
    repo_root: str | Path,
) -> dict[str, Any]:
    """Compile the unchanged 18-action support through the authenticated v1 API."""

    root = Path(repo_root).resolve()
    lineage = dict(protocol.get("lineage", {}))
    round1_path = _repo_path(
        root,
        str(lineage.get("round1_protocol_path", "")),
        name="v1 protocol",
    )
    round1_protocol = oracle_round1.load_oracle_protocol(round1_path, repo_root=root)
    support = oracle_round1.compile_primary_action_support(round1_protocol, repo_root=root)
    expected = int(dict(protocol.get("primary_estimand", {})).get("expected_action_count", 0))
    if len(support["primary_actions"]) != expected or expected != 18:
        raise ValueError("oracle round2 primary action support differs")
    return support


def adapt_round2_physical_cells_for_v1(
    physical_cells: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map round2 proposal-only cell fields to the v1 truth-matrix contract."""

    adapted = []
    for raw in physical_cells:
        row = deepcopy(dict(raw))
        config = deepcopy(dict(row.get("proposal_config", {})))
        expected = str(row.get("proposal_config_sha256", "")).lower()
        if canonical_sha256(config) != expected:
            raise ValueError("oracle round2 proposal config hash differs")
        adapted.append(
            {
                "physical_cell_id": str(row.get("physical_cell_id", "")),
                "config": config,
                "config_sha256": expected,
            }
        )
    if not adapted or len({row["physical_cell_id"] for row in adapted}) != len(adapted):
        raise ValueError("oracle round2 physical cell identities differ")
    return adapted


def execute_stage_a_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    raw_root: str | Path,
    worker_plan: Mapping[str, Any],
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    cells = build_round2_physical_cells(protocol)
    if len(cells) != 15:
        raise ValueError("oracle round2 Stage A requires all 15 frozen physical cells")
    support = compile_round2_primary_action_support(protocol, repo_root=repo_root)
    actions = support["primary_actions"]
    if len(actions) != 18:
        raise ValueError("oracle round2 Stage A requires the full 18-action support")
    sampling = dict(protocol.get("sampling", {}))
    branch = dict(protocol.get("buffer_discriminating_branch", {}))
    return run_context_truth_matrix(
        protocol=protocol,
        stage_id="contextA_round2_stage_a_truth",
        physical_cells=adapt_round2_physical_cells_for_v1(cells),
        actions=actions,
        seed_root=int(dict(sampling.get("seed_roots", {}))["context_scout"]),
        n_pairs=int(branch["stage_a_pairs_per_action_cell"]),
        worker_plan=deepcopy(dict(worker_plan)),
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )


def _cell_lateness_values(
    arrays_by_action: Mapping[str, Any],
    *,
    cell_id: str,
) -> list[float]:
    values: list[float] = []
    if not arrays_by_action:
        raise ValueError(f"oracle round2 cell lacks truth arrays: {cell_id}")
    for action_id, raw in sorted(arrays_by_action.items()):
        if not isinstance(raw, Mapping) or "lateness" not in raw:
            raise ValueError(
                f"oracle round2 action lacks lateness array: {cell_id}/{action_id}"
            )
        array = np.asarray(raw["lateness"], dtype=float).reshape(-1)
        if array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError("oracle round2 lateness arrays must be finite and nonempty")
        values.extend(float(value) for value in array)
    return values


def derive_round2_candidate_contexts_from_matrix(
    *,
    protocol: Mapping[str, Any],
    physical_cells: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Mechanically derive every adjacent-unique lateness midpoint per cell."""

    arrays_by_cell = matrix.get("arrays_by_cell")
    if not isinstance(arrays_by_cell, Mapping):
        raise TypeError("oracle round2 matrix arrays_by_cell must be a mapping")
    derived_cells = []
    for raw_cell in physical_cells:
        cell = deepcopy(dict(raw_cell))
        cell_id = str(cell.get("physical_cell_id", ""))
        arrays = arrays_by_cell.get(cell_id)
        if not isinstance(arrays, Mapping):
            raise ValueError(f"oracle round2 matrix lacks physical cell {cell_id}")
        values = _cell_lateness_values(arrays, cell_id=cell_id)
        unique = sorted(set(values))
        if len(unique) < 2:
            raise ValueError("oracle round2 lateness breakpoint derivation lacks variation")
        deadlines = derive_round2_deadline_contexts_from_lateness(
            unique,
            due_shift_window=(unique[0], unique[-1]),
        )
        if len(deadlines) != len(unique) - 1:
            raise ValueError("oracle round2 deadline breakpoint derivation is incomplete")
        cell["deadline_rule"] = (
            "all_midpoints_between_adjacent_unique_lateness_values"
        )
        cell["deadline_contexts_min"] = deadlines
        derived_cells.append(cell)
    contexts = build_round2_candidate_contexts(
        protocol,
        physical_cells=derived_cells,
    )
    context_ids = [str(row["analysis_context_id"]) for row in contexts]
    if len(context_ids) != len(set(context_ids)):
        raise ValueError("oracle round2 deadline context IDs collide")
    return contexts


def assess_round2_context_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    contexts: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    matrix: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run the unchanged v1 estimator, then apply only frozen round2 semantics."""

    context_by_id = {
        str(row["analysis_context_id"]): deepcopy(dict(row)) for row in contexts
    }
    if len(context_by_id) != len(contexts):
        raise ValueError("oracle round2 candidate context IDs must be unique")
    round1_rows = assess_context_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=actions,
        matrix=matrix,
    )
    upgraded = []
    for raw in round1_rows:
        row = apply_round2_candidate_gate(raw, actions=actions, protocol=protocol)
        context_id = str(row.get("analysis_context_id", ""))
        context = context_by_id.get(context_id)
        if context is None:
            raise ValueError("oracle round2 assessment context binding differs")
        row["cell_role"] = str(context.get("cell_role", ""))
        row["truth_source"] = "same_physical_trace_deadline_recensoring"
        row["additional_truth_simulation_count"] = 0
        for legacy_field in (
            "g_process_time_multiplier",
            "transport_time_multiplier",
            "g_input_buffer_capacity",
            "d_output_buffer_capacity",
        ):
            row.pop(legacy_field, None)
        upgraded.append(row)
    return upgraded


def _buffer_d_mean(cell: Mapping[str, Any]) -> float:
    stages = dict(dict(cell.get("overrides", {})).get("process_time_stages", {}))
    d_stage = dict(stages.get("D", {}))
    value = float(d_stage.get("mean_multiplier", math.nan))
    if not math.isfinite(value):
        raise ValueError("oracle round2 buffer cell lacks frozen D mean multiplier")
    return value


def _round2_selection_score(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[Any, ...]:
    selected = sorted(
        (deepcopy(dict(row)) for row in rows),
        key=lambda row: str(row["analysis_context_id"]),
    )
    return (
        tuple(
            sorted(
                min(
                    float(value)
                    for value in row.get("split_oracle_margins", [0.0])
                )
                for row in selected
            )
        ),
        tuple(
            sorted(float(row.get("pooled_oracle_margin", 0.0)) for row in selected)
        ),
        tuple(
            sorted(float(row.get("pooled_oracle_uplift", 0.0)) for row in selected)
        ),
        tuple(sorted(float(row["due_shift_min"]) for row in selected)),
        tuple(str(row["analysis_context_id"]) for row in selected),
        tuple(str(row["oracle_action_id"]) for row in selected),
    )


def select_round2_stage_a_preliminary_contexts(
    *,
    stage_a_assessments: Sequence[Mapping[str, Any]],
    physical_cells: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    source_commit: str,
    protocol_sha256: str,
) -> dict[str, Any]:
    """Jointly optimize finite buffer branches through the core exact DP."""

    rows = [deepcopy(dict(row)) for row in stage_a_assessments]
    row_by_id = {str(row.get("analysis_context_id", "")): row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError("oracle round2 Stage A assessment IDs must be unique")
    eligible_buffer_actions_by_cell: dict[str, set[str]] = {}
    for row in rows:
        exact_id = str(row.get("oracle_action_id", ""))
        if (
            row.get("eligible") is True
            and row.get("oracle_mechanism_family") == "buffer"
            and list(row.get("split_oracle_action_ids", []))
            == [exact_id, exact_id]
        ):
            eligible_buffer_actions_by_cell.setdefault(
                str(row.get("physical_cell_id", "")), set()
            ).add(exact_id)
    buffer_cells_by_level = {
        _buffer_d_mean(row): deepcopy(dict(row))
        for row in physical_cells
        if row.get("cell_role") == "buffer_discriminating"
    }
    frozen_levels = [
        float(value)
        for value in dict(protocol["buffer_discriminating_branch"])[
            "d_process_mean_multiplier"
        ]
    ]
    branch_options = []
    for left_level, right_level in zip(frozen_levels, frozen_levels[1:]):
        left_cell = buffer_cells_by_level.get(left_level)
        right_cell = buffer_cells_by_level.get(right_level)
        if left_cell is None or right_cell is None:
            continue
        left_id = str(left_cell["physical_cell_id"])
        right_id = str(right_cell["physical_cell_id"])
        common_actions = sorted(
            eligible_buffer_actions_by_cell.get(left_id, set())
            & eligible_buffer_actions_by_cell.get(right_id, set())
        )
        for action_id in common_actions:
            branch_options.append(
                {
                    "physical_cell_ids": [left_id, right_id],
                    "d_process_mean_multipliers": [left_level, right_level],
                    "oracle_action_id": action_id,
                }
            )
    branch_options.sort(
        key=lambda row: (
            tuple(row["physical_cell_ids"]),
            str(row["oracle_action_id"]),
        )
    )
    branch_hash = canonical_sha256(branch_options)
    blocked = {
        "schema_version": "oracle-round2-preliminary-context-freeze-v1",
        "status": "blocked_no_stage_a_preliminary_selection",
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "buffer_branch_option_count": len(branch_options),
        "buffer_branch_options_sha256": branch_hash,
        "manuscript_replacement_authorized": False,
    }
    if not branch_options:
        return {
            **blocked,
            "reason": (
                "no_adjacent_D_mean_levels_share_one_eligible_exact_buffer_oracle"
            ),
        }
    feasible = []
    for branch in branch_options:
        action_id = str(branch["oracle_action_id"])
        required = {
            str(cell_id): action_id for cell_id in branch["physical_cell_ids"]
        }
        selection = select_round2_oracle_diverse_contexts(
            rows,
            protocol=protocol,
            required_pair_action_id_by_cell=required,
        )
        if selection.get("status") != "selected_round2_oracle_diverse_contexts":
            continue
        selected_ids = [
            str(value) for value in selection.get("selected_context_ids", [])
        ]
        if any(context_id not in row_by_id for context_id in selected_ids):
            raise ValueError("oracle round2 preliminary selected context binding differs")
        selected = [deepcopy(row_by_id[context_id]) for context_id in selected_ids]
        if canonical_sha256(selected) != str(selection["selected_rows_sha256"]):
            raise ValueError("oracle round2 preliminary selected rows hash differs")
        anchors = []
        for cell_id in branch["physical_cell_ids"]:
            matches = [
                row
                for row in selected
                if str(row["physical_cell_id"]) == str(cell_id)
                and str(row["oracle_action_id"]) == action_id
                and row.get("oracle_mechanism_family") == "buffer"
            ]
            if not matches:
                raise RuntimeError(
                    "oracle round2 constrained core selection lost a buffer anchor"
                )
            anchors.append(max(matches, key=lambda row: _round2_selection_score([row])))
        feasible.append(
            (
                _round2_selection_score(selected),
                selection,
                selected,
                deepcopy(branch),
                anchors,
            )
        )
    if not feasible:
        return {
            **blocked,
            "reason": "no_complete_selection_including_buffer_go_anchors",
        }
    _score, selection, selected, branch, anchors = max(
        feasible,
        key=lambda item: (
            item[0],
            tuple(str(row["analysis_context_id"]) for row in item[2]),
            tuple(item[3]["physical_cell_ids"]),
            str(item[3]["oracle_action_id"]),
        ),
    )
    selected_ids = [str(row["analysis_context_id"]) for row in selected]
    buffer_freeze = {
        "schema_version": "oracle-round2-buffer-branch-freeze-v1",
        "status": "go_stage_b",
        "frozen_physical_cell_ids": deepcopy(branch["physical_cell_ids"]),
        "frozen_d_process_mean_multipliers": deepcopy(
            branch["d_process_mean_multipliers"]
        ),
        "frozen_oracle_action_id": str(branch["oracle_action_id"]),
        "stage_a_anchor_context_ids": [
            str(row["analysis_context_id"]) for row in anchors
        ],
        "stage_a_anchor_rows_sha256": canonical_sha256(anchors),
        "buffer_branch_option_count": len(branch_options),
        "buffer_branch_options_sha256": branch_hash,
        "selected_by_joint_complete_set_search": True,
        "selection_algorithm": "core_exact_constrained_dynamic_programming",
        "truth_oracle_id_semantics": "exact_action_id",
        "gate_lowered": False,
        "same_partition_seed_extension_used": False,
        "manuscript_replacement_authorized": False,
    }
    return {
        "schema_version": "oracle-round2-preliminary-context-freeze-v1",
        "status": "frozen_stage_a_preliminary_contexts",
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "buffer_branch_freeze": buffer_freeze,
        "buffer_branch_option_count": len(branch_options),
        "buffer_branch_options_sha256": branch_hash,
        "buffer_anchor_context_ids": [
            str(row["analysis_context_id"]) for row in anchors
        ],
        "context_count": 8,
        "physical_cell_count": 4,
        "selected_context_ids": selected_ids,
        "selected_contexts": selected,
        "stage_a_selection": selection,
        "selection_algorithm": "core_exact_constrained_dynamic_programming",
        "truth_fields_frozen_for_stage_b": [
            "physical_cell_id",
            "due_shift_min",
            "oracle_action_id",
            "split_oracle_action_ids",
            "oracle_mechanism_family",
        ],
        "proposal_fields_read": [],
        "manuscript_replacement_authorized": False,
    }


def _preliminary_selected_rows(
    preliminary_context_freeze: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if preliminary_context_freeze.get("status") != (
        "frozen_stage_a_preliminary_contexts"
    ):
        raise RuntimeError(
            "oracle round2 Stage B is blocked without a complete preliminary freeze"
        )
    rows = [
        deepcopy(dict(row))
        for row in preliminary_context_freeze.get("selected_contexts", [])
    ]
    ids = [str(row.get("analysis_context_id", "")) for row in rows]
    expected_ids = [
        str(value)
        for value in preliminary_context_freeze.get("selected_context_ids", ids)
    ]
    if (
        len(rows) != 8
        or len(set(ids)) != 8
        or ids != expected_ids
        or len({str(row.get("physical_cell_id", "")) for row in rows}) != 4
    ):
        raise ValueError("oracle round2 preliminary context freeze shape differs")
    return rows


def build_round2_stage_b_fixed_contexts(
    *,
    protocol: Mapping[str, Any],
    physical_cells: Sequence[Mapping[str, Any]],
    preliminary_context_freeze: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build only the eight Stage-A-frozen recensoring contexts."""

    frozen_rows = _preliminary_selected_rows(preliminary_context_freeze)
    cell_by_id = {
        str(row["physical_cell_id"]): deepcopy(dict(row))
        for row in physical_cells
    }
    contexts = []
    for index, frozen in enumerate(frozen_rows):
        cell_id = str(frozen["physical_cell_id"])
        cell = cell_by_id.get(cell_id)
        if cell is None:
            raise ValueError("oracle round2 Stage B frozen physical cell differs")
        due_shift = float(frozen["due_shift_min"])
        if not math.isfinite(due_shift):
            raise ValueError("oracle round2 Stage B frozen deadline must be finite")
        config = deepcopy(dict(cell["proposal_config"]))
        config["case_id"] = str(frozen["analysis_context_id"])
        config["demand"]["due_base_min"] = {
            str(key): float(value) + due_shift
            for key, value in config["demand"]["due_base_min"].items()
        }
        report = config["runtime_report"]["oracle_diversity_round2"]
        report["analysis_context_id"] = str(frozen["analysis_context_id"])
        report["due_shift_min"] = due_shift
        contexts.append(
            {
                "schema_version": "oracle-round2-candidate-context-v1",
                "analysis_context_id": str(frozen["analysis_context_id"]),
                "analysis_context_index": index,
                "physical_cell_id": cell_id,
                "physical_cell_index": int(cell["physical_cell_index"]),
                "cell_role": str(cell["cell_role"]),
                "due_shift_min": due_shift,
                "truth_source": "same_physical_trace_deadline_recensoring",
                "additional_truth_simulation_count": 0,
                "proposal_config": config,
                "proposal_config_sha256": canonical_sha256(config),
            }
        )
    return contexts


def execute_stage_b_truth_matrix(
    *,
    protocol: Mapping[str, Any],
    repo_root: str | Path,
    raw_root: str | Path,
    worker_plan: Mapping[str, Any],
    preliminary_context_freeze: Mapping[str, Any],
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    frozen_rows = _preliminary_selected_rows(preliminary_context_freeze)
    frozen_ids = list(
        dict.fromkeys(str(row["physical_cell_id"]) for row in frozen_rows)
    )
    all_cells = build_round2_physical_cells(protocol)
    cell_by_id = {str(row["physical_cell_id"]): row for row in all_cells}
    if any(cell_id not in cell_by_id for cell_id in frozen_ids):
        raise ValueError("oracle round2 Stage B frozen cell binding differs")
    cells = [deepcopy(cell_by_id[cell_id]) for cell_id in frozen_ids]
    if len(cells) != 4:
        raise ValueError("oracle round2 Stage B requires all four preliminary cells")
    support = compile_round2_primary_action_support(protocol, repo_root=repo_root)
    actions = support["primary_actions"]
    sampling = dict(protocol.get("sampling", {}))
    branch = dict(protocol.get("buffer_discriminating_branch", {}))
    return run_context_truth_matrix(
        protocol=protocol,
        stage_id="contextB_round2_stage_b_qualification",
        physical_cells=adapt_round2_physical_cells_for_v1(cells),
        actions=actions,
        seed_root=int(dict(sampling.get("seed_roots", {}))["context_qualification"]),
        n_pairs=int(branch["stage_b_pairs_per_action_cell"]),
        worker_plan=deepcopy(dict(worker_plan)),
        raw_root=raw_root,
        simulation_fn=simulation_fn,
    )


def evaluate_round2_stage_b_qualification(
    assessments: Sequence[Mapping[str, Any]],
    *,
    preliminary_context_freeze: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    frozen = _preliminary_selected_rows(preliminary_context_freeze)
    observed = [deepcopy(dict(row)) for row in assessments]
    observed_by_id = {
        str(row.get("analysis_context_id", "")): row for row in observed
    }
    frozen_ids = [str(row["analysis_context_id"]) for row in frozen]
    reasons = []
    if len(observed_by_id) != 8 or set(observed_by_id) != set(frozen_ids):
        reasons.append("stage_b_context_identity_drift")
    for expected in frozen:
        context_id = str(expected["analysis_context_id"])
        row = observed_by_id.get(context_id)
        if row is None:
            continue
        exact_id = str(expected["oracle_action_id"])
        if row.get("eligible") is not True:
            reasons.append("stage_b_original_gate_failure")
        if str(row.get("physical_cell_id", "")) != str(expected["physical_cell_id"]):
            reasons.append("stage_b_physical_cell_drift")
        if float(row.get("due_shift_min", math.nan)) != float(expected["due_shift_min"]):
            reasons.append("stage_b_deadline_drift")
        if str(row.get("oracle_action_id", "")) != exact_id:
            reasons.append("stage_b_exact_oracle_id_drift")
        if list(row.get("split_oracle_action_ids", [])) != [exact_id, exact_id]:
            reasons.append("stage_b_split_exact_oracle_id_drift")
        if row.get("oracle_mechanism_family") != expected.get(
            "oracle_mechanism_family"
        ):
            reasons.append("stage_b_oracle_family_drift")
    stage_b_selection = None
    if not reasons:
        stage_b_selection = select_round2_oracle_diverse_contexts(
            observed,
            protocol=protocol,
        )
        if stage_b_selection.get("status") != (
            "selected_round2_oracle_diverse_contexts"
        ):
            reasons.append("stage_b_selector_gate_drift")
        elif set(stage_b_selection.get("selected_context_ids", [])) != set(
            frozen_ids
        ):
            reasons.append("stage_b_selected_context_drift")
        stage_a_selection = preliminary_context_freeze.get("stage_a_selection")
        if isinstance(stage_a_selection, Mapping):
            for key in (
                "context_count",
                "physical_cell_count",
                "contexts_per_physical_cell",
                "minimum_deadline_separation_min",
                "same_trace_oracle_switch_count",
                "family_counts",
                "truth_oracle_id_semantics",
            ):
                if stage_b_selection.get(key) != stage_a_selection.get(key):
                    reasons.append(f"stage_b_selector_metric_drift:{key}")
    if reasons:
        return {
            "schema_version": "oracle-round2-stage-b-verdict-v1",
            "status": "no_go_stage_b",
            "reasons": sorted(set(reasons)),
            "gate_lowered": False,
            "same_partition_seed_extension_used": False,
            "manuscript_replacement_authorized": False,
        }
    return {
        "schema_version": "oracle-round2-stage-b-verdict-v1",
        "status": "qualified_stage_b",
        "replicated_context_count": 8,
        "replicated_context_ids": frozen_ids,
        "stage_b_selection": stage_b_selection,
        "truth_oracle_id_semantics": "exact_action_id",
        "gate_lowered": False,
        "same_partition_seed_extension_used": False,
        "manuscript_replacement_authorized": False,
    }


def build_round2_context_freeze(
    *,
    stage_b_assessments: Sequence[Mapping[str, Any]],
    stage_b_verdict: Mapping[str, Any],
    preliminary_context_freeze: Mapping[str, Any],
    protocol: Mapping[str, Any],
    source_commit: str,
    protocol_sha256: str,
) -> dict[str, Any]:
    """Freeze only the independently replicated Stage B eight-context set."""

    if stage_b_verdict.get("status") != "qualified_stage_b":
        return {
            "schema_version": "oracle-round2-context-freeze-v1",
            "status": "blocked_no_round2_context_freeze",
            "reason": "stage_b_complete_eight_context_replication_failed",
            "source_commit": str(source_commit),
            "protocol_sha256": str(protocol_sha256),
            "manuscript_replacement_authorized": False,
        }
    frozen = _preliminary_selected_rows(preliminary_context_freeze)
    selected_ids = [str(row["analysis_context_id"]) for row in frozen]
    verdict_ids = [str(value) for value in stage_b_verdict.get("replicated_context_ids", [])]
    stage_b_by_id = {
        str(row.get("analysis_context_id", "")): deepcopy(dict(row))
        for row in stage_b_assessments
    }
    if (
        verdict_ids != selected_ids
        or len(stage_b_by_id) != 8
        or set(stage_b_by_id) != set(selected_ids)
    ):
        raise ValueError("oracle round2 Stage B replicated context binding differs")
    selected = [stage_b_by_id[context_id] for context_id in selected_ids]
    rows_by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in selected:
        rows_by_cell.setdefault(str(row["physical_cell_id"]), []).append(row)
    drift_rows = []
    for cell_id, rows in sorted(rows_by_cell.items()):
        action_ids = sorted({str(row["oracle_action_id"]) for row in rows})
        if len(action_ids) > 1:
            drift_rows.append(
                {
                    "physical_cell_id": cell_id,
                    "analysis_context_ids": sorted(
                        str(row["analysis_context_id"]) for row in rows
                    ),
                    "exact_oracle_action_ids": action_ids,
                }
            )
    if len(drift_rows) < int(
        dict(protocol.get("context_gate", {})).get(
            "minimum_same_trace_oracle_switch_count", 0
        )
    ):
        raise ValueError("oracle round2 exact-ID drift ledger differs from selection")
    return {
        "schema_version": "oracle-round2-context-freeze-v1",
        "status": "frozen_round2_oracle_diverse_contexts",
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "truth_oracle_id_semantics": "exact_action_id",
        "proposal_fields_read": [],
        "stage_a_preliminary_selection": preliminary_context_freeze.get(
            "stage_a_selection"
        ),
        "stage_b_selection": stage_b_verdict.get("stage_b_selection"),
        "selected_contexts": selected,
        "exact_id_drift_ledger": drift_rows,
        "manuscript_replacement_authorized": False,
        "tracked_at_head_required_before_method_stages": True,
    }


def _identified_payload(
    payload: Mapping[str, Any],
    *,
    identity_field: str,
) -> dict[str, Any]:
    value = deepcopy(dict(payload))
    value[identity_field] = canonical_sha256(value)
    return value


def _write_authenticated_artifact(
    path: Path,
    payload: Mapping[str, Any],
    *,
    identity_field: str,
) -> dict[str, Any]:
    value = _identified_payload(payload, identity_field=identity_field)
    if path.is_file():
        observed = _load_identified_payload(path, identity_field=identity_field)
        if observed != value:
            raise ValueError(f"oracle round2 resumed artifact differs: {path}")
        return observed
    _write_json_atomic(path, value)
    return value


def write_round2_matrix_summary(
    path: str | Path,
    matrix: Mapping[str, Any],
    *,
    schema_version: str,
) -> dict[str, Any]:
    summary = matrix_json_summary(matrix)
    if "arrays_by_cell" in summary:
        raise RuntimeError("oracle round2 matrix summary retained raw arrays")
    payload = {"schema_version": str(schema_version), **summary}
    return _write_authenticated_artifact(
        Path(path),
        payload,
        identity_field="matrix_summary_sha256",
    )


def verify_round2_formal_source_at_head(
    repo_root: str | Path,
    *,
    protocol_path: str | Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Require task-critical source at HEAD while allowing only artifact dirt."""

    root = Path(repo_root).resolve()
    resolved_protocol = _repo_path(root, protocol_path, name="protocol")
    sources = dict(protocol.get("sources", {}))
    lineage = dict(protocol.get("lineage", {}))
    critical = [
        resolved_protocol,
        root / "src/oracle_diversity_round2.py",
        root / "src/oracle_diversity_round2_runner.py",
        root / "src/oracle_diversity.py",
        root / "src/oracle_diversity_runner.py",
        _repo_path(root, str(sources.get("catalog_spec_path", "")), name="catalog spec"),
        _repo_path(root, str(sources.get("graph_protocol_path", "")), name="graph protocol"),
        _repo_path(root, str(sources.get("design_spec_path", "")), name="design spec"),
    ]
    for key, value in sorted(lineage.items()):
        if key.endswith("_path") and isinstance(value, str) and value.strip():
            critical.append(_repo_path(root, value, name=f"lineage {key}"))
    deduped: list[Path] = []
    seen: set[str] = set()
    for item in critical:
        resolved_item = Path(item).resolve()
        key = str(resolved_item).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(resolved_item)
    audits = [verify_tracked_file_at_head(root, path) for path in deduped]
    critical_file_sha256_by_path = {}
    for path, audit in zip(deduped, audits, strict=True):
        relative = path.relative_to(root).as_posix()
        if isinstance(audit, Mapping) and audit.get("sha256"):
            critical_file_sha256_by_path[relative] = str(audit["sha256"])
        elif isinstance(audit, Mapping) and audit.get("file_sha256"):
            critical_file_sha256_by_path[relative] = str(audit["file_sha256"])
        elif path.is_file():
            critical_file_sha256_by_path[relative] = oracle_round1.file_sha256(path)
        else:
            critical_file_sha256_by_path[relative] = None
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    allowed_prefixes = (
        "artifacts/runs/oracle_diversity/",
        "artifacts/results/current/oracle_diversity/",
        f"artifacts/runs/{RESULT_NAMESPACE}/",
        f"artifacts/results/current/{RESULT_NAMESPACE}/",
    )
    disallowed_dirty = []
    legacy_dirty_rows = []
    round2_dirty_rows = []
    for line in status.splitlines():
        if not line.strip():
            continue
        relative = line[3:].strip().replace("\\", "/")
        if " -> " in relative:
            relative = relative.split(" -> ", 1)[1]
        relative = relative.strip('"')
        if not any(relative.startswith(prefix) for prefix in allowed_prefixes):
            disallowed_dirty.append(relative)
        elif relative.startswith(
            (
                "artifacts/runs/oracle_diversity/",
                "artifacts/results/current/oracle_diversity/",
            )
        ):
            legacy_dirty_rows.append(line)
        else:
            round2_dirty_rows.append(line)
    if disallowed_dirty:
        raise ValueError(
            "oracle round2 formal truth source is dirty outside allowlisted roots: "
            + ", ".join(sorted(disallowed_dirty))
        )
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip().lower()
    if len(source_commit) != 40 or any(ch not in "0123456789abcdef" for ch in source_commit):
        raise ValueError("oracle round2 source commit differs")
    return {
        "schema_version": "oracle-round2-formal-source-audit-v1",
        "tracked_at_head": True,
        "byte_identical_to_head": True,
        "source_commit": source_commit,
        "critical_files": audits,
        "critical_file_sha256_by_path": critical_file_sha256_by_path,
        "allowed_dirty_roots": list(allowed_prefixes),
        "legacy_dirty_paths": sorted(legacy_dirty_rows),
        "legacy_dirty_state_sha256": canonical_sha256(sorted(legacy_dirty_rows)),
        "round2_dirty_paths_at_check": sorted(round2_dirty_rows),
        "disallowed_dirty_paths": [],
    }


def validate_round2_freeze_input_bindings(
    *,
    preliminary_context_freeze: Mapping[str, Any],
    stage_b_assessment_artifact: Mapping[str, Any],
    stage_b_verdict: Mapping[str, Any],
    source_commit: str,
    protocol_sha256: str,
) -> dict[str, Any]:
    """Bind preliminary selection, Stage B assessments, and verdict."""

    preliminary_hash = str(
        preliminary_context_freeze.get("preliminary_context_freeze_sha256", "")
    )
    assessment_hash = str(
        stage_b_assessment_artifact.get("stage_b_assessments_sha256", "")
    )
    expected = (str(source_commit), str(protocol_sha256))
    if (
        (
            str(preliminary_context_freeze.get("source_commit", "")),
            str(preliminary_context_freeze.get("protocol_sha256", "")),
        )
        != expected
        or (
            str(stage_b_assessment_artifact.get("source_commit", "")),
            str(stage_b_assessment_artifact.get("protocol_sha256", "")),
        )
        != expected
        or (
            str(stage_b_verdict.get("source_commit", "")),
            str(stage_b_verdict.get("protocol_sha256", "")),
        )
        != expected
        or not preliminary_hash
        or str(
            stage_b_assessment_artifact.get(
                "preliminary_context_freeze_sha256", ""
            )
        )
        != preliminary_hash
        or str(
            stage_b_verdict.get("preliminary_context_freeze_sha256", "")
        )
        != preliminary_hash
        or not assessment_hash
        or str(stage_b_verdict.get("stage_b_assessments_sha256", ""))
        != assessment_hash
    ):
        raise ValueError("oracle round2 final freeze input binding differs")
    return {
        "schema_version": "oracle-round2-freeze-input-binding-audit-v1",
        "valid": True,
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "preliminary_context_freeze_sha256": preliminary_hash,
        "stage_b_assessments_sha256": assessment_hash,
        "stage_b_verdict_sha256": stage_b_verdict.get(
            "stage_b_verdict_sha256"
        ),
    }


def _load_protocol(
    repo_root: str | Path,
    protocol_path: str | Path,
) -> tuple[Path, Path, dict[str, Any], dict[str, Path]]:
    root = Path(repo_root).resolve()
    resolved = _repo_path(root, protocol_path, name="protocol")
    protocol = load_oracle_round2_protocol(resolved, repo_root=root)
    return root, resolved, protocol, round2_stage_roots(protocol, repo_root=root)


def _preflight_binding(
    *,
    root: Path,
    protocol_path: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = verify_round2_formal_source_at_head(
        root,
        protocol_path=protocol_path,
        protocol=protocol,
    )
    freeze = _load_identified_payload(
        paths["preflight_result"] / "protocol_freeze.json",
        identity_field="protocol_freeze_sha256",
    )
    frozen_source = _load_identified_payload(
        paths["preflight_result"] / "formal_source_audit.json",
        identity_field="formal_source_audit_sha256",
    )
    if (
        freeze.get("source_commit") != source["source_commit"]
        or freeze.get("protocol_sha256") != canonical_sha256(protocol)
        or freeze.get("worker_plan") != _frozen_worker_plan(protocol)
        or freeze.get("formal_source_audit_sha256")
        != frozen_source.get("formal_source_audit_sha256")
        or source.get("legacy_dirty_state_sha256")
        != frozen_source.get("legacy_dirty_state_sha256")
    ):
        raise ValueError("oracle round2 preflight binding differs")
    return source, freeze


def _write_runtime_environment(stage_root: Path) -> dict[str, Any]:
    value = build_runtime_environment_manifest()
    return _write_authenticated_artifact(
        stage_root / "runtime_environment.json",
        value,
        identity_field="runtime_environment_sha256",
    )


def run_preflight_round2(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source = verify_round2_formal_source_at_head(
        root,
        protocol_path=resolved,
        protocol=protocol,
    )
    registry = build_round2_seed_registry(protocol)
    worker_plan = _frozen_worker_plan(protocol)
    runtime_audit = build_round2_preflight_runtime_audit(
        root,
        protocol=protocol,
    )
    stage_root = paths["preflight_result"]
    command = {
        "stage": "preflight-round2",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "worker_plan": worker_plan,
    }
    initialize_stage_run(stage_root, command=command)
    source_artifact = _write_authenticated_artifact(
        stage_root / "formal_source_audit.json",
        source,
        identity_field="formal_source_audit_sha256",
    )
    registry_artifact = _write_authenticated_artifact(
        stage_root / "seed_registry.json",
        registry,
        identity_field="seed_registry_artifact_sha256",
    )
    runtime_artifact = _write_authenticated_artifact(
        stage_root / "preflight_runtime_audit.json",
        runtime_audit,
        identity_field="preflight_runtime_audit_sha256",
    )
    freeze = _write_authenticated_artifact(
        stage_root / "protocol_freeze.json",
        {
            "schema_version": "oracle-round2-protocol-freeze-v1",
            "status": "frozen_before_round2_truth",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "protocol_file_sha256": oracle_round1.file_sha256(resolved),
            "worker_plan": worker_plan,
            "formal_source_audit_sha256": source_artifact[
                "formal_source_audit_sha256"
            ],
            "seed_registry_sha256": registry["seed_registry_sha256"],
            "seed_registry_artifact_sha256": registry_artifact[
                "seed_registry_artifact_sha256"
            ],
            "preflight_runtime_audit_sha256": runtime_artifact[
                "preflight_runtime_audit_sha256"
            ],
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        identity_field="protocol_freeze_sha256",
    )
    return freeze


def run_stage_a_truth(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root,
        protocol_path=resolved,
        protocol=protocol,
        paths=paths,
    )
    stage_root = paths["stage_a_truth_result"]
    command = {
        "stage": "stage-a-truth",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
        "raw_root": str(paths["stage_a_runtime"].resolve()),
    }
    launch_audit = assert_round2_truth_launch_environment(root, protocol=protocol)
    with round2_truth_host_lease(repo_root=root, stage_id="stage-a-truth") as lease:
        initialize_stage_run(stage_root, command=command)
        _write_runtime_environment(stage_root)
        _write_authenticated_artifact(
            stage_root / "truth_launch_audit.json",
            {**launch_audit, "host_truth_lease": deepcopy(dict(lease))},
            identity_field="truth_launch_audit_sha256",
        )
        append_stage_event(stage_root, {"event": "stage_a_truth_started"})
        matrix = execute_stage_a_truth_matrix(
            protocol=protocol,
            repo_root=root,
            raw_root=paths["stage_a_runtime"],
            worker_plan=freeze["worker_plan"],
            simulation_fn=simulation_fn,
        )
        summary = write_round2_matrix_summary(
            stage_root / "matrix_summary.json",
            matrix,
            schema_version="oracle-round2-stage-a-matrix-summary-v1",
        )
        append_stage_event(stage_root, {"event": "stage_a_truth_complete"})
        return summary


def _truth_matrix_identity(
    *,
    protocol: Mapping[str, Any],
    stage_id: str,
    cells: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
    seed_root: int,
    n_pairs: int,
) -> tuple[dict[str, int], str]:
    stride = int(dict(protocol.get("sampling", {})).get("seed_stride", 0))
    if stride <= 0 or int(n_pairs) <= 0 or int(n_pairs) > stride:
        raise ValueError("oracle round2 pair count must fit the positive seed stride")
    base_seed_by_cell = {
        str(row["physical_cell_id"]): int(seed_root) + index * stride
        for index, row in enumerate(cells)
    }
    protocol_sha256 = canonical_sha256(protocol)
    identity = canonical_sha256(
        {
            "schema_version": "oracle-context-truth-matrix-identity-v1",
            "stage_id": str(stage_id),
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
                for row in actions
            ],
            "n_pairs": int(n_pairs),
        }
    )
    return base_seed_by_cell, identity


def _stage_a_matrix(
    *,
    root: Path,
    protocol: Mapping[str, Any],
    paths: Mapping[str, Path],
    worker_plan: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    _frozen_worker_plan({"runtime": {"truth_worker_plan": worker_plan}})
    cells = build_round2_physical_cells(protocol)
    support = compile_round2_primary_action_support(protocol, repo_root=root)
    actions = support["primary_actions"]
    branch = dict(protocol.get("buffer_discriminating_branch", {}))
    adapted = adapt_round2_physical_cells_for_v1(cells)
    base_seed_by_cell, identity = _truth_matrix_identity(
        protocol=protocol,
        stage_id="contextA_round2_stage_a_truth",
        cells=adapted,
        actions=actions,
        seed_root=int(dict(dict(protocol.get("sampling", {})).get("seed_roots", {}))["context_scout"]),
        n_pairs=int(branch["stage_a_pairs_per_action_cell"]),
    )
    matrix = load_action_matrix(
        raw_root=paths["stage_a_runtime"],
        physical_cells=adapted,
        actions=actions,
        base_seed_by_cell=base_seed_by_cell,
        n_pairs=int(branch["stage_a_pairs_per_action_cell"]),
        matrix_identity_sha256=identity,
    )
    matrix["stage_id"] = "contextA_round2_stage_a_truth"
    matrix["protocol_sha256"] = canonical_sha256(protocol)
    matrix["base_seed_by_cell"] = base_seed_by_cell
    expected = _load_identified_payload(
        paths["stage_a_truth_result"] / "matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    if (
        expected.get("scientific_result_sha256") != matrix.get("scientific_result_sha256")
        or expected.get("matrix_identity_sha256") != matrix.get("matrix_identity_sha256")
    ):
        raise ValueError("oracle round2 Stage A matrix binding differs")
    return cells, actions, matrix


def run_stage_a_assess(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root,
        protocol_path=resolved,
        protocol=protocol,
        paths=paths,
    )
    stage_root = paths["stage_a_assess_result"]
    command = {
        "stage": "stage-a-assess",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
    }
    cells, actions, matrix = _stage_a_matrix(
        root=root,
        protocol=protocol,
        paths=paths,
        worker_plan=freeze["worker_plan"],
    )
    initialize_stage_run(stage_root, command=command)
    contexts = derive_round2_candidate_contexts_from_matrix(
        protocol=protocol,
        physical_cells=cells,
        matrix=matrix,
    )
    assessments = assess_round2_context_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=actions,
        matrix=matrix,
    )
    assessment_artifact = _write_authenticated_artifact(
        stage_root / "assessments.json",
        {
            "schema_version": "oracle-round2-stage-a-assessments-v1",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "matrix_scientific_result_sha256": matrix[
                "scientific_result_sha256"
            ],
            "physical_cell_count": len(cells),
            "analysis_context_count": len(assessments),
            "eligible_context_count": sum(
                int(row.get("eligible") is True) for row in assessments
            ),
            "assessments": assessments,
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        identity_field="stage_a_assessments_sha256",
    )
    preliminary = select_round2_stage_a_preliminary_contexts(
        stage_a_assessments=assessments,
        physical_cells=cells,
        protocol=protocol,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
    )
    buffer_freeze = preliminary.get("buffer_branch_freeze")
    if not isinstance(buffer_freeze, Mapping):
        buffer_freeze = {
            "schema_version": "oracle-round2-buffer-branch-freeze-v1",
            "status": "no_go_stage_b",
            "reason": preliminary.get("reason"),
            "buffer_branch_option_count": preliminary.get(
                "buffer_branch_option_count", 0
            ),
            "buffer_branch_options_sha256": preliminary.get(
                "buffer_branch_options_sha256"
            ),
            "gate_lowered": False,
            "same_partition_seed_extension_used": False,
            "manuscript_replacement_authorized": False,
        }
    buffer_artifact = _write_authenticated_artifact(
        stage_root / "buffer_branch_freeze.json",
        {
            **buffer_freeze,
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "stage_a_assessments_sha256": assessment_artifact[
                "stage_a_assessments_sha256"
            ],
        },
        identity_field="buffer_branch_freeze_sha256",
    )
    return _write_authenticated_artifact(
        stage_root / "preliminary_context_freeze.json",
        {
            **preliminary,
            "stage_a_assessments_sha256": assessment_artifact[
                "stage_a_assessments_sha256"
            ],
            "buffer_branch_freeze_sha256": buffer_artifact[
                "buffer_branch_freeze_sha256"
            ],
        },
        identity_field="preliminary_context_freeze_sha256",
    )



def validate_round2_stage_b_pretruth_bindings(
    *,
    stage_a_matrix_summary: Mapping[str, Any],
    stage_a_assessment_artifact: Mapping[str, Any],
    buffer_branch_freeze: Mapping[str, Any],
    preliminary_context_freeze: Mapping[str, Any],
    source_commit: str,
    protocol_sha256: str,
) -> dict[str, Any]:
    expected = (str(source_commit), str(protocol_sha256))
    if (
        (
            str(stage_a_assessment_artifact.get("source_commit", "")),
            str(stage_a_assessment_artifact.get("protocol_sha256", "")),
        )
        != expected
        or (
            str(buffer_branch_freeze.get("source_commit", "")),
            str(buffer_branch_freeze.get("protocol_sha256", "")),
        )
        != expected
        or (
            str(preliminary_context_freeze.get("source_commit", "")),
            str(preliminary_context_freeze.get("protocol_sha256", "")),
        )
        != expected
    ):
        raise ValueError("oracle round2 Stage B pretruth source/protocol binding differs")
    matrix_hash = str(stage_a_matrix_summary.get("scientific_result_sha256", ""))
    assessment_hash = str(
        stage_a_assessment_artifact.get("stage_a_assessments_sha256", "")
    )
    buffer_hash = str(
        buffer_branch_freeze.get("buffer_branch_freeze_sha256", "")
    )
    if (
        not matrix_hash
        or str(
            stage_a_assessment_artifact.get(
                "matrix_scientific_result_sha256", ""
            )
        )
        != matrix_hash
        or not assessment_hash
        or str(
            buffer_branch_freeze.get("stage_a_assessments_sha256", "")
        )
        != assessment_hash
        or str(
            preliminary_context_freeze.get("stage_a_assessments_sha256", "")
        )
        != assessment_hash
        or not buffer_hash
        or str(
            preliminary_context_freeze.get("buffer_branch_freeze_sha256", "")
        )
        != buffer_hash
    ):
        raise ValueError("oracle round2 Stage B pretruth artifact hash binding differs")
    if buffer_branch_freeze.get("status") != "go_stage_b":
        raise RuntimeError("oracle round2 Stage B pretruth buffer branch binding differs")
    rows = _preliminary_selected_rows(preliminary_context_freeze)
    selection = preliminary_context_freeze.get("stage_a_selection")
    if isinstance(selection, Mapping):
        selected_ids = [str(row["analysis_context_id"]) for row in rows]
        if list(selection.get("selected_context_ids", selected_ids)) != selected_ids:
            raise ValueError("oracle round2 Stage B preliminary selection ID binding differs")
        if (
            selection.get("selected_rows_sha256")
            and str(selection.get("selected_rows_sha256")) != canonical_sha256(rows)
        ):
            raise ValueError("oracle round2 Stage B preliminary selected rows binding differs")
    return {
        "schema_version": "oracle-round2-stage-b-pretruth-binding-audit-v1",
        "valid": True,
        "source_commit": str(source_commit),
        "protocol_sha256": str(protocol_sha256),
        "stage_a_matrix_scientific_result_sha256": matrix_hash,
        "stage_a_assessments_sha256": assessment_hash,
        "buffer_branch_freeze_sha256": buffer_hash,
        "preliminary_context_freeze_sha256": preliminary_context_freeze.get(
            "preliminary_context_freeze_sha256"
        ),
    }


def run_stage_b_qualify(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
    simulation_fn: Callable[..., dict[str, Any]] = _default_simulation,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, freeze = _preflight_binding(
        root=root,
        protocol_path=resolved,
        protocol=protocol,
        paths=paths,
    )
    stage_a_summary = _load_identified_payload(
        paths["stage_a_truth_result"] / "matrix_summary.json",
        identity_field="matrix_summary_sha256",
    )
    stage_a_assessments = _load_identified_payload(
        paths["stage_a_assess_result"] / "assessments.json",
        identity_field="stage_a_assessments_sha256",
    )
    buffer_freeze = _load_identified_payload(
        paths["stage_a_assess_result"] / "buffer_branch_freeze.json",
        identity_field="buffer_branch_freeze_sha256",
    )
    preliminary = _load_identified_payload(
        paths["stage_a_assess_result"] / "preliminary_context_freeze.json",
        identity_field="preliminary_context_freeze_sha256",
    )
    pretruth_binding = validate_round2_stage_b_pretruth_bindings(
        stage_a_matrix_summary=stage_a_summary,
        stage_a_assessment_artifact=stage_a_assessments,
        buffer_branch_freeze=buffer_freeze,
        preliminary_context_freeze=preliminary,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
    )
    if preliminary.get("status") != "frozen_stage_a_preliminary_contexts":
        raise RuntimeError(
            "oracle round2 Stage B is closed without a complete Stage A selection"
        )
    stage_root = paths["stage_b_result"]
    command = {
        "stage": "stage-b-qualify",
        "source_commit": source["source_commit"],
        "protocol_sha256": canonical_sha256(protocol),
        "protocol_freeze_sha256": freeze["protocol_freeze_sha256"],
        "preliminary_context_freeze_sha256": preliminary[
            "preliminary_context_freeze_sha256"
        ],
        "stage_b_pretruth_binding_audit": pretruth_binding,
        "raw_root": str(paths["stage_b_runtime"].resolve()),
    }
    launch_audit = assert_round2_truth_launch_environment(root, protocol=protocol)
    with round2_truth_host_lease(repo_root=root, stage_id="stage-b-qualify") as lease:
        initialize_stage_run(stage_root, command=command)
        _write_runtime_environment(stage_root)
        _write_authenticated_artifact(
            stage_root / "truth_launch_audit.json",
            {**launch_audit, "host_truth_lease": deepcopy(dict(lease))},
            identity_field="truth_launch_audit_sha256",
        )
        matrix = execute_stage_b_truth_matrix(
            protocol=protocol,
            repo_root=root,
            raw_root=paths["stage_b_runtime"],
            worker_plan=freeze["worker_plan"],
            preliminary_context_freeze=preliminary,
            simulation_fn=simulation_fn,
        )
    matrix_artifact = write_round2_matrix_summary(
        stage_root / "matrix_summary.json",
        matrix,
        schema_version="oracle-round2-stage-b-matrix-summary-v1",
    )
    all_cells = build_round2_physical_cells(protocol)
    frozen_ids = {
        str(row["physical_cell_id"])
        for row in preliminary["selected_contexts"]
    }
    cells = [
        row for row in all_cells if str(row["physical_cell_id"]) in frozen_ids
    ]
    actions = compile_round2_primary_action_support(
        protocol,
        repo_root=root,
    )["primary_actions"]
    contexts = build_round2_stage_b_fixed_contexts(
        protocol=protocol,
        physical_cells=cells,
        preliminary_context_freeze=preliminary,
    )
    assessments = assess_round2_context_truth_matrix(
        protocol=protocol,
        contexts=contexts,
        actions=actions,
        matrix=matrix,
    )
    assessment_artifact = _write_authenticated_artifact(
        stage_root / "assessments.json",
        {
            "schema_version": "oracle-round2-stage-b-assessments-v1",
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "matrix_scientific_result_sha256": matrix[
                "scientific_result_sha256"
            ],
            "matrix_summary_sha256": matrix_artifact["matrix_summary_sha256"],
            "preliminary_context_freeze_sha256": preliminary[
                "preliminary_context_freeze_sha256"
            ],
            "physical_cell_count": len(cells),
            "analysis_context_count": len(assessments),
            "assessments": assessments,
            "proposal_fields_read": [],
            "manuscript_replacement_authorized": False,
        },
        identity_field="stage_b_assessments_sha256",
    )
    verdict = evaluate_round2_stage_b_qualification(
        assessments,
        preliminary_context_freeze=preliminary,
        protocol=protocol,
    )
    return _write_authenticated_artifact(
        stage_root / "stage_b_verdict.json",
        {
            **verdict,
            "source_commit": source["source_commit"],
            "protocol_sha256": canonical_sha256(protocol),
            "preliminary_context_freeze_sha256": preliminary[
                "preliminary_context_freeze_sha256"
            ],
            "stage_b_assessments_sha256": assessment_artifact[
                "stage_b_assessments_sha256"
            ],
        },
        identity_field="stage_b_verdict_sha256",
    )


def run_freeze_contexts_round2(
    *,
    repo_root: str | Path,
    protocol_path: str | Path,
) -> dict[str, Any]:
    root, resolved, protocol, paths = _load_protocol(repo_root, protocol_path)
    source, _freeze = _preflight_binding(
        root=root,
        protocol_path=resolved,
        protocol=protocol,
        paths=paths,
    )
    preliminary = _load_identified_payload(
        paths["stage_a_assess_result"] / "preliminary_context_freeze.json",
        identity_field="preliminary_context_freeze_sha256",
    )
    stage_b = _load_identified_payload(
        paths["stage_b_result"] / "assessments.json",
        identity_field="stage_b_assessments_sha256",
    )
    verdict = _load_identified_payload(
        paths["stage_b_result"] / "stage_b_verdict.json",
        identity_field="stage_b_verdict_sha256",
    )
    binding = validate_round2_freeze_input_bindings(
        preliminary_context_freeze=preliminary,
        stage_b_assessment_artifact=stage_b,
        stage_b_verdict=verdict,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
    )
    result = build_round2_context_freeze(
        stage_b_assessments=stage_b["assessments"],
        stage_b_verdict=verdict,
        preliminary_context_freeze=preliminary,
        protocol=protocol,
        source_commit=source["source_commit"],
        protocol_sha256=canonical_sha256(protocol),
    )
    selection_artifact = _write_authenticated_artifact(
        paths["freeze_result"] / "context_selection_verdict.json",
        result,
        identity_field="context_selection_verdict_sha256",
    )
    if result.get("status") != "frozen_round2_oracle_diverse_contexts":
        return selection_artifact
    return _write_authenticated_artifact(
        paths["context_freeze"],
        {
            **result,
            "freeze_input_binding_audit": binding,
            "context_selection_verdict_sha256": selection_artifact[
                "context_selection_verdict_sha256"
            ],
        },
        identity_field="context_freeze_sha256",
    )


def _future_stage_fail_closed(stage: str) -> dict[str, Any]:
    raise RuntimeError(
        f"oracle round2 stage {stage} is intentionally unavailable until the "
        "tracked context freeze passes independent review"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    common = {"repo_root": args.repo_root, "protocol_path": args.protocol}
    if args.stage == "preflight-round2":
        result = run_preflight_round2(**common)
    elif args.stage == "stage-a-truth":
        result = run_stage_a_truth(**common)
    elif args.stage == "stage-a-assess":
        result = run_stage_a_assess(**common)
    elif args.stage == "stage-b-qualify":
        result = run_stage_b_qualify(**common)
    elif args.stage == "freeze-contexts-round2":
        result = run_freeze_contexts_round2(**common)
    else:
        result = _future_stage_fail_closed(args.stage)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
