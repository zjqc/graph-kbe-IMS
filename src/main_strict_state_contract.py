"""Torch-free integrity contracts shared by strict T0 evidence runners."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Mapping


FREEZE_COMMIT_SENTINEL = "CURRENT_CLEAN_COMMIT_CONTAINING_THIS_CONTRACT"


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def audit_seed_namespaces(strict_contract: Mapping[str, Any]) -> dict[str, Any]:
    development = dict(strict_contract["development_input"])
    validation = dict(strict_contract["independent_validation_bank"])
    development_count = int(development["path_count"])
    development_first = int(development["first_seed"])
    development_last = int(development["last_seed"])
    validation_count = int(validation["n_rep"])
    validation_first = int(validation["base_seed"])
    validation_last = int(validation["last_seed"])
    if (
        development_count <= 0
        or development_last - development_first + 1 != development_count
    ):
        raise ValueError("development seed range does not match its path count")
    if (
        validation_count <= 0
        or validation_last - validation_first + 1 != validation_count
    ):
        raise ValueError("validation seed range does not match its path count")
    if max(development_first, validation_first) <= min(
        development_last, validation_last
    ):
        raise ValueError("development and validation seed namespaces overlap")
    development_values = list(range(development_first, development_last + 1))
    validation_values = list(range(validation_first, validation_last + 1))
    return {
        "schema_version": "main_seed_namespace_audit_v1",
        "development_range": [development_first, development_last],
        "validation_range": [validation_first, validation_last],
        "development_count": development_count,
        "validation_count": validation_count,
        "development_seed_values_sha256": _canonical_sha256(
            development_values
        ),
        "validation_seed_values_sha256": _canonical_sha256(validation_values),
        "disjoint": True,
    }


def resolve_freeze_commit_marker(
    freeze_contract: Mapping[str, Any],
    *,
    current_commit: str,
    parent_commit: str,
    commit_subject: str,
) -> str:
    current = str(current_commit)
    registered = str(freeze_contract.get("freeze_commit", ""))
    if registered == current:
        return current
    if registered != FREEZE_COMMIT_SENTINEL:
        raise ValueError("current source is not the registered freeze commit")
    if str(freeze_contract.get("freeze_parent_commit", "")) != str(parent_commit):
        raise ValueError("freeze commit parent disagrees with the frozen contract")
    if str(freeze_contract.get("freeze_commit_subject", "")) != str(commit_subject):
        raise ValueError("freeze commit subject disagrees with the frozen contract")
    return current


def resolve_current_freeze_commit(
    repo_root: str | Path,
    freeze_contract: Mapping[str, Any],
    *,
    current_commit: str,
) -> str:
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
    return resolve_freeze_commit_marker(
        freeze_contract,
        current_commit=str(current_commit),
        parent_commit=parent,
        commit_subject=subject,
    )
