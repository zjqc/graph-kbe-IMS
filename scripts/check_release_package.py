#!/usr/bin/env python3
"""Release-package hygiene and manuscript-coverage audit."""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_MANIFEST = "manifests/package_sha256.json"
REGENERATED_OUTPUT_PREFIX = "figures/generated/"
failures: list[str] = []

def fail(msg: str) -> None:
    failures.append(msg)
    print(f"[FAIL] {msg}")

def ok(msg: str) -> None:
    print(f"[PASS] {msg}")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def in_git_metadata(path: Path) -> bool:
    return ".git" in path.parts

def package_inventory(root: Path) -> dict[str, str]:
    """Return the curated inventory covered by ``package_sha256.json``.

    The manifest cannot contain its own hash.  Regenerated figure outputs are
    deliberately excluded as well: they are products of
    ``scripts/figures/build_all_figures.py``, not immutable source/evidence
    inputs.  Everything else in the release tree, including frozen artifacts,
    is inventoried by exact bytes.
    """
    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or in_git_metadata(path):
            continue
        rel = path.relative_to(root).as_posix()
        if rel == PACKAGE_MANIFEST or rel.startswith(REGENERATED_OUTPUT_PREFIX):
            continue
        if "__pycache__" in path.parts or path.suffix.lower() in {".pyc", ".pyo"}:
            continue
        entries[rel] = sha256_file(path)
    return entries

files = [p for p in ROOT.rglob("*") if p.is_file() and not in_git_metadata(p)]
rels = [p.relative_to(ROOT).as_posix() for p in files]

# A cloned GitHub working copy necessarily has local .git metadata.  That
# metadata is not part of the released file tree, so it is excluded rather than
# treated as package content.
ok("Git metadata excluded from package audit")

bad_cache = [r for r in rels if "__pycache__" in r or r.endswith(".pyc") or (r.endswith(".log") and "/" not in r)]
if bad_cache:
    fail("cache/transient files present: " + ", ".join(bad_cache[:8]))
else:
    ok("no Python caches or root-level transient logs")

process_re = re.compile(r"(?i)(handoff|old[_-]?version|implementation[_-]?plan|remediation[_-]?plan|design[_-]?notes)")
ai_re = re.compile(r"(?i)(devin|codex|claude|chatgpt|openai|copilot)")
version_re = re.compile(r"(?i)(^|[\\/._-])v\d+([\\/._-]|$)")
name_hits = [r for r in rels if process_re.search(r) or ai_re.search(r) or version_re.search(r)]
if name_hits:
    fail("process/version/AI-like file names present: " + ", ".join(name_hits[:12]))
else:
    ok("no process, handoff, AI-tool, or vN filenames")

mds = sorted(r for r in rels if r.lower().endswith(".md"))
if mds == ["README.md", "REPRODUCTION.md"]:
    ok("only README.md and REPRODUCTION.md remain as Markdown")
else:
    fail("unexpected Markdown files: " + ", ".join(mds))

scan_ext = {".py", ".json", ".jsonl", ".txt", ".md", ".csv", ".ps1", ".cmd", ".tex", ".svg"}
content_hits: list[str] = []
for p in files:
    rel = p.relative_to(ROOT).as_posix()
    if rel in {"scripts/check_release_package.py", "configs/full_state_graph_kbe_preregistration.json"}:
        continue
    try:
        if p.suffix.lower() in scan_ext and p.stat().st_size < 30_000_000:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if ai_re.search(text) or process_re.search(text):
                content_hits.append(rel)
        elif p.suffix.lower() == ".gz" and p.stat().st_size < 30_000_000:
            text = gzip.decompress(p.read_bytes()).decode("utf-8", errors="ignore")
            if ai_re.search(text) or process_re.search(text):
                content_hits.append(rel + " (gzip content)")
        elif p.suffix.lower() in {".npz", ".pt", ".zip"} and p.stat().st_size < 30_000_000:
            try:
                with zipfile.ZipFile(p) as zf:
                    names = "\n".join(zf.namelist())
                if ai_re.search(names) or process_re.search(names):
                    content_hits.append(rel + " (archive member names)")
            except zipfile.BadZipFile:
                pass
    except OSError:
        pass
if content_hits:
    fail("process/AI terms in content or compressed members: " + ", ".join(content_hits[:12]))
else:
    ok("no AI/handoff terms in text, gzip content, or archive member names")

required = [
    "scripts/verify_paper_results.py",
    "scripts/verify_followup_results.py",
    "scripts/inspect_model.py",
    "scripts/figures/build_all_figures.py",
    "scripts/iise_revision_figures.py",
    "configs/full_state_graph_kbe_preregistration.json",
    "configs/engineering_action_catalog.json",
    "configs/budgeted_engineering_action_catalog.json",
    "configs/oracle_diversity_round5.json",
    "configs/budgeted_action_ranking.json",
    "configs/bidirectional_rightsizing_round4.json",
    "configs/prospective_design.json",
    "configs/iise_revision_sensitivity.json",
    "configs/iise_revision_sensitivity_dense.json",
    "configs/iise_revision_transfer.json",
    "configs/iise_revision_followup.json",
    "configs/iise_revision_load_boundary.json",
    "artifacts/results/current/oracle_diversity_round5/confirmation/analysis/confirmation_analysis.json",
    "artifacts/results/current/budgeted_action_ranking/replication_publication_bundle/replication_verdict.json",
    "artifacts/results/current/bidirectional_rightsizing_round4/validation_results.json",
    "src/signed_graph_kbe.py",
    "artifacts/results/current/prospective_design/prospective_analysis/prospective_analysis.json",
    "artifacts/runs/main/full_state_graph_kbe/development/model_selection/selection_report.json",
    "artifacts/runs/main/full_state_graph_kbe/validation/one_look/validation_evaluation.json",
    "artifacts/runs/main/full_state_graph_kbe/validation/one_look/validation_predictions.npz",
    "artifacts/runs/iise_revision/iise-20261128-dense-gate-07b31e/collected/evidence/audit/sensitivity_summary.csv",
    "artifacts/runs/iise_revision/iise-20261125-xfer-c6c72177/collected/evidence/proposals/proposal_freeze.json",
    "artifacts/runs/iise_revision/iise-20261125-des-3ace99/collected/evidence/audit/audit.json",
    "artifacts/runs/iise_revision/iise-20261126-e1-audit-fb603d/collected/evidence/analysis/e1_summary.csv",
    "artifacts/runs/iise_revision/iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e2_summary.csv",
    "artifacts/runs/iise_revision/iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e4_throughput.csv",
    "artifacts/runs/iise_revision/iise-20261126-e2-e5-94ad12/collected/evidence/analysis/e5_wall_time_summary.csv",
    "artifacts/runs/iise_revision/iise-20261128-load-boundary-e14bba/collected/evidence/boundary/boundary_summary.json",
    "scripts/figures/figure_data/journal_figure_data.json",
    "scripts/figures/figure_data/replication_metrics_by_budget_method.csv",
    "diagnostics/graph_kbe_history_retrain",
]
missing = [r for r in required if not (ROOT / r).exists()]
if missing:
    fail("required manuscript evidence/code missing: " + ", ".join(missing))
else:
    ok("all manuscript-referenced code, configs, model evidence, and experiment evidence present")

lineage = [
    "configs/oracle_diversity.json",
    "configs/oracle_diversity_round2.json",
    "configs/oracle_diversity_round3.json",
    "configs/oracle_diversity_round4.json",
    "artifacts/results/current/oracle_diversity",
    "artifacts/results/current/oracle_diversity_round2",
    "artifacts/results/current/oracle_diversity_round3",
    "artifacts/results/current/oracle_diversity_round4",
]
missing_lineage = [r for r in lineage if not (ROOT / r).exists()]
if missing_lineage:
    fail("immutable Experiment-1 lineage dependency missing: " + ", ".join(missing_lineage))
else:
    ok("required immutable Experiment-1 protocol lineage present")

manifest_path = ROOT / PACKAGE_MANIFEST
if not manifest_path.exists():
    fail("package SHA-256 manifest missing: " + PACKAGE_MANIFEST)
else:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = manifest.get("files")
        if not isinstance(recorded, dict):
            raise ValueError("files field is not an object")
        expected = package_inventory(ROOT)
        missing_entries = sorted(r for r in recorded if not (ROOT / r).exists())
        extra_entries = sorted(set(expected) - set(recorded))
        mismatched_entries = sorted(
            r for r, h in recorded.items()
            if r in expected and expected[r] != h
        )
        count_problems = []
        if manifest.get("file_count") != len(recorded):
            count_problems.append("file_count does not equal the number of recorded entries")
        if manifest.get("file_count") != len(expected):
            count_problems.append("file_count does not equal the curated inventory size")
        if missing_entries or extra_entries or mismatched_entries or count_problems:
            details = []
            if missing_entries:
                details.append("missing: " + ", ".join(missing_entries[:8]))
            if extra_entries:
                details.append("unrecorded: " + ", ".join(extra_entries[:8]))
            if mismatched_entries:
                details.append("hash mismatch: " + ", ".join(mismatched_entries[:8]))
            details.extend(count_problems)
            fail("package SHA-256 manifest mismatch (" + "; ".join(details) + ")")
        else:
            ok("package SHA-256 manifest matches the curated repository inventory")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        fail("package SHA-256 manifest is unreadable or invalid: " + str(exc))

print(f"\n{len(failures)} release-audit failures")
if failures:
    sys.exit(1)
print("release package audit passed")
