#!/usr/bin/env python3
"""Scan the package for identifying strings and non-portable absolute paths.

Generic patterns (drive letters, ``/Users/``, Windows host names, GPU UUIDs)
are always checked.  Private identity tokens (author initials, usernames,
hostnames, IP addresses) are supplied separately so the secret values never
live inside this repository:

    python scripts/check_anonymity.py --tokens-file <path>/private_tokens.txt
    python scripts/check_anonymity.py --token <string> [--token ...]

``private_tokens.txt`` is a plain newline-separated list of forbidden
strings kept OUTSIDE the repo.  Exit status is nonzero on any hit.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TEXT_EXT = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml",
    ".cmd", ".ps1", ".sh", ".log", ".toml", ".cfg", ".ini", ".svg",
    ".vbs", ".env",
}

# Generic, non-secret patterns: absolute drive paths (incl. JSON-escaped
# ``E:\\``), POSIX user dirs, Windows host names, GPU UUIDs, RFC1918-ish
# tailnet addresses.
GENERIC_PAT = re.compile(
    r"[A-Za-z]:\\\\|[A-Za-z]:\\(?!Program)|/Users/|(?<![\w.])[A-Za-z]:/"
    r"|DESKTOP-[A-Z0-9-]+|GPU-[0-9A-Fa-f-]{20,}|100\.(6[4-9]|[7-9]\d|1[0-2]\d)\.",
    re.IGNORECASE,
)


def iter_text_files(root: Path):
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts or p.name in {"check_anonymity.py", "anonymization.json"}:
            continue
        if p.suffix.lower() in TEXT_EXT or (p.suffix == "" and p.stat().st_size < 4_000_000):
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--tokens-file", type=Path, default=None)
    ap.add_argument("--token", action="append", default=[])
    args = ap.parse_args()

    tokens = list(args.token)
    if args.tokens_file:
        tokens += [
            line.strip()
            for line in args.tokens_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    bad = []
    for p in iter_text_files(args.root):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except PermissionError:
            continue
        n = len(GENERIC_PAT.findall(txt))
        for tok in tokens:
            n += txt.lower().count(tok.lower())
        if n:
            bad.append((str(p.relative_to(args.root)).replace("\\", "/"), n))
    for f, n in bad:
        print(f"  {n:5d}  {f}")
    print(f"{len(bad)} files with residual hits")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
