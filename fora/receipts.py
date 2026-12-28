"""Bind a completed portal result to the exact archived single-file solvers."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


def verified(file: Path) -> tuple[dict, dict[str, tuple[Path, bytes]]]:
    """Return only completed, manifest-backed submissions. Never infer the uploaded bytes from a folder alone."""
    result = json.loads(file.read_bytes())
    if result.get("status") != "completed":
        return result, {}
    name = file.name.removesuffix("-result.json")
    manifest = file.with_name(name + "-manifest.txt")
    upload = file.with_name(name) / "algorithms"
    if not manifest.is_file():
        raise ValueError(f"{name}: missing upload manifest")
    rows = {}
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+([a-zA-Z0-9_-]+)/solve\.py", line)
        if not match or match[2] in rows:
            raise ValueError(f"{name}: malformed or duplicate manifest entry")
        sha, slug = match.groups()
        path = upload / slug / "solve.py"
        if not path.is_file() or path.resolve() != upload.resolve() / slug / "solve.py":
            raise ValueError(f"{name}/{slug}: missing or linked solver")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"{name}/{slug}: upload manifest hash mismatch")
        rows[slug] = path, raw
    files = {f.relative_to(upload).as_posix() for f in upload.rglob("*") if f.is_file()}
    if files != {f"{slug}/solve.py" for slug in rows}:
        raise ValueError(f"{name}: unmanifested files in the uploaded package")
    problems = result.get("problems") or []
    if not rows or len(problems) != len(rows) or {p.get("slug") for p in problems} != rows.keys():
        raise ValueError(f"{name}: manifest and scored problem lists differ")
    if any(type(p.get("score")) not in (int, float) or not math.isfinite(p["score"]) for p in problems):
        raise ValueError(f"{name}: invalid problem score")
    receipt = result.get("id")
    log = file.with_name(name + ".log")
    if not receipt or (log.is_file() and receipt not in log.read_text(errors="replace")):
        raise ValueError(f"{name}: missing or mismatched receipt id")
    return result, rows
