"""Problems as the portal publishes them (data/problems/<slug>/: problem.json, instances/, checker/).
Standard library only. Owner: lead."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from fora.types import PUBLIC, Case, Problem


def load(problem_dir: Path) -> Problem:
    meta = json.loads((problem_dir / "problem.json").read_text())
    index = json.loads((problem_dir / "instances" / "index.json").read_text())
    public = tuple(
        Case(name=i["name"], path=str((problem_dir / "instances" / i["file"]).resolve()),
             time_limit=int(i["time_limit_s"]), kind=PUBLIC)
        for i in sorted(index, key=lambda i: (problem_dir / "instances" / i["file"]).stat().st_size)
    )  # smallest first: the "first instance" of C1
    checker = meta.get("checker")
    return Problem(
        slug=meta["slug"], name=meta.get("name") or meta["slug"], direction=meta["objective"],
        statement=meta["description"], instance_schema=meta["instance_schema"],
        solution_schema=meta["solution_schema"], solution_json_schema=meta.get("solution_json_schema", ""),
        checker=str((problem_dir / checker).resolve()) if checker else None, public=public,
        root=str(problem_dir.resolve()),
    )


def load_all(data_dir: Path, slugs: list[str] | None = None) -> list[Problem]:
    folders = sorted(p for p in (data_dir / "problems").iterdir() if (p / "problem.json").is_file())
    problems = [load(p) for p in folders]
    if slugs:
        known = {p.slug for p in problems}
        unknown = sorted(set(slugs) - known)
        if unknown:
            raise ValueError(f"Unknown problems {unknown}; available: {sorted(known)}")
        problems = [p for p in problems if p.slug in slugs]
    return problems


def instance_stats(path: str, limit: int = 40) -> str:
    """A compact structural summary of an instance (sizes, key samples, value ranges) for prompts.
    No raw data beyond a few sample keys."""
    data = json.loads(Path(path).read_text())
    lines: list[str] = []

    def walk(value, where: str, depth: int) -> None:
        if len(lines) >= limit or depth > 4:
            return
        if isinstance(value, dict):
            keys = list(value)
            if len(keys) > 12 and depth > 0:  # a map keyed by ids; the top level always lists its fields
                lines.append(f"{where}: map with {len(keys)} keys like {keys[:3]}")
                walk(value[keys[0]], f"{where}[{keys[0]!r}]", depth + 1)
            else:
                for k in keys:
                    walk(value[k], f"{where}.{k}" if where else k, depth + 1)
        elif isinstance(value, list):
            numbers = [v for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if numbers and len(numbers) == len(value):
                lines.append(f"{where}: list of {len(value)} numbers in [{min(numbers):g}, {max(numbers):g}]")
            else:
                kinds = Counter(type(v).__name__ for v in value)
                lines.append(f"{where}: list of {len(value)} ({dict(kinds)})")
                if value:
                    walk(value[0], f"{where}[0]", depth + 1)
        else:
            lines.append(f"{where}: {type(value).__name__} = {str(value)[:60]}")

    walk(data, "", 0)
    size = Path(path).stat().st_size
    return f"{Path(path).name} ({size // 1024} KB)\n" + "\n".join(lines[:limit])
