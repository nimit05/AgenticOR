"""Run one A3 measurement in its own metered process tree, including solver and checker children."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from fora import engine, evolve_run
from fora.types import Case, Report, RunResult


def evaluate(source, cases, *, slug, python, checker, workers, limit):
    if not checker or not isinstance(checker, str):
        raise ValueError("Standalone measurement needs a published checker")
    with tempfile.TemporaryDirectory(prefix="fora-panel-") as tmp:
        path = Path(tmp)
        (path / "input.json").write_text(json.dumps({
            "source": source, "cases": [c.to_dict() for c in cases], "slug": slug, "python": str(python),
            "checker": checker, "workers": workers,
        }))
        with (path / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-B", "-m", "fora.panel_worker", tmp],
                                       cwd=evolve_run.ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                timeout = 60 + sum(2 * (c.time_limit + engine.CHECKER_TIMEOUT_S + 10) for c in cases)
                code = evolve_run._bounded_wait(process, timeout, limit)
            finally:
                if process.poll() is None:
                    evolve_run.kill_tree(process.pid)
                    process.wait()
        if code:
            raise RuntimeError(f"{slug}: panel worker exited {code}: " + (path / "worker.log").read_text()[-500:])
        rows = json.loads((path / "output.json").read_bytes())
        if [r["case"] for r in rows] != [c.name for c in cases]:
            raise ValueError("panel worker returned incomplete or misordered evidence")
        return Report([RunResult(**row) for row in rows])


def objectives(source, cases, **options):
    """Retry only absent measurements. Real failures remain explicit None entries."""
    found, todo = {}, list(cases)
    for _ in range(2):
        report = evaluate(source, todo, **options)
        found.update({row.case: row.objective if row.ok else None for row in report.results if row.measured})
        todo = [c for c in todo if c.name not in found]
        if not todo:
            return found
    raise ValueError(f"{options['slug']}: no measurement on {[c.name for c in todo]}")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    job = json.loads((folder / "input.json").read_bytes())
    job["cases"] = [Case.from_dict(c) for c in job["cases"]]
    report = engine.evaluate(**job)
    (folder / "output.json").write_text(json.dumps([r.to_dict() for r in report.results]))
