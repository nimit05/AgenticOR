"""FrontierOR starter entry point. Run under the starter's Python 3.14 environment."""

import os
import subprocess
import tempfile
from pathlib import Path

from frontieror.data import Problem
from frontieror.tools import Tools

ROOT = Path(__file__).resolve().parent
SLUG = "fischetti1998"


def find_algorithm(problem: Problem, tools: Tools, settings: dict) -> None:
    if problem.slug != SLUG:
        raise ValueError(f"Only {SLUG} is supported by the orienteering pilot")
    if not problem.instances:
        raise ValueError("Cannot validate a solver without instances")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "winner.py"
        cmd = [
            str(ROOT / ".venv/bin/python"),
            "experiment.py",
            "--iterations",
            str(settings["iterations"]),
            "--export",
            str(path),
        ]
        if settings.get("model"):
            cmd.extend(["--model", settings["model"]])
        env = os.environ.copy()
        env.pop("FRONTIEROR_TOKEN", None)
        run = subprocess.run(
            cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.PIPE, text=True
        )
        tools.log_file("evolution.txt", run.stdout)
        code = path.read_text()

    # The exported standalone solver already implements the four CLI arguments.
    report = tools.test(code, add_data_loader=False)
    for result in report.results:
        tools.log(
            f"{result.instance}: {result.status}, objective={result.objective}, "
            f"checker={result.checked}, {result.wall_s:.3f}s"
        )
    if not report.passed or not report.results:
        raise RuntimeError(
            "Rejected solver: "
            + "; ".join(f"{r.instance} {r.status} {r.message}" for r in report.failures)
        )
    tools.log(f"Saved {tools.save(code, add_data_loader=False)}")
