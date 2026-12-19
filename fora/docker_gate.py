"""Release replay in the official Docker image (C5), through the official starter toolkit.
Framework Python only (imports `frontieror`). Owner: INFRA agent.

On Apple Silicon the amd64 image runs under emulation: it checks correctness (imports, crashes,
feasibility, output format), not speed.
"""

from pathlib import Path
from typing import Sequence

from fora.types import Case, Problem, Report


def available(root: Path) -> bool:
    """Docker answers and the official solver and checker images are present."""
    raise NotImplementedError


def replay(problem: Problem, source: str, cases: Sequence[Case] | None = None, *, root: Path,
           keep: Path | None = None, log=print) -> Report:
    """Run the exact composed solve.py text (no loader added) in the official python-3.14 image with the
    sandbox limits, then the published checker in its image, on `cases` (default: the public cases).
    Uses frontieror.testing.Runner(docker=True) and frontieror.tools.Tools.test(..., add_data_loader=False).
    Converts each InstanceResult to a RunResult (same statuses)."""
    raise NotImplementedError
