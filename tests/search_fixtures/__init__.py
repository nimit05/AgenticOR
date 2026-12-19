"""Fixtures and helpers for the SEARCH tests (A3, A4, cut validator). Owner: SEARCH agent.

Files: knapsack_mip.py (a highspy MIP solver body following the MIP contract), cover_cuts.py (a valid
cover-inequality module), bad_cuts.py (an invalid module: sum of all x <= 1), greedy.py (a greedy solver
body whose ordering rule is evolvable), known_tiny_*.json (feasible solutions of the toy tiny instance).
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

from fora import engine, evolve_store
from fora.types import TRAIN, Case, Formulation
from tests.support import make_ctx

HERE = Path(__file__).resolve().parent
KNOWN_TINY = [str(HERE / "known_tiny_a.json"), str(HERE / "known_tiny_b.json")]


def read(name: str) -> str:
    return (HERE / name).read_text()


def diff(search: str, replace: str, note: str = "A focused change.") -> str:
    """A model reply in OpenEvolve's SEARCH/REPLACE format."""
    return f"{note}\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


def formulation(cut_families=None) -> Formulation:
    return Formulation(version=1, author="A1", problem_class="0/1 knapsack", sets="items I",
                       parameters="weight w_i, value v_i, capacity C", variables="x_i in {0,1}",
                       objective="maximize sum v_i x_i", constraints="sum w_i x_i <= C (R1)",
                       output_reconstruction="chosen = {i : x_i = 1}", requirements=[], model_kind="exact",
                       methods=[], cut_families=list(cut_families or []))


def train_cases(problem, limit: int = 2) -> list[Case]:
    return [Case(c.name, c.path, limit, kind=TRAIN) for c in problem.public]


def references(problem, solver: str, cases, ctx) -> dict:
    report = engine.evaluate(engine.compose(solver), cases, slug=problem.slug, python=ctx.python,
                             checker=problem.checker)
    return report.objectives()


class SearchCase:
    """Mixin for unittest.TestCase: a temporary folder, a fake-reply script for the worker processes and
    a dead model endpoint so nothing can reach a real model."""

    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-search-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for name, value in ((evolve_store.FAKE_ENV, None), ("FORA_LLM_BASE", "http://127.0.0.1:9/v1")):
            previous = os.environ.get(name)
            self.addCleanup(self._restore, name, previous)
            if value is not None:
                os.environ[name] = value

    @staticmethod
    def _restore(name, previous):
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous

    def script(self, replies: dict, delays=None) -> Path:
        path = self.tmp / "fake_replies.json"
        path.write_text(json.dumps({**replies, **({"_delays": delays} if delays else {})}))
        path.with_name(path.name + ".pos").unlink(missing_ok=True)  # restart the shared cursor
        os.environ[evolve_store.FAKE_ENV] = str(path)
        return path

    def ctx(self, responder=None, **budget):
        settings = {"final_testing_minutes": 0, "evolve_parallel": 1, "evolve_islands": 2, "patience": 6,
                    "validator_seconds": 20, "certify_seconds": 20, **budget}
        return make_ctx(responder, tmp=self.tmp / "run", overrides={"budget": settings})


def as_json_reply(obj) -> str:
    return "```json\n" + json.dumps(obj) + "\n```\n"
