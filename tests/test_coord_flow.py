"""Coordinator workflow tests with mocked agents (no model, no Docker). Owner: COORD.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_coord*.py' -v
"""

import hashlib
import json
import re
import shutil
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, docker_gate, engine, instances, registry
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (ADV_VALIDATION, HOLD, OK, PASS, PUBLIC, REGRESSION, REVISE, STRESS, TINY, VALIDATION,
                        BudgetExceeded, Candidate, Case, Finding, Formulation, Kit, Method, Report, Requirement, Review,
                        RunResult, Strengthening)
from tests.support import make_ctx, toy_problem

BODY = "def solve(instance, time_limit_s):\n    return {'objective_value': 0.0, 'chosen': []}\n"
REAL_FINAL_STRESS = a5.final_stress  # the harness mocks it; the real-engine test runs the real one
# a4.certify's record of a family whose every generated cut was certified (fora.types.fully_checked)
CHECKED = {"kind": "sample", "instances": {"tiny_instance": {
    "status": "certified", "scope": "instance", "distinct": 2, "checked": 2, "certified": 2, "open": 0, "unchecked": 0,
    "unmapped": 0, "malformed": 0}}}


def tagged(tag: str) -> str:
    return f"# TAG:{tag}\n{BODY}"


def method(name: str, rank: int, uses_mip: bool = False) -> Method:
    return Method(name=name, family="mip" if uses_mip else "constructive", plan=f"build {name}", applies="yes",
                  resources="fits", reproducible="yes", experiment="try it", uses_mip=uses_mip, rank=rank)


def formulation(version: int = 1) -> Formulation:
    return Formulation(version=version, author="A1", problem_class="knapsack", sets="I", parameters="w, v, C",
                       variables="x_i in {0,1}", objective="max v.x", constraints="w.x <= C (R1)",
                       output_reconstruction="chosen = {i: x_i = 1}",
                       requirements=[Requirement("R1", "capacity", "constraint")], model_kind="exact",
                       methods=[method("m1", 1), method("m2", 2, uses_mip=True)], cut_families=["cover"])


def review(checkpoint: str, decision: str, *owners: str, evidence=None) -> Review:
    return Review(checkpoint, decision, "subject",
                  findings=[Finding(observation=f"{o} defect", owner=o) for o in owners],
                  feedback={o: f"fix it, {o}" for o in owners}, evidence=evidence or {})


class Harness:
    """Mocks every agent and the engine. Candidate solvers carry `# TAG:<lineage>`; `outcome(tag, case)`
    returns (status, objective) for the fake engine and `docker_ok(tag)` decides the Docker replay."""

    def __init__(self, test: unittest.TestCase, overrides: dict | None = None, real_engine: bool = False):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-coord-"))
        test.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.problem = toy_problem()
        self.ctx = make_ctx(None, tmp=self.tmp / "runs" / "toyknap" / "r1", overrides=overrides)
        self.ctx.settings.root = self.tmp
        self.ctx.memory = mock.MagicMock()
        self.order: list[tuple] = []
        self.reviews: dict[str, list] = {}
        self.outcome = lambda tag, case: (OK, 10.0)
        self.docker_ok = lambda tag: True
        self.docker_stress_ok = lambda tag: True
        self.replayed: list[list[str]] = []
        self.docker_ready = False
        self.evaluations: list[tuple[str, list[Case]]] = []
        self.gates: list[list[str]] = []
        self.count = 0
        tiny_path = self.problem.public[0].path
        self.kit = Kit(invariants=["I1: weight within capacity"], verifier="def verify(i, s):\n    return {}\n",
                       tiny=[Case("tiny-a", tiny_path, 5, TINY, expected={"feasible": True, "objective": 10})],
                       stress=[Case("stress-1", tiny_path, 5, STRESS), Case("stress-2", tiny_path, 5, STRESS)])
        self.evolved: list[Candidate] = []
        self.modules: list[Strengthening] = []
        self.applicable = False
        self.incompatible: set[str] = set()
        # A5's validation suites: ordinary (VALIDATION) and adversarial (ADV_VALIDATION), verified witnesses
        self.suite_names = {VALIDATION: ["validation-0", "validation-1", "validation-2"],
                            ADV_VALIDATION: ["adv-validation-x", "adv-validation-y"]}
        self.suite_extra: dict[str, list[Case]] = {}  # more cases a draw returns (tests of the freeze checks)
        patches = {
            (a1, "formulate"): self.formulate, (a1, "revise"): self.revise, (a1, "next_method"): self.next_method,
            (a2, "build"): self.build, (a2, "repair"): self.repair, (a2, "integrate"): self.integrate,
            (a2, "construct"): self.construct,
            (a3, "evolve"): self.evolve, (a4, "applicable"): lambda c: self.applicable,
            (a4, "research"): self.research, (a4, "certify"): self.certify,
            (a5, "prepare"): self.prepare, (a5, "disclose"): self.disclose, (a5, "final_stress"): self.final_stress,
            (a5, "draw_suite"): self.draw_suite,
            (instances, "make"): self.make,
            (docker_gate, "available"): lambda root: self.docker_ready,
            (docker_gate, "replay"): self.replay,
            (a5, "approve_release"): self.approve,
        }
        for checkpoint, name in (("C0", "review_formulation"), ("C1", "review_first_run"), ("C2", "review_baseline"),
                                 ("C3", "review_candidate"), ("V", "review_validity"), ("C5", "review_release")):
            patches[(a5, name)] = self._reviewer(checkpoint, name)
        if not real_engine:
            patches[(engine, "evaluate")] = self.evaluate
        for (module, name), fn in patches.items():
            patcher = mock.patch.object(module, name, side_effect=fn)
            self.__dict__[f"mock_{name}"] = patcher.start()
            test.addCleanup(patcher.stop)
        patcher = mock.patch.object(a6, "build", side_effect=self.a6_build)
        self.mock_a6_build = patcher.start()
        test.addCleanup(patcher.stop)

    # --- agents
    def formulate(self, problem, ctx):
        self.order.append(("formulate",))
        return formulation(1)

    def revise(self, problem, f, rev, ctx):
        self.order.append(("revise", f.version))
        return replace(f, version=f.version + 1)

    def next_method(self, f, tried):
        rest = [m for m in sorted(f.methods, key=lambda m: m.rank) if m.name not in tried]
        return rest[0] if rest else None

    def prepare(self, problem, ctx):
        self.order.append(("prepare",))
        return self.kit

    def construct(self, problem, f, ctx, *, report=None, previous=None, gate=()):
        """A2's feasible construction of the guaranteed chain (decision 3): tag "construct-<n>"."""
        self.count += 1
        self.order.append(("construct", self.count))
        return Candidate(solver=tagged(f"construct-{self.count}"), origin="A2 (construction)",
                         method="feasible construction (fallback)", parent=previous.id if previous else None)

    def final_stress(self, problem, kit, ctx, *, attempt):
        self.order.append(("final_stress", attempt))
        return [Case(f"final{attempt}-k{i}", self.variant(f"{ctx.run_dir.name}/final{attempt}-{i}"), 5, STRESS,
                     expected=self.witnessed(f"{ctx.run_dir.name}-final{attempt}-{i}")) for i in range(2)]

    def witnessed(self, tag: str, objective: float = 10.0) -> dict:
        """A checker-verified witness record (the harness's checker is mocked: objective 10 everywhere)."""
        path = self.tmp / "cases" / "witness" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"objective_value": objective, "chosen": []}))
        return {"feasible": True, "objective": None, "witness": str(path), "witness_objective": objective,
                "why": "witness accepted"}

    def draw_suite(self, problem, kit, ctx, kind, *, draw, write=True, verifier=None, knobs=None, as_kind=None,
                   label=None, prefix=None, block=None):
        self.order.append(("draw_suite", kind, draw, as_kind))
        if as_kind is not None:  # the typical case of a C5 final suite: none in the harness
            return [], {}
        suffix = "" if draw == 0 else f"-d{draw}"
        run = ctx.run_dir.name  # every run draws fresh content (the suite store rejects inputs seen in earlier runs)
        cases = [Case(f"{name}{suffix}", self.variant(f"{run}/{name}{suffix}"), 5, kind,
                      expected=self.witnessed(f"{run}-{name}{suffix}"))
                 for name in self.suite_names[kind]] + list(self.suite_extra.get(kind, []))
        return cases, {"role": "a5:" + kind, "family": "harness", "version": "v1", "draw": draw, "cases": {}}

    def variant(self, tag: str) -> str:
        """A distinct copy of the large public instance (datasets must not repeat each other's content)."""
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        data["capacity"] += 1 + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % 1_000_003
        path = self.tmp / "cases" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return str(path)

    def a6_build(self, problem, ctx, *, out_dir, seed, incumbent=None, spec=None, existing=None):
        self.order.append(("a6_build", bool(incumbent)))
        train = [Case(f"train-{i}", self.variant(f"train-{i}"), 5, "train") for i in range(2)]
        adversarial = {"train": [Case("adv-train-x", self.variant("adv-train-x"), 5, "train", expected={"feasible": True})],
                       "twins": [Case("adv-twin-x", self.variant("adv-twin-x"), 5, "train", expected={"feasible": True})],
                       "validation": [], "rows": [{}, {}], "minutes": 0.1, "calls": 1}
        return {"spec": None, "generator": "", "train": train, "holdout": [], "validation": [],
                "adversarial": adversarial, "records": {}, "seconds": 1.0}

    def disclose(self, problem, kit, names, ctx, pool=()):
        self.order.append(("disclose", tuple(names)))
        moved = [replace(c, kind=REGRESSION) for c in kit.stress if c.name in names]
        fresh = [Case(f"{c.name}-fresh", c.path, c.time_limit, STRESS) for c in kit.stress if c.name in names]
        return replace(kit, stress=[c for c in kit.stress if c.name not in names] + fresh,
                       regression=kit.regression + moved)

    def build(self, problem, f, m, ctx, gate=()):
        self.gates.append([c.name for c in gate])
        self.count += 1
        self.order.append(("build", m.name, f.version))
        return Candidate(solver=tagged(f"{m.name}b{self.count}"), origin="A2", method=m.name,
                         formulation_version=f.version, uses_mip=m.uses_mip)

    def repair(self, problem, f, cand, rev, ctx, report=None, gate=()):
        self.gates.append([c.name for c in gate])
        self.count += 1
        self.order.append(("repair", f.version, report))
        tag = re.search(r"# TAG:(\S+)", cand.solver).group(1)
        return replace(cand, solver=tagged(f"{tag}r{self.count}"), parent=cand.id, formulation_version=f.version)

    def integrate(self, problem, solver, module_code, ctx):
        self.order.append(("integrate", solver.origin))
        if solver.origin in self.incompatible:
            return None, "variable names differ from the module's"
        return replace(solver, origin="A2+A4", strengthening=module_code, parent=solver.id), "compatible"

    def evolve(self, problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3):
        self.order.append(("evolve", iterations, tuple(sorted(refs)), tuple(c.name for c in train)))
        if isinstance(self.evolved, Exception):
            raise self.evolved
        return list(self.evolved)

    def research(self, problem, f, baseline, train, refs, known, ctx, *, out_dir, iterations, top=2):
        self.order.append(("research", iterations, tuple(sorted(known))))
        return list(self.modules)

    def certify(self, problem, baseline, module, cases, known, ctx):
        self.order.append(("certify", tuple(c.name for c in cases)))
        return replace(module, admission={f: {"status": "certified", "instances": 2, "checks": CHECKED}
                                          for f in module.families})

    def make(self, problem, ctx, *, role, purpose, kind, scales, out_dir, seed, repairs=2):
        self.order.append(("make", role, kind))
        return [Case(f"{kind}-{i}", problem.public[-1].path, 5, kind) for i, _ in enumerate(scales)]

    def _reviewer(self, checkpoint, name):
        def fn(*args, **kw):
            self.order.append((name,))
            queue = self.reviews.get(checkpoint) or []
            item = queue.pop(0) if queue else PASS
            return review(checkpoint, item) if isinstance(item, str) else item
        return fn

    def approve(self, *args, **kw):
        """C5's independent approval (a5.approve_release), mocked like the other reviews here: bound to the bytes
        it is shown (the coordinator checks the named hash). tests/test_paired.py exercises the real one."""
        self.order.append(("approve_release",))
        queue = self.reviews.get("C5A") or []
        item = queue.pop(0) if queue else PASS
        if isinstance(item, str):
            return Review("C5A", item, "subject", evidence={"approval": {"sha256": kw.get("sha256")}})
        return item

    # --- engine and Docker
    def evaluate(self, source, cases, *, slug, python, checker, workers=2, keep=None):
        tag = "+".join(re.findall(r"# TAG:(\S+)", source))
        self.evaluations.append((tag, list(cases)))
        rows = []
        for c in cases:
            status, objective = self.outcome(tag, c)
            rows.append(RunResult(case=c.name, kind=c.kind, status=status,
                                  message="feasible" if status == OK else f"Infeasible: weight {len(c.name)} exceeds 10",
                                  objective=objective if status == OK else None, claimed=objective, seconds=0.2,
                                  limit=c.time_limit, solution=str(keep / f"{c.name}.json") if keep and status == OK else None,
                                  peak_mb=40.0, checked=True))
        return Report(rows)

    def replay(self, problem, source, cases=None, *, root, keep=None, log=print):
        tag = "+".join(re.findall(r"# TAG:(\S+)", source))
        cases = list(cases or problem.public)
        self.replayed.append([c.name for c in cases])
        rows = []
        for c in cases:
            ok = self.docker_ok(tag) if c.kind == PUBLIC else self.docker_stress_ok(tag)
            rows.append(RunResult(case=c.name, kind=c.kind, status=OK if ok else "crash",
                                  message="feasible" if ok else "ImportError in the image", objective=10.0 if ok else None,
                                  claimed=10.0, seconds=1.0, limit=c.time_limit))
        return Report(rows)

    # --- helpers
    def state(self) -> dict:
        return json.loads((self.ctx.run_dir / "state.json").read_text())

    def names(self) -> list[str]:
        return [o[0] for o in self.order]

    def history(self, event: str) -> list[dict]:
        return [h for h in self.state()["history"] if h["event"] == event]

    def released_source(self) -> str:
        return (self.tmp / "algorithms" / "toyknap" / "solve.py").read_text()


class BaselineTests(unittest.TestCase):
    def test_happy_path_freezes_and_releases(self):
        h = Harness(self)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        self.assertTrue(state["incumbent"]["released"])
        self.assertEqual(state["baseline"]["id"], state["incumbent"]["id"])
        self.assertIn("# TAG:m1b1", h.released_source())
        self.assertTrue((h.ctx.run_dir / "release" / "release.json").is_file())
        self.assertTrue((h.ctx.run_dir / "release" / "docker.json").is_file())
        self.assertTrue((h.ctx.run_dir / "reviews" / "C0-1.json").is_file())
        self.assertTrue((h.ctx.run_dir / "a1" / "feedback-C1-1.json").is_file())  # C1 report reaches A1 on PASS
        self.assertTrue((h.ctx.run_dir / "a2" / "feedback-C1-1.json").is_file())
        # C1: first public case + tiny; C2 adds every public and stress case
        c1, c2 = h.evaluations[0][1], h.evaluations[1][1]
        self.assertEqual([c.name for c in c1], [h.problem.public[0].name, "tiny-a"])
        self.assertEqual({c.kind for c in c2}, {PUBLIC, TINY, STRESS})
        self.assertEqual(state["clock"]["phase_started"], None)

    def test_release_replays_a_fresh_stress_sample_in_docker(self):
        h = Harness(self, overrides={"run": {"docker": True, "docker_stress": 1}})
        h.docker_ready = True
        h.docker_stress_ok = lambda tag: "r" in tag  # the first build crashes on the sealed sample in the image
        state = coordinator.baseline_phase(h.problem, h.ctx)
        first, second = h.replayed[0], h.replayed[1]
        self.assertEqual(first[:len(h.problem.public)], [c.name for c in h.problem.public])
        self.assertEqual(len(first), len(h.problem.public) + 1)
        self.assertTrue(first[-1].startswith("final1-") and second[-1].startswith("final2-"))  # fresh per attempt
        self.assertFalse(state["releases"][0]["passed"])
        self.assertIn("sealed stress case", state["releases"][0]["why"])
        self.assertNotIn(first[-1], state["releases"][0]["why"])  # the sealed name stays out of the record
        self.assertEqual(state["status"], "released")  # A2's repair passes the next C5
        self.assertEqual(state["release"]["docker"]["stress"]["cases"], 1)
        c5 = [cases for tag, cases in h.evaluations if any(c.name.startswith("final") for c in cases)]
        self.assertTrue(c5 and all(not {"stress-1", "stress-2"} & {c.name for c in cases} for cases in c5))
        self.assertEqual([e["attempt"] for e in state["datasets"]["stress_c5"]], [1, 2])

    def test_c0_revise_loop(self):
        h = Harness(self)
        h.reviews["C0"] = [REVISE, REVISE, PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual([o for o in h.order if o[0] == "revise"], [("revise", 1), ("revise", 2)])
        self.assertEqual(state["formulation"]["version"], 3)
        self.assertEqual(state["formulation"]["c0"], PASS)
        self.assertEqual(("build", "m1", 3), next(o for o in h.order if o[0] == "build"))

    def test_c0_bounded_then_proceeds_with_open_points(self):
        h = Harness(self, overrides={"budget": {"formulation_revisions": 2}})
        h.reviews["C0"] = [REVISE, REVISE, REVISE]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(h.names().count("revise"), 2)
        self.assertEqual(state["formulation"]["c0"], REVISE)
        self.assertTrue(state["formulation"]["untested"])
        self.assertTrue(h.history("revisions exhausted"))
        self.assertEqual(state["status"], "released")

    def test_c0_hold_carries_assumption(self):
        h = Harness(self)
        hold = review("C0", HOLD)
        hold.untested.append("rounding of weights")
        h.reviews["C0"] = [hold]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(h.names().count("revise"), 0)
        self.assertEqual(state["formulation"]["c0"], HOLD)
        self.assertIn("rounding of weights", state["formulation"]["untested"])

    def test_literature_stage_is_recorded(self):
        from fora import dossier

        h = Harness(self)
        plain = h.formulate

        def formulate(problem, ctx):  # A1's literature stage writes its dossier before the formulation
            dossier.save(ctx.run_dir, {"entries": [{"id": "L1", "title": "T", "status": "verified"}],
                                       "source": {"status": "found", "id": "L1", "doi": "10.1/x"}})
            return plain(problem, ctx)

        h.mock_formulate.side_effect = formulate
        state = coordinator.baseline_phase(h.problem, h.ctx)
        events = [e for e in state["history"] if e["stage"] == "A1" and e["event"] == "literature"]
        self.assertEqual(len(events), 1)
        self.assertIn("source paper found: 10.1/x; 1/1 references verified", events[0]["why"])

    def test_c1_code_defect_goes_to_a2(self):
        h = Harness(self)
        h.reviews["C1"] = [review("C1", REVISE, "A2"), PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(h.names().count("repair"), 1)
        self.assertEqual(h.names().count("revise"), 0)
        self.assertEqual(h.names().count("build"), 1)
        self.assertEqual(state["status"], "released")
        self.assertIn("r2", h.released_source())  # the repaired candidate was frozen

    def test_c1_routes_by_finding_owner_not_by_feedback_keys(self):
        # A5 writes feedback for both A1 and A2 at every C1; only the confirmed findings decide the routing.
        h = Harness(self)
        code_defect = review("C1", REVISE, "A2")
        code_defect.feedback["A1"] = "No defect is attributed to you by this review."
        hypothesis = Finding(observation="R1 may be misread", owner="A1", confirmed=False)
        code_defect.findings.append(hypothesis)
        h.reviews["C1"] = [code_defect, PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(h.names().count("revise"), 0)
        self.assertEqual(h.names().count("repair"), 1)
        self.assertEqual(state["formulation"]["version"], 1)
        self.assertEqual(h.history("review")[1]["owners"], ["A2"])

    def test_reproduced_counterexample_becomes_a_regression_case(self):
        h = Harness(self)
        witness = h.ctx.run_dir / "cases" / "regression" / "C1-1_w1.json"
        witness.parent.mkdir(parents=True, exist_ok=True)
        witness.write_text(Path(h.problem.public[0].path).read_text())
        case = Case("C1-1_w1", str(witness), 5, TINY, expected={"feasible": True, "objective": 10.0})
        h.reviews["C1"] = [review("C1", REVISE, "A2", evidence={"regression_cases": [case.to_dict()]}), PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["kit"]["regression"], ["C1-1_w1"])
        c1_again = [cases for tag, cases in h.evaluations][1]
        self.assertIn("C1-1_w1", [c.name for c in c1_again])  # the repair is retested on it
        self.assertEqual(next(c for c in c1_again if c.name == "C1-1_w1").kind, REGRESSION)

    def test_c1_model_defect_goes_to_a1_then_rebuild(self):
        h = Harness(self)
        h.reviews["C1"] = [review("C1", REVISE, "A1"), PASS]
        coordinator.baseline_phase(h.problem, h.ctx)
        names = h.names()
        self.assertEqual(names.count("revise"), 1)
        self.assertEqual(names.count("repair"), 0)
        builds = [o for o in h.order if o[0] == "build"]
        self.assertEqual(builds, [("build", "m1", 1), ("build", "m1", 2)])
        # the corrected model is reviewed (C0) before A2 rebuilds
        i = names.index("revise")
        self.assertEqual(names[i + 1], "review_formulation")
        self.assertEqual(names[i + 2], "build")

    def test_c1_both_owners_model_first(self):
        h = Harness(self)
        h.reviews["C1"] = [review("C1", REVISE, "A1", "A2"), PASS]
        coordinator.baseline_phase(h.problem, h.ctx)
        names = h.names()
        i = names.index("revise")
        self.assertEqual(names[i:i + 3], ["revise", "review_formulation", "repair"])
        repair = next(o for o in h.order if o[0] == "repair")
        self.assertEqual(repair[1], 2)  # A2 repairs against the corrected formulation v2

    def test_same_failure_back_to_model_then_next_method(self):
        h = Harness(self, overrides={"budget": {"same_failure_limit": 2, "repairs": 3}})
        first = h.problem.public[0].name
        h.outcome = lambda tag, c: ("infeasible", None) if tag.startswith("m1") and c.name == first else (OK, 10.0)
        h.reviews["C1"] = [review("C1", REVISE, "A2") for _ in range(4)] + [PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        builds = [o[1] for o in h.order if o[0] == "build"]
        self.assertEqual(builds, ["m1", "m1", "m2"])  # fresh build from the reviewed model, then the next method
        self.assertEqual(h.names().count("repair"), 2)
        self.assertTrue(h.history("back to the reviewed model"))
        self.assertTrue(h.history("switch"))
        self.assertEqual(state["methods"]["tried"], ["m1", "m2"])
        self.assertIn("# TAG:m2", h.released_source())

    def test_c2_disclosed_stress_becomes_regression(self):
        h = Harness(self)
        h.outcome = lambda tag, c: ("timeout", None) if c.name == "stress-1" and "r" not in tag else (OK, 10.0)
        h.reviews["C2"] = [review("C2", REVISE, "A2", evidence={"disclosed": ["stress-1"], "stress_results": "x"}), PASS]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertIn(("disclose", ("stress-1",)), h.order)
        repair = next(o for o in h.order if o[0] == "repair")
        rows = repair[2].results
        self.assertNotIn(STRESS, {r.kind for r in rows})  # undisclosed stress never reaches A2
        self.assertIn(("stress-1", REGRESSION), {(r.case, r.kind) for r in rows})
        self.assertNotIn("stress-2", {r.case for r in rows})
        kit = json.loads((h.ctx.run_dir / coordinator.KIT).read_text())
        self.assertEqual([c["name"] for c in kit["regression"]], ["stress-1"])
        self.assertIn("stress-1-fresh", [c["name"] for c in kit["stress"]])
        self.assertEqual(state["kit"]["regression"], ["stress-1"])
        last_c2 = next(cases for _, cases in reversed(h.evaluations)  # C2 runs the sealed stress set
                       if any(c.kind == STRESS and c.name.startswith("stress-") for c in cases))
        self.assertIn("stress-1", {c.name for c in last_c2 if c.kind == REGRESSION})
        self.assertEqual(state["status"], "released")

    def test_c2_hold_without_owner_ends_with_a_flagged_fallback_never_unresolved(self):
        """Decision 3: no verified baseline, but the held candidates pass the public cases: the best of them is the
        registry's fallback (never eligible, flagged, its open issues listed); the status is never "unresolved"."""
        h = Harness(self)
        h.reviews["C2"] = [HOLD, HOLD]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "fallback")
        self.assertEqual(len(state["held"]), 2)
        self.assertIsNone(state["incumbent"])
        self.assertFalse((h.tmp / "algorithms" / "toyknap" / "solve.py").exists())  # nothing published
        self.assertIn("no method produced a verified baseline", state["unresolved"][0])
        chosen = state["fallback"]
        self.assertEqual(chosen["tier"], "fallback")
        self.assertIn(chosen["candidate"], {e["id"] for e in state["held"]})
        key = registry.key_of(h.problem, h.ctx.settings)
        view = registry.view(h.ctx.settings, key)
        self.assertIsNone(view["incumbent"])
        self.assertNotIn(chosen["sha256"], view["eligible"])
        designated = registry.fallback(h.ctx.settings, key)
        self.assertEqual((designated["sha256"], designated["tier"]), (chosen["sha256"], "fallback"))
        self.assertTrue(designated["unresolved"])  # e.g. no Docker replay of its public cases
        self.assertEqual(state["decisions"][-1]["kind"], "fallback")
        self.assertIsNone(coordinator._Run(h.problem, h.ctx).needs_solver())  # nothing new: no second ranking

    def test_baseline_release_failure_goes_back_to_a2(self):
        h = Harness(self, overrides={"run": {"docker": True}})
        h.docker_ready = True
        h.docker_ok = lambda tag: "r" in tag  # the first build crashes in the image, the repair works
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(h.names().count("repair"), 1)
        self.assertEqual(state["status"], "released")
        self.assertEqual([r["passed"] for r in state["releases"]], [False, True])
        self.assertEqual(state["release"]["docker"]["status"], "pass")

    def test_budget_reserve_stops_development_and_the_chain_still_gives_a_solver(self):
        h = Harness(self)
        h.ctx.budget.deadline = time.time() + 30  # less than final_testing_minutes: no development time
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertIn("budget", state["unresolved"][0])
        self.assertEqual(h.names().count("build"), 1)
        self.assertFalse([cases for _, cases in h.evaluations if any(c.kind == TINY for c in cases)])  # no C1 or C2
        # decision 3: the [fallback] reserve keeps a window: the one runnable build is ranked and designated
        self.assertEqual(state["status"], "fallback")
        self.assertEqual(state["fallback"]["source"], "run")

    def test_role_budget_exhausted_during_repair(self):
        h = Harness(self)
        h.reviews["C1"] = [review("C1", REVISE, "A2")]
        h.mock_repair.side_effect = BudgetExceeded("a2: 16 model calls used")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "fallback")  # the first build, held at C1, is the flagged fallback
        self.assertTrue(h.history("stop"))
        self.assertEqual(state["fallback"]["tier"], "fallback")

    def test_a5_records_are_kept_and_bound(self):
        h = Harness(self)
        folder = h.ctx.run_dir / "reviews"

        def a5_writes(*args, **kw):  # like A5: reserve the next free record, write it, return the review
            folder.mkdir(parents=True, exist_ok=True)
            n = 1 + len([p for p in folder.glob("C1-*.json") if ".binding" not in p.name])
            rev = review("C1", PASS)
            rev.evidence["by"] = "A5"
            (folder / f"C1-{n}.json").write_text(json.dumps(rev.to_dict()))
            return rev

        (folder).mkdir(parents=True)
        (folder / "C1-1.json").write_text("")  # a record A5 reserved earlier and never finished
        h.mock_review_first_run.side_effect = a5_writes
        state = coordinator.baseline_phase(h.problem, h.ctx)
        record = json.loads((folder / "C1-2.json").read_text())
        self.assertEqual(record["evidence"], {"by": "A5"})  # A5's record, not overwritten
        binding = json.loads((folder / "C1-2.binding.json").read_text())
        self.assertEqual(binding["record"], "reviews/C1-2.json")
        self.assertEqual(binding["author"], "A2")
        self.assertTrue(binding["same_model"])  # fora.toml uses one model order for every role
        self.assertEqual(next(e for e in state["history"] if e["stage"] == "C1")["record"], "reviews/C1-2.json")
        self.assertEqual(state["release"]["review_record"], "reviews/C5-1.json")  # written by the coordinator
        c0 = json.loads((folder / "C0-1.binding.json").read_text())
        self.assertEqual(c0["formulation_version"], 1)  # the version under review (none was reviewed before)

    def test_review_error_becomes_hold(self):
        h = Harness(self)
        h.mock_review_first_run.side_effect = RuntimeError("model down")
        state = coordinator.baseline_phase(h.problem, h.ctx)
        c1 = json.loads((h.ctx.run_dir / "reviews" / "C1-1.json").read_text())
        self.assertEqual(c1["decision"], HOLD)
        self.assertEqual(state["status"], "released")  # C1 HOLD continues to C2, which passed


class ImproveTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness(self)
        state = coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.assertEqual(state["status"], "released")
        self.base_id = state["incumbent"]["id"]
        self.base_source = self.h.released_source()
        self.h.order.clear()
        self.h.evaluations.clear()

    def h_candidate(self, tag="H1"):
        return Candidate(solver=tagged(tag), origin="A3", method="m1", parent=self.base_id)

    def better(self, *tags, value=12.0):
        return lambda tag, c: (OK, value) if any(tag.startswith(t) for t in tags) else (OK, 10.0)

    def test_references_and_data_separation(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        coordinator.improve_phase(h.problem, h.ctx)
        self.assertIn(("a6_build", True), h.order)  # A6 challenges the incumbent (run outcomes only)
        evolve = next(o for o in h.order if o[0] == "evolve")
        self.assertEqual(evolve[1], 26)  # A4 not applicable: A3 gets its iterations
        self.assertFalse(any(n.startswith("validation") for n in evolve[2] + evolve[3]))
        self.assertFalse(any(n.startswith("stress") for n in evolve[2] + evolve[3]))
        self.assertIn("adv-train-x", evolve[3])  # an adversarial defeat is training evidence
        self.assertIn("adv-twin-x", evolve[3])  # so is its twin: a new seed of a failed template is a repair test
        self.assertNotIn("adv-validation-x", evolve[2] + evolve[3])  # A5's adversarial validation stays sealed
        state = h.state()
        # the suites' references are their verified witness objectives, fixed before any contender runs them:
        # the frozen baseline's reference run does not include them
        self.assertEqual(state["references"]["validation-0"], 10.0)
        reference_run = next(cases for tag, cases in h.evaluations if any(c.name == "train-0" for c in cases))
        self.assertFalse({c.kind for c in reference_run} & {VALIDATION, ADV_VALIDATION})
        compare = [cases for tag, cases in h.evaluations][1:]
        sealed = {c.name for c in h.kit.stress}
        # the sealed C2 set joins the head-to-head as a feasibility gate (coordinator only); no other stress case
        self.assertTrue(all({c.name for c in cases if c.kind == STRESS} <= sealed for cases in compare))
        self.assertTrue(any(sealed & {c.name for c in cases} for cases in compare))
        shared = (h.ctx.run_dir / "comparison.json").read_text()
        self.assertFalse(any(name in shared for name in sealed))  # sealed names stay out of shared records
        datasets = state["datasets"]
        self.assertEqual(datasets["train"]["cases"], ["train-0", "train-1", "adv-train-x", "adv-twin-x"])
        self.assertEqual(datasets["validation"]["cases"], ["validation-0", "validation-1", "validation-2"])
        self.assertEqual(datasets["adversarial_validation"]["cases"], ["adv-validation-x", "adv-validation-y"])
        self.assertEqual(datasets["adversarial"]["kept"], ["adv-train-x"])
        groups = [set(datasets[k]["sha256"].values()) for k in ("train", "validation", "adversarial_validation", "stress_c2")]
        self.assertFalse(any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]))
        self.assertTrue((h.ctx.run_dir / "coverage.json").is_file())

    def test_duplicate_generated_case_is_dropped(self):
        h = self.h
        build = h.a6_build

        def duplicated(*args, **kw):
            built = build(*args, **kw)
            built["validation"].append(replace(built["train"][0], name="validation-copy", kind="validation"))
            return built

        h.mock_a6_build.side_effect = duplicated
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertNotIn("validation-copy", state["datasets"]["validation"]["cases"])
        self.assertEqual(state["datasets"]["overlaps_dropped"], ["validation-copy"])

    def test_rejected_candidate_never_replaces_incumbent(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        h.outcome = self.better("H1")
        h.reviews["C3"] = [review("C3", REVISE, "A3")]
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertEqual(h.released_source(), self.base_source)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertIsNone(comparison["winner"])
        self.assertEqual(comparison["decisions"][0]["decision"], "rejected")
        self.assertIn("A5 C3 REVISE", comparison["decisions"][0]["why"])
        experiments = [c.args for c in h.ctx.memory.add.call_args_list if c.args[0] == "experiments"]
        self.assertTrue(any(r[1].get("decision") == "rejected" for r in experiments))

    def test_non_improving_candidate_is_not_reviewed(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        state = coordinator.improve_phase(h.problem, h.ctx)  # same objectives as the baseline
        self.assertNotIn("review_candidate", h.names())
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertIn("no reproducible gain", comparison["decisions"][0]["why"])

    def test_blocked_candidate_is_not_reviewed(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        first = h.problem.public[0].name
        h.outcome = lambda tag, c: ("crash", None) if tag == "H1" and c.name == first else (
            (OK, 12.0) if tag == "H1" else (OK, 10.0))
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertNotIn("review_candidate", h.names())
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertIn("failed public cases", comparison["decisions"][0]["why"])

    def test_a_generated_case_without_a_verified_witness_never_reaches_the_comparison(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        # A5's draw also returns a case without a verified witness: the suite store drops it, so a crash there
        # can neither block nor score (an unwitnessed generated case is never a scored case)
        h.suite_extra[VALIDATION] = [Case("validation-nowit", h.variant("validation-nowit"), 5, VALIDATION)]
        h.outcome = lambda tag, c: ("crash", None) if c.name == "validation-nowit" else ((OK, 12.0) if tag == "H1" else (OK, 10.0))
        state = coordinator.improve_phase(h.problem, h.ctx)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertNotIn("validation-nowit", [c["name"] for c in comparison["cases"]])
        rows = {r["variant"]: r for r in comparison["rows"]}
        self.assertEqual(rows["H"]["blockers"], [])
        self.assertEqual(state["incumbent"]["origin"], "A3")
        # a crash on a witnessed (known feasible) adversarial validation case still blocks
        h2 = Harness(self)
        coordinator.baseline_phase(h2.problem, h2.ctx)
        h2.evolved = [self.h_candidate()]
        h2.outcome = lambda tag, c: ("crash", None) if c.name == "adv-validation-x" and tag == "H1" else (
            (OK, 12.0) if tag == "H1" else (OK, 10.0))
        coordinator.improve_phase(h2.problem, h2.ctx)
        rows = {r["variant"]: r for r in json.loads((h2.ctx.run_dir / "comparison.json").read_text())["rows"]}
        self.assertIn("missing outputs ['adv-validation-x']", "; ".join(rows["H"]["blockers"]))

    def test_improving_candidate_promoted_and_released(self):
        h = self.h
        h.evolved = [self.h_candidate()]
        h.outcome = self.better("H1")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["origin"], "A3")
        self.assertTrue(state["incumbent"]["released"])
        self.assertEqual(state["verified"][-1]["id"], self.base_id)
        self.assertIn("# TAG:H1", h.released_source())
        self.assertEqual(state["status"], "released")
        self.assertTrue((h.ctx.run_dir / "reviews" / "C3-1.json").is_file())

    def test_four_way_with_admitted_module_and_incompatible_hc(self):
        h = self.h
        h.applicable = True
        h.evolved = [self.h_candidate()]
        h.modules = [Strengthening(code="# TAG:cuts\ndef separate(instance, point, round_index):\n    return []\n",
                                   families=["cover"], arguments={"cover": "standard cover argument"})]
        h.reviews["V"] = [Review("C4", PASS, "family cover", evidence={"verdict": {  # issue 15: a bare PASS is no proof
            "verdict": "sound", "covered": True, "assumptions": ["0/1 variables"], "gaps": []}})]
        h.incompatible = {"A3"}
        h.outcome = self.better("m1b1+cuts", value=11.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        rows = {r["variant"]: r for r in comparison["rows"]}
        self.assertEqual(set(rows), {"B", "H", "C", "HC"})
        self.assertIsNone(rows["C"]["skipped"])
        self.assertIn("incompatible", rows["HC"]["skipped"])
        self.assertIn("variable names differ", rows["HC"]["skipped"])
        self.assertEqual(comparison["winner"], state["incumbent"]["id"])
        self.assertEqual(state["incumbent"]["origin"], "A2+A4")
        self.assertTrue((h.ctx.run_dir / "reviews" / "C4-1.json").is_file())  # C4: it carries an A4 module
        research = next(o for o in h.order if o[0] == "research")
        self.assertFalse(any(n.startswith("validation") for n in research[2]))

    def test_open_family_needs_a5_proof(self):
        h = self.h
        h.applicable = True
        h.modules = [Strengthening(code="# TAG:cuts\ndef separate(instance, point, round_index):\n    return []\n",
                                   families=["cover"], arguments={"cover": "a sketch"})]
        h.mock_certify.side_effect = lambda p, b, m, cases, known, ctx: replace(
            m, admission={"cover": {"status": "open", "checks": CHECKED}})
        h.reviews["V"] = [HOLD]
        h.outcome = self.better("m1b1+cuts")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertIn("review_validity", h.names())
        self.assertEqual(state["hypotheses"][0]["families"], {"cover": "open"})
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        rows = {r["variant"]: r for r in comparison["rows"]}
        self.assertEqual(rows["C"]["skipped"], "no admitted A4 module")
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        maths = [c.args[1] for c in h.ctx.memory.add.call_args_list if c.args[0] == "mathematics"]
        self.assertTrue(maths and maths[0]["conjecture"])

    def test_release_reverts_on_docker_failure(self):
        h = self.h
        h.ctx.settings.run["docker"] = True
        h.docker_ready = True
        h.docker_ok = lambda tag: not tag.startswith("H1")
        h.evolved = [self.h_candidate()]
        h.outcome = self.better("H1")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertTrue(state["incumbent"]["released"])
        self.assertEqual(h.released_source(), self.base_source)
        self.assertTrue(h.history("reverted"))
        self.assertFalse(state["releases"][-1]["passed"])
        self.assertEqual(state["releases"][-1]["docker"]["status"], "fail")
        self.assertEqual(state["verified"], [])

    def test_budget_exhaustion_stops_generation_and_keeps_incumbent(self):
        h = self.h
        h.ctx.budget.deadline = time.time() + 60  # inside the C5 reserve
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertNotIn("evolve", h.names())
        self.assertNotIn("a6_build", h.names())
        self.assertTrue(h.history("stop"))
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertTrue(state["incumbent"]["released"])
        self.assertEqual(state["status"], "released")

    def test_search_budget_error_is_recorded_and_incumbent_kept(self):
        h = self.h
        h.evolved = BudgetExceeded("a3: 40 model calls used")
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertTrue(any(e["stage"] == "A3" and e["event"] == "budget" for e in state["history"]))
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertIn("A3 found no candidate", {r["variant"]: r for r in comparison["rows"]}["H"]["skipped"])

    def test_no_solver_at_all_makes_the_chain_build_a_feasible_construction(self):
        """Decision 3: nothing exists to improve and no candidate was ever built: the chain asks A2 for a simple
        feasible construction from the reviewed formulation and designates it."""
        h = Harness(self)
        h.ctx.settings.extra["sections"]["fallback"] = {"reserve_minutes": 1, "calls": 2}
        coordinator.save_state(h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        (h.ctx.run_dir / coordinator.FORMULATION).write_text(json.dumps(formulation().to_dict()))
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertIn("no verified baseline to improve", state["unresolved"])
        self.assertEqual(h.names().count("construct"), 1)
        self.assertEqual((state["status"], state["fallback"]["source"]), ("fallback", "construction"))
        self.assertEqual(registry.fallback(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings))["sha256"],
                         state["fallback"]["sha256"])

    def test_constructions_are_repaired_until_one_passes_the_public_cases(self):
        h = Harness(self)
        h.ctx.settings.extra["sections"]["fallback"] = {"reserve_minutes": 1, "calls": 3}
        coordinator.save_state(h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        (h.ctx.run_dir / coordinator.FORMULATION).write_text(json.dumps(formulation().to_dict()))
        h.outcome = lambda tag, c: ("infeasible", None) if tag == "construct-1" and c.kind == PUBLIC else (OK, 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual([o for o in h.order if o[0] == "construct"], [("construct", 1), ("construct", 2)])
        self.assertEqual(state["fallback"]["tier"], "fallback")
        self.assertEqual(state["fallback"]["ranking"][-1]["tier"], "last-resort")  # construct-1 fails a public case

    def test_last_resort_when_nothing_passes_the_public_cases(self):
        h = Harness(self)
        h.ctx.settings.extra["sections"]["fallback"] = {"reserve_minutes": 1, "calls": 2}
        coordinator.save_state(h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        (h.ctx.run_dir / coordinator.FORMULATION).write_text(json.dumps(formulation().to_dict()))
        h.outcome = lambda tag, c: ("infeasible", None) if c.kind == PUBLIC else (OK, 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "last-resort")
        designated = registry.fallback(h.ctx.settings, registry.key_of(h.problem, h.ctx.settings))
        self.assertEqual(designated["tier"], "last-resort")
        self.assertTrue(any("fails public case" in u for u in designated["unresolved"]))


class RealEngineTest(unittest.TestCase):
    """The baseline phase with the real evaluation engine on the toy fixture (agents mocked)."""

    SOLVER = (
        "# TAG:greedy\n"
        "def solve(instance, time_limit_s):\n"
        "    items = sorted(instance['items'], key=lambda it: -it['value'] / max(it['weight'], 1))\n"
        "    room, chosen, value = instance['capacity'], [], 0\n"
        "    for it in items:\n"
        "        if it['weight'] <= room:\n"
        "            room -= it['weight']\n"
        "            chosen.append(it['id'])\n"
        "            value += it['value']\n"
        "    return {'objective_value': float(value), 'chosen': chosen}\n"
    )

    GENERATOR = (
        "import random\n"
        "SIZE_MAX = 2.0\n"
        "def generate(seed, knobs):\n"
        "    rng = random.Random(seed)\n"
        "    n = max(4, round(20 * knobs['size']))\n"
        "    items = [{'id': i, 'weight': rng.randint(8, 40), 'value': rng.randint(12, 99)} for i in range(n)]\n"
        "    capacity = sum(it['weight'] for it in items) // 2\n"
        "    return {'instance': {'capacity': capacity, 'items': items},\n"
        "            'witness': {'objective_value': 0.0, 'chosen': []}, 'measures': {'items': n}}\n"
    )

    def test_baseline_with_real_engine(self):
        h = Harness(self, real_engine=True)
        h.mock_build.side_effect = lambda p, f, m, ctx, gate=(): Candidate(solver=self.SOLVER, origin="A2", method=m.name)
        h.mock_final_stress.side_effect = REAL_FINAL_STRESS
        h.kit = replace(h.kit, stress=[replace(c, time_limit=5) for c in h.kit.stress], generator=self.GENERATOR)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released", state["history"][-3:])
        self.assertEqual(set(state["release"]["public"]), {c.name for c in h.problem.public})
        self.assertTrue(all(isinstance(v, float) for v in state["release"]["public"].values()))
        # C5 ran a FRESH final set from A5's generator, not C2's stress cases
        self.assertEqual(state["release"]["stress"], {"ok": 2, "total": 2})
        final = state["release"]["final_stress"]
        self.assertEqual((final["cases"], final["witnessed"]), (2, 2))
        self.assertTrue(final["suite"].startswith("fin-"))  # frozen in the evaluator-only suite store
        c5 = json.loads((h.ctx.run_dir / "release" / "attempts" / "1" / "native.json").read_text())
        names = {r["case"] for r in c5["results"]}
        self.assertFalse(names & {"stress-1", "stress-2"})
        self.assertTrue(any(n.startswith("final1-") for n in names))
        self.assertEqual(state["datasets"]["stress_c5"][0]["cases"], sorted(n for n in names if n.startswith("final")))
        kept = h.ctx.run_dir / "solutions" / state["incumbent"]["id"] / "C1-1"
        self.assertTrue(any(kept.glob("*.json")))


if __name__ == "__main__":
    unittest.main()
