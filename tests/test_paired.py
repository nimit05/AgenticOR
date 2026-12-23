"""Paired runs (amendment section 2, rollout P1·4; fora/paired.py), offline: mocked agents that answer through the
fake model (so every review binding records the model that answered), a fake engine keyed by `# TAG:` lines, a
scratch registry and suite store under a temporary root, no Docker.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired.py' -v

Acceptance (section 6, P1·4): both parents in both tracks, one unchanged control, opposite-model reviews, one shared
budget, a first run without a parent, and an import without editable source.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, docker_gate, engine, instances, llm, paired, registry, tracks
from fora import release as releases
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_audit
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (ADV_VALIDATION, HOLD, OK, PASS, PUBLIC, REGRESSION, STRESS, TINY, VALIDATION, Budget, Candidate,
                        Case, Context, Finding, Kit, Report, Review, RunResult)
from tests.support import algo_python, as_json, toy_problem
from tests.test_coord_flow import formulation

OPUS, ASTRA, SOL = "claude-opus-5-5", "gpt-6.3-astra", "gpt-6.2-sol"
NAMES = ("opus-author", "gpt-author")
BODY = "def solve(instance, time_limit_s):\n    return {'objective_value': 0.0, 'chosen': []}\n"


def tagged(tag: str) -> str:
    return f"# TAG:{tag}\n{BODY}"


def tag_of(source: str) -> str:
    return "+".join(re.findall(r"# TAG:(\S+)", source))


PACKAGE_SHA = re.compile(r'"sha256": "([0-9a-f]{64})"')
PACKAGE_PARENT = re.compile(r'"parent": (null|"(?:[^"\\]|\\.)*")')


def approval(messages, *, decision: str = "PASS", sha: str | None = None) -> str:
    """The release reviewer's reply to a5.approve_release: it copies the package's full SHA-256 and its parent (issue
    23: exactly, or an explicit null for a root package) from the prompt."""
    named = sha or PACKAGE_SHA.search(messages[-1]["content"]).group(1)
    shown = messages[-1]["content"].split("# The package under release", 1)[-1]
    parent = json.loads(PACKAGE_PARENT.search(shown).group(1))
    return as_json({"decision": decision, "sha256": named, "parent": parent, "findings": [],
                    "untested": ["larger private instances"], "summary": "the evidence supports this release"})


def responder(answered: dict | None = None, down: set | None = None, release=None):
    """The fake model (the transport): every role answers; `answered` maps a requested model to the id the endpoint
    says answered (an alias or a server-side fallback); a model in `down` is unavailable (HTTP 503). The C5 approval
    (role a5:release) is answered by the production prompt's own package hash unless `release(role, messages, model)`
    answers instead."""
    answered, down = dict(answered or {}), set(down or ())

    def respond(role, messages, model):
        if model in down:
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)
        if role == a5.APPROVAL_ROLE and release is not None:
            return release(role, messages, model)
        if role == a5.APPROVAL_ROLE:
            text = approval(messages)
        elif role.startswith("audit"):
            text = as_json({"decision": "PASS", "findings": [], "summary": "the tests follow the statement"})
        else:
            text = "ok"
        return (text, {"answered_model": answered[model]}) if model in answered else text

    return respond


class Paired:
    """A paired run on the toy fixture under a temporary root: registry, suite store, runs. Agents are mocked; each
    mocked agent call that a model would answer goes through ctx.ask (fake model), so bindings see real call records.
    Objectives come from `values` by TAG prefix (default 10)."""

    def __init__(self, test: unittest.TestCase, *, sets: list[str] | None = None):
        self.test = test
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-paired-"))
        test.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        test.addCleanup(env.stop)
        os.environ.pop("FORA_REGISTRY", None)
        sleep = mock.patch.object(llm.time, "sleep")
        sleep.start()
        test.addCleanup(sleep.stop)
        test.addCleanup(llm.set_responder, None)
        llm.set_responder(responder())
        self.problem = toy_problem()
        self.sets = ["run.docker=false", "run.literature=false", *(sets or [])]
        self.base = self.settings(None)
        self.run_dir = self.tmp / "runs" / "toyknap" / "R1"
        self.values: dict[str, float] = {}
        self.order: list[tuple] = []
        self.blocked: dict[str, set] = {}  # tag prefix -> case names it fails (infeasible)
        self.reviews: dict[str, list] = {}
        self.migrated = 0
        self.count = 0
        self.kit_cases = {}
        tiny_path = self.problem.public[0].path
        self.kit = Kit(invariants=["I1: weight within capacity"], verifier="def verify(i, s):\n    return {}\n",
                       tiny=[Case("tiny-a", tiny_path, 5, TINY, expected={"feasible": True, "objective": 10})],
                       stress=[Case("stress-1", tiny_path, 5, STRESS)])
        self.suite_names = {VALIDATION: ["val-0", "val-1", "val-2"], ADV_VALIDATION: ["adv-x", "adv-y"]}
        patches = {
            (a1, "formulate"): self.formulate, (a1, "revise"): lambda p, f, r, c: f,
            (a1, "next_method"): lambda f, tried: next((m for m in sorted(f.methods, key=lambda m: m.rank)
                                                        if m.name not in tried), None),
            (a2, "build"): self.build, (a2, "repair"): self.repair, (a2, "integrate"): self.integrate,
            (a2, "migrate"): self.migrate,
            (a3, "evolve"): self.evolve, (a4, "applicable"): lambda c: False,
            (a5, "prepare"): self.prepare, (a5, "disclose"): lambda p, kit, names, ctx, pool=(): kit,
            (a5, "final_stress"): self.final_stress, (a5, "draw_suite"): self.draw_suite,
            (instances, "make"): lambda *a, **k: [],
            (docker_gate, "available"): lambda root: False,
            (engine, "evaluate"): self.evaluate,
            (a6, "build"): self.a6_build, (a6, "challenge"): self.a6_challenge,
        }
        # C0-C4 are mocked agent reviews that answer through the fake model (their critique call). C5 is NOT mocked:
        # the production checks (a5.review_release) and the production approval (a5.approve_release) run, and only
        # the transport (llm.set_responder) is faked, so the paired guard sees exactly what a real run produces.
        for name in ("review_formulation", "review_first_run", "review_baseline", "review_candidate",
                     "review_validity"):
            patches[(a5, name)] = self.reviewer(name)
        for (module, name), fn in patches.items():
            patcher = mock.patch.object(module, name, side_effect=fn)
            patcher.start()
            test.addCleanup(patcher.stop)

    # --- settings and contexts
    def settings(self, track: str | None, pin: Path | None = None):
        overrides = coordinator.parse_sets(self.sets)
        if pin is not None:
            overrides.setdefault("run", {})["paired"] = str(pin)
        settings = config.load(overrides=overrides, track=track)
        settings.root = self.tmp
        return settings

    def ctx(self, track: str) -> Context:
        sets = paired.track_sets(track, self.run_dir, self.budget)
        overrides = coordinator.parse_sets([*self.sets, *sets])
        settings = config.load(overrides=overrides, track=track)
        settings.root = self.tmp
        # as fora.coordinator.build_context: the worker runs under the configuration frozen at launch (plan task 8)
        settings = paired.worker_settings(settings, [*self.sets, *sets])
        folder = self.run_dir / track
        folder.mkdir(parents=True, exist_ok=True)
        return Context(run_dir=folder, settings=settings, python=algo_python(),
                       budget=Budget(dict(settings.budget["calls"])), memory=mock.MagicMock(), log=lambda m: None)

    # --- registry
    def seed_incumbent(self, tag: str = "inc", *, editable: bool = True, loader: str = "current",
                       authors: tuple = (OPUS,)) -> str:
        """A released solver in the scratch registry. `authors`: the models its kept review binding says wrote it
        (its recoverable authorship); empty: no binding, so its authorship cannot be established."""
        cand = Candidate(solver=tagged(tag), origin="A2", method="m1")
        text = engine.compose(cand.solver, None, loader=loader)
        key = registry.key_of(self.problem, self.base)
        parent = {}
        folder = self.tmp / "seed" / tag
        folder.mkdir(parents=True, exist_ok=True)
        if editable:
            (folder / "candidate.json").write_text(json.dumps(cand.to_dict()))
            (folder / "formulation.json").write_text(json.dumps(formulation().to_dict()))
            parent = {"candidate.json": folder / "candidate.json", "formulation.json": folder / "formulation.json"}
        reviews = []
        if authors:
            (folder / "C2-1.json").write_text(json.dumps({"checkpoint": "C2", "decision": PASS, "subject": cand.id}))
            (folder / "C2-1.binding.json").write_text(json.dumps({
                "checkpoint": "C2", "decision": PASS, "subject": cand.id, "author": "A2",
                "author_models_used": list(authors), "reviewer_models_used": [ASTRA if authors[0] == OPUS else OPUS]}))
            reviews = [folder / "C2-1.json"]
        registry.save_record(self.base, key, text.encode(), info={"origin": "A2", "candidate": cand.id, "run": "old/run",
                                                                 "scores": {"public_seconds": {"x": 0.2}}},
                             parent=parent, reviews=reviews)
        view = registry.view(self.base, key)
        registry.publish(self.base, key, releases.sha256(text), expected=view["token"], why="seeded")
        return releases.sha256(text)

    # --- the run
    def run(self, *, before_tracks=None) -> dict:
        self.pin, self.budget = paired.prepare(self.base, self.problem, self.run_dir, python=algo_python(),
                                               log=lambda m: None)
        if before_tracks:
            before_tracks()
        for name in NAMES:
            ctx = self.ctx(name)
            coordinator.baseline_phase(self.problem, ctx)
            ctx = self.ctx(name)  # a new process per phase
            coordinator.improve_phase(self.problem, ctx)
        return paired.finalize(self.problem, self.run_dir, python=algo_python(), sets=self.sets, log=lambda m: None,
                               root=self.tmp)

    def state(self, track: str) -> dict:
        return coordinator.load_state(self.run_dir / track)

    # --- agents (each "model" answer goes through ctx.ask)
    @staticmethod
    def _ctx_of(args, kw) -> Context:
        return kw.get("ctx") or next(a for a in args if isinstance(a, Context))

    def formulate(self, problem, ctx):
        ctx.ask("a1", [{"role": "user", "content": "formulate"}])
        return formulation(1)

    def prepare(self, problem, ctx):
        ctx.ask("a5:verifier", [{"role": "user", "content": "kit"}])
        return self.kit

    def build(self, problem, f, m, ctx, gate=()):
        ctx.ask("a2:build", [{"role": "user", "content": "build"}])
        self.count += 1
        self.order.append(("build", ctx.run_dir.name, m.name))
        return Candidate(solver=tagged(f"{ctx.run_dir.name}-{m.name}"), origin="A2", method=m.name,
                         formulation_version=f.version)

    def repair(self, problem, f, cand, rev, ctx, report=None, gate=()):
        ctx.ask("a2:repair", [{"role": "user", "content": "repair"}])
        return replace(cand, solver=tagged(tag_of(cand.solver) + "r"), parent=cand.id)

    def migrate(self, problem, f, legacy, sha, ctx, *, method=None, gate=()):
        ctx.ask("a2:migrate", [{"role": "user", "content": "migrate"}])
        self.migrated += 1
        self.order.append(("migrate", ctx.run_dir.name, sha[:12], engine.has_loader(legacy)))
        return Candidate(solver=tagged(f"{tag_of(legacy)}-mig-{ctx.run_dir.name}"), origin="A2 (migration)",
                         method="incumbent (migrated)", parent=sha[:12])

    def integrate(self, problem, solver, module_code, ctx):
        return None, "no module"

    def evolve(self, problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
               start_level=None):
        ctx.ask("a3", [{"role": "user", "content": "evolve"}])
        tag = tag_of(baseline.solver)
        self.order.append(("evolve", ctx.run_dir.name, tag, iterations, str(Path(out_dir).relative_to(ctx.run_dir)),
                           tuple(sorted({c.kind for c in train}))))
        return [Candidate(solver=tagged(f"{tag}-h-{ctx.run_dir.name}"), origin="A3", method=baseline.method, parent=baseline.id,
                          metrics={"train_quality": 1.1, "baseline_quality": 1.0})]

    def a6_build(self, problem, ctx, *, out_dir, seed, incumbent=None, spec=None, existing=None):
        self.order.append(("a6_build", ctx.run_dir.name, tag_of(incumbent or "")))
        name = ctx.run_dir.name
        train = [Case(f"train-{name}-{i}", self.variant(f"{name}/train-{i}"), 5, "train") for i in range(2)]
        return {"spec": None, "generator": "", "train": list((existing or {}).get("train") or train), "holdout": [],
                "validation": [], "adversarial": {"train": [], "twins": [], "rows": [{}], "minutes": 0.1, "calls": 0},
                "records": {}, "seconds": 1.0}

    def a6_challenge(self, problem, ctx, spec, code, incumbent, *, out_dir, seed):
        self.order.append(("a6_challenge", ctx.run_dir.name, tag_of(incumbent)))
        return {"train": [], "twins": [], "validation": [], "rows": [{}, {}], "generator": code, "minutes": 0.1,
                "calls": 0}

    def final_stress(self, problem, kit, ctx, *, attempt):
        return [Case(f"final{attempt}-k{i}", self.variant(f"{ctx.run_dir}/final{attempt}-{i}"), 5, STRESS,
                     expected=self.witnessed(f"{ctx.run_dir.name}-final{attempt}-{i}")) for i in range(2)]

    def draw_suite(self, problem, kit, ctx, kind, *, draw, write=True, verifier=None, knobs=None, as_kind=None,
                   label=None, prefix=None, block=None):
        if as_kind is not None:
            return [], {}
        if write:
            ctx.ask("a5:validation", [{"role": "user", "content": "generator"}])
        run = ctx.run_dir.name
        cases = [Case(f"{run}-{name}-d{draw}", self.variant(f"{run}/{name}-d{draw}"), 5, kind,
                      expected=self.witnessed(f"{run}-{name}-d{draw}")) for name in self.suite_names[kind]]
        return cases, {"role": "a5:" + kind, "family": "harness", "version": "v1", "draw": draw, "cases": {}}

    def witnessed(self, tag: str, objective: float = 10.0) -> dict:
        path = self.tmp / "cases" / "witness" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"objective_value": objective, "chosen": []}))
        return {"feasible": True, "objective": None, "witness": str(path), "witness_objective": objective,
                "why": "witness accepted"}

    def variant(self, tag: str) -> str:
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        data["capacity"] += 1 + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16) % 1_000_003
        path = self.tmp / "cases" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return str(path)

    def reviewer(self, name):
        def fn(*args, **kw):
            ctx = self._ctx_of(args, kw)
            ctx.ask("a5:critique", [{"role": "user", "content": name}])
            self.order.append((name, ctx.run_dir.name))
            queue = self.reviews.get(name) or []
            decision = queue.pop(0) if queue else PASS
            return Review({"review_formulation": "C0", "review_first_run": "C1", "review_baseline": "C2",
                           "review_candidate": kw.get("checkpoint", "C3"), "review_validity": "C4",
                           "review_release": "C5"}[name], decision, "subject")
        return fn

    def evaluate(self, source, cases, *, slug, python, checker, workers=2, keep=None):
        tag = tag_of(source)
        value = next((v for prefix, v in sorted(self.values.items(), key=lambda kv: -len(kv[0])) if tag.startswith(prefix)),
                     10.0)
        failing = next((names for prefix, names in self.blocked.items() if tag.startswith(prefix)), set())
        rows = []
        for c in cases:
            bad = c.name in failing
            rows.append(RunResult(case=c.name, kind=c.kind, status="infeasible" if bad else OK,
                                  message="Infeasible: weight" if bad else "feasible", objective=None if bad else value,
                                  claimed=value, seconds=0.2, limit=c.time_limit,
                                  solution=str(keep / f"{c.name}.json") if keep and not bad else None, peak_mb=40.0,
                                  checked=True))
        return Report(rows)


class PairedAcceptanceTests(unittest.TestCase):
    """Rollout P1·4: both parents in both tracks, one unchanged control, opposite-model reviews, one shared budget."""

    def test_both_parents_in_both_tracks_one_control_and_opposite_model_reviews(self):
        h = Paired(self)
        pinned_sha = h.seed_incumbent("inc")
        h.values = {"inc": 10.0, "inc-h": 11.0, "opus-author-m1": 10.0, "opus-author-m1-h": 12.0,
                    "gpt-author-m1": 10.0, "gpt-author-m1-h": 11.5}
        record = h.run()
        # both starting points of both tracks were evolved, each in its own folder, on development data only
        evolved = {(o[1], o[2]) for o in h.order if o[0] == "evolve"}
        self.assertEqual(evolved, {("opus-author", "inc"), ("opus-author", "opus-author-m1"),
                                   ("gpt-author", "inc"), ("gpt-author", "gpt-author-m1")})
        folders = {o[4] for o in h.order if o[0] == "evolve"}
        self.assertEqual(folders, {"evolution/incumbent", "evolution/fresh"})
        self.assertTrue(all(VALIDATION not in o[5] and ADV_VALIDATION not in o[5] for o in h.order if o[0] == "evolve"))
        # A6 probed both starting solvers in each track
        for name in NAMES:
            probed = {o[2] for o in h.order if o[0] in ("a6_build", "a6_challenge") and o[1] == name and o[2]}
            self.assertEqual(probed, {"inc", f"{name}-m1"})
        # one reviewed nominee per starting point per track, deduplicated, plus the unchanged control once
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]),
                         ["G/fresh", "G/incumbent", "O/fresh", "O/incumbent"])
        self.assertEqual(record["contenders"].count("control"), 1)
        self.assertEqual(record["control"]["sha256"], pinned_sha)
        self.assertEqual(len(set(s["sha256"] for s in record["shortlist"]) | {pinned_sha}), 5)
        # B, H, C, HC within each parent, every skip with its reason
        for name in NAMES:
            lines = h.state(name)["paired"]["lines"]
            for tag in ("incumbent", "fresh"):
                variants = {v["variant"]: v for v in lines[tag]["variants"]}
                self.assertEqual(set(variants) >= {"B", "H", "C", "HC"}, True)
                self.assertTrue(variants["C"]["skipped"] and variants["HC"]["skipped"])
                self.assertEqual(lines[tag]["nominee"]["variant"], "H")
        # opposite-model reviews: every nominee's binding has a reviewer of the other family, within the pinned pair
        for name in NAMES:
            authors, reviewer = (OPUS, ASTRA) if name == "opus-author" else (ASTRA, OPUS)
            for nominee in h.state(name)["paired"]["nominees"]:
                path = h.run_dir / name / nominee["review_record"]
                binding = json.loads(path.with_name(path.stem + ".binding.json").read_text())
                self.assertEqual(binding["reviewer_models_used"], [reviewer])
                self.assertIn(authors, binding["author_models_used"])
                self.assertTrue(binding["independent"])
                self.assertFalse(binding["same_family"])
                self.assertEqual(binding["artifact_sha256"], nominee["sha256"])
            audit = h.state(name)["paired"]["audit"]
            self.assertEqual((audit["decision"], audit["auditor"], audit["a5"]), (PASS, [authors], [reviewer]))
        # one comparison under the rule: the best nominee beats the control and is published through the registry
        self.assertEqual(record["outcome"]["outcome"], "promote")
        self.assertEqual(record["decision"]["released"], "O/fresh")
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], record["decision"]["sha256"])
        stored = registry.record(h.base, key, record["decision"]["sha256"])
        self.assertTrue(any(r.startswith("O-fresh-C3-") for r in stored["reviews"]))  # the nominee's review travels
        self.assertTrue(any(r.startswith("C5-") for r in stored["reviews"]))
        # the original incumbent was never modified: the pinned copy and the registry record keep their bytes
        self.assertEqual(releases.sha256((h.run_dir / "pinned" / "solve.py").read_bytes()), pinned_sha)
        self.assertEqual(releases.sha256(registry.solver_bytes(h.base, key, pinned_sha)), pinned_sha)
        # validation opened once, after both tracks closed; its suites retired with the decision
        closed = max(h.state(n)["paired"]["closed"] for n in NAMES)
        final_state = coordinator.load_state(h.run_dir / "final")
        decision = next(d for d in final_state["decisions"] if d["kind"] == "paired")
        self.assertGreater(decision["time"], closed)
        self.assertEqual(len(decision["suite_ids"]), 4)  # ordinary + adversarial of each track
        store = coordinator._Run(h.problem, h.ctx("opus-author")).suite_store
        self.assertTrue(all(store.suite(s)["status"] == "retired" for s in decision["suite_ids"]))
        for name in NAMES:  # no track ran a validation case
            runs = [p.name for p in (h.run_dir / name / "solutions").rglob("*.json")]
            reports = [json.loads(p.read_text()) for p in (h.run_dir / name / "solutions").rglob("*.json")
                       if p.name != "candidate.json"]
            self.assertFalse(any(r.get("kind") in (VALIDATION, ADV_VALIDATION) for rep in reports
                                 for r in rep.get("results") or []), runs)
        # the C5 of the one winner: deterministic checks (no reviewer expected), then the approval by its own track's
        # A5 (the model opposite its authors), bound to the full hash, its authors and the replay evidence
        checks = json.loads(next((h.run_dir / "final" / "reviews").glob("C5-*.binding.json")).read_text())
        self.assertTrue(checks["deterministic"])
        c5 = json.loads(next((h.run_dir / "final" / "reviews").glob("C5A-*.binding.json")).read_text())
        self.assertEqual((c5["decision"], c5["reviewer_models_used"], c5["author_models_used"]), (PASS, [ASTRA], [OPUS]))
        self.assertTrue(c5["independent"])
        self.assertEqual(c5["artifact_sha256"], record["decision"]["sha256"])
        self.assertTrue(c5["replay"]["native"] and c5["environment"]["env"] and c5["checks_record"])
        self.assertTrue(any(r.startswith("C5A-") for r in stored["reviews"]))  # the approval travels with the bytes

    def test_one_declared_budget_reserved_before_search_and_split_between_starting_points(self):
        h = Paired(self, sets=["paired.compute_minutes=120", "paired.final_minutes=5"])
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        record = h.run()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual(budget["compute_minutes"], 120.0)
        self.assertGreaterEqual(budget["reserve_s"], max(300.0, budget["estimate"]["seconds"]))
        self.assertAlmostEqual(budget["deadline"] - budget["tracks_deadline"], budget["reserve_s"], places=0)
        self.assertEqual(budget["estimate"]["contenders"], 5)
        self.assertLess(budget["declared"], min(h.state(n)["history"][0]["time"] for n in NAMES))  # before any search
        self.assertEqual(budget["calls_total"]["a3"], 2 * budget["tracks"]["opus-author"]["calls"]["a3"])
        self.assertFalse(os.access(h.run_dir / "budget.json", os.W_OK))  # one declaration, read-only
        for name in NAMES:
            state = h.state(name)
            self.assertEqual(state["clock"]["deadline_at"], budget["tracks_deadline"])
            lines = state["paired"]["lines"]
            first, second = lines["incumbent"]["budget"], lines["fresh"]["budget"]
            # fora.track_lines: the usable incumbent line is primary and works first; the fresh line has its share
            self.assertEqual((first["role"], second["role"]), ("primary", "secondary"))
            self.assertEqual((first["share"], second["share"]), (0.7, 0.3))
            self.assertEqual(state["paired"]["schedule"]["primary"], "incumbent")
            total = h.base.budget["evolution_iterations"]
            self.assertEqual(second["iterations"]["a3"], int(0.3 * total))
            self.assertEqual(first["iterations"]["a3"], total - int(0.3 * total))
            calls = h.base.budget["calls"]["a3"]
            self.assertEqual(first["calls_share"]["a3"], calls - int(0.3 * calls))  # the incumbent line's share ...
            # ... and the rest, with what the first line left unused, to the next
            self.assertEqual(second["calls_share"]["a3"], calls + first["reassigned"]["a3"] - first["calls_used"]["a3"])
            self.assertTrue(first["reassigned"].get("a3"))  # A4 not applicable: its share went to A3, recorded
        accounting = record["budget"]
        for name in NAMES:
            row = accounting["tracks"][name]
            self.assertEqual(row["calls_unused"]["a3"], row["calls_declared"]["a3"] - row["calls_used"]["a3"])
        self.assertIsNotNone(accounting["unused_s"])
        self.assertIsNotNone(accounting["tracks_unused_s"])

    def test_time_short_reduces_the_shortlist_by_development_evidence_before_validation(self):
        # small protected windows and A6 loops: the fresh lines fit beside the primary incumbent lines (fora.track_lines),
        # so every track nominates from both starting points and the declared rule has nominees to drop
        h = Paired(self, sets=["paired.compute_minutes=60", "paired.final_minutes=1", "paired.dev_min_minutes=30",
                               "paired.search_min_minutes=1", "data.adversary.minutes=1"])
        h.seed_incumbent("inc")
        h.values = {"inc-h": 10.5, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.0}

        original = paired.finalize

        def late(problem, run_dir, **kw):  # the tracks ran long: a few seconds of the problem's budget remain
            budget_path = Path(run_dir) / "budget.json"
            data = json.loads(budget_path.read_text())
            budget_path.chmod(0o644)
            data["deadline"] = time.time() + 40.0
            budget_path.write_text(json.dumps(data))
            return original(problem, run_dir, **kw)

        with mock.patch.object(paired, "finalize", side_effect=late):
            record = h.run()
        self.assertTrue(any(s["name"].endswith("/fresh") for s in record["shortlist"]))  # both starting points ran
        self.assertTrue(record["reductions"])
        self.assertIn("control", record["contenders"])  # the control is never dropped
        dropped = [r["dropped"] for r in record["reductions"]]
        kept = [c for c in record["contenders"] if c != "control"]
        self.assertTrue(set(dropped).isdisjoint(kept))
        gains = {s["name"]: s["development"]["gain"] for s in record["shortlist"]}
        self.assertTrue(all(gains[d] <= min(gains[k] for k in kept) for d in dropped))
        # every case of the frozen suites still ran: only contenders were removed
        decision = next(d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired")
        self.assertEqual(sum(1 for c in decision["cases"] if c["group"]), 10)


class FirstRunAndImportTests(unittest.TestCase):
    def test_a_first_run_without_a_parent_develops_fresh_solvers_only(self):
        h = Paired(self)
        h.values = {"opus-author-m1": 10.0, "gpt-author-m1": 10.0, "opus-author-m1-h": 11.0}
        record = h.run()
        self.assertIsNone(h.pin["sha256"])
        self.assertIn("first run", h.pin["why"])
        self.assertFalse((h.run_dir / "pinned" / "solve.py").exists())
        for name in NAMES:
            lines = h.state(name)["paired"]["lines"]
            self.assertIsNone(lines["incumbent"].get("parent"))
            self.assertIn("no eligible incumbent", lines["incumbent"]["why"])
            self.assertEqual({o[2] for o in h.order if o[0] == "evolve" and o[1] == name}, {f"{name}-m1"})
        self.assertIsNone(record["control"])
        self.assertNotIn("control", record["contenders"])
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/fresh", "O/fresh"])
        self.assertEqual(record["outcome"]["outcome"], "first")  # no improvement claimed over a missing baseline
        self.assertEqual(record["decision"]["released"], "O/fresh")
        key = registry.key_of(h.problem, h.base)
        events = registry.history(h.base, key)
        self.assertEqual(events[-1]["action"], "publish")
        self.assertIn("no eligible incumbent", events[-1]["claim"])

    def test_an_import_without_editable_source_is_a_qualified_replay_control_and_a2_migrates_it(self):
        h = Paired(self)
        pinned_sha = h.seed_incumbent("legacy", editable=False, loader="legacy-1")
        h.values = {"legacy": 10.0, "legacy-mig": 10.0, "opus-author-m1": 9.0, "gpt-author-m1": 9.0}
        record = h.run()
        self.assertFalse(h.pin["editable"])
        self.assertTrue(h.pin["qualified"])  # its exact bytes passed the public cases and the registry's regressions
        self.assertEqual(h.pin["loader_found"], "legacy-1")
        self.assertIn("no editable source", h.pin["why"])
        # the replay control is the pinned bytes, unchanged, with their own (legacy) loader
        self.assertEqual(record["control"]["sha256"], pinned_sha)
        self.assertEqual(engine.loader_of((h.run_dir / "pinned" / "solve.py").read_text()), "legacy-1")
        # A2 migrated the legacy program into a NEW candidate in each track, reviewed at C2, then evolved
        self.assertEqual(h.migrated, 2)
        self.assertTrue(all(o[3] for o in h.order if o[0] == "migrate"))  # A2 saw the composed legacy program
        for name in NAMES:
            line = h.state(name)["paired"]["lines"]["incumbent"]
            self.assertTrue(line.get("migrated"))
            parent = line["parent"]
            self.assertEqual(parent["origin"], "A2 (migration)")
            self.assertNotEqual(parent["sha256"], pinned_sha)
            text = (h.run_dir / name / parent["path"]).parent.joinpath("solve.py").read_text()
            self.assertEqual(text.count(engine.MAIN_GUARD), 1)  # never a second loader
            self.assertIn(("evolve", name, f"legacy-mig-{name}"), {o[:3] for o in h.order})
        self.assertIn("control", record["contenders"])

    def test_an_import_without_editable_source_and_without_migration_is_the_control_only(self):
        h = Paired(self, sets=["paired.migrate=false"])
        h.seed_incumbent("legacy", editable=False)
        record = h.run()
        self.assertEqual(h.migrated, 0)
        for name in NAMES:
            line = h.state(name)["paired"]["lines"]["incumbent"]
            self.assertIsNone(line.get("parent"))
            self.assertIn("replay control only", line["why"])
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["G/fresh", "O/fresh"])
        self.assertIn("control", record["contenders"])
        self.assertEqual(record["outcome"]["outcome"], "keep")  # nothing beat the control
        self.assertEqual(record["decision"]["kept"], h.pin["version"])

    def test_a_legacy_loader_release_with_editable_source_is_recovered_byte_for_byte(self):
        h = Paired(self)
        pinned_sha = h.seed_incumbent("old", editable=True, loader="legacy-1")
        h.values = {"old": 10.0, "old-h": 10.0}  # A3 finds nothing better: B is the copy under the current loader
        record = h.run()
        self.assertTrue(h.pin["editable"])
        self.assertEqual(h.pin["loader"], "legacy-1")
        for name in NAMES:
            line = h.state(name)["paired"]["lines"]["incumbent"]
            self.assertEqual(line["loader"], "legacy-1")
            nominee = line["nominee"]
            self.assertEqual(nominee["variant"], "B")  # the copy recomposed with the current loader: a new artifact
            self.assertNotEqual(nominee["sha256"], pinned_sha)
            self.assertEqual(nominee["review"]["checkpoint"], "C3")  # ... so it needed its own review
            text = (h.run_dir / name / nominee["path"]).parent.joinpath("solve.py").read_text()
            self.assertEqual(engine.loader_of(text), "current")
            self.assertEqual(text.count(engine.MAIN_GUARD), 1)
        # both tracks nominated the same recomposed bytes: deduplicated by exact hash
        self.assertEqual(len([d for d in record["duplicates"] if d["line"] == "incumbent"]), 1)
        self.assertEqual(record["control"]["sha256"], pinned_sha)


class IndependenceTests(unittest.TestCase):
    def test_a_paired_track_has_one_pinned_model_per_side_and_no_fallback(self):
        settings = config.load(overrides={"run": {"paired": "pin.json"}}, track="opus-author")
        self.assertEqual({r: settings.models(r) for r in ("a1", "a2", "a3", "a4", "a6", "literature", "audit", "a5")},
                         {"a1": [OPUS], "a2": [OPUS], "a3": [OPUS], "a4": [OPUS], "a6": [OPUS], "literature": [OPUS],
                          "audit": [OPUS], "a5": [ASTRA]})
        settings = config.load(overrides={"run": {"paired": "pin.json"}}, track="gpt-author")
        self.assertEqual((settings.models("a1"), settings.models("a5")), ([ASTRA], [OPUS]))
        self.assertNotIn(SOL, [m for r in config.AUTHOR_ROLES + ("a5", "audit") for m in settings.models(r)])
        one = config.paired_experiment({})
        other = config.paired_experiment({"gpt": SOL})
        self.assertNotEqual(one["id"], other["id"])  # another model is another experiment
        with self.assertRaises(ValueError):
            config.paired_pair({"opus": OPUS, "gpt": "claude-opus-5"})  # same family: no cross-model review

    def test_an_unavailable_pinned_reviewer_is_never_replaced_and_the_candidate_holds(self):
        h = Paired(self)
        llm.set_responder(responder(down={ASTRA}))  # opus-author's A5 (and gpt-author's authors) are down
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "gpt-author-m1-h": 12.0}
        record = h.run()
        calls = [json.loads(line) for line in (h.run_dir / "opus-author" / "calls.jsonl").read_text().splitlines()]
        a5_calls = [c for c in calls if c["role"].startswith("a5")]
        self.assertTrue(a5_calls and all(c["model"] == ASTRA and "error" in c for c in a5_calls))  # no fallback tried
        self.assertFalse(h.state("opus-author")["paired"]["nominees"])
        self.assertFalse(any(s["track"] == "opus-author" for s in record["shortlist"]))
        held = [b for b in (h.run_dir / "opus-author" / "reviews").glob("C2-*.binding.json")]
        self.assertTrue(all(json.loads(p.read_text())["decision"] == HOLD for p in held))

    def test_self_review_through_an_alias_or_a_fallback_is_held(self):
        h = Paired(self)
        # the endpoint answers opus-author's A5 requests with a Claude model: a self-review through an alias
        llm.set_responder(responder(answered={ASTRA: "claude-opus-5-5-20261201"}))
        record = h.run()
        bindings = [json.loads(p.read_text()) for p in (h.run_dir / "opus-author" / "reviews").glob("C2-*.binding.json")]
        self.assertTrue(bindings)
        self.assertTrue(all(b["decision"] == HOLD and "self-review" in b["not_independent"] for b in bindings))
        self.assertFalse(any(s["track"] == "opus-author" for s in record["shortlist"]))
        # ... and a model outside the pinned pair (a silent fallback) is a separate experiment: held too
        h2 = Paired(self)
        llm.set_responder(responder(answered={OPUS: SOL}))
        record = h2.run()
        bindings = [json.loads(p.read_text()) for p in (h2.run_dir / "gpt-author" / "reviews").glob("C2-*.binding.json")]
        self.assertTrue(all(b["decision"] == HOLD and "outside the pinned pair" in b["not_independent"] for b in bindings))
        answered = record["tracks"]["gpt-author"]["answered"]
        self.assertEqual(answered[OPUS], {SOL: answered[OPUS][SOL]})  # recorded as it answered

    def test_a_nominee_of_another_experiment_or_without_review_is_held_at_the_shortlist(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}

        def tamper():  # after the pin, before the tracks: the gpt-author nominees will be checked against it
            pass

        record = h.run(before_tracks=tamper)
        nominee = h.state("gpt-author")["paired"]["nominees"][0]
        rec = h.state("gpt-author")["paired"]
        overrides = coordinator.parse_sets(h.sets)
        overrides["run"]["paired"] = str(h.run_dir / "pin.json")
        settings = tracks._load(overrides, "gpt-author", h.tmp)
        self.assertEqual(paired.check_nominee(h.run_dir / "gpt-author", nominee, pin=h.pin, settings=settings,
                                              track_rec=rec), [])
        other = dict(h.pin, experiment=config.paired_experiment({"gpt": SOL}))
        self.assertTrue(any("experiment" in r for r in paired.check_nominee(
            h.run_dir / "gpt-author", nominee, pin=other, settings=settings, track_rec=rec)))
        missing = dict(nominee, review_record="reviews/C3-99.json")
        self.assertTrue(any("missing" in r for r in paired.check_nominee(
            h.run_dir / "gpt-author", missing, pin=h.pin, settings=settings, track_rec=rec)))
        # a missing audit of A5's tests is a missing independent review: held
        missing_audit = dict(rec, audit={"decision": a5_audit.UNAVAILABLE})
        self.assertTrue(any("audit" in r for r in paired.check_nominee(
            h.run_dir / "gpt-author", nominee, pin=h.pin, settings=settings, track_rec=missing_audit)))
        # decision 1: a confirmed defect holds the nominee by default ("hold") until A5's tests are corrected;
        # "hold-missing" only records it with the nominee
        self.assertEqual(settings.paired.get("audit"), "hold")
        failed_audit = dict(rec, audit={"decision": "REVISE", "confirmed": 1})
        held = paired.check_nominee(h.run_dir / "gpt-author", nominee, pin=h.pin, settings=settings,
                                    track_rec=failed_audit)
        self.assertTrue(any("audit confirmed" in r and "until A5's tests are corrected" in r for r in held), held)
        corrected = dict(rec, audit={"decision": PASS, "audit_decision": "REVISE", "confirmed": 1, "corrected": True})
        self.assertEqual(paired.check_nominee(h.run_dir / "gpt-author", nominee, pin=h.pin, settings=settings,
                                              track_rec=corrected), [])
        overrides["paired"] = {"audit": "hold-missing"}
        lenient = tracks._load(overrides, "gpt-author", h.tmp)
        self.assertEqual(paired.check_nominee(h.run_dir / "gpt-author", nominee, pin=h.pin, settings=lenient,
                                              track_rec=failed_audit), [])
        overrides["paired"] = {}  # no setting at all: the code default is "hold" too
        bare = tracks._load(overrides, "gpt-author", h.tmp)
        bare.extra["paired"] = {k: v for k, v in bare.paired.items() if k != "audit"}
        self.assertTrue(any("audit confirmed" in r for r in paired.check_nominee(
            h.run_dir / "gpt-author", nominee, pin=h.pin, settings=bare, track_rec=failed_audit)))
        self.assertTrue(record["shortlist"])
        self.assertTrue(all(s["tests_audit"]["decision"] == PASS for s in record["shortlist"]))


class HistoricalVersionTests(unittest.TestCase):
    """Amendment section 1: every eligible historical version joins the common comparison (deduplicated by exact hash,
    suspended ones excluded); a winning one is a winner like any other (section 5): C5 on its exact bytes, natively
    and in Docker (faked here), then re-published through the registry against the pinned token."""

    def run_with(self, docker_ok) -> tuple[Paired, dict, dict]:
        h = Paired(self, sets=["run.docker=true"])
        shas = {"old": h.seed_incumbent("old")}  # v1, the version actually submitted once
        shas["current"] = h.seed_incumbent("inc")  # v2 promoted above it under the old rule; v1 stays eligible
        shas["bad"] = h.seed_incumbent("bad")  # v3, then suspended: never a contender again
        key = registry.key_of(h.problem, h.base)
        registry.suspend(h.base, key, shas["bad"], why="confirmed infeasible answer")
        registry.publish(h.base, key, shas["current"], expected=registry.view(h.base, key)["token"], why="v2 in front")
        self.assertEqual(sorted(s for s, _ in registry.eligible(h.base, key)), [shas["old"]])
        h.values = {"old": 12.0}  # the old version is better on the fresh suites; everything else ties at 10
        replayed = []

        def replay(problem, source, cases=None, *, root, keep=None, log=print):
            tag = tag_of(source)
            replayed.append((tag, sorted({c.kind for c in cases or []})))
            ok = docker_ok(tag)
            return Report([RunResult(case=c.name, kind=c.kind, status=OK if ok else "crash",
                                     message="feasible" if ok else "ImportError in the image",
                                     objective=12.0 if ok else None, claimed=12.0, seconds=1.0, limit=c.time_limit,
                                     checked=ok)  # the image's answers are judged by the published checker
                           for c in cases or []])

        with mock.patch.object(docker_gate, "available", return_value=True), \
                mock.patch.object(docker_gate, "replay", side_effect=replay):
            record = h.run()
        self.assertEqual([x["sha256"] for x in record["historical"] if not x.get("duplicate")], [shas["old"]])
        self.assertNotIn(shas["bad"], [x["sha256"] for x in record["historical"]])
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", f"hist/{shas['old'][:12]}"))
        self.assertTrue(any(tag == "old" and "public" in kinds and "stress" in kinds for tag, kinds in replayed))
        return h, record, shas

    def test_an_older_eligible_version_beats_the_incumbent_passes_c5_and_is_republished(self):
        h, record, shas = self.run_with(lambda tag: True)
        self.assertEqual((record["decision"]["released"], record["decision"]["historical"]), (f"hist/{shas['old'][:12]}", True))
        c5 = record["decision"]["c5"]
        self.assertEqual((c5["passed"], c5["review"], c5["docker"]["status"]), (True, PASS, "pass"))
        self.assertGreaterEqual(c5["final_stress"]["cases"], 1)  # a fresh final suite bound to these bytes
        key = registry.key_of(h.problem, h.base)
        after = registry.view(h.base, key)
        self.assertEqual(after["incumbent"], shas["old"])  # re-published through the registry
        self.assertIn(shas["current"], after["eligible"])
        self.assertEqual(registry.history(h.base, key)[-1]["action"], "publish")
        decisions = coordinator.load_state(h.run_dir / "final")["decisions"]
        self.assertEqual([d for d in decisions if d["kind"] == "paired"][-1]["historical"], [shas["old"]])

    def test_a_historical_winner_failing_c5_in_docker_keeps_the_eligible_incumbent(self):
        h, record, shas = self.run_with(lambda tag: tag != "old")
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["outcome"], "block")
        self.assertIn("did not pass C5", record["decision"]["why"])
        view = registry.view(h.base, registry.key_of(h.problem, h.base))
        self.assertEqual(view["incumbent"], shas["current"])  # the eligible incumbent stays; no runner-up ranked
        self.assertIn(shas["old"], view["eligible"])
        self.assertNotIn("fallback", record)  # something is eligible: the fallback chain does not run


class PairedFallbackTests(unittest.TestCase):
    def test_no_eligible_contender_designates_the_best_available_solver(self):
        """Decision 3: a first paired run (no incumbent) whose every nominee fails a known-feasible gate never ends
        unresolved: the comparison's fallback ranking picks the best and the registry designates it, flagged."""
        h = Paired(self)
        h.blocked = {"opus-author": {"o-tiny-a", "g-tiny-a"}, "gpt-author": {"o-tiny-a", "g-tiny-a"}}
        record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "fallback")
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["fallback"]["tier"], "fallback")  # every public case passes
        self.assertTrue(any("blocking feasibility failure" in u for u in record["fallback"]["unresolved"]))
        key = registry.key_of(h.problem, h.base)
        self.assertIsNone(registry.view(h.base, key)["incumbent"])
        self.assertEqual(registry.fallback(h.base, key)["sha256"], record["fallback"]["sha256"])
        self.assertIn(record["fallback"]["name"], record["contenders"])


class AuditHoldTests(unittest.TestCase):
    """Decision 1 in a paired run: "hold" is the default; a confirmed defect in A5's tests holds the track's nominees
    until the tests are corrected (a5_audit.correct), and a correction lifts the hold."""

    CONFIRMED = {"decision": "REVISE", "confirmed": [{"target": "verifier", "problem": "capacity not checked"}],
                 "hypotheses": [], "summary": "one defect"}

    def run_with(self, corrected: bool) -> tuple[Paired, dict]:
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        fixes = []

        def correct(problem, kit, result, ctx, *, out_dir):
            fixes.append(ctx.run_dir.name)
            return {"corrected": corrected, "kit": replace(kit, notes="corrected") if corrected else kit,
                    "fixed": ["verifier"] if corrected else [], "still": [] if corrected else [{"target": "verifier"}],
                    "why": "corrected" if corrected else "still disagrees"}

        def audit(problem, kit, ctx, *, out_dir):
            ctx.ask("audit", [{"role": "user", "content": "audit"}])  # the opposite model answers (independent)
            return dict(self.CONFIRMED)

        with mock.patch.object(a5_audit, "audit", side_effect=audit), \
                mock.patch.object(a5_audit, "correct", side_effect=correct):
            record = h.run()
        self.assertEqual(sorted(fixes), sorted(NAMES))  # A5 of each track was asked to correct its tests
        return h, record

    def test_an_uncorrected_defect_holds_every_nominee_of_the_track(self):
        h, record = self.run_with(corrected=False)
        for name in NAMES:
            audit = h.state(name)["paired"]["audit"]
            self.assertEqual((audit["mode"], audit["decision"], audit["correction"]["corrected"]), ("hold", "REVISE", False))
        self.assertEqual(record["shortlist"], [])
        self.assertTrue(record["held"])
        self.assertTrue(all(any("until A5's tests are corrected" in r for r in e["why"]) for e in record["held"]))

    def test_corrected_tests_lift_the_hold(self):
        h, record = self.run_with(corrected=True)
        for name in NAMES:
            audit = h.state(name)["paired"]["audit"]
            self.assertEqual((audit["decision"], audit["audit_decision"], audit["corrected"]), (PASS, "REVISE", True))
            self.assertEqual(coordinator.Kit.from_dict(json.loads((h.run_dir / name / coordinator.KIT).read_text())).notes,
                             "corrected")
        self.assertTrue(record["shortlist"])
        self.assertFalse([e for e in record["held"] if any("audit" in r for r in e["why"])])


class AuditTests(unittest.TestCase):
    """The opposite-model audit of A5's test logic, with the real published checker of the toy fixture."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-audit-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(llm.set_responder, None)
        self.problem = toy_problem()
        tiny = self.tmp / "tiny.json"
        tiny.write_text(json.dumps({"capacity": 10, "items": [{"id": 0, "weight": 6, "value": 6},
                                                              {"id": 1, "weight": 5, "value": 5},
                                                              {"id": 2, "weight": 5, "value": 5}]}))
        verifier = ("def verify(instance, solution):\n"
                    "    items = {it['id']: it for it in instance['items']}\n"
                    "    chosen = solution.get('chosen') or []\n"
                    "    value = float(sum(items[c]['value'] for c in chosen))\n"
                    "    return {'feasible': True, 'objective': value, 'violations': []}\n")  # forgets the capacity
        self.kit = Kit(invariants=["I1 weight within capacity"], verifier=verifier,
                       tiny=[Case("tiny-1", str(tiny), 5, TINY, expected={"feasible": True, "objective": 6})], stress=[])

    def ctx(self, reply: str) -> Context:
        llm.set_responder(lambda role, messages, model: reply)
        settings = config.load(overrides={"run": {"literature": False}})
        return Context(run_dir=self.tmp, settings=settings, python=algo_python(), budget=Budget({"audit": 2}),
                       log=lambda m: None)

    def test_a_defect_reproduced_against_the_published_checker_is_confirmed(self):
        reply = as_json({"decision": "REVISE", "summary": "two defects", "findings": [
            {"target": "tiny", "name": "tiny-1", "requirement": "maximize value", "problem": "the optimum is 10",
             "instance": None, "solution": {"objective_value": 10.0, "chosen": [1, 2]}, "feasible": True, "objective": 10},
            {"target": "verifier", "name": "", "requirement": "capacity", "problem": "capacity is not checked",
             "instance": {"capacity": 5, "items": [{"id": 0, "weight": 6, "value": 6}]},
             "solution": {"objective_value": 6.0, "chosen": [0]}, "feasible": False, "objective": None},
            {"target": "invariant", "name": "I1", "requirement": "", "problem": "vague", "instance": None,
             "solution": None}]})
        result = a5_audit.audit(self.problem, self.kit, self.ctx(reply), out_dir=self.tmp / "audit")
        self.assertEqual(result["decision"], "REVISE")
        self.assertEqual(sorted(f["target"] for f in result["confirmed"]), ["tiny", "verifier"])
        self.assertEqual([f["target"] for f in result["hypotheses"]], ["invariant"])
        self.assertTrue((self.tmp / "audit" / "audit.json").is_file())

    DEFECTS = {"decision": "REVISE", "summary": "two defects", "findings": [
        {"target": "tiny", "name": "tiny-1", "requirement": "maximize value", "problem": "the optimum is 10",
         "instance": None, "solution": {"objective_value": 10.0, "chosen": [1, 2]}, "feasible": True, "objective": 10},
        {"target": "verifier", "name": "", "requirement": "capacity", "problem": "capacity is not checked",
         "instance": {"capacity": 5, "items": [{"id": 0, "weight": 6, "value": 6}]},
         "solution": {"objective_value": 6.0, "chosen": [0]}, "feasible": False, "objective": None}]}
    FIXED = ("def verify(instance, solution):\n"
             "    items = {it['id']: it for it in instance['items']}\n"
             "    chosen = solution.get('chosen') or []\n"
             "    weight = sum(items[c]['weight'] for c in chosen)\n"
             "    value = float(sum(items[c]['value'] for c in chosen))\n"
             "    ok = weight <= instance['capacity']\n"
             "    return {'feasible': ok, 'objective': value if ok else None, 'violations': [] if ok else ['capacity']}\n")

    def scripted(self, replies: dict) -> Context:
        llm.set_responder(lambda role, messages, model: replies[role.split(":")[0]])
        settings = config.load(overrides={"run": {"literature": False}})
        return Context(run_dir=self.tmp, settings=settings, python=algo_python(), budget=Budget({"audit": 2, "a5": 2}),
                       log=lambda m: None)

    def test_a_confirmed_defect_is_corrected_by_a5_and_reproduced_again(self):
        """Decision 1: the hold lasts until the tests are corrected. A5 corrects its verifier (adopted only when it
        agrees with the published checker); the refuted tiny expectation is corrected from the checker's verdict."""
        ctx = self.scripted({"audit": as_json(self.DEFECTS), "a5": "```python\n" + self.FIXED + "```"})
        result = a5_audit.audit(self.problem, self.kit, ctx, out_dir=self.tmp / "audit")
        self.assertEqual(len(result["confirmed"]), 2)
        fixed = a5_audit.correct(self.problem, self.kit, result, ctx, out_dir=self.tmp / "audit" / "correction")
        self.assertTrue(fixed["corrected"], fixed)
        self.assertEqual(fixed["still"], [])
        self.assertEqual(fixed["kit"].verifier, self.FIXED)
        tiny = fixed["kit"].tiny[0].expected
        self.assertEqual((tiny["feasible"], tiny["objective"], tiny["best_known"]), (True, None, 10.0))
        self.assertEqual(self.kit.verifier.count("weight"), 0)  # the input kit is never edited in place

    def test_a_correction_that_still_disagrees_keeps_the_hold(self):
        wrong = "```python\n" + self.kit.verifier + "```"  # A5 returns the same verifier: it still disagrees
        ctx = self.scripted({"audit": as_json(self.DEFECTS), "a5": wrong})
        result = a5_audit.audit(self.problem, self.kit, ctx, out_dir=self.tmp / "audit")
        fixed = a5_audit.correct(self.problem, self.kit, result, ctx, out_dir=self.tmp / "audit" / "correction")
        self.assertFalse(fixed["corrected"])
        self.assertEqual([f["target"] for f in fixed["still"]], ["verifier"])
        self.assertIn("still disagrees", fixed["why"])

    def test_an_unreproduced_claim_is_a_hypothesis_and_a_silent_auditor_is_missing(self):
        reply = as_json({"decision": "REVISE", "summary": "", "findings": [
            {"target": "tiny", "name": "tiny-1", "requirement": "", "problem": "claims 7 is optimal", "instance": None,
             "solution": {"objective_value": 11.0, "chosen": [0, 1]}, "feasible": True, "objective": 11}]})
        result = a5_audit.audit(self.problem, self.kit, self.ctx(reply), out_dir=self.tmp / "audit")
        self.assertEqual(result["decision"], PASS)  # the checker rejects the auditor's solution: nothing confirmed
        self.assertEqual(len(result["hypotheses"]), 1)
        result = a5_audit.audit(self.problem, self.kit, self.ctx("no json here"), out_dir=self.tmp / "audit2")
        self.assertEqual(result["decision"], a5_audit.UNAVAILABLE)


class LoaderTests(unittest.TestCase):
    def test_compose_reproduces_old_releases_and_never_appends_a_second_loader(self):
        body = tagged("x")
        old = engine.compose(body, loader="legacy-1")
        self.assertEqual(engine.loader_of(old), "legacy-1")
        self.assertEqual(engine.loader_of(engine.compose(body)), "current")
        self.assertTrue(engine.has_loader(old))
        self.assertFalse(engine.has_loader(body))
        self.assertEqual(engine.compose(body).count(engine.MAIN_GUARD), 1)


if __name__ == "__main__":
    unittest.main()
