"""The matched pilot (fora/pilot.py), offline: in the places `prepare` built, the control is a whole paired run
(test_paired.Paired) and the experiment a whole combined run (test_team.TeamRun): scripted agents and solver runs, the
production coordinators, reviews, comparison, C5 and approvals. The decision rule is table-driven.

    starter/.venv/bin/python -m unittest tests.test_pilot -v
"""

import copy
import json
import os
import shutil
import stat
import unittest
from pathlib import Path
from unittest import mock

from fora import (changes, combined, config, engine, feasibility, llm, paired, pilot, preflight, recompute, registry,
                  selection, suites)
from fora import problem as problem_loader
from fora.agents import a5_checker as a5
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, INFEASIBLE, OK, REGRESSION, VALIDATION, Case, Kit, Report,
                        RunResult)
from tests.support import FIXTURES, ROOT, algo_python, toy_problem
from tests.test_paired import ASTRA, NAMES, OPUS, Paired, approval, tag_of, tagged
from tests.test_recompute import HONEST, LIAR, SECOND, TWO, VERIFIER, Judged
from tests.test_team import TeamRun

SLUG = "toyknap"
SETS = ["run.docker=false", "run.literature=false", "paired.compute_minutes=600"]
MIXED = "gpt-m1-h(opus)-h(gpt)"  # the team's finalist that both models wrote (tests/test_team.py)
TEAM_VALUES = {"gpt-m1-h(opus)": 11.0, MIXED: 13.0}  # each step better, so that the next one starts from it
TOKENS = {"prompt_tokens": 100, "completion_tokens": 10}


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*"))
            if p.is_file() and not p.name.endswith(".lock")}


class World(Paired):
    """A live-like parent folder (registry beside a worktree with its history) and a pilot prepared from it. `checker`
    False: the problem publishes none, and its earlier run left two verifiers."""

    def __init__(self, test, *, incumbent: str | None = "inc", generators=NAMES, checker: bool = True):
        super().__init__(test)
        self.defeats: list[str] = []  # what the team's adversary defeats (TeamRun.defeats)
        self.prefix = ""  # of every tag the control's agents write, so the arms' solvers have different bytes
        self.live, self.history = self.tmp / "live", self.tmp / "live" / "worktree"
        self.out = self.tmp / "pilot"
        data = self.history / "data" / "problems" / SLUG
        shutil.copytree(FIXTURES / "problems" / SLUG, data)
        if not checker:
            meta = data / "problem.json"
            meta.write_text(json.dumps(json.loads(meta.read_text()) | {"checker": None}))
        for folder in ("algorithms/toyknap", "submissions/round", "state/memory"):
            (self.history / folder).mkdir(parents=True)
            (self.history / folder / "kept.txt").write_text(folder)
        (self.history / "state" / "usage.jsonl").write_text('{"model": "live"}\n')
        for name in generators:
            folder = self.history / "runs" / SLUG / "old" / name
            for spec in a5.SUITES.values():
                (folder / "a5_private" / "suites" / spec["folder"]).mkdir(parents=True)
                (folder / "a5_private" / "suites" / spec["folder"] / "generator.py").write_text(f"# {name}\n")
            (folder / "a5_private" / "kit.json").write_text(json.dumps(Kit([], f"# {name}\n", [], []).to_dict()))
            (folder / "failure-history.json").write_text(json.dumps({"entries": [], "earlier": []}))
        self.registry = str(self.live / "registry")
        os.environ["FORA_REGISTRY"] = self.registry  # restored by the harness's environment patch
        (self.live / "registry").mkdir()
        self.problem = problem_loader.load(data)
        self.sets, self.root = list(SETS), self.history
        self.base = self.settings(None)
        self.sha = self.seed_incumbent(incumbent) if incumbent else None
        self.before = tree(self.live)

    def settings(self, track, pin=None):
        settings = super().settings(track, pin)
        settings.root = getattr(self, "root", self.tmp)
        return settings

    def ctx(self, track):
        ctx = super().ctx(track)
        ctx.settings.root = self.root
        return ctx

    def build(self, *args, **kw):
        made = super().build(*args, **kw)
        return type(made)(solver=tagged(self.prefix + tag_of(made.solver)), origin=made.origin, method=made.method,
                          formulation_version=made.formulation_version)

    def prepare_pilot(self, **kw) -> dict:
        return pilot.prepare([SLUG], self.out, **{"sets": SETS, "source": ROOT, "history": self.history,
                                                  "data": self.history / "data", "python": algo_python(),
                                                  "log": lambda m: None} | kw)

    def place(self, name: str) -> pilot.Place:
        return pilot.place_of(self.out, name)

    def folder(self, name: str) -> Path:
        return self.place(name).root / "runs" / SLUG / self.manifest["pilot"]

    def run_arm(self, name: str) -> dict:
        """One arm's whole run in its place, from launch to its own final step."""
        arm = next(a for a in pilot.ARMS if a.name == name)
        place, harness = self.place(name), self
        if name == pilot.EXPERIMENT:  # scripted by its own harness; the objectives stay this world's
            self.team = harness = TeamRun(self.test)
            harness.values, harness.blocked, harness.defeats = self.values, self.blocked, list(self.defeats)
        else:
            self.prefix = "control-"
        harness.root, harness.run_dir, harness.sets = place.root, self.folder(name), [*SETS, *arm.sets]
        harness.problem = problem_loader.load(place.root / "data" / "problems" / SLUG)
        with place.active(), mock.patch.object(harness, "tmp", place.root):
            harness.base = harness.settings(None)
            record = harness.run()
        os.environ["FORA_REGISTRY"] = self.registry
        return record

    def both(self) -> dict:
        self.manifest = self.prepare_pilot()
        return {arm.name: self.run_arm(arm.name) for arm in pilot.ARMS}

    def read(self, name: str) -> pilot.Shortlist:
        place = self.place(name)
        with place.active():
            return pilot.read_run(place, self.folder(name), self.problem)

    def registries(self) -> dict:
        return {n: {(folder.name, k): v[0] for folder in (self.place(n).registry, self.place(n).root / "algorithms")
                    for k, v in tree(folder).items()} for n in (pilot.CONTROL, pilot.EXPERIMENT)}

    def authority(self, registry_folder: Path) -> tuple:
        """What a registry would submit: its incumbent, its designation and every authorization it ever wrote."""
        with mock.patch.dict(os.environ, {"FORA_REGISTRY": str(registry_folder)}):
            settings = self.place("evaluator").settings(SETS)
            key = registry.key_of(self.problem, settings)
            view = registry.view(settings, key)
            return view["incumbent"], view["fallback_digest"], [
                p.name for p in sorted(registry_folder.rglob("*.json"))
                if p.parent.name in (registry.AUTHORIZATIONS, registry.PUBLICATIONS)]

    def evaluate_pilot(self, **kw) -> dict:
        result = pilot.evaluate(self.out, python=algo_python(), log=lambda m: None, **kw)
        return result["problems"][SLUG]


class PrepareTests(unittest.TestCase):
    def test_generator_pack_requires_both_families_and_binds_scripts_and_settings(self):
        w = World(self)
        pack = w.tmp / "pack"
        with self.assertRaisesRegex(pilot.Refused, "incomplete generator pack"):
            w.prepare_pilot(generator_pack=pack)
        for name in NAMES:
            for kind in a5.SUITES:
                path = pack / SLUG / name / kind
                path.mkdir(parents=True)
                (path / "generator.py").write_text("# pinned")
                (path / "knobs.json").write_text('[{"size": 0.5}]')
        signatures = []
        for i in range(3):
            w.out = w.tmp / f"draw-{i}"
            if i == 1:
                (path / "generator.py").write_text("# different")
            if i == 2:
                (path / "knobs.json").write_text('[{"size": 0.7}]')
            signatures.append(w.prepare_pilot(generator_pack=pack)["matched"]["conditions"])
        self.assertEqual(len(set(signatures)), 3)

    def test_arms_start_equal_isolated_and_the_suite_is_closed(self):
        w = World(self)
        panel = w.history / "state" / "scoring-20261226"
        panel.mkdir()
        (panel / "portal.json").write_text("{}")
        (panel / "compare.log").write_text("rankings")
        w.before = tree(w.live)
        w.manifest = m = w.prepare_pilot()
        control, combined, evaluator = (w.place(n) for n in ("control", "combined", "evaluator"))
        self.assertEqual(pilot.tree_digest(control.registry), pilot.tree_digest(combined.registry))
        self.assertEqual(m["matched"]["snapshot"]["control"], m["matched"]["snapshot"]["combined"])
        for place in (control, combined):
            self.assertFalse((place.root / "state" / panel.name).exists())
            self.assertTrue((place.root / "state" / "memory" / "kept.txt").is_file())
            settings = place.settings(SETS)
            with place.active():
                self.assertEqual(registry.location(settings), place.registry)
            self.assertTrue(all(path.is_relative_to(place.root) for path in (
                settings.runs_dir, settings.state_dir, settings.algorithms_dir)))
            self.assertFalse((place.root / "state" / "usage.jsonl").exists())  # its own cost record starts empty
            self.assertTrue((place.root / "runs" / SLUG / "old" / NAMES[0] / "failure-history.json").is_file())
            self.assertFalse(list((place.root / "runs").rglob("generator.py")))
            for path in place.root.rglob("*"):  # nothing in an arm names the evaluator's folder
                if path.is_file() and path.suffix in (".json", ".toml") and not path.is_symlink():
                    self.assertNotIn(str(evaluator.folder), path.read_text(errors="replace"))
        self.assertEqual({(r["track"], r["kind"]) for r in m["suites"][SLUG]},
                         {(n, k) for n in NAMES for k in (VALIDATION, ADV_VALIDATION)})  # both families, both kinds
        for name in pilot.SEALED:
            self.assertEqual(stat.S_IMODE((evaluator.root / name).stat().st_mode), 0)
        totals = m["matched"]["calls_total"]
        self.assertEqual(totals["control"], totals["combined"])
        self.assertEqual(totals["control"]["a2"], 2 * config.load().budget["calls"]["a2"])
        self.assertEqual(tree(w.live), w.before)

    def test_the_command_line_prepares_both_arms_with_the_launch_profile(self):
        w = World(self)
        pilot.main(["prepare", SLUG, "--out", str(w.out), "--history", str(w.history), "--python", algo_python(),
                    "--data", str(w.history / "data"), "--minutes", "600", "--set", "run.docker=false"])
        manifest = pilot.load_manifest(w.out)
        self.assertEqual(manifest["sets"], [*preflight.profile(600), "run.docker=false"])
        for name in ("control", "combined"):
            found = manifest["matched"]["protocols"][name][SLUG]
            self.assertTrue(found["configuration"]["strategy"]["hybrid"])
        self.assertEqual(tree(w.live), w.before)

    def test_commands_name_isolated_places_and_run_the_arms_in_turn(self):
        w = World(self)
        m = w.prepare_pilot(concurrency=2)
        rows = pilot.launch_commands(w.out)
        self.assertEqual([what for what, _ in rows], ["control", "combined", "evaluate"])
        # two problems at once in either arm: a paired problem takes two of fora.run's jobs, a combined one takes one
        for (what, command), flag, jobs in zip(rows, ("--paired", "--combined"), (4, 2)):
            for part in (f"FORA_REGISTRY={w.place(what).registry}", f"FORA_STATE_DIR={w.place(what).root / 'state'}",
                         f"fora.run {flag} {SLUG} --run-id {m['pilot']} --concurrency {jobs}",
                         "--set run.docker=false"):
                self.assertIn(part, command)
        self.assertIn(f"cd {w.place('evaluator').root}", rows[2][1])

    def test_a_repeat_starts_from_the_same_problems_settings_and_records(self):
        w, seen = World(self), []
        for k, change in enumerate((None, None, "settings", "concurrency", "history", "registry")):
            w.out = w.live / f"pilot-{k}"
            if change == "history":
                (w.history / "runs" / SLUG / "old" / NAMES[0] / "failure-history.json").write_text('{"entries": [1]}')
            elif change == "registry":
                w.seed_incumbent("another")
            sets = [*SETS, "selection.min_gain=0.02"] if change == "settings" else SETS
            seen.append(w.prepare_pilot(sets=sets, concurrency=1 + (change == "concurrency"))["matched"]["conditions"])
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(len(set(seen)), 5)

    def test_only_the_mode_may_differ(self):
        def protocol(**sections) -> dict:
            return paired.resolved_protocol(config.load(overrides=sections), toy_problem(), code={})

        control, on = protocol(), {"enabled": True}
        self.assertEqual(pilot.differences(control, protocol(combined=on)), [])
        self.assertEqual(pilot.differences(control, protocol(combined=on | {"nominees": 3})),
                         ["configuration.combined.nominees"])
        self.assertIn("configuration.budget.calls.a3", pilot.differences(
            control, protocol(combined=on, budget={"calls": {"a3": 1}})))
        swapped = protocol()
        swapped["review"]["tracks"]["opus-author"] = "gpt"  # a track with another side is not a track that is gone
        self.assertEqual(pilot.differences(control, swapped), ["review.tracks.opus-author"])

    def test_arms_with_other_settings_or_total_calls_are_refused(self):
        w = World(self)
        extra = pilot.Arm("combined", "--combined", ("combined.enabled=true", "budget.calls.a3=20"), 1)
        with mock.patch.object(pilot, "ARMS", (pilot.ARMS[0], extra)), \
                self.assertRaisesRegex(pilot.Refused, "differ in more than the mode"):
            w.prepare_pilot()
        self.assertFalse(w.out.exists())  # a refused preparation leaves nothing behind
        with self.assertRaisesRegex(pilot.Refused, "calls_total"):  # half of each track's A2 calls, not of the pools
            w.prepare_pilot(sets=[*SETS, "paired.calls_per_track=0.5"])

    def test_refusals_before_anything_is_measured(self):
        w = World(self, generators=NAMES[:1])  # one family's generator alone would not be neutral
        with self.assertRaisesRegex(pilot.Refused, "no earlier"):
            w.prepare_pilot()
        for sets in (["registry.path=/x"], ["combined.enabled=true"], ["run.track=opus-author"]):
            with self.subTest(sets=sets), self.assertRaisesRegex(pilot.Refused, "sets these itself"):
                w.prepare_pilot(sets=sets)
        with self.assertRaisesRegex(pilot.Refused, "live data"):
            pilot.prepare([SLUG], w.history / "runs" / "p", source=ROOT, history=w.history, python=algo_python())
        w.prepare_pilot(write_generators=True)  # the evaluator's own calls, answered by the fake model
        self.assertEqual(tree(w.live), w.before)
        with self.assertRaisesRegex(pilot.Refused, "exists"):
            w.prepare_pilot()

    def test_a_short_suite_is_refused(self):
        w = World(self)
        w.suite_names = {VALIDATION: ["val-0"], ADV_VALIDATION: ["adv-x", "adv-y"]}
        with self.assertRaisesRegex(pilot.Refused, "1 usable case"):
            w.prepare_pilot()


class EvaluateTests(unittest.TestCase):
    """On the output of a real offline paired run and a real offline combined run."""

    def test_one_measurement_two_decisions_two_dry_releases_and_nothing_published(self):
        w = World(self, incumbent=None)
        w.values |= {"control-opus-author-m1-h": 11.0} | TEAM_VALUES
        records = w.both()
        self.assertEqual(w.team.errors(), [])
        self.assertTrue(all(r["decision"]["released"] for r in records.values()))  # each arm in its own registry
        self.assertEqual(tree(w.live), w.before)
        before, seen, asked = w.registries(), [], []
        real, answer = engine.evaluate, w.team.respond
        llm.set_responder(lambda role, messages, model: asked.append((role, model)) or answer(role, messages, model))
        with mock.patch.object(engine, "evaluate", side_effect=lambda source, cases, **kw: (
                seen.append((tag_of(source), str(kw.get("keep")), {c.name for c in cases})),
                real(source, cases, **kw))[1]):
            row = w.evaluate_pilot(approve=True)
        self.assertEqual(row["evidence"], [])
        union = [(tag, frozenset(cases)) for tag, keep, cases in seen if keep.endswith("/pilot")]
        self.assertEqual(len(union), len({tag for tag, _ in union}))  # exact bytes ran once
        self.assertEqual(len({cases for _, cases in union}), 1)  # on identical cases
        self.assertEqual({tag for tag, _ in union}, {tag_of(e["text"]) for n in before for e in w.read(n).entries})
        # the control's winner has one author family and its opposite approves; the team's has two and both do
        for name, value, status in (("control", 11.0, "independent"), ("combined", 13.0, "cross-reviewed")):
            arm = row["arms"][name]
            self.assertEqual(arm["selection"]["outcome"], selection.FIRST)
            self.assertEqual({k: arm["release"][k] for k in ("c5", "c5a", "review_status")},
                             {"c5": "pass", "c5a": "pass", "review_status": status}, arm["release"])
            self.assertEqual(arm["standing"]["status"], "eligible")
            self.assertEqual(max(c["V"] for c in arm["candidates"]), value / 10)
            self.assertEqual((arm["reviews"], arm["isolation"]), ([], []))
            self.assertEqual(arm["budget"], {"respected": True, "why": []})
            self.assertGreater(arm["seconds"], 0)
        approvers = [model for role, model in asked if role == a5.APPROVAL_ROLE]
        self.assertEqual(sorted(approvers), sorted([ASTRA, OPUS, ASTRA]))
        self.assertAlmostEqual(row["quality"]["gain"]["V"], 0.2)
        # published nothing: the live-like world and both arms are byte for byte as before, and even the disposable
        # copies name the same incumbent and designation, with no authorization added
        self.assertEqual(tree(w.live), w.before)
        self.assertEqual(w.registries(), before)
        for name in before:
            dry = w.place("evaluator").folder / "dry" / name / SLUG
            self.assertEqual(w.authority(dry / "registry")[1:], w.authority(w.place(name).registry)[1:])
            self.assertIn(w.authority(dry / "registry")[0], (None, w.authority(w.place(name).registry)[0]))
            self.assertFalse(list(dry.glob("AgenticOR/algorithms/*/solve.py")))
            self.assertFalse(list(dry.rglob("submissions")))
        store = suites.Store.of(w.place("evaluator").settings(SETS), SLUG, w.problem)
        self.assertEqual({store.suite(r["id"])["status"] for r in w.manifest["suites"][SLUG]}, {"retired"})
        with mock.patch.object(pilot, "evaluate_problem", side_effect=AssertionError("measured twice")):
            self.assertEqual(w.evaluate_pilot()["cases"], row["cases"])
        evaluation = json.loads((w.out / pilot.EVALUATION).read_text())
        text = pilot.report([evaluation], pilot.decide([evaluation]))
        for part in ("1 eligible, 0 fallback", "the control is this revision", "dry C5 pass, C5A pass (cross-reviewed)",
                     "tokens unknown", "ordinary +0.2"):
            self.assertIn(part, text)

    def test_the_reading_is_what_each_run_wrote(self):
        w = World(self, incumbent=None)
        w.values |= TEAM_VALUES
        w.defeats = ["gpt-m1-h(opus)"]  # a required case the team adds during its run
        records = w.both()
        for name, record in records.items():
            found = w.read(name)
            self.assertEqual((found.evidence, found.reviews, found.control), ([], [], None))
            self.assertEqual({e["name"] for e in found.entries if e["kind"] == "nominee"},
                             {r["name"] for r in [*record["shortlist"], *record.get("apart", [])]})
        found = w.read("combined")
        self.assertEqual(found.calls, w.team.st["paired"]["calls_used"])
        required, = found.required.regression
        union, _ = pilot.union_required(w.problem, w.place("evaluator"), SETS, {
            n: (w.place(n), w.read(n)) for n in records}, reserved=set())
        self.assertIn(required.path, [c.path for c in union])  # the control's candidates face it too
        self.assertEqual(set(found.kits), set(combined.VERIFIERS.values()))
        self.assertEqual(set(w.read("control").kits), set(NAMES))
        with mock.patch.object(pilot.team_evidence, "defects", return_value={"opus": "unsound", "gpt": ""}):
            self.assertIsNone(w.read("combined").kits["verify-opus"])  # as finalize: a defective kit is no gate
        (w.folder("combined") / "team" / "required.json").write_text("{")
        self.assertIn("required list", " ".join(w.read("combined").evidence))

    def test_a_mixed_solver_needs_both_models_and_one_veto_holds_it(self):
        w = World(self, incumbent=None)
        w.values |= TEAM_VALUES
        w.both()
        w.team.model.release = lambda messages, model: approval(messages, decision="PASS" if model == OPUS else "HOLD")
        arm = w.evaluate_pilot(approve=True)["arms"]["combined"]
        self.assertEqual((arm["release"]["c5"], arm["release"]["c5a"]), ("pass", "hold"))
        self.assertEqual(arm["standing"]["status"], "unresolved")

    def test_an_uncovered_change_fails_the_reviews(self):
        w = World(self, incumbent=None)
        w.values |= TEAM_VALUES
        w.both()
        with mock.patch.object(changes, "team_coverage", side_effect=lambda team, sha, pin: changes.Coverage(
                sha, None, ("claude", "gpt"), (OPUS, ASTRA), (), ("a change is missing",), {})):
            arm = w.evaluate_pilot()["arms"]["combined"]
        self.assertTrue(arm["reviews"])
        self.assertEqual({c["review"] for c in arm["candidates"]}, {None})
        self.assertNotIn(arm["selection"]["outcome"], (selection.FIRST, selection.PROMOTE))

    def test_a_cross_reviewed_solver_is_measured_beside_an_independent_incumbent_and_never_wins(self):
        w = World(self)
        w.values |= TEAM_VALUES  # a mixed-author fresh solver must still respect the incumbent's review status
        with mock.patch.object(registry, "review_status", side_effect=lambda s, k, sha: (
                registry.INDEPENDENT if sha == w.sha else None)):
            w.both()
            arm = w.evaluate_pilot()["arms"]["combined"]
        apart = [c for c in arm["candidates"] if c["review"] == changes.STATUS_CROSS]
        self.assertTrue(apart)
        for candidate in apart:
            self.assertIn("never displaces", " ".join(candidate["blocked"]))
            self.assertIsNotNone(candidate["V"])
        self.assertNotIn(arm["selection"]["winner"], [c["sha256"][:12] for c in apart])

    def test_without_approval_c5a_is_not_run_and_never_passed(self):
        w = World(self, incumbent=None)
        w.values |= TEAM_VALUES
        w.both()
        with mock.patch.object(llm, "chat", side_effect=AssertionError("a model was asked")):
            row = w.evaluate_pilot()
        for name in ("control", "combined"):
            self.assertEqual((row["arms"][name]["release"]["c5"], row["arms"][name]["release"]["c5a"]),
                             ("pass", "not run"))
            self.assertEqual(row["arms"][name]["standing"]["status"], "unresolved")
        evaluation = json.loads((w.out / pilot.EVALUATION).read_text())
        self.assertNotIn(pilot.decide([evaluation])["verdict"], (pilot.ADVANCE, pilot.REPEAT))

    def test_a_historical_winner_goes_through_its_own_release_step(self):
        w = World(self)
        w.both()
        place, found = w.place("control"), w.read("control")
        entry = next(e for e in found.entries if e["kind"] == "control") | {"name": "hist/x", "kind": "historical",
                                                                            "authors": [OPUS]}
        pilot._seal(w.place("evaluator"), closed=False)
        evaluator = w.place("evaluator")
        required = pilot.union_required(w.problem, evaluator, SETS, {"control": (place, found)}, reserved=set())
        row = pilot.dry_release(w.problem, "control", place, evaluator, found, entry,
                                {"outcome": selection.FIRST, "why": "best"}, required, python=algo_python(),
                                approve=True, log=lambda m: None)
        self.assertEqual((row["c5"], row["c5a"], row["review_status"]), ("pass", "pass", "independent"), row)

    def test_missing_evidence_leaves_the_suite_sealed(self):
        w = World(self)
        w.manifest = w.prepare_pilot()
        w.run_arm(pilot.CONTROL)
        row = w.evaluate_pilot()  # the experimental arm never finished
        self.assertFalse(row["opened"])
        self.assertIn("no finished final/paired.json", row["evidence"][0])
        store = suites.Store.of(w.place("evaluator").settings(SETS), SLUG, w.problem)
        self.assertEqual({store.suite(r["id"])["status"] for r in w.manifest["suites"][SLUG]}, {"frozen"})
        w.run_arm(pilot.EXPERIMENT)
        self.assertTrue(w.evaluate_pilot()["opened"])

    def test_an_interrupted_measurement_uses_the_suite_up(self):
        w = World(self)
        w.both()
        with mock.patch.object(pilot, "measure_and_select", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            w.evaluate_pilot()
        row = w.evaluate_pilot()
        self.assertIn("interrupted", row["evidence"][0])
        self.assertEqual(pilot.decide([json.loads((w.out / pilot.EVALUATION).read_text())])["verdict"], "inconclusive")

    def test_changed_bytes_changed_conditions_and_other_code_are_not_evaluated(self):
        w = World(self)
        w.both()
        with mock.patch.object(config, "code_revision", return_value={"digest": "other"}), \
                self.assertRaisesRegex(pilot.Refused, "not the code"):
            w.evaluate_pilot()
        manifest = json.loads((w.out / pilot.MANIFEST).read_text())
        changed = copy.deepcopy(manifest)
        changed["matched"]["protocols"]["combined"][SLUG]["selection"]["min_gain"] = 0.5
        (w.out / pilot.MANIFEST).write_text(json.dumps(changed))
        self.assertIn("prepared conditions", w.evaluate_pilot()["evidence"][0])
        (w.out / pilot.MANIFEST).write_text(json.dumps(manifest))
        for path in (w.folder("combined") / "team" / "solutions").glob("*/candidate.json"):
            data = json.loads(path.read_text())
            path.write_text(json.dumps(data | {"solver": data["solver"] + "\n# edited\n"}))
        row = w.evaluate_pilot()
        self.assertFalse(row["opened"])
        self.assertIn("bytes changed", " ".join(row["evidence"]))

    def test_a_case_either_arm_saw_leaves_the_evaluation_for_both(self):
        w = World(self)
        w.both()
        place = w.place("evaluator")
        pilot._seal(place, closed=False)
        case = pilot.suite_cases(place, SETS, w.problem, w.manifest["suites"][SLUG])[0]
        with w.place("combined").active():
            suites.Store.of(w.place("combined").settings(SETS), SLUG, w.problem).register(
                [Case("seen", case.path, 5, "train")], run="x")
        row = w.evaluate_pilot()
        self.assertEqual((row["overlap"], row["opened"]), (1, True))
        self.assertNotIn(suites.hashes(case.path)[0], row["cases"])  # fresh evidence is what was scored
        self.assertEqual(len(row["cases"]) + 1, sum(len(r["cases"]) for r in w.manifest["suites"][SLUG]))

    def test_neutral_comparison_marks_extremes_for_both_arms(self):
        w = World(self)
        w.both()
        with mock.patch.object(pilot, "select", wraps=pilot.select) as compare:
            self.assertTrue(w.evaluate_pilot()["opened"])
        self.assertEqual(compare.call_count, 2)
        for call in compare.call_args_list:
            cases = call.args[3]
            self.assertTrue(call.kwargs["policy"].advisory)
            self.assertTrue(any(c.kind == ADV_VALIDATION for c in cases))
            self.assertEqual([c.name for c in cases if feasibility.advisory(c)],
                             [c.name for c in cases if feasibility.extreme(c)])
        strict = w.place("evaluator").settings([*SETS, 'combined.extremes=block'])
        self.assertFalse(paired.promotion_policy(strict, matched_pilot=True).advisory)
        self.assertFalse(paired.promotion_policy(w.place("evaluator").settings(SETS)).advisory)

    def test_the_required_union_holds_both_arms_cases(self):
        w = World(self)
        w.both()
        arms = {arm.name: (w.place(arm.name), w.read(arm.name)) for arm in pilot.ARMS}
        lists = (arms["control"][1].kits["opus-author"], arms["combined"][1].required)  # a track's, the team's
        for k, kit in enumerate(lists):
            kit.regression.append(Case("same-name", w.variant(f"own-{k}"), 5, REGRESSION,
                                       expected=w.witnessed(f"own-{k}")))
            kit.regression.append(Case("shared", w.variant("shared"), 5 - k, REGRESSION,
                                       expected=w.witnessed("shared")))
        cases, record = pilot.union_required(w.problem, w.place("evaluator"), SETS, arms, reserved=set())
        self.assertEqual(record["problems"], [])
        self.assertEqual(len({c.name for c in cases}), 3)
        self.assertEqual([c.time_limit for c in cases if c.name == "shared"], [4])  # the stricter limit


class UncheckedTests(unittest.TestCase):
    """A problem without a published checker, both arms real offline runs."""

    def test_a_lost_self_test_stops_the_pilot_before_opening_validation(self):
        w = World(self, incumbent=None, checker=False)
        w.values |= TEAM_VALUES
        w.both()
        (w.folder("combined") / "verify-gpt" / pilot.team_evidence.SELF_TEST).unlink()
        row = w.evaluate_pilot(approve=True)
        self.assertFalse(row["opened"])
        self.assertIn("verifier defect (verify-gpt)", " ".join(row["evidence"]))

    def test_every_answer_is_judged_by_the_verifiers_of_both_arms(self):
        w = World(self, incumbent=None, checker=False)
        w.values |= TEAM_VALUES
        w.both()
        folders = {(w.folder("control") / n).resolve() for n in NAMES} | {
            (w.folder("combined") / n).resolve() for n in combined.VERIFIERS.values()}
        real, judges = engine.evaluate, []

        def spy(source, cases, **kw):
            judges.append((str(kw.get("keep")), kw["checker"]))
            return real(source, cases, **kw)

        with mock.patch.object(engine, "evaluate", side_effect=spy):
            row = w.evaluate_pilot(approve=True)
        self.assertEqual(row["evidence"], [])
        shared = [j for keep, j in judges if "/evaluation/" in keep]
        self.assertTrue(shared)
        for judge in shared:
            self.assertEqual((set(judge.runs), judge.required), (folders, 4))
        for name in ("control", "combined"):  # an arm's own release step keeps its own two verifiers
            own = [j for keep, j in judges if f"/dry/{name}/" in keep]
            self.assertTrue(own)
            self.assertEqual({(frozenset(j.runs), j.required) for j in own},
                             {(frozenset(f for f in folders if w.folder(name).resolve() in f.parents), 2)})
            self.assertEqual(row["arms"][name]["release"]["c5a"], "pass", row["arms"][name]["release"])

    def test_a_disagreement_holds_both_arms(self):
        w = World(self, incumbent=None, checker=False)
        w.values |= TEAM_VALUES
        w.both()
        real = engine.evaluate

        def unsettled(source, cases, **kw):
            report = real(source, cases, **kw)
            if tag_of(source) != MIXED or "/evaluation/" not in str(kw["keep"]):
                return report
            first, *rest = report.results
            lost = RunResult(first.case, first.kind, CHECKER_ERROR, recompute.UNSETTLED, None, 1.0, 0.1, 5)
            return Report([lost, *rest])

        with mock.patch.object(engine, "evaluate", side_effect=unsettled):
            row = w.evaluate_pilot(approve=True)
        self.assertIn("no decision for either arm", " ".join(row["evidence"]))
        self.assertTrue(all("standing" not in arm for arm in row["arms"].values()))
        self.assertEqual(pilot.decide([json.loads((w.out / pilot.EVALUATION).read_text())])["verdict"], "inconclusive")

    def test_the_suite_needs_two_earlier_verifiers_or_writes_its_own(self):
        w = World(self, checker=False)
        old = w.history / "runs" / SLUG / "old"
        self.assertEqual(pilot.witness_kits(w.history, SLUG, list(NAMES)), tuple(old / n for n in NAMES))
        (old / NAMES[0] / "a5_private" / "kit.json").unlink()
        with self.assertRaisesRegex(pilot.Refused, "no two A5 verifiers"):
            w.prepare_pilot()

        def prepare(problem, ctx):
            ctx.save("a5_private/kit.json", Kit([], f"# new {ctx.run_dir.name}\n", [], []).to_dict())

        with mock.patch.object(a5, "prepare", side_effect=prepare):
            self.assertTrue(w.prepare_pilot(write_generators=True)["suites"][SLUG])


class NeutralJudgeTests(Judged):
    """The judge of both arms' verifiers on real answers (tests/test_recompute.py's verifiers and solvers)."""

    def judge(self, *verifiers: str) -> recompute.Judge:
        names = [*(f"control/{n}" for n in NAMES), *(f"combined/{n}" for n in combined.VERIFIERS.values())]
        for name, verifier in zip(names, verifiers):
            self.kit(name, verifier)
        arms = {arm: (None, pilot.Shortlist(self.tmp / arm, kits=dict.fromkeys(kits))) for arm, kits in (
            ("control", NAMES), ("combined", combined.VERIFIERS.values()))}
        return pilot.neutral_judge(self.problem, arms, python=self.python)

    def test_all_four_must_agree_and_no_arm_judges_alone(self):
        sound = [VERIFIER, SECOND, VERIFIER + "\n# team\n", SECOND + "\n# team\n"]
        judge = self.judge(*sound)
        self.assertEqual((self.one(HONEST, judge).status, self.one(HONEST, judge).objective), (OK, 7.0))
        self.assertEqual(self.one(LIAR, judge).status, INFEASIBLE)
        rejects = ("def verify(instance, solution):\n"
                   "    return {'feasible': False, 'violations': ['no'], 'objective': None}\n")
        for k in range(4):  # one dissenting verifier, of whichever arm, leaves no verdict
            with self.subTest(verifier=k):
                shutil.rmtree(self.tmp / "control")
                shutil.rmtree(self.tmp / "combined")
                found = self.one(HONEST, self.judge(*(rejects if i == k else v for i, v in enumerate(sound))), TWO)
                self.assertEqual(found.status, CHECKER_ERROR)
        shutil.rmtree(self.tmp / "combined" / "verify-gpt")
        self.assertEqual(self.one(HONEST, self.judge(*sound[:3])).status, CHECKER_ERROR)  # a missing one is no assent

    def test_a_published_checker_judges_alone(self):
        self.assertEqual(pilot.neutral_judge(toy_problem(), {"control": (None, pilot.Shortlist(self.tmp))},
                                             python=self.python), toy_problem().checker)


class SelectionRules(unittest.TestCase):
    """The standing rules of a final step, on fake measurements."""

    def decide(self, **entry):
        entries = [{"name": "control", "kind": "control", "sha256": "c", "review": "independent"},
                   {"name": "new", "kind": "nominee", "sha256": "n", "review": "independent",
                    "authors": [OPUS]} | entry]
        with mock.patch.object(selection, "head_to_head", return_value={}) as rule:
            _, blocked = pilot.select(
                pilot.Shortlist(Path("/r"), entries=entries), {"c": "control", "n": "new"}, {}, [],
                texts={"control": "", "new": ""}, direction="maximize", policy=None, sealed=set())
        self.assertEqual(rule.call_args.kwargs["extra_blockers"], blocked)
        return blocked

    def test_what_may_not_win_is_blocked(self):
        self.assertEqual(self.decide(), {})
        self.assertIn("new", self.decide(apart="it never displaces the incumbent"))
        self.assertIn("new", self.decide(review=None))
        self.assertIn("new", self.decide(kind="archived", authors=[]))

    def test_the_time_a_problem_waited_between_waves_is_not_its_own(self):
        found = pilot.Shortlist(Path("/r"), budget={"declared": 100.0}, record={
            "time": 900.0, "seconds": 50.0, "budget": {"clock": {"paused_s": 300.0}}})
        self.assertEqual(pilot.elapsed(found), 550.0)


class UsageTests(unittest.TestCase):
    def rows(self, *rows) -> dict:
        w = Paired(self)
        (w.tmp / "sub").mkdir()
        (w.tmp / "sub" / "calls.jsonl").write_text("\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows))
        return pilot.usage(w.tmp, ["/evaluator"], {})

    def test_requests_replies_tokens_wait_and_leaks(self):
        ok = {"model": "m", "reply": "x", "usage": TOKENS, "seconds": 2}
        found = self.rows(ok, ok, {"model": "m", "error": "503", "seconds": 3},
                          {"model": "m", "error": "cut", "rejected": "cut", "usage": TOKENS})
        self.assertEqual((found["attempted"], found["replies"], found["wait_s"]), (4, 2, 7.0))
        self.assertEqual(found["tokens"], {"m": [300, 30]})  # a rejected response was paid for
        self.assertIsNone(self.rows(ok, {"model": "m", "reply": "x"})["tokens"])  # unknown, never low
        self.assertIsNone(self.rows(ok, "{broken")["tokens"])
        self.assertEqual(self.rows(ok | {"messages": "see /evaluator/x"})["leaks"], 1)

    def test_a_missing_empty_or_cut_call_record_is_an_unknown_cost(self):
        w = Paired(self)
        for folder, roles in (("team", ("a2:build", "a3")), ("verify-opus", ("a5:verifier",)),
                              ("final", ("a5:release",))):
            (w.tmp / folder).mkdir()
            (w.tmp / folder / "calls.jsonl").write_text("\n".join(json.dumps(
                {"role": role, "model": "m", "reply": "x", "usage": TOKENS}) for role in roles))
        for calls, known in (({"a2": 1, "a3": 1, "a5": 1}, True), ({"a3": 3}, True),  # requests a search left in flight
                             ({"a2": 2}, False), ({"a4": 1}, False), ({"a5": 2}, False)):  # the final step's is apart
            with self.subTest(calls):
                self.assertEqual(pilot.usage(w.tmp, [], calls)["tokens"] is not None, known)
        (w.tmp / "verify-opus" / "calls.jsonl").write_text("")
        self.assertIsNone(pilot.usage(w.tmp, [], {"a5": 1})["tokens"])


class BudgetTests(unittest.TestCase):
    def check(self, calls=None, *, chain=0, c5_s=None, chain_started=None, **final) -> dict:
        budget = {"compute_minutes": 540, "calls_total": {"a2": 32, "a3": 80, "a4": 60}}
        found = pilot.Shortlist(Path("/r"), budget=budget, calls=calls or {"a3": 80}, chain_calls=chain,
                                c5_grant_s=900.0, chain_grant_s=600.0, chain_started=chain_started, record={
            "budget": {"tracks_unused_s": 100.0, "unused_s": 50.0, "clock": {"deadline": 10000.0}} | final, paired.TIMING: {"c5_s": c5_s}})
        return pilot.budget_check(found, found)

    def test_the_final_step_counts_and_a_missing_time_is_unknown(self):
        self.assertTrue(self.check()["respected"])
        self.assertTrue(self.check(unused_s=-200.0)["respected"])  # a replay in flight at the deadline
        late = self.check(unused_s=-900.0)
        self.assertEqual((late["respected"], late["why"]), (False, ["the final step ended 900 s after its deadline"]))
        for key in ("tracks_unused_s", "unused_s"):
            self.assertIsNone(self.check(**{key: None})["respected"])

    def test_c5_may_use_what_it_is_granted_from_its_start(self):
        for c5_s, unused, respected in ((850.0, -800.0, True),  # started 50 s before the deadline
                                        (3000.0, -800.0, False),  # started with more than its grant left
                                        (850.0, -1300.0, False),  # the comparison before it ended too late
                                        (None, -800.0, False)):  # no C5 ran
            with self.subTest(c5_s=c5_s, unused=unused):
                self.assertIs(self.check(c5_s=c5_s, unused_s=unused)["respected"], respected)

    def test_the_final_steps_chain_may_use_its_reserve_from_its_start(self):
        for started, c5_s, unused, respected in (
                (9950.0, None, -540.0, True),  # started 50 s before the deadline
                (9000.0, None, -540.0, False),  # started with more than its reserve left
                (9950.0, None, -900.0, False), (None, None, -540.0, False),  # no chain constructed
                (10850.0, 1500.0, -1450.0, True)):  # after a C5 that began 50 s before the deadline and held
            with self.subTest(started=started, unused=unused):
                self.assertIs(self.check(c5_s=c5_s, chain_started=started, unused_s=unused)["respected"], respected)

    def test_the_final_chains_start_and_reserve_are_read_from_its_run(self):
        w = World(self, incumbent=None)
        w.manifest = w.prepare_pilot()
        w.blocked = {f"{side}-": {w.problem.public[0].name} for side in ("gpt", "opus")}  # nothing passes: it constructs
        w.run_arm(pilot.EXPERIMENT)
        found = w.read(pilot.EXPERIMENT)
        self.assertEqual(found.chain_grant_s, 60.0 * w.base.extra["sections"]["fallback"]["reserve_minutes"])
        self.assertLessEqual(found.chain_started, found.record["time"] + found.record["seconds"])

    def test_a_granted_call_is_no_overspending(self):
        for calls, chain, respected in (
                ({"a3": 140, "a4": 0}, 0, True), ({"a3": 90, "a4": 50}, 0, True),  # A3 used what A4 left
                ({"a3": 91, "a4": 50}, 0, False), ({"a3": 80, "a4": 61}, 0, False),
                ({"a2": 38}, 0, False), ({"a2": 38}, 6, True), ({"a2": 39}, 6, False)):  # a guaranteed chain's own
            with self.subTest(calls=calls, chain=chain):
                self.assertIs(self.check(calls, chain=chain)["respected"], respected)

    def test_a_tracks_guaranteed_chain_is_read_from_its_history(self):
        w = World(self, incumbent=None)
        w.manifest = w.prepare_pilot()
        w.blocked = {"control-": {w.problem.public[0].name}}
        for name in ("review_first_run", "review_baseline"):
            w.reviews[name] = ["HOLD"] * 100
        w.run_arm(pilot.CONTROL)
        found = w.read(pilot.CONTROL)
        self.assertEqual(found.evidence, [])
        self.assertEqual(found.chain_calls, 2 * w.base.extra["sections"]["fallback"]["calls"])  # one in each track


def arm(status="eligible", **over) -> dict:
    return {"standing": {"status": status, "sha": "s" if status == "eligible" else None, "kept": False},
            "reviews": [], "isolation": [], "budget": {"respected": True, "why": []},
            "usage": {"tokens": {"m": [100, 100]}, "attempted": 5, "replies": 5, "wait_s": 1.0}, "seconds": 100.0,
            "selection": {"outcome": "first"}, "release": None, "candidates": []} | over


def evaluation(control=None, combined=None, *, loss=False, cases=("a",), name="p1", code="c", conditions="k",
               **row) -> dict:
    control, combined = control or arm(), combined or arm()
    return {"pilot": name, "slugs": ["x"], "code": code, "conditions": conditions, "problems": {"x": {
        "slug": "x", "opened": True, "evidence": [], "cases": list(cases), "arms": {"control": control,
                                                                                  "combined": combined},
        "quality": {"evidence": "complete", "loss": loss, "gain": {"V": 0.0, "Q": 0.0},
                    "noise": {"V": 0.0, "Q": 0.0}}} | row}}


CHEAP = {"tokens": {"m": [50, 100]}, "attempted": 5, "replies": 5, "wait_s": 1.0}


class DecisionTests(unittest.TestCase):
    def test_every_clause(self):
        fewer = {"tokens": {"m": [100, 100]}, "attempted": 1, "replies": 1, "wait_s": 1.0}
        mixed = {"tokens": {"m": [50, 200]}, "attempted": 5, "replies": 5, "wait_s": 1.0}
        blind = {"tokens": None, "attempted": 5, "replies": 5, "wait_s": 1.0}
        table = [
            ("gains coverage", evaluation(arm("fallback"), arm()), "repeat"),
            ("coverage over no solver at all", evaluation(arm("none"), arm()), "repeat"),
            ("cheaper, no quality loss", evaluation(combined=arm(usage=CHEAP)), "repeat"),
            ("faster, no quality loss", evaluation(combined=arm(seconds=90.0)), "repeat"),
            ("cheaper but worse", evaluation(combined=arm(usage=CHEAP), loss=True), "stop"),
            ("no benefit", evaluation(), "stop"),
            ("fewer calls alone are no saving", evaluation(combined=arm(usage=fewer)), "stop"),
            ("tokens moved, no prices", evaluation(combined=arm(usage=mixed)), "inconclusive"),
            ("unknown tokens", evaluation(combined=arm(usage=blind)), "inconclusive"),
            ("unknown time", evaluation(combined=arm(seconds=None)), "inconclusive"),
            ("unknown quality", evaluation(combined=arm(usage=CHEAP), loss=None), "inconclusive"),
            ("loses an eligible problem", evaluation(arm(), arm("fallback", usage=CHEAP)), "stop"),
            ("eligible became unresolved", evaluation(arm(), arm("unresolved", usage=CHEAP)), "inconclusive"),
            ("unresolved control is no gain", evaluation(arm("unresolved"), arm()), "inconclusive"),
            ("a review failed", evaluation(combined=arm(usage=CHEAP, reviews=["x: HOLD"])), "stop"),
            ("isolation failed", evaluation(combined=arm(usage=CHEAP, isolation=["leak"])), "stop"),
            ("isolation unchecked", evaluation(combined=arm(usage=CHEAP, isolation=None)), "inconclusive"),
            ("over budget", evaluation(combined=arm(usage=CHEAP, budget={"respected": False, "why": ["+1"]})), "stop"),
            ("budget unknown", evaluation(combined=arm(usage=CHEAP, budget={"respected": None})), "inconclusive"),
            ("the control broke a rule", evaluation(arm(reviews=["x"]), arm(usage=CHEAP)), "inconclusive"),
            ("evidence missing", evaluation(arm("none"), arm(), evidence=["gone"]), "inconclusive"),
            ("not opened", evaluation(arm("none"), arm(), opened=False), "inconclusive"),
            ("an arm missing", evaluation(arm("none"), arm(), arms={"control": arm()}), "inconclusive"),
            ("unreadable", {}, "inconclusive"),
        ]
        for name, found, verdict in table:
            with self.subTest(name):
                self.assertEqual(pilot.decide([found])["verdict"], verdict)
        self.assertEqual(pilot.decide([])["verdict"], "inconclusive")

    def test_prices_make_moved_tokens_comparable(self):
        found = evaluation(combined=arm(usage={"tokens": {"m": [50, 110]}, "attempted": 5, "replies": 5, "wait_s": 1}))
        self.assertEqual(pilot.decide([found], {"m": [1, 1]})["verdict"], "repeat")
        self.assertEqual(pilot.decide([found], {"m": [1, 9]})["verdict"], "stop")
        self.assertEqual(pilot.decide([found], {})["verdict"], "inconclusive")

    def test_advance_needs_the_same_benefit_on_fresh_cases_and_unchanged_code(self):
        first = evaluation(arm("none"), arm(), cases=["a"])
        table = [
            ("repeated", evaluation(arm("fallback"), arm(), cases=["b"], name="p2"), "advance"),
            ("same cases", evaluation(arm("none"), arm(), cases=["a", "b"], name="p2"), "repeat"),
            ("cases not recorded", evaluation(arm("none"), arm(), cases=[], name="p2"), "repeat"),
            ("another benefit", evaluation(combined=arm(usage=CHEAP), cases=["b"], name="p2"), "repeat"),
            ("other code", evaluation(arm("none"), arm(), cases=["b"], name="p2", code="d"), "repeat"),
            ("other conditions", evaluation(arm("none"), arm(), cases=["b"], name="p2", conditions="l"), "repeat"),
            ("not repeated", evaluation(cases=["b"], name="p2"), "stop"),
            ("unreadable repeat", {}, "inconclusive"),
        ]
        for name, second, verdict in table:
            with self.subTest(name):
                self.assertEqual(pilot.decide([first, second])["verdict"], verdict)

    def test_a_saving_is_measured_where_both_arms_are_eligible(self):
        def two(control, combined, first=None) -> dict:
            """x: eligible in both arms, the experiment as `first`; y: the arms given."""
            found = evaluation(combined=first)
            found["slugs"].append("y")
            found["problems"]["y"] = evaluation(control, combined)["problems"]["x"] | {"slug": "y"}
            return found

        quick, slow = {"usage": CHEAP, "seconds": 5.0}, {"seconds": 900.0}
        table = [
            ("only on a problem neither solved", two(arm("none"), arm("none", **quick)), "stop"),
            ("only on a problem both left unresolved", two(arm("unresolved"), arm("unresolved", **quick)),
             "inconclusive"),
            ("a control's unresolved solver may be lost", two(arm("unresolved"), arm("none"), arm(**quick)),
             "inconclusive"),
            ("on the solved problem", two(arm("none"), arm("none"), arm(**quick)), "repeat"),
            ("lost again on the other problem", two(arm("none"), arm("none", **slow), arm(seconds=90.0)), "stop"),
        ]
        for name, found, verdict in table:
            with self.subTest(name):
                self.assertEqual(pilot.decide([found])["verdict"], verdict)

    def test_unresolved_and_fallback_are_counted_apart(self):
        found = pilot.judge(evaluation(arm("fallback"), arm("unresolved")))["counts"]
        self.assertEqual((found["control"]["fallback"], found["control"]["eligible"]), (1, 0))
        self.assertEqual((found["combined"]["unresolved"], found["combined"]["eligible"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
