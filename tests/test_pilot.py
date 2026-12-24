"""The matched pilot (fora/pilot.py), offline: both arms run through the paired harness (test_paired.Paired: mocked
agents, a fake engine, the production comparison, C5 and approval) in the places `prepare` built; the combined arm's
folder is then written in its own layout. The decision rule is table-driven.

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

from fora import config, coordinator, llm, pilot, registry, selection, suites
from fora import problem as problem_loader
from fora.agents import a5_checker as a5
from fora.types import ADV_VALIDATION, REGRESSION, VALIDATION, Case
from tests.support import FIXTURES, ROOT, algo_python
from tests.test_paired import ASTRA, NAMES, OPUS, Paired, tag_of, tagged

SLUG = "toyknap"
SETS = ["run.docker=false", "run.literature=false", "paired.compute_minutes=300"]
TOKENS = {"prompt_tokens": 100, "completion_tokens": 10}


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*"))
            if p.is_file() and not p.name.endswith(".lock")}


class World(Paired):
    """A live-like parent folder (registry beside a worktree with its history) and a pilot prepared from it."""

    def __init__(self, test, *, incumbent: str | None = "inc", generators=NAMES):
        super().__init__(test)
        self.arm = ""  # prefixes every tag the agents write, so the arms' solvers have different bytes
        self.live, self.history = self.tmp / "live", self.tmp / "live" / "worktree"
        self.out = self.tmp / "pilot"
        shutil.copytree(FIXTURES / "problems" / SLUG, self.history / "data" / "problems" / SLUG)
        for folder in ("algorithms/toyknap", "submissions/round", "state/memory"):
            (self.history / folder).mkdir(parents=True)
            (self.history / folder / "kept.txt").write_text(folder)
        (self.history / "state" / "usage.jsonl").write_text('{"model": "live"}\n')
        for name in generators:
            folder = self.history / "runs" / SLUG / "old" / name
            for spec in a5.SUITES.values():
                (folder / "a5_private" / "suites" / spec["folder"]).mkdir(parents=True)
                (folder / "a5_private" / "suites" / spec["folder"] / "generator.py").write_text(f"# {name}\n")
            (folder / "failure-history.json").write_text(json.dumps({"entries": [], "earlier": []}))
        os.environ["FORA_REGISTRY"] = str(self.live / "registry")  # restored by the harness's environment patch
        (self.live / "registry").mkdir()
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
        return type(made)(solver=tagged(self.arm + tag_of(made.solver)), origin=made.origin, method=made.method,
                          formulation_version=made.formulation_version)

    def prepare_pilot(self, **kw) -> dict:
        return pilot.prepare([SLUG], self.out, **{"sets": SETS, "source": ROOT, "history": self.history,
                                                  "data": self.history / "data", "python": algo_python(),
                                                  "log": lambda m: None} | kw)

    def place(self, name: str) -> pilot.Place:
        return pilot.place_of(self.out, name)

    def folder(self, name: str) -> Path:
        return self.place(name).root / "runs" / SLUG / self.manifest["pilot"]

    def run_arm(self, arm: pilot.Arm) -> dict:
        """One arm's whole run in its place, its agents' tags prefixed with the arm's name."""
        place = self.place(arm.name)
        self.arm, self.root, self.run_dir = f"{arm.name}-", place.root, self.folder(arm.name)
        self.sets = [*SETS, *arm.sets]
        self.problem = problem_loader.load(place.root / "data" / "problems" / SLUG)
        with place.active(), mock.patch.object(self, "tmp", place.root):
            self.base = self.settings(None)
            return self.run()

    def as_combined(self, *, status="cross-reviewed", authors=(OPUS, ASTRA), only: str | None = None) -> None:
        """Rewrite the experimental arm's folder in the combined layout: one portfolio in the run folder."""
        folder = self.folder(pilot.EXPERIMENT)
        record = json.loads((folder / "final" / "paired.json").read_text())
        record["shortlist"] = [row | {"authors": list(authors), "review_status": status} for row in record["shortlist"]
                               if only in (None, row["name"])]
        used: dict = {}
        for name in NAMES:
            shutil.copytree(folder / name / "solutions", folder / "solutions", dirs_exist_ok=True)
            for role, n in coordinator.load_state(folder / name)["paired"]["calls_used"].items():
                used[role] = used.get(role, 0) + n
        record["budget"]["calls_used"] = used
        (folder / "final" / "combined.json").write_text(json.dumps(record))
        (folder / "final" / "paired.json").unlink()

    def both(self, **combined) -> None:
        self.manifest = self.prepare_pilot()
        for arm in pilot.ARMS:
            self.run_arm(arm)
        self.as_combined(**combined)

    def evaluate_pilot(self, **kw) -> dict:
        result = pilot.evaluate(self.out, python=algo_python(), log=lambda m: None, **kw)
        return result["problems"][SLUG]


class PrepareTests(unittest.TestCase):
    def test_arms_start_equal_isolated_and_the_suite_is_closed(self):
        w = World(self)
        w.manifest = m = w.prepare_pilot()
        control, combined, evaluator = (w.place(n) for n in ("control", "combined", "evaluator"))
        self.assertEqual(pilot.tree_digest(control.registry), pilot.tree_digest(combined.registry))
        self.assertEqual(m["matched"]["snapshot"]["control"], m["matched"]["snapshot"]["combined"])
        for place in (control, combined):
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
        self.assertEqual(m["matched"]["calls_total"]["a2"], 2 * config.load().budget["calls"]["a2"])
        self.assertEqual(tree(w.live), w.before)

    def test_commands_name_isolated_places_and_run_the_arms_in_turn(self):
        w = World(self)
        m = w.prepare_pilot()
        rows = pilot.launch_commands(w.out)
        self.assertEqual([what for what, _ in rows], ["control", "combined", "evaluate"])
        for (what, command), flag in zip(rows, ("--paired", "--combined")):
            for part in (f"FORA_REGISTRY={w.place(what).registry}", f"FORA_STATE_DIR={w.place(what).root / 'state'}",
                         f"fora.run {flag} {SLUG} --run-id {m['pilot']}", "--set run.docker=false"):
                self.assertIn(part, command)
        self.assertIn(f"cd {w.place('evaluator').root}", rows[2][1])

    def test_only_the_mode_may_differ(self):
        base = {"configuration": {"combined": {}, "budget": {"calls": {"a2": 16}}}, "review": {"experiment": "x"}}
        other = copy.deepcopy(base)
        other["configuration"]["combined"]["enabled"] = True
        other["review"]["experiment"] = "y"
        self.assertEqual(pilot.differences(pilot.ARMS[1], base, other), [])
        other["configuration"]["budget"]["calls"]["a2"] = 32
        self.assertEqual(pilot.differences(pilot.ARMS[1], base, other), ["configuration.budget.calls.a2"])
        w = World(self)
        extra = pilot.Arm("combined", "--combined", ("combined.enabled=true", "budget.calls.a2=20"), "combined",
                          pilot.ARMS[1].differs)
        with mock.patch.object(pilot, "ARMS", (pilot.ARMS[0], extra)), \
                self.assertRaisesRegex(pilot.Refused, "differ in more than the mode"):
            w.prepare_pilot()
        self.assertFalse(w.out.exists())  # a refused preparation leaves nothing behind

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
    def test_one_measurement_two_decisions_two_dry_releases_and_nothing_published(self):
        w = World(self)
        w.values = {"inc": 10.0, "control-opus-author-m1-h": 11.0, "combined-opus-author-m1-h": 13.0}
        w.both(status="independent", authors=(OPUS,), only="O/fresh")
        places = {n: tree(w.place(n).registry) | tree(w.place(n).root / "algorithms") for n in ("control", "combined")}
        self.assertEqual(tree(w.live), w.before)  # each arm's finalize published into its own registry only
        for name in places:
            place = w.place(name)
            with place.active():
                key = registry.key_of(w.problem, place.settings(SETS))
                self.assertNotEqual(registry.view(place.settings(SETS), key)["incumbent"], w.sha)
        seen = []
        real = pilot.engine.evaluate
        with mock.patch.object(pilot.engine, "evaluate", side_effect=lambda source, cases, **kw: (
                seen.append((tag_of(source), str(kw.get("keep")), {c.name for c in cases})),
                real(source, cases, **kw))[1]):
            row = w.evaluate_pilot(approve=True)
        self.assertEqual(row["evidence"], [])
        union = [(tag, frozenset(cases)) for tag, keep, cases in seen if keep.endswith("/pilot")]
        self.assertEqual(len(union), len({tag for tag, _ in union}))  # exact bytes ran once, the shared control too
        self.assertEqual(len({cases for _, cases in union}), 1)  # on identical cases
        self.assertIn("inc", {tag for tag, _ in union})
        for name, value in (("control", 11.0), ("combined", 13.0)):
            arm = row["arms"][name]
            self.assertEqual(arm["selection"]["outcome"], selection.PROMOTE)
            self.assertEqual((arm["release"]["c5"], arm["release"]["c5a"]), ("pass", "pass"))
            self.assertEqual(arm["standing"]["status"], "eligible")
            self.assertEqual(max(c["V"] for c in arm["candidates"]), value / 10)
            self.assertEqual((arm["reviews"], arm["isolation"]), ([], []))
            self.assertEqual(arm["budget"], {"respected": True, "why": []})
        self.assertEqual(row["quality"]["evidence"], "complete")
        self.assertAlmostEqual(row["quality"]["gain"]["V"], 0.2)
        # published nothing: the live-like world and both arms' registries and algorithms are byte for byte as before
        self.assertEqual(tree(w.live), w.before)
        for name, before in places.items():
            now = tree(w.place(name).registry) | tree(w.place(name).root / "algorithms")
            self.assertEqual({k: v[0] for k, v in now.items()}, {k: v[0] for k, v in before.items()})
        self.assertFalse(list(w.place("evaluator").folder.glob("dry/*/*/AgenticOR/algorithms/*/solve.py")))
        store = suites.Store.of(w.place("evaluator").settings(SETS), SLUG, w.problem)
        self.assertEqual({store.suite(r["id"])["status"] for r in w.manifest["suites"][SLUG]}, {"retired"})
        with mock.patch.object(pilot, "evaluate_problem", side_effect=AssertionError("measured twice")):
            self.assertEqual(w.evaluate_pilot()["cases"], row["cases"])
        text = pilot.report([json.loads((w.out / pilot.EVALUATION).read_text())],
                            pilot.decide([json.loads((w.out / pilot.EVALUATION).read_text())]))
        self.assertIn("dry C5 pass, C5A pass", text)

    def test_without_approval_c5a_is_not_run_and_never_passed(self):
        w = World(self, incumbent=None)
        w.both(status="cross-reviewed")
        with mock.patch.object(llm, "chat", side_effect=AssertionError("a model was asked")):
            row = w.evaluate_pilot()
        for name in ("control", "combined"):
            self.assertEqual((row["arms"][name]["release"]["c5"], row["arms"][name]["release"]["c5a"]),
                             ("pass", "not run"))
            self.assertEqual(row["arms"][name]["standing"]["status"], "unresolved")
        evaluation = json.loads((w.out / pilot.EVALUATION).read_text())
        self.assertNotIn(pilot.decide([evaluation])["verdict"], (pilot.ADVANCE, pilot.REPEAT))

    def test_a_solver_by_both_families_is_never_approved_by_one_of_them(self):
        w = World(self, incumbent=None)
        w.both(status="cross-reviewed")
        arm = w.evaluate_pilot(approve=True)["arms"]["combined"]
        self.assertEqual((arm["release"]["c5"], arm["release"]["c5a"]), ("pass", "not run"))
        self.assertEqual({c["review"] for c in arm["candidates"]}, {"cross-reviewed"})

    def test_a_false_claim_of_independence_fails_the_reviews(self):
        w = World(self, incumbent=None)
        w.both(status="independent", authors=(OPUS, ASTRA))
        arm = w.evaluate_pilot()["arms"]["combined"]
        self.assertTrue(arm["reviews"])
        self.assertEqual({c["review"] for c in arm["candidates"]}, {None})
        self.assertNotIn(arm["selection"]["outcome"], (selection.FIRST, selection.PROMOTE))

    def test_missing_evidence_leaves_the_suite_sealed(self):
        w = World(self)
        w.manifest = w.prepare_pilot()
        w.run_arm(pilot.ARMS[0])
        row = w.evaluate_pilot()  # the experimental arm never finished
        self.assertFalse(row["opened"])
        self.assertIn("no finished final/combined.json", row["evidence"][0])
        store = suites.Store.of(w.place("evaluator").settings(SETS), SLUG, w.problem)
        self.assertEqual({store.suite(r["id"])["status"] for r in w.manifest["suites"][SLUG]}, {"frozen"})
        w.run_arm(pilot.ARMS[1])
        w.as_combined()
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
        path = next((w.folder("combined") / "solutions").glob("*/candidate.json"))
        for path in (w.folder("combined") / "solutions").glob("*/candidate.json"):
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

    def test_the_required_union_holds_both_arms_cases(self):
        w = World(self)
        w.both()
        arms = {}
        for k, arm in enumerate(pilot.ARMS):
            place = w.place(arm.name)
            with place.active():
                found = pilot.LAYOUTS[arm.layout](place, w.folder(arm.name), w.problem)
            found.kits[0][1].regression.append(Case("same-name", w.variant(f"own-{k}"), 5, REGRESSION,
                                                    expected=w.witnessed(f"own-{k}")))
            found.kits[0][1].regression.append(Case("shared", w.variant("shared"), 5 - k, REGRESSION,
                                                    expected=w.witnessed("shared")))
            arms[arm.name] = place, found
        cases, record = pilot.union_required(w.problem, w.place("evaluator"), SETS, arms, reserved=set())
        self.assertEqual(record["problems"], [])
        self.assertEqual(len({c.name for c in cases}), 3)
        self.assertEqual([c.time_limit for c in cases if c.name == "shared"], [4])  # the stricter limit


class SelectionRules(unittest.TestCase):
    """The per-arm decision's two standing rules, on fake measurements."""

    def decide(self, *, review, control_review):
        entries = [{"name": "control", "kind": "control", "sha256": "c", "text": "", "review": control_review},
                   {"name": "new", "kind": "nominee", "sha256": "n", "text": "", "review": review, "authors": [OPUS]}]
        with mock.patch.object(selection, "head_to_head", return_value={}) as rule:
            _, blocked = pilot.select(pilot.Shortlist(entries=entries), {"c": "control", "n": "new"}, {}, [],
                                      texts={"control": "", "new": ""}, direction="maximize", policy=None, sealed=set())
        self.assertEqual(rule.call_args.kwargs["extra_blockers"], blocked)
        return blocked

    def test_cross_reviewed_never_displaces_an_independent_incumbent(self):
        self.assertIn("new", self.decide(review="cross-reviewed", control_review="independent"))
        self.assertEqual(self.decide(review="cross-reviewed", control_review="cross-reviewed"), {})
        self.assertEqual(self.decide(review="independent", control_review="independent"), {})
        self.assertIn("new", self.decide(review=None, control_review=None))


class UsageTests(unittest.TestCase):
    def rows(self, *rows) -> dict:
        w = Paired(self)
        (w.tmp / "sub").mkdir()
        (w.tmp / "sub" / "calls.jsonl").write_text("\n".join(json.dumps(r) if isinstance(r, dict) else r for r in rows))
        return pilot.usage(w.tmp, ["/evaluator"])

    def test_requests_replies_tokens_wait_and_leaks(self):
        ok = {"model": "m", "reply": "x", "usage": TOKENS, "seconds": 2}
        found = self.rows(ok, ok, {"model": "m", "error": "503", "seconds": 3},
                          {"model": "m", "error": "cut", "rejected": "cut", "usage": TOKENS})
        self.assertEqual((found["attempted"], found["replies"], found["wait_s"]), (4, 2, 7.0))
        self.assertEqual(found["tokens"], {"m": [300, 30]})  # a rejected response was paid for
        self.assertIsNone(self.rows(ok, {"model": "m", "reply": "x"})["tokens"])  # unknown, never low
        self.assertIsNone(self.rows(ok, "{broken")["tokens"])
        self.assertEqual(self.rows(ok | {"messages": "see /evaluator/x"})["leaks"], 1)


def arm(status="eligible", **over) -> dict:
    return {"standing": {"status": status, "sha": "s" if status == "eligible" else None, "kept": False},
            "reviews": [], "isolation": [], "budget": {"respected": True, "why": []},
            "usage": {"tokens": {"m": [100, 100]}, "attempted": 5, "replies": 5, "wait_s": 1.0}, "seconds": 100.0,
            "selection": {"outcome": "first"}, "release": None, "candidates": []} | over


def evaluation(control=None, combined=None, *, loss=False, cases=("a",), name="p1", code="c", **row) -> dict:
    control, combined = control or arm(), combined or arm()
    return {"pilot": name, "slugs": ["x"], "code": code, "problems": {"x": {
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
            ("not repeated", evaluation(cases=["b"], name="p2"), "stop"),
            ("unreadable repeat", {}, "inconclusive"),
        ]
        for name, second, verdict in table:
            with self.subTest(name):
                self.assertEqual(pilot.decide([first, second])["verdict"], verdict)

    def test_unresolved_and_fallback_are_counted_apart(self):
        found = pilot.judge(evaluation(arm("fallback"), arm("unresolved")))["counts"]
        self.assertEqual((found["control"]["fallback"], found["control"]["eligible"]), (1, 0))
        self.assertEqual((found["combined"]["unresolved"], found["combined"]["eligible"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
