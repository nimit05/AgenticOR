"""Dataset hygiene (amendment P0·3): the evaluator-only suite store, A6's training-only data, A5's validation suites,
the checker-cost rule and C5. Offline: no model, no Docker (the coordinator harness of test_coord_flow mocks the
agents and the engine; the store, the generators' runner and the checker-cost rule run for real).

    starter/.venv/bin/python -m unittest tests.test_suites -v
"""

import hashlib
import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fora import coordinator, coverage, engine, instances, suites
from fora import problem as problems
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, OK, PUBLIC, REGRESSION, STRESS, TINY, TRAIN, VALIDATION, Candidate,
                        Case, score)
from tests.support import make_ctx, toy_problem
from tests.test_a6_adversary import KNOB_GEN, optional_problem
from tests.test_coord_flow import Harness, tagged

WEIGHTS = {VALIDATION: 0.7, ADV_VALIDATION: 0.3}  # the promotion weights of the amendment (MOD-A's evaluator)


def contract_quality(comparison: dict, references: dict, variant: str, direction: str = "maximize") -> float:
    """Q = 0.70 x mean ordinary validation score + 0.30 x mean adversarial validation score; every other kind 0."""
    rows = {r["case"]: r for r in comparison["per_case"][variant]}
    groups = {kind: [] for kind in WEIGHTS}
    for case in comparison["cases"]:
        if case["kind"] in groups:
            row = rows[case["name"]]
            ok = row["status"] == OK and row["objective"] is not None
            groups[case["kind"]].append(score(row["objective"], references[case["name"]], direction) if ok else 0.0)
    return sum(WEIGHTS[k] * (sum(v) / len(v)) for k, v in groups.items() if v)


class Files:
    def __init__(self, test: unittest.TestCase):
        self.dir = Path(tempfile.mkdtemp(prefix="fora-suites-"))
        test.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name: str, data, text: str | None = None) -> str:
        path = self.dir / f"{name}.json"
        path.write_text(text if text is not None else json.dumps(data))
        return str(path)

    def case(self, name: str, data, kind: str, *, witness: float | None = 10.0, text: str | None = None) -> Case:
        expected = None
        if witness is not None:
            wpath = self.write(f"{name}.witness", {"objective_value": witness, "chosen": []})
            expected = {"feasible": True, "witness": wpath, "witness_objective": witness, "checker_seconds": 0.2}
        return Case(name, self.write(name, data, text), 5, kind, expected=expected)


def knapsack(seed: int, n: int = 6) -> dict:
    rng = random.Random(seed)
    return {"capacity": 50 + seed, "items": [{"id": i, "weight": rng.randint(1, 20), "value": rng.randint(1, 30)}
                                              for i in range(n)]}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.files = Files(self)
        self.store = suites.Store(self.files.dir / "store", "toy")

    def test_renamed_reordered_and_permuted_duplicates_are_rejected(self):
        seen = knapsack(1)
        self.store.register([self.files.case("train-0", seen, TRAIN, witness=None)], run="toy/r1")
        reordered = json.dumps({"items": seen["items"], "capacity": seen["capacity"]})  # keys in another order
        permuted = dict(seen, items=list(reversed(seen["items"])))  # the same entities in another order
        floats = json.dumps(dict(seen, capacity=float(seen["capacity"])))  # 51.0 for 51
        fresh = knapsack(2)
        drawn = [self.files.case("val-renamed", None, VALIDATION, text=reordered),
                 self.files.case("val-permuted", permuted, VALIDATION),
                 self.files.case("val-float", None, VALIDATION, text=floats),
                 self.files.case("val-new", fresh, VALIDATION),
                 self.files.case("val-new-again", fresh, VALIDATION)]  # the same new input under another name
        frozen = self.store.freeze(VALIDATION, drawn, run="toy/r1", minimum=3)
        self.assertEqual([c.name for c in frozen["cases"]], ["val-new"])
        for name in ("val-renamed", "val-float"):
            self.assertIn("seen before: the same input as train case train-0", frozen["dropped"][name])
        self.assertIn("a re-ordered copy of the input", frozen["dropped"]["val-permuted"])
        self.assertIn("duplicate", frozen["dropped"]["val-new-again"])
        self.assertFalse(frozen["suite"]["sufficient"])  # 1 of the 3 cases an ordinary suite needs
        self.assertEqual(frozen["cases"][0].expected["suite_id"], frozen["suite"]["id"])
        self.assertEqual(frozen["cases"][0].expected["witness_objective"], 10.0)
        # a second suite cannot reuse the frozen case under a new name either
        again = self.store.freeze(ADV_VALIDATION, [self.files.case("adv-copy", None, ADV_VALIDATION,
                                                                    text=json.dumps(fresh, indent=3)),
                                                   self.files.case("adv-new", knapsack(3), ADV_VALIDATION)], run="toy/r2")
        self.assertEqual([c.name for c in again["cases"]], ["adv-new"])
        self.assertIn("validation case val-new", again["dropped"]["adv-copy"])

    def test_empty_final_suites_are_rejected(self):
        with self.assertRaises(suites.EmptySuite):
            self.store.freeze(suites.FINAL, [], run="toy/r1")
        self.store.register([self.files.case("reg-0", knapsack(4), REGRESSION)], run="toy/r1")
        only_bad = [self.files.case("final1-k0", knapsack(4), STRESS),  # a renamed regression case
                    self.files.case("final1-k1", knapsack(5), STRESS, witness=None)]  # no verified witness
        with self.assertRaises(suites.EmptySuite) as caught:
            self.store.freeze(suites.FINAL, only_bad, run="toy/r1")
        self.assertIn("no checker-verified witness", str(caught.exception))
        rejected = [s for s in self.store.suites(kind=suites.FINAL)]
        self.assertTrue(rejected and all(s["status"] == "rejected" for s in rejected))
        self.assertIsNone(self.store.available(suites.FINAL, run="toy/r1"))

    def test_scored_and_final_cases_need_a_verified_witness_and_the_right_kind(self):
        drawn = [self.files.case("v0", knapsack(6), VALIDATION, witness=None),
                 replace(self.files.case("v1", knapsack(7), VALIDATION), expected={"feasible": True}),
                 self.files.case("v2", knapsack(8), TRAIN),
                 self.files.case("v3", knapsack(9), VALIDATION)]
        frozen = self.store.freeze(VALIDATION, drawn, run="toy/r1", minimum=1)
        self.assertEqual([c.name for c in frozen["cases"]], ["v3"])
        self.assertIn("kind train", frozen["dropped"]["v2"])
        self.assertTrue(frozen["suite"]["sufficient"])
        row = frozen["suite"]["cases"][0]
        self.assertEqual((row["witness_objective"], row["checker_seconds"]), (10.0, 0.2))
        self.assertTrue(row["witness"].endswith("v3.witness.json"))

    def test_a_suite_is_handed_out_once_and_retired_by_its_decision(self):
        frozen = self.store.freeze(VALIDATION, [self.files.case(f"v{i}", knapsack(10 + i), VALIDATION) for i in range(3)],
                                   run="toy/r1", generator={"role": "a5:validation", "version": "abc"})
        sid = frozen["suite"]["id"]
        record, cases = self.store.available(VALIDATION, run="toy/r1")
        self.assertEqual((record["id"], [c.name for c in cases]), (sid, ["v0", "v1", "v2"]))
        self.assertIsNone(self.store.available(VALIDATION, run="toy/r2"))  # another run draws its own
        self.store.expose([sid], event="compare", run="toy/r1", candidate="c1", cases=3)
        self.assertIsNone(self.store.available(VALIDATION, run="toy/r1"))  # run once: never handed out again
        retired = self.store.sync_decisions([{"id": "d1", "suite_ids": [sid], "why": "comparison"}])
        self.assertEqual(retired, [sid])
        self.assertEqual(self.store.suite(sid)["retired"]["by"], "d1")
        self.assertEqual(self.store.sync_decisions([{"id": "d2", "suite_ids": [sid]}]), [])  # idempotent
        kept, dropped = suites.honest(cases, self.store)
        self.assertEqual(kept, [])
        self.assertTrue(all("retired" in why for why in dropped.values()))

    def test_an_overlap_found_after_freezing_rejects_the_suite_before_anyone_runs_it(self):
        frozen = self.store.freeze(ADV_VALIDATION, [self.files.case(f"a{i}", knapsack(20 + i), ADV_VALIDATION)
                                                    for i in range(2)], run="toy/r1")
        copy = self.files.case("train-late", None, TRAIN, text=json.dumps(knapsack(21), sort_keys=True), witness=None)
        self.store.register([copy], run="toy/r1")  # A6's TRAIN registered after the freeze holds the same input
        self.assertIsNone(self.store.available(ADV_VALIDATION, run="toy/r1"))
        record = self.store.suite(frozen["suite"]["id"])
        self.assertEqual(record["status"], "rejected")
        self.assertIn("a1: also train", record["rejected"]["why"])

    def test_overlap_is_checked_across_tracks(self):
        shared = suites.Store(self.files.dir / "store", "toy")  # both tracks' coordinators open the same store
        self.store.freeze(VALIDATION, [self.files.case("o-v", knapsack(30), VALIDATION)], run="toy/r1/opus-author",
                          track="opus-author", minimum=1)
        frozen = shared.freeze(VALIDATION, [self.files.case("g-v", knapsack(30), VALIDATION),
                                            self.files.case("g-w", knapsack(31), VALIDATION)],
                               run="toy/r1/gpt-author", track="gpt-author", minimum=1)
        self.assertEqual([c.name for c in frozen["cases"]], ["g-w"])
        self.assertIn("run toy/r1/opus-author", frozen["dropped"]["g-v"])

    def test_a_final_suite_verifies_one_candidate_only(self):
        frozen = self.store.freeze(suites.FINAL, [self.files.case(f"f{i}", knapsack(40 + i), STRESS) for i in range(2)],
                                   run="toy/r1")
        sid = frozen["suite"]["id"]
        self.store.bind(sid, "sha-winner")
        self.store.bind(sid, "sha-winner")  # the same candidate again: fine
        with self.assertRaises(suites.Bound):
            self.store.bind(sid, "sha-runner-up")
        self.store.retire(sid, by="C5:toy/r1:1", why="block")
        with self.assertRaises(suites.Bound):
            self.store.bind(sid, "sha-winner")  # a closed final suite decides nothing more
        self.assertIsNone(self.store.available(suites.FINAL, run="toy/r1"))


class LabelTests(unittest.TestCase):
    """Adding training or regression cases cannot add ranking quality: nothing on the data side relabels them into a
    scored kind (MOD-A's evaluator gives every unscored kind 0 weight)."""

    def test_training_and_regression_cases_never_become_scored(self):
        files = Files(self)
        store = suites.Store(files.dir / "store", "toy")
        v = store.freeze(VALIDATION, [files.case(f"v{i}", knapsack(100 + i), VALIDATION) for i in range(3)], run="r")["cases"]
        a = store.freeze(ADV_VALIDATION, [files.case(f"a{i}", knapsack(200 + i), ADV_VALIDATION) for i in range(2)], run="r")["cases"]
        base = [files.case("public", knapsack(300), PUBLIC, witness=None), *v, *a]
        scored_before, _ = suites.honest(base, store)
        scored_before = [(c.name, c.kind) for c in scored_before if c.kind in suites.SCORED_KINDS]
        self.assertEqual(len(scored_before), 5)
        rng = random.Random(7)
        objective = {c.name: 10.0 for c in base}
        for trial in range(40):
            extra = []
            for k in range(rng.randint(1, 6)):
                name = f"x{trial}-{k}"
                kind = rng.choice([TRAIN, REGRESSION, TINY, STRESS, PUBLIC])
                case = files.case(name, knapsack(1000 * trial + k), kind)
                store.register([case], run="r")
                forged = rng.random()
                if forged < 0.3:  # an agent (or a bug) labels a training/regression case as validation
                    case = replace(case, kind=rng.choice(suites.SCORED_KINDS))
                elif forged < 0.5:  # ... even with a real suite id
                    target = rng.choice(v + a)
                    case = replace(case, kind=target.kind, expected=dict(case.expected) | {"suite_id": target.expected["suite_id"]})
                elif forged < 0.6:  # a seen training input renamed into a suite's name
                    target = rng.choice(v + a)
                    case = replace(case, name=target.name, kind=target.kind, expected=dict(target.expected))
                extra.append(case)
                if case.name not in objective:  # seen inputs may look much better
                    objective[case.name] = rng.choice([10.0, 15.0, 30.0])
            kept, dropped = suites.honest(base + extra, store)
            scored = [(c.name, c.kind) for c in kept if c.kind in suites.SCORED_KINDS]
            self.assertEqual(scored, scored_before, dropped)
            # with the amendment's weights the quality is computed from the scored cases alone: unchanged
            quality = sum(WEIGHTS[k] * sum(score(objective.get(n, 10.0), 10.0, "maximize") for n, kk in scored if kk == k)
                          / sum(1 for _, kk in scored if kk == k) for k in WEIGHTS)
            self.assertAlmostEqual(quality, 1.0)
            self.assertTrue(all(c.kind not in suites.SCORED_KINDS for c in kept if c.name.startswith("x")))

    def test_a6_output_is_training_data_whatever_its_label(self):
        h = Harness(self)
        built = {"train": [Case("t", "p", 5, TRAIN)], "holdout": [Case("h", "p", 5, VALIDATION)],
                 "validation": [Case("v", "p", 5, VALIDATION)],
                 "adversarial": {"train": [Case("adv-train-d", "p", 5, TRAIN)],
                                 "twins": [Case("adv-twin-d", "p", 5, ADV_VALIDATION)]}}
        run = coordinator._Run(h.problem, h.ctx)
        self.assertEqual({c.kind for c in run.a6_cases(built)}, {TRAIN})
        self.assertEqual([c.name for c in run.a6_cases(built)], ["t", "h", "v", "adv-train-d", "adv-twin-d"])


class CoordinatorTests(unittest.TestCase):
    def harness(self, *, docker: bool = False, **kw) -> Harness:
        h = Harness(self, **kw)
        h.docker_ready = docker
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released", state["history"][-3:])
        h.order.clear()
        h.evaluations.clear()
        return h

    def cand(self, h: Harness, tag: str) -> Candidate:
        return Candidate(solver=tagged(tag), origin="A3", method="m1", parent=h.state()["baseline"]["id"])

    def comparison(self, h: Harness) -> dict:
        return json.loads((h.ctx.run_dir / "comparison.json").read_text())

    def test_suites_are_frozen_before_search_with_their_records(self):
        h = Harness(self)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        frozen = [e for e in state["suites"]["log"] if e["status"] == "frozen"]
        self.assertEqual({e["kind"] for e in frozen}, {VALIDATION, ADV_VALIDATION})
        self.assertTrue(all(e["sufficient"] for e in frozen))
        store = suites.Store.of(h.ctx.settings, "toyknap")
        self.assertTrue(store.path.is_file())
        self.assertFalse((h.ctx.run_dir / "state").exists())
        for record in store.suites(kind=VALIDATION) + store.suites(kind=ADV_VALIDATION):
            self.assertEqual(record["run"], "toyknap/r1")
            self.assertEqual(record["generator"]["role"], "a5:" + record["kind"])
            self.assertTrue(all(row["witness_objective"] == 10.0 and row["witness"] for row in record["cases"]))
            self.assertTrue(all(isinstance(row["features"], list) for row in record["cases"]))  # measured per case
        # sealed: no suite name in shared memory, and the authors' view of a report drops the suite rows
        run = coordinator._Run(h.problem, h.ctx)
        report = h.evaluate(tagged("x"), [Case("validation-0", h.problem.public[0].path, 5, VALIDATION),
                                          Case("adv-validation-x", h.problem.public[0].path, 5, ADV_VALIDATION),
                                          h.problem.public[0]], slug="toyknap", python="py", checker=None)
        self.assertEqual([r.case for r in run.visible(report).results], [h.problem.public[0].name])

    def test_a_renamed_copy_of_a_training_case_is_rejected_from_a_suite(self):
        h = Harness(self)
        train0 = json.loads(Path(h.variant("train-0")).read_text())  # the content A6's mocked train-0 will have
        text = json.dumps({"items": train0["items"], "capacity": train0["capacity"]})
        path = h.tmp / "cases" / "renamed.json"
        path.write_text(text)
        h.suite_extra[VALIDATION] = [Case("validation-renamed", str(path), 5, VALIDATION, expected=h.witnessed("renamed"))]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertIn("validation-renamed", state["datasets"]["overlaps_dropped"])
        h.evolved = [self.cand(h, "H1")]
        coordinator.improve_phase(h.problem, h.ctx)
        names = [c["name"] for c in self.comparison(h)["cases"]]
        self.assertNotIn("validation-renamed", names)
        self.assertIn("validation-0", names)

    def test_adding_training_or_regression_cases_cannot_raise_ranking_quality(self):
        """The same comparison with and without extra training and regression data (more A6 train, an A6 case it
        labelled validation, an A6 defeat copied into a blocking regression case, an extra disclosed regression
        case). The challenger looks much better on every unscored case: the scored cases and the amendment's
        quality are identical, and every added case reaches the comparison with an unscored kind or not at all."""
        results = {}
        for extra in (False, True):
            h = Harness(self)
            if extra:
                h.kit = replace(h.kit, regression=[Case("reg-extra", h.variant("reg-extra"), 5, REGRESSION,
                                                        expected=h.witnessed("reg-extra"))])
                plain = h.a6_build

                def more(*args, _plain=plain, _h=h, **kw):
                    built = _plain(*args, **kw)
                    built["train"] = built["train"] + [Case(f"train-more-{i}", _h.variant(f"more-{i}"), 5, TRAIN)
                                                       for i in range(3)]
                    built["validation"] = [Case("a6-labelled-validation", _h.variant("a6v"), 5, VALIDATION,
                                                expected=_h.witnessed("a6v"))]
                    built["adversarial"]["train"].append(Case("adv-train-z", _h.variant("adv-train-z"), 5, TRAIN,
                                                              expected=_h.witnessed("adv-z") | {"defeat": "failed"}))
                    return built

                h.mock_a6_build.side_effect = more
            coordinator.baseline_phase(h.problem, h.ctx)
            h.evolved = [self.cand(h, "H1")]
            scored = {VALIDATION, ADV_VALIDATION}
            h.outcome = lambda tag, c, _s=scored: (OK, 10.0) if c.kind in _s else (OK, 15.0 if tag == "H1" else 10.0)
            state = coordinator.improve_phase(h.problem, h.ctx)
            comparison = self.comparison(h)
            refs = state["references"]
            results[extra] = {"scored": sorted((c["name"], c["kind"]) for c in comparison["cases"] if c["kind"] in scored),
                              "kinds": {c["name"]: c["kind"] for c in comparison["cases"]},
                              "quality": {v: contract_quality(comparison, refs, v) for v in comparison["per_case"]},
                              "state": state}
        plain, more = results[False], results[True]
        self.assertEqual(plain["scored"], more["scored"])
        self.assertEqual(len(plain["scored"]), 5)
        self.assertEqual(plain["quality"], more["quality"])
        self.assertEqual(set(more["quality"].values()), {1.0})  # the seen inputs add nothing
        added = set(more["kinds"]) - set(plain["kinds"])
        self.assertEqual(added, {"reg-extra", "block-adv-train-z"})
        self.assertTrue(all(more["kinds"][n] == REGRESSION for n in added))
        train = more["state"]["cases"][TRAIN]
        self.assertTrue({"a6-labelled-validation", "adv-train-z", "train-more-0"} <= {c["name"] for c in train})
        self.assertEqual({c["kind"] for c in train}, {TRAIN})

    def test_a_corrupt_shared_exposure_file_holds_the_comparison_and_is_kept(self):
        """Review P1: unreadable shared exposure records make exposure UNKNOWN: no scored suite is certified, the
        comparison holds for insufficient evidence with the reason recorded, and the file is never overwritten."""
        h = Harness(self)
        exposure = suites.Store.of(h.ctx.settings, "toyknap", h.problem).shared
        exposure.folder.mkdir(parents=True, exist_ok=True)
        exposure.path.write_text('{"cases": {')  # a torn write
        state = coordinator.baseline_phase(h.problem, h.ctx)
        log = state["suites"]["log"]
        self.assertFalse([e for e in log if e["status"] == "frozen"])
        self.assertTrue(log and all("exposure unknown" in e["why"] for e in log if e["status"] == "rejected"), log)
        h.evolved = [self.cand(h, "H1")]
        coordinator.improve_phase(h.problem, h.ctx)
        comparison = self.comparison(h)
        self.assertEqual(comparison["outcome"], "hold")
        self.assertIn("insufficient independent cases", comparison["why"])
        self.assertFalse([c for c in comparison["cases"] if c["kind"] in suites.SCORED_KINDS])
        self.assertEqual(exposure.path.read_text(), '{"cases": {')

    def test_c5_with_an_empty_final_suite_holds_and_never_goes_back_to_a2(self):
        h = Harness(self)
        h.mock_final_stress.side_effect = lambda problem, kit, ctx, *, attempt: []
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertFalse(state["incumbent"]["released"])  # frozen, not released
        # decision 3: nothing is eligible in the registry, so the frozen baseline is the flagged fallback
        self.assertEqual(state["status"], "fallback")
        self.assertEqual(state["fallback"]["candidate"], state["incumbent"]["id"])
        record = state["releases"][0]
        self.assertEqual((record["passed"], record["outcome"]), (False, "hold"))
        self.assertTrue(any("final suite rejected" in why for why in record["hold"]))
        self.assertEqual(h.names().count("repair"), 0)  # a missing test is nobody's code defect
        self.assertTrue(any(e["event"] == "held" for e in state["history"]))
        self.assertEqual(state["datasets"]["stress_c5"][0]["cases"], [])
        self.assertIn("rejected", state["datasets"]["stress_c5"][0])

    def test_c5_outcomes_cannot_reorder_finalists(self):
        h = self.harness(docker=True, overrides={"run": {"docker": True}})
        h.evolved = [self.cand(h, "H1"), self.cand(h, "H2")]
        values = {"H1": 12.0, "H2": 12.5}
        h.outcome = lambda tag, c: (OK, values.get(tag, 10.0))
        h.docker_ok = lambda tag: not tag.startswith("H2")  # the winner fails C5 in the image
        state = coordinator.improve_phase(h.problem, h.ctx)
        comparison = self.comparison(h)
        decisions = {d["variant"]: d["decision"] for d in comparison["decisions"]}
        winner = comparison["winner"]
        self.assertEqual(decisions, {"H2": "promoted", "H": "not chosen"})
        self.assertEqual(winner, self.cand(h, "H2").id)
        attempts = [r for r in state["releases"] if r["phase"] == "improve"]
        self.assertEqual([(r["candidate"], r["outcome"]) for r in attempts], [(winner, "block")])  # one C5, one winner
        runner_up = self.cand(h, "H1").id
        self.assertNotIn(runner_up, [r["candidate"] for r in state["releases"]])
        self.assertEqual(state["incumbent"]["id"], state["baseline"]["id"])  # the incumbent stays
        self.assertTrue(any(e["event"] == "reverted" for e in state["history"]))
        # the final suite was bound to the winner and closed with its decision; the runner-up cannot use it
        store = suites.Store.of(h.ctx.settings, "toyknap")
        sid = state["datasets"]["stress_c5"][-1]["suite"]
        record = store.suite(sid)
        source = engine.compose(tagged("H2"))
        self.assertEqual(record["bound"]["candidate"], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(record["status"], "retired")
        with self.assertRaises(suites.Bound):
            store.bind(sid, hashlib.sha256(engine.compose(tagged("H1")).encode()).hexdigest())
        # and its cases never entered the comparison
        final_names = {row["name"] for row in record["cases"]}
        self.assertFalse(final_names & {c["name"] for c in comparison["cases"]})

    def test_c5_replays_public_required_regressions_and_the_whole_final_suite_in_docker(self):
        h = Harness(self, overrides={"run": {"docker": True}})
        h.docker_ready = True
        h.kit = replace(h.kit, regression=[
            Case("reg-witnessed", h.variant("reg-w"), 5, REGRESSION, expected=h.witnessed("reg-w")),
            Case("reg-unknown", h.variant("reg-u"), 5, REGRESSION, expected={"feasible": None})])
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        replayed = h.replayed[0]
        self.assertEqual(replayed, [*(c.name for c in h.problem.public), "final1-k0", "final1-k1", "reg-witnessed"])
        self.assertEqual(state["release"]["docker"]["status"], "pass")

    def test_a_checker_failure_at_c5_is_a_defective_test_that_holds(self):
        h = Harness(self)
        h.outcome = lambda tag, c: (CHECKER_ERROR, None) if c.name == "final1-k0" else (OK, 10.0)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        record = state["releases"][0]
        self.assertEqual((record["passed"], record["outcome"]), (False, "hold"))
        self.assertTrue(any("could not judge" in why for why in record["hold"]))
        self.assertEqual(record["gate"], [])  # not a blocking solver failure
        self.assertEqual(h.names().count("repair"), 0)
        store = suites.Store.of(h.ctx.settings, "toyknap")
        self.assertIn("final1-k0", store.suite(state["datasets"]["stress_c5"][0]["suite"])["defects"])

    def test_failures_on_a_closed_suite_are_disclosed_into_regression_and_a_fresh_suite_is_drawn(self):
        h = self.harness()
        h.evolved = [self.cand(h, "H1")]
        h.outcome = lambda tag, c: ("crash", None) if (tag == "H1" and c.name == "validation-1") else (OK, 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        run = coordinator._Run(h.problem, h.ctx)
        disclosed = [c for c in run.kit.regression if c.name == "validation-1"]
        self.assertEqual(len(disclosed), 1)
        self.assertEqual(disclosed[0].kind, REGRESSION)
        self.assertNotIn("suite_id", disclosed[0].expected)
        self.assertNotIn("a5_private", disclosed[0].path)
        store = suites.Store.of(h.ctx.settings, "toyknap")
        closed = [s for s in store.suites(kind=VALIDATION) if s["status"] == "retired"
                  and s["purpose"] != "a first-release qualification"]  # the baseline's first release qualified apart
        self.assertEqual(len(closed), 1)
        self.assertEqual(closed[0]["disclosed"], ["validation-1"])
        self.assertEqual(state["cases"][VALIDATION], [])
        # the next comparison draws a fresh suite (a retired one is never handed out again)
        fresh = run.validation_cases(purpose="next attempt")
        self.assertEqual(sorted(c.name for c in fresh if c.kind == VALIDATION), ["validation-0-d1", "validation-1-d1",
                                                                                  "validation-2-d1"])


class CheckerCostTests(unittest.TestCase):
    """Decision 4: checker cost is a test-validity rule only. A generated case is a valid measurement only if the
    published checker judges its witness within the checker's own limits (measured and recorded at generation); a
    case above them is dropped, never shrunk or redrawn smaller (no size cap)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-checker-cost-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        folder = self.tmp / "slowknap"
        shutil.copytree(toy_problem().root, folder)
        checker = folder / "checker" / "feasibility_check.py"
        checker.write_text(checker.read_text().replace(
            "    instance = json.load(open(args.instance_path))\n",
            "    instance = json.load(open(args.instance_path))\n"
            "    if len(instance['items']) > 150:\n        __import__('time').sleep(3)  # slow on large instances\n"))
        self.problem = problems.load(folder)

    def test_the_allowance_is_the_checkers_own_limits_by_default(self):
        ctx = make_ctx(None, tmp=self.tmp / "run")
        self.assertEqual(instances.checker_allowance(ctx), (float(engine.CHECKER_TIMEOUT_S), float(engine.MEMORY_MB)))

    def test_a_case_the_checker_cannot_judge_is_dropped_never_shrunk(self):
        ctx = make_ctx(None, tmp=self.tmp / "run", overrides={"data": {"checker_time_share": 1.0 / 120}})
        self.assertEqual(instances.checker_allowance(ctx)[0], 1.0)
        cases, found = instances.generate(self.problem, KNOB_GEN, ctx, kind=TRAIN, out_dir=self.tmp / "out", seed=3,
                                          knobs=[{"size": 1.0}, {"size": 0.0}])
        self.assertEqual([c.name for c in cases], ["train-k1-4"])  # the large case is dropped, not redrawn smaller
        records = instances.records(self.tmp / "out")
        self.assertNotIn("train-k0-3", records)
        self.assertFalse(any("shrunk_from" in r for r in records.values()))
        self.assertTrue(all(c.expected["checker_seconds"] < 1.0 for c in cases))
        self.assertTrue(any("cannot serve as a measurement" in p and "not a size limit" in p for p in found))
        self.assertTrue((self.tmp / "out" / "rejected").is_dir())


class FeatureRecordTests(unittest.TestCase):
    def test_the_features_each_case_exercises_are_recorded(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-features-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        problem = optional_problem(tmp / "opt")
        ctx = make_ctx(None, tmp=tmp / "run")
        base = json.loads(Path(problem.public[0].path).read_text())
        off = tmp / "off.json"
        off.write_text(json.dumps(base))
        on = tmp / "on.json"
        on.write_text(json.dumps(base | {"bonus": {"threshold": 5, "amount": 3}}))
        rows, features = coverage.case_features(problem, ctx, [Case("off", str(off), 5, VALIDATION),
                                                               Case("on", str(on), 5, VALIDATION)])
        self.assertEqual([f["id"] for f in features], ["S1"])
        self.assertEqual(rows["off"]["features"], [])
        self.assertEqual(rows["on"]["features"], ["S1"])  # the optional block the public instances never fill


if __name__ == "__main__":
    unittest.main()
