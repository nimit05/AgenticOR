"""The paired run's finalize after a track's own registry change, the suspended incumbent as a non-competing reference,
and the fallback designation under identical conditions (fora/paired.py finalize steps 5b, 6 and 6b;
fora/coordinator.py own_update_token, chain, rescue). Offline: the paired fixture (tests.test_paired.Paired: the
production C5 and release approval with only the model transport faked), the coordinator harness, scratch registries.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_finalize.py' -v

1. StockSim, 22 December: the Opus track suspended the pinned incumbent after a genuine feasibility failure and added
   its witness to the regression suite; finalize read that as a foreign registry change and held the winner before
   C5. A verified suspension of the pinned incumbent by a track of the SAME run is the experiment's own update: the
   token after it is the comparison's, the winner faces the witness (in the gates, else in C5) and is published.
   Anything else stays foreign.
2. Measure before replacing: the suspended incumbent runs as a NON-COMPETING reference on the scored cases; the
   winner's V and Q against it are recorded and a winner worse on ordinary validation is flagged (never blocked),
   in paired.json, the registry's publication or fallback note and the package build's console.
3. The fallback designation compares every shortlisted solver under identical conditions: a decision's ranking is
   used only when it matches the pool (every member, the same bytes, one recorded measurement, complete evidence),
   else the whole pool is measured together; a track's own chain measures its constructions on the very cases its
   pool ran.
4. Plan task 5: the partial Wang ranking replayed with every pool hash accounted for; a contender missing a measured
   case never wins; a partial suspended reference reports insufficient evidence and raises no warning; a
   designation's incomplete evidence reaches the package manifest.
"""

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fora import coordinator, engine, fallback, paired, registry, selection, submission
from fora import release as releases
from fora.types import ADV_VALIDATION, HOST_SLEPT, OK, PUBLIC, REGRESSION, VALIDATION, Case, Report, RunResult
from tests.support import toy_problem
from tests.test_coord_flow import Harness, formulation
from tests.test_coord_flow import tagged as coord_tagged
from tests.test_paired import NAMES, Paired, tag_of
from tests.test_registry_submission import settings_at, two_problem_data

BLOCK = "block-big"  # the known-feasible blocking regression case the pinned incumbent fails


def blocking_case(h: Paired) -> Case:
    """A known-feasible blocking regression case of both tracks' kits (an A6 defeat kept with its witness)."""
    return Case(BLOCK, h.variant("regression/block-big"), 5, REGRESSION,
                expected=h.witnessed("block-big") | {"blocking": True, "source": "A6"})


def own_track_suspension(test: unittest.TestCase, values: dict | None = None,
                         seen: list | None = None, slept=None) -> tuple[Paired, str, dict]:
    """A paired run whose pinned incumbent ("inc") fails a known-feasible blocking regression case of the kits: a
    track suspends it during its run (_Run.check_incumbent_line, actor "coordinator toyknap/R1/<track>") and the
    witness joins the registry's regression suite; then finalize. `values`: objectives by tag prefix; `seen`
    collects (tag, keep folder, case kinds) of every evaluation; `slept(keep, row)`: rows the host slept through
    (not measured, on every attempt)."""
    h = Paired(test)
    inc = h.seed_incumbent("inc")
    h.kit = replace(h.kit, regression=[blocking_case(h)])
    h.blocked = {"inc": {BLOCK}}  # the pinned bytes and every copy of them fail it; the fresh solvers pass
    h.values = dict(values or {})
    if seen is not None or slept is not None:
        inner = engine.evaluate.side_effect

        def spy(source, cases, **kw):
            keep = str(kw.get("keep") or "")
            if seen is not None:
                seen.append((tag_of(source), keep, sorted({c.kind for c in cases})))
            report = inner(source, cases, **kw)
            if slept is not None:
                report = Report([replace(r, status=HOST_SLEPT, objective=None, solution=None) if slept(keep, r) else r
                                 for r in report.results])
            return report

        engine.evaluate.side_effect = spy
    record = h.run()
    return h, inc, record


class OwnExperimentUpdateTests(unittest.TestCase):
    """coordinator.own_update_token(experiment=) and paired.experiment_actors on a scratch registry."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-own-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.inc = self.record("# pinned\n", publish=True)
        self.token = registry.view(self.settings, self.key)["token"]
        self.final = "coordinator toyknap/R1/final"
        self.track = "coordinator toyknap/R1/opus-author"
        witness = self.root / "witness.json"
        witness.write_text(json.dumps({"capacity": 7}))
        self.witness = Case("block-big", str(witness), 5, REGRESSION, expected={"feasible": True})

    def record(self, text: str, *, publish: bool = False) -> str:
        sha = registry.sha256(text)
        registry.save_record(self.settings, self.key, text.encode(), info={"origin": "A2"})
        if publish:
            registry.publish(self.settings, self.key, sha, expected=registry.view(self.settings, self.key)["token"],
                             why="seeded")
        return sha

    def own(self, experiment=()):
        return coordinator.own_update_token(self.settings, self.key, self.token, actor=self.final, sha=self.inc,
                                            experiment=set(experiment))

    def test_a_tracks_suspension_of_the_pinned_incumbent_is_the_experiments_own_update(self):
        registry.suspend(self.settings, self.key, self.inc, why="confirmed feasibility failure of the pinned incumbent",
                         witnesses=[self.witness], actor=self.track)
        token, rec = self.own(experiment={self.track})
        self.assertEqual(token, registry.view(self.settings, self.key)["token"])  # the token after the own events
        self.assertNotEqual(token, self.token)
        self.assertEqual(rec["foreign"], [])
        self.assertEqual(len(rec["experiment"]), 2)  # the suspension and its witness joining the suite
        self.assertEqual(len(rec["experiment_regressions"]), 1)
        self.assertTrue(rec["experiment_regressions"][0].startswith("reg-"))

    def test_without_a_verified_actor_the_same_change_stays_foreign(self):
        registry.suspend(self.settings, self.key, self.inc, why="confirmed failure", witnesses=[self.witness],
                         actor=self.track)
        token, rec = self.own()  # before this fix: the StockSim hold
        self.assertIsNone(token)
        self.assertEqual(len(rec["foreign"]), 2)
        token, rec = self.own(experiment={"coordinator toyknap/R0/opus-author"})  # another run's track
        self.assertIsNone(token)

    def test_any_other_change_by_a_track_of_the_run_stays_foreign(self):
        other = self.record("# another eligible version\n")
        registry.add_eligible(self.settings, self.key, other, why="kept out", actor="migration")
        self.token = registry.view(self.settings, self.key)["token"]
        registry.suspend(self.settings, self.key, other, why="a failure of another hash", actor=self.track)
        token, rec = self.own(experiment={self.track})
        self.assertIsNone(token)  # only the pinned incumbent's suspension and witnesses are the experiment's
        self.assertEqual(len(rec["foreign"]), 1)
        self.assertEqual(rec["experiment"], [])

    def test_a_track_change_is_verified_only_against_its_own_state(self):
        run_dir = self.root / "runs" / "toyknap" / "R1"
        settings = {n: self.settings for n in NAMES}
        pin = {"sha256": self.inc}
        states = {"opus-author": {"suspended": [{"sha256": self.inc, "why": "confirmed failure"}]},
                  "gpt-author": {"suspended": [{"sha256": self.inc, "why": "local only", "scope": "track"}]}}
        found = paired.experiment_actors(run_dir, list(NAMES), settings, states, pin, {self.inc: {"why": "x"}})
        self.assertEqual(found["actors"], ["coordinator toyknap/R1/opus-author"])
        self.assertFalse(found["tracks"]["gpt-author"]["verified"])  # a track-local note is no registry suspension
        found = paired.experiment_actors(run_dir, list(NAMES), settings, states, pin, {})
        self.assertEqual(found["actors"], [])  # the registry does not show the suspension: nothing is own


class TrackSuspensionReleaseTests(unittest.TestCase):
    """Fix 1 end to end, with fix 2's reference: the StockSim case on the paired fixture."""

    def test_the_winner_completes_c5_after_a_track_suspended_the_pinned_incumbent(self):
        h, inc, record = own_track_suspension(self)
        key = registry.key_of(h.problem, h.base)
        suspends = [e for e in registry.history(h.base, key) if e.get("action") == "suspend" and e.get("sha") == inc]
        self.assertTrue(suspends and suspends[0]["actor"].startswith("coordinator toyknap/R1/"))  # a track did it
        self.assertIsNone(record["control"])  # the comparison ran after it: no control
        self.assertEqual(record["outcome"]["outcome"], "first")
        winner = record["outcome"]["winner"]
        self.assertEqual(record["token"]["foreign"], [])
        self.assertTrue(record["token"]["experiment"])
        self.assertTrue(any(t["verified"] for t in record["token"]["tracks"].values()))
        rows = record["token"]["experiment_regressions"]
        self.assertTrue(rows)
        self.assertEqual(record["token"]["regressions"]["in_comparison"], rows)  # the gates already ran the witness
        self.assertEqual(record["token"]["regressions"]["missing"], [])
        self.assertEqual(record["decision"]["released"], winner, record["decision"].get("why"))
        sources = [s for c in record["release"]["required_regressions"]["cases"] for s in c["sources"]]
        self.assertTrue(all(f"registry:{r}" in sources for r in rows))  # C5 ran it too, natively and in Docker
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], record["decision"]["sha256"])
        # fix 2: the suspended incumbent measured apart as a non-competing reference (all objectives equal here)
        self.assertEqual(record["reference"]["name"], paired.REFERENCE)
        self.assertNotIn(paired.REFERENCE, record["contenders"])
        self.assertEqual(record["decision"]["reference"]["winner"], winner)
        self.assertEqual(record["decision"]["reference"]["V"], record["decision"]["reference"]["reference_V"])
        self.assertNotIn(selection.QUALITY_REGRESSION, record["decision"])

    def test_a_replacement_worse_than_the_suspended_incumbent_is_released_and_flagged(self):
        # the pinned bytes ("inc") score 12 on every case they answer; its copies ("inc-") and the fresh solvers 10
        h, inc, record = own_track_suspension(self, values={"inc": 12.0, "inc-": 10.0})
        winner = record["outcome"]["winner"]
        self.assertEqual(record["outcome"]["outcome"], "first")  # the reference never competes
        self.assertEqual(record["decision"]["released"], winner)  # never blocked
        flag = record["decision"][selection.QUALITY_REGRESSION]
        self.assertEqual((flag["V"], flag["reference_V"], flag["against"]), (1.0, 1.2, inc))
        self.assertLess(flag["gain"]["V"], -flag["required"]["V"])
        self.assertIn(selection.QUALITY_REGRESSION, flag["note"])
        self.assertTrue(record["reference"]["contenders"][winner][selection.QUALITY_REGRESSION])
        key = registry.key_of(h.problem, h.base)
        publication = registry.publication(h.base, key, record["decision"]["sha256"])
        self.assertIn(selection.QUALITY_REGRESSION, publication["why"])  # the registry's publication note
        row, refusals = submission.check_entry(h.base, "toyknap", key, record["decision"]["sha256"])
        self.assertEqual(refusals, [])
        self.assertTrue(row["quality_regression"].startswith("QUALITY REGRESSION"))

    def test_the_reference_never_changes_the_contenders_measurement(self):
        """The reference runs in a measurement of its own on the scored cases only: the contenders' rows, gates and
        ranking are those of the comparison."""
        seen = []
        h, inc, record = own_track_suspension(self, seen=seen)
        folder = str(h.run_dir / "final" / "runs" / paired.REFERENCE)
        reference = [(tag, kinds) for tag, keep, kinds in seen if keep.startswith(folder)]
        self.assertTrue(reference)
        self.assertTrue(all(tag == "inc" and set(kinds) <= {VALIDATION, ADV_VALIDATION} for tag, kinds in reference))
        self.assertTrue(all(Path(keep).name.startswith("paired-reference") for _tag, keep, _k in seen
                            if keep.startswith(folder)))
        self.assertEqual([r["name"] for r in record["head_to_head"]], record["contenders"])
        decisions = [d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired"]
        self.assertEqual(decisions[-1]["reference"]["sha256"], inc)
        self.assertFalse(decisions[-1]["reference"]["competing"])
        self.assertNotIn(inc, decisions[-1]["contenders"])

    def test_a_partial_suspended_reference_reports_insufficient_evidence_and_flags_nothing(self):
        """Plan task 5: the reference needs the contenders' complete scored set. Here it is the same worse-on-ordinary
        replacement as above, but the host slept through the reference's runs of one ordinary case on every attempt:
        V over the remaining cases is no evidence, so no quality warning; the release goes on (never blocked)."""
        folder = paired.REFERENCE

        def slept(keep: str, row) -> bool:
            return f"/runs/{folder}/" in keep and row.kind == VALIDATION and "val-0" in row.case

        h, inc, record = own_track_suspension(self, values={"inc": 12.0, "inc-": 10.0}, slept=slept)
        winner = record["outcome"]["winner"]
        self.assertEqual(record["decision"]["released"], winner)
        self.assertTrue(record["reference"]["incomplete"])
        self.assertNotIn(selection.QUALITY_REGRESSION, record["decision"])
        shown = record["decision"]["reference"]
        self.assertEqual(shown["evidence"], "insufficient evidence")
        self.assertTrue(shown["missing"]["reference"])
        self.assertEqual(shown["missing"]["contender"], [])
        self.assertFalse(any("val-0" in m for m in shown["missing"]["reference"]))  # sealed names stay out
        self.assertFalse(record["reference"]["contenders"][winner][selection.QUALITY_REGRESSION])
        key = registry.key_of(h.problem, h.base)
        publication = registry.publication(h.base, key, record["decision"]["sha256"])
        self.assertNotIn(selection.QUALITY_REGRESSION, publication["why"])


class AgainstReferenceTests(unittest.TestCase):
    def profile(self, v: float, a: float, noise: float = 0.0) -> dict:
        per_case = {"o1": {"group": selection.ORDINARY, "score": v}, "a1": {"group": selection.ADVERSARIAL, "score": a}}
        weights = {selection.ORDINARY: 0.7, selection.ADVERSARIAL: 0.3}
        return {"V": v, "A": a, "Q": round(0.7 * v + 0.3 * a, 6), "worst": min(v, a), "margin": 0.5,
                "noise": {selection.ORDINARY: noise, selection.ADVERSARIAL: 0.0}, "weights_applied": weights,
                "per_case": per_case}

    def test_worse_on_ordinary_validation_beyond_the_required_margin_is_flagged(self):
        policy = selection.Policy()
        out = selection.against_reference(self.profile(1.0, 1.3), self.profile(1.1, 1.0), policy)
        self.assertTrue(out[selection.QUALITY_REGRESSION])  # worse on V, although better on Q
        self.assertGreater(out["gain"]["Q"], 0)
        out = selection.against_reference(self.profile(1.0, 1.0), self.profile(1.0001, 1.0), policy)
        self.assertFalse(out[selection.QUALITY_REGRESSION])  # within min_gain
        out = selection.against_reference(self.profile(1.0, 1.0, noise=0.05), self.profile(1.04, 1.0), policy)
        self.assertFalse(out[selection.QUALITY_REGRESSION])  # within the run-to-run noise
        self.assertEqual(out["required"]["V"], 0.05)


class FallbackIdenticalConditionsTests(unittest.TestCase):
    """Fix 3: every shortlisted fallback is compared under identical conditions before designation."""

    def setUp(self):
        self.h = Harness(self)
        coordinator.save_state(self.h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.run.kit = replace(self.h.kit, regression=[Case("block-r", self.h.variant("block-r"), 5, REGRESSION,
                                                            expected=self.h.witnessed("block-r"))])

    def entry(self, tag: str, source: str) -> dict:
        text = engine.compose(coord_tagged(tag))
        return {"name": tag, "sha256": releases.sha256(text), "text": text, "candidate": tag, "origin": "A2",
                "source": source}

    def test_a_decision_ranking_of_part_of_the_pool_never_short_circuits_the_whole_pool(self):
        """Wang, 22 December: the decision ranked only its contender (4 blocking failures); the tracks' fallbacks were
        never ranked. Now the whole pool runs on the same cases and the better track fallback is designated."""
        h = self.h
        h.outcome = lambda tag, c: ("infeasible", None) if tag == "arch" and c.kind == REGRESSION else (OK, 10.0)
        pool = [self.entry("arch", "paired contender"), self.entry("trackfb", "run opus-author")]
        ranked = [{"name": "arch", "sha256": pool[0]["sha256"], "tier": "fallback", "public_native": True,
                   "public_docker": None, "public_failed": [], "blocking_count": 4, "unresolved": [], "Q": 1.4}]
        chosen = self.run.chain(pool, "no eligible solver", ranked=ranked)
        self.assertEqual(chosen["name"], "trackfb")
        self.assertEqual(sorted(r["name"] for r in chosen["ranking"]), ["arch", "trackfb"])
        measured = {tag: sorted(c.name for c in cases) for tag, cases in h.evaluations}
        self.assertEqual(measured["arch"], measured["trackfb"])  # the decision's contender ran again, on the same cases
        self.assertIn("block-r", measured["arch"])
        decision = [d for d in self.run.st["decisions"] if d["kind"] == "fallback"][-1]
        self.assertEqual(sorted(decision["contenders"]), sorted(e["sha256"] for e in pool))

    def test_a_decision_ranking_of_the_whole_pool_is_used_with_its_leaders_docker_replay(self):
        h = self.h
        h.docker_ready = True
        self.h.ctx.settings.run["docker"] = True
        pool = [self.entry("only", "paired contender")]
        # plan task 5: reused only with the recorded measurement every row shares (selection.head_to_head's signature)
        cases = [*h.problem.public, *self.run.required_set()[0], *self.run.validation_cases(purpose="comparison")]

        def measure(name, batch, label, seed):
            return Report([RunResult(c.name, c.kind, OK, "", 10.0, None, 0.1, c.time_limit) for c in batch])

        choice = selection.head_to_head(["only"], cases, measure, incumbent=None, direction="maximize",
                                        policy=self.run.policy, extra_blockers={"only": ["no release approval"]},
                                        shas={"only": pool[0]["sha256"]}, protocol=coordinator.protocol_digest(h.ctx.settings))
        self.assertEqual(choice["outcome"], selection.FALLBACK, choice["why"])
        ranked = choice["fallback"]
        self.assertEqual(ranked[0]["sha256"], pool[0]["sha256"])
        chosen = self.run.chain(pool, "no eligible solver", ranked=ranked)
        self.assertEqual(h.evaluations, [])  # nothing measured again: the decision's rows are all comparable
        self.assertEqual(len(h.replayed), 1)  # but its leader's public cases are replayed in Docker like any other
        self.assertEqual(chosen["ranking"][0]["public_docker"], True)
        self.assertEqual(chosen["reuse"]["why"], "reused: the decision measured every pool member together, completely")

    def test_a_ranking_is_reused_only_when_hashes_measurement_and_completeness_match(self):
        """Plan task 5: a decision's fallback ranking stands in for the pool only with the same hashes, one recorded
        measurement (cases, limits, seeds, retries, protocol) and complete evidence; anything else is measured again."""
        pool = [self.entry("only", "paired contender")]
        row = {"name": "only", "sha256": pool[0]["sha256"], "tier": "fallback", "public_native": True,
               "public_docker": None, "public_failed": [], "blocking_count": 0, "unresolved": [], "Q": 1.0,
               "incomplete": [], "evidence_signature": "one-measurement"}
        variants = {"no recorded measurement": {k: v for k, v in row.items() if k != "evidence_signature"},
                    "incomplete": row | {"incomplete": ["block-r"]},
                    "different bytes": row | {"sha256": "0" * 64},
                    "different bytes under": {k: v for k, v in row.items() if k != "sha256"},
                    "comparison protocol": row | {"gate_signature": "old-protocol"}}
        for why, variant in variants.items():
            self.h.evaluations.clear()
            chosen = self.run.chain(pool, "no eligible solver", ranked=[variant])
            self.assertEqual([tag for tag, _cases in self.h.evaluations], ["only"], why)  # measured again
            self.assertIn(why, chosen["reuse"]["why"])

    def test_a_contender_missing_an_ordinary_case_never_wins_the_pool_ranking(self):
        """Plan task 5's acceptance example through the coordinator's own ranking (chain -> rank_pool): ordinary
        ratios [0.5, 1.4, 1.4] against [missing, 1.3, 1.3], adversarial means 1.0, on fresh validation suites."""
        h = self.h
        values = {"complete": {"validation-0": 5.0, "validation-1": 14.0, "validation-2": 14.0},
                  "partial": {"validation-0": None, "validation-1": 13.0, "validation-2": 13.0}}

        def outcome(tag, case):
            value = next((v for k, v in values.get(tag, {}).items() if case.name.startswith(k)), 10.0)
            return (HOST_SLEPT, None) if value is None else (OK, value)

        h.outcome = outcome
        pool = [self.entry("partial", "run gpt-author"), self.entry("complete", "run opus-author")]
        chosen = self.run.chain(pool, "no eligible solver",
                                validation=lambda: self.run.validation_cases(purpose="the fallback ranking"))
        self.assertEqual(chosen["name"], "complete")
        by = {r["name"]: r for r in chosen["ranking"]}
        self.assertEqual(by["complete"]["Q"], 1.07)
        self.assertIsNone(by["partial"]["Q"])
        self.assertEqual(by["partial"]["incomplete"], ["1 sealed case(s)"])
        # the stored designation carries the evidence: incomplete flags, per-case results, Docker status, the pool
        designated = registry.fallback(h.ctx.settings, self.run.key)
        self.assertEqual(designated["sha256"], pool[1]["sha256"])
        self.assertEqual((designated["rank"]["incomplete"], designated["rank"]["unknown"]), ([], 0))
        evidence = designated["evidence"]
        self.assertEqual(evidence["public"], {c.name: "pass" for c in h.problem.public})
        self.assertEqual({c["case"]: c["outcome"] for c in evidence["cases"]}, {"block-r": "pass"})
        self.assertEqual(evidence["sealed"], {"cases": 5, "fail": 0, "unmeasured": 0})
        self.assertIsNone(evidence["docker"]["status"])
        self.assertIn("[run] docker is off", evidence["docker"]["note"])  # a Docker replay not run stays visible
        self.assertTrue(any("no Docker replay" in u and "[run] docker is off" in u for u in designated["unresolved"]))
        self.assertEqual(sorted(evidence["pool"]["included"]), sorted(e["sha256"] for e in pool))
        decision = [d for d in self.run.st["decisions"] if d["kind"] == "fallback"][-1]
        self.assertEqual(decision["incomplete"], {pool[0]["sha256"]: ["1 sealed case(s)"]})

    def test_the_partial_wang_ranking_is_replaced_by_the_whole_pool_with_every_hash_accounted_for(self):
        """Wang, 22 December, replayed: the common comparison's fallback ranking held ONE archived contender (4
        blocking failures, Q 1.4069, no Docker replay) while the pool held eleven distinct solvers: the tracks'
        candidates and the registry's records. The whole pool is measured together, the better track solver is
        designated, and every hash is accounted for: included, a duplicate alias, or beyond the predeclared limit."""
        h, run = self.h, self.run
        key, settings = run.key, h.ctx.settings
        h.outcome = lambda tag, c: (OK, 10.0) if tag == "g2" or c.kind != REGRESSION else ("infeasible", None)

        def track(name: str, tags: list[str]) -> Path:
            folder = h.tmp / "runs" / "toyknap" / "W" / name
            (folder / "solutions").mkdir(parents=True)
            state = coordinator.new_state("toyknap", name)
            for tag in tags:
                cand = coordinator.Candidate(solver=coord_tagged(tag), origin="A2", method="m1")
                (folder / "solutions" / f"{cand.id}.json").write_text(json.dumps(cand.to_dict()))
                state.setdefault("candidates", []).append({"id": cand.id, "path": f"solutions/{cand.id}.json"})
            coordinator.save_state(folder, state)
            return folder

        folders = [track("opus-author", ["o1", "o2", "o3", "o4", "o5"]),
                   track("gpt-author", ["g1", "g2", "o3", "g3", "g4"])]
        arch = self.entry("arch", "paired contender")
        for tag in ("r1", "r2", "arch"):
            registry.save_record(settings, key, engine.compose(coord_tagged(tag)).encode(), info={"origin": "A2"})
        ledger: dict = {}
        pool = run.external_pool(folders, extra=[arch], ledger=ledger)
        sha = {tag: releases.sha256(engine.compose(coord_tagged(tag))) for tag in
               ("arch", "o1", "o2", "o3", "o4", "o5", "g1", "g2", "g3", "g4", "r1", "r2")}
        self.assertEqual(len(pool), 11)
        self.assertEqual(sorted(i["sha256"] for i in ledger["included"]), sorted(e["sha256"] for e in pool))
        self.assertEqual([(e["sha256"], e["why"]) for e in ledger["excluded"]],
                         [(sha["o1"], "beyond the [fallback] contenders limit (4 per source)")])
        self.assertEqual(sorted(a["sha256"] for a in ledger["aliases"]), sorted([sha["o3"], sha["arch"]]))
        self.assertEqual(ledger["limits"], {"contenders": 4})
        ranked = [{"name": "arch", "sha256": arch["sha256"], "tier": "fallback", "public_native": True,
                   "public_docker": None, "public_failed": [], "blocking_count": 4, "unresolved": [], "Q": 1.4069,
                   "incomplete": [], "evidence_signature": "the common comparison"}]
        chosen = run.chain(pool, "no eligible solver after the common comparison", ranked=ranked, ledger=ledger)
        measured = {tag: sorted(c.name for c in cases) for tag, cases in h.evaluations}
        self.assertEqual(sorted(measured), sorted(t for t in sha if t != "o1"))  # 11 distinct solvers, once each
        self.assertEqual(len({tuple(v) for v in measured.values()}), 1)  # on the very same cases
        self.assertEqual(chosen["sha256"], sha["g2"])
        self.assertIn("the decision ranked 1 of 11", chosen["reuse"]["why"])
        self.assertEqual(chosen["pool_ledger"]["excluded"], ledger["excluded"])
        designated = registry.fallback(settings, key)
        self.assertEqual(designated["sha256"], sha["g2"])
        self.assertEqual((len(designated["evidence"]["pool"]["included"]), designated["evidence"]["pool"]["excluded"]),
                         (11, [{"sha256": sha["o1"], "why": "beyond the [fallback] contenders limit (4 per source)"}]))
        decision = [d for d in run.st["decisions"] if d["kind"] == "fallback"][-1]
        self.assertEqual(sorted(decision["contenders"]), sorted(e["sha256"] for e in pool))


    def test_a_tracks_constructions_run_on_the_very_cases_its_pool_ran(self):
        """The track's own chain: the pool (with fresh validation suites) and A2's constructions are one ranking."""
        h = self.h
        h.ctx.settings.extra["sections"]["fallback"] = {"reserve_minutes": 1, "calls": 2}
        (h.ctx.run_dir / coordinator.FORMULATION).write_text(json.dumps(formulation().to_dict()))
        run = coordinator._Run(h.problem, h.ctx)
        run.set_kit(self.run.kit)
        old = coordinator.Candidate(solver=coord_tagged("old"), origin="A2", method="m1")
        run.note_candidate(old, "test")
        h.outcome = lambda tag, c: ("infeasible", None) if tag == "old" and c.kind == PUBLIC else (OK, 10.0)
        state = run.rescue("no verified finalist")
        self.assertEqual(state["source"], "construction")
        measured = {tag: sorted(c.name for c in cases) for tag, cases in h.evaluations if tag in ("old", "construct-1")}
        self.assertEqual(measured["old"], measured["construct-1"])
        kinds = {c.kind for tag, cases in h.evaluations if tag == "construct-1" for c in cases}
        self.assertTrue({VALIDATION, ADV_VALIDATION} <= kinds)  # the pool's validation suites, not a cheaper set
        decisions = [d for d in run.st["decisions"] if d["kind"] == "fallback"]
        self.assertEqual(len(decisions), 1)  # one ranking, closed once over every row
        self.assertEqual(len(decisions[0]["contenders"]), 2)


class FallbackReviewFixTests(unittest.TestCase):
    """The independent review of plan task 5 (fixes 2, 4 and 5): one ranked row per SHA-256 in the pool and the
    rescue; a decision's ranking reused only for the registry evidence its measurement saw; a designation the
    registry refused is reported as not designated."""

    def setUp(self):
        self.h = Harness(self)
        coordinator.save_state(self.h.ctx.run_dir, coordinator.new_state("toyknap", "r1"))
        self.run = coordinator._Run(self.h.problem, self.h.ctx)
        self.run.kit = replace(self.h.kit, regression=[Case("block-r", self.h.variant("block-r"), 5, REGRESSION,
                                                            expected=self.h.witnessed("block-r"))])
        self.settings, self.key = self.h.ctx.settings, self.run.key

    def entry(self, tag: str, source: str, name: str | None = None) -> dict:
        text = engine.compose(coord_tagged(tag))
        return {"name": name or tag, "sha256": releases.sha256(text), "text": text, "candidate": name or tag,
                "origin": "A2", "source": source}

    @staticmethod
    def flaky(case_name: str):
        """The first run of `case_name` by each solver times out; later runs pass (a nondeterministic solver)."""
        seen: dict = {}

        def outcome(tag, case):
            if case.name == case_name:
                seen[tag] = seen.get(tag, 0) + 1
                return ("timeout", None) if seen[tag] == 1 else (OK, 10.0)
            return (OK, 10.0)
        return outcome

    def test_the_same_bytes_are_one_ranked_row_whatever_name_they_join_under(self):
        """Fix 2. Before: fallback_measure deduplicated by NAME, so the same bytes under a second name ran again and
        ranked as a second row; its luckier run hid the timeout measured on those very bytes."""
        self.h.outcome = self.flaky("block-r")
        first = self.entry("x", "run")
        evidence = self.run.fallback_evidence([first], scored=False)
        self.assertEqual(self.run.fallback_measure(evidence, [self.entry("x", "construction", "construct-2")]), [])
        ranked = self.run.fallback_ranking(evidence)
        self.assertEqual([(r["name"], r["blocking_count"]) for r in ranked], [("x", 1)])  # the timeout is kept
        self.assertEqual(evidence["aliases"], {"construct-2": "x"})
        self.assertEqual([tag for tag, _cases in self.h.evaluations], ["x"])  # measured once

    def test_a_rescue_construction_identical_to_a_pool_member_is_an_alias(self):
        h = self.h
        h.ctx.settings.extra["sections"]["fallback"] = {"reserve_minutes": 1, "calls": 1}
        (h.ctx.run_dir / coordinator.FORMULATION).write_text(json.dumps(formulation().to_dict()))
        run = coordinator._Run(h.problem, h.ctx)
        run.set_kit(self.run.kit)
        old = coordinator.Candidate(solver=coord_tagged("old"), origin="A2", method="m1")
        run.note_candidate(old, "test")
        h.outcome = self.flaky(h.problem.public[0].name)  # the pool's run of the public case times out
        h.mock_construct.side_effect = lambda *a, **kw: coordinator.Candidate(
            solver=coord_tagged("old"), origin="A2 (construction)", method="feasible construction (fallback)",
            notes="the same bytes again")  # A2 returns the very code it was asked to repair
        state = run.rescue("no verified finalist")
        self.assertEqual([tag for tag, _cases in h.evaluations], ["old"])  # never measured twice
        self.assertEqual(len({r["sha256"] for r in state["ranking"]}), len(state["ranking"]))
        self.assertEqual(state["tier"], "last-resort")  # the measured public timeout of these bytes stays
        self.assertTrue(state["ranking"][0]["public_failed"])
        ledger = state["pool_ledger"]
        self.assertEqual([i["sha256"] for i in ledger["included"]], [state["sha256"]])
        self.assertTrue(ledger["aliases"])
        self.assertTrue(all(a["sha256"] == state["sha256"] and a["source"] == "construction" and a["of"] == old.id
                            for a in ledger["aliases"]))

    def test_a_reused_ranking_never_misses_a_regression_case_added_after_its_measurement(self):
        """Fix 4. Before: chain() checked the designation only against the token it read when it started, after the
        decision had measured, so a regression case another worktree added in between was never run and the
        designation was written from the reused ranking anyway."""
        from tests.test_trust_writes import concurrent

        pool = [self.entry("only", "paired contender")]
        ranked = [{"name": "only", "sha256": pool[0]["sha256"], "tier": "fallback", "public_native": True,
                   "public_docker": None, "public_failed": [], "blocking_count": 0, "unresolved": [], "Q": 1.0,
                   "incomplete": [], "evidence_signature": "one-measurement"}]
        concurrent("regression", self.h)(self.settings, self.key)  # after the decision measured, before the chain
        chosen = self.run.chain(pool, "no eligible solver", ranked=ranked)
        added = [r["name"] for r in registry.regression_rows(self.settings, self.key)]
        self.assertIn("never ran the registry's regression case", chosen["reuse"]["why"])
        measured = [c.name for tag, cases in self.h.evaluations for c in cases]
        self.assertTrue(set(added) <= set(measured))  # measured again, on the case added meanwhile
        self.assertTrue(chosen.get("registry"))  # and designated: re-measuring never holds the designation
        # a ranking whose measurement ran the registry's current regression cases is reused as before
        self.h.evaluations.clear()
        cases = [*self.h.problem.public, *self.run.required_set()[0]]
        runs = [Report([RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=10.0, claimed=None,
                                  seconds=0.1, limit=c.time_limit) for c in cases])]
        row = fallback.row_of("only", runs, cases, direction="maximize", sha256=pool[0]["sha256"],
                              known_feasible=selection.required_feasible(cases)) | {"evidence_signature": "m2"}
        row["gate_signature"] = fallback.gate_signature(cases, self.run.policy, coordinator.protocol_digest(self.settings))
        chosen = self.run.chain(pool, "no eligible solver", ranked=[row])
        self.assertEqual(self.h.evaluations, [])
        self.assertTrue(chosen["reuse"]["why"].startswith("reused"))

    def test_a_new_shorter_limit_on_the_same_input_requires_remeasurement(self):
        pool = [self.entry("only", "paired contender")]
        case = replace(self.run.kit.regression[0], time_limit=60)
        self.run.kit = replace(self.run.kit, regression=[case])
        cases = [*self.h.problem.public, case]
        runs = [Report([RunResult(c.name, c.kind, OK, "", 10.0, None, 15 if c == case else 0.1, c.time_limit)
                        for c in cases])]
        row = fallback.row_of("only", runs, cases, direction="maximize", sha256=pool[0]["sha256"])
        row["evidence_signature"] = fallback.evidence_signature(cases, self.run.policy.record())
        row["gate_signature"] = fallback.gate_signature(cases, self.run.policy, coordinator.protocol_digest(self.settings))
        registry.add_regressions(self.settings, self.key, [replace(case, name="stricter", time_limit=5)])
        result = self.run.chain(pool, "updated registry", ranked=[row])
        self.assertIn("limits", result["reuse"]["why"])
        self.assertEqual([c.time_limit for _, batch in self.h.evaluations for c in batch if c.kind == REGRESSION], [5])

    def test_a_designation_the_registry_refused_is_reported_as_not_designated(self):
        """Fix 5. Before: after a Conflict the state's fallback, final_status() and the reports still named the tier
        and hash as designated."""
        from unittest import mock

        from tests.test_trust_writes import concurrent

        pool = [self.entry("fb", "test")]
        foreign = concurrent("regression", self.h)  # one write by another worktree, made once

        def rank_pool(pool_, **kw):  # the first ranking is measured while the other worktree writes
            foreign(self.settings, self.key)
            return [{"name": "fb", "sha256": pool[0]["sha256"], "tier": "fallback", "unresolved": [],
                     "public_native": True, "public_docker": None, "public_failed": [], "blocking_count": 0,
                     "Q": None, "source": "test"}]

        with mock.patch.object(self.run, "rank_pool", side_effect=rank_pool):
            record = self.run.chain(pool, "test chain")
        self.assertIs(record["designated"], False)
        self.assertIn("Conflict", record["not_designated"])
        self.assertIs(self.run.st["fallback"]["designated"], False)
        self.assertEqual(self.run.final_status(), "held")
        self.assertIsNone(registry.fallback(self.settings, self.key))
        with mock.patch.object(self.run, "rank_pool", side_effect=rank_pool):
            record = self.run.chain(pool, "test chain again")  # nothing moved this time: designated
        self.assertIs(record["designated"], True)
        self.assertEqual(self.run.final_status(), "fallback")

    def test_paired_reports_a_refused_designation_as_not_designated(self):
        from unittest import mock

        h = Paired(self)
        h.blocked = {"opus-author": {"o-tiny-a", "g-tiny-a"}, "gpt-author": {"o-tiny-a", "g-tiny-a"}}

        def refuse(*args, **kwargs):
            raise registry.Conflict("the registry moved since the ranking started (test)")

        with mock.patch.object(fallback, "designate", side_effect=refuse):
            record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "fallback")
        self.assertIs(record["fallback"]["designated"], False)
        self.assertIn("Conflict", record["fallback"]["not_designated"])
        self.assertIs(record["decision"]["fallback"]["designated"], False)
        self.assertIn("not designated", record["decision"]["fallback"]["why"])
        self.assertIsNone(registry.fallback(h.base, registry.key_of(h.problem, h.base)))


class SubmissionQualityFlagTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-qr-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = two_problem_data(self.root)
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.note = ("O/fresh: first under the comparison rule; QUALITY REGRESSION (quality_regression): O/fresh is "
                     "worse on ordinary validation than the suspended incumbent 14e906614129: V 1.0 vs 1.2")

    def test_the_build_warns_loudly_for_a_flagged_incumbent_and_a_flagged_fallback(self):
        key1 = registry.key_of(self.problems["toyknap"], self.settings)
        key2 = registry.key_of(self.problems["toyknap2"], self.settings)
        one = registry.sha256("# one\n")
        registry.save_record(self.settings, key1, b"# one\n", info={"origin": "A2"})
        registry.publish(self.settings, key1, one, expected=registry.view(self.settings, key1)["token"], why=self.note)
        two = registry.sha256("# two\n")
        registry.save_record(self.settings, key2, b"# two\n", info={"origin": "A2"})
        registry.set_fallback(self.settings, key2, two, tier="fallback", why=f"paired: no eligible solver; {self.note}")
        lines = []
        manifest = submission.build(self.settings, ["toyknap", "toyknap2"], self.root / "pkg", data_dir=self.data,
                                    log=lines.append)
        rows = {r["problem"]: r for r in manifest["problems"]}
        self.assertTrue(rows["toyknap"]["quality_regression"].startswith("QUALITY REGRESSION"))
        self.assertTrue(rows["toyknap2"]["quality_regression"].startswith("QUALITY REGRESSION"))
        self.assertEqual(sorted(manifest["quality_regressions"]), ["toyknap", "toyknap2"])
        for slug, sha in (("toyknap", one), ("toyknap2", two)):
            self.assertTrue(any(line.startswith(f"!!! {slug}: {sha[:12]} QUALITY REGRESSION") for line in lines))
        self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])

    def test_the_manifest_carries_a_designations_incomplete_evidence(self):
        """Plan task 5: selection.measure's incomplete measurements reach the row, the designation and the manifest."""
        key = registry.key_of(self.problems["toyknap"], self.settings)
        text = "# partial\n"
        registry.save_record(self.settings, key, text.encode(), info={"origin": "A2"})
        cases = [Case(c.name, c.path, 10, PUBLIC) for c in self.problems["toyknap"].public] + [
            Case("reg-x", "", 10, REGRESSION, expected={"feasible": True})]
        runs = [Report([RunResult(case=c.name, kind=c.kind, status=HOST_SLEPT if c.name == "reg-x" else OK,
                                   message="", objective=None if c.name == "reg-x" else 10.0, claimed=None,
                                   seconds=0.1, limit=10) for c in cases])]
        row = fallback.rank([fallback.row_of("partial", runs, cases, direction="maximize", sha256=registry.sha256(text),
                                             known_feasible=selection.required_feasible(cases))])[0]
        fallback.designate(self.settings, key, row, why="test")
        manifest = submission.build(self.settings, ["toyknap"], self.root / "pkg", data_dir=self.data,
                                    log=lambda m: None)
        (entry,) = manifest["problems"]
        self.assertEqual(entry["fallback"]["rank"]["incomplete"], ["reg-x"])
        self.assertEqual((entry["fallback"]["rank"]["unknown"], entry["fallback"]["rank"]["blocking_count"]), (1, 0))
        self.assertTrue(any("reg-x" in u and "without a measured outcome" in u for u in entry["unresolved"]))
        self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])

    def test_no_flag_without_the_marker(self):
        self.assertIsNone(submission.quality_regression("published after C5"))
        self.assertIsNone(submission.quality_regression(None))


if __name__ == "__main__":
    unittest.main()
