"""Compact serialization of the fixed loader and the requalification of solvers whose answers were too large
(reviewer P0: "fix compact serialization and independently requalify affected solvers"), offline: the composed
programs run with the algorithm environment's interpreter, temporary registries, the paired fixture
(tests.test_paired.Paired: the production C5 and release approval with only the model transport faked), no Docker,
no model.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_loader_compact.py' -v

The current loader (engine.LOADER, "compact-1") writes the answer as compact JSON; the loader it replaced is kept as
"legacy-2", so every earlier release still reproduces byte for byte. A recorded solver whose failure was an answer over
the 16 MiB limit is never changed, un-suspended or made eligible: its editable source is recomposed with the current
loader into NEW bytes awaiting qualification (registry.requalify_loader, also at a paired run's pin), which only a
comparison can qualify and only a win with C5's independent review can publish.
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, registry
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import PASS, REGRESSION, TOO_LARGE, Candidate, Case
from tests.support import FIXTURES, algo_python, toy_problem
from tests.test_coord_flow import formulation
from tests.test_dispositions import tree
from tests.test_paired import ASTRA, OPUS, Paired, tagged
from tests.test_paired_archived import row_of
from tests.test_registry_submission import settings_at
from tests.test_release_path import bindings

BODY = 'def solve(instance, time_limit_s):\n    return {"objective_value": 1.5, "chosen": [0, 2]}\n'
# Golden hashes computed with fora/engine.py of commit f730a31 (before the compact loader): BODY composed with that
# build's "current" loader (now "legacy-2") and with "legacy-1", and that build's LOADER text itself.
BEFORE_CURRENT = "c278ebdbb6fcefdc0b6c967db2cb9d440ed988c185c2bb54c181c280e26426ab"
BEFORE_LEGACY_1 = "d67bd4e102b8b31685f8fd3911634d28aa2e8c876a7befebda6dd877eb29bdb2"
BEFORE_LOADER_TEXT = "715b63a5f4c48ca2c45b6cf8d06ce60944a1730ebb80a46f31f673acde73ea43"
SPACED_DUMP = "json.dump(solution, file, default=plain, allow_nan=False)"  # the legacy-2 loader's write

ANSWER_BODY = '''class Vector:
    """Stands for a numpy array: the loader's `plain` default serializes it through tolist()."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


def solve(instance, time_limit_s):
    return {"objective_value": 12.25, "chosen": [0, 1, 2], "routes": [{"id": 1, "stops": Vector([3, 4])}],
            "label": "a, b: c"}
'''
ANSWER = {"objective_value": 12.25, "chosen": [0, 1, 2], "routes": [{"id": 1, "stops": [3, 4]}], "label": "a, b: c"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run_composed(test: unittest.TestCase, text: str) -> tuple[int, bytes | None]:
    """Run a composed solve.py the way the official sandbox does; (exit code, the answer file's bytes or None)."""
    folder = Path(tempfile.mkdtemp(prefix="fora-loader-"))
    test.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    (folder / "solve.py").write_text(text)
    instance = toy_problem().public[0].path
    out = folder / "answer.json"
    done = subprocess.run([algo_python(), str(folder / "solve.py"), "--problem", "toyknap", "--instance", instance,
                           "--output", str(out), "--time-limit", "5"], capture_output=True, text=True, timeout=60)
    return done.returncode, (out.read_bytes() if out.is_file() else None)


class CompactLoaderTests(unittest.TestCase):
    def test_the_current_loader_writes_compact_json(self):
        code, data = run_composed(self, engine.compose(ANSWER_BODY))
        self.assertEqual(code, 0)
        self.assertEqual(data, json.dumps(ANSWER, separators=engine.COMPACT_SEPARATORS).encode())
        self.assertEqual(json.loads(data), ANSWER)  # numpy-like values through `plain`, strings untouched
        text = data.decode().replace('"a, b: c"', "")
        self.assertNotIn(", ", text)  # no space after a separator, no indentation, no newline
        self.assertNotIn(": ", text)
        self.assertNotIn("\n", text)

    def test_the_spaced_loader_of_earlier_releases_writes_the_same_answer_larger(self):
        code, spaced = run_composed(self, engine.compose(ANSWER_BODY, loader="legacy-2"))
        self.assertEqual(code, 0)
        self.assertEqual(spaced, json.dumps(ANSWER).encode())  # exactly what releases before the change wrote
        _, compact = run_composed(self, engine.compose(ANSWER_BODY))
        self.assertEqual(json.loads(spaced), json.loads(compact))
        self.assertLess(len(compact), len(spaced))

    def test_nan_is_refused_and_no_partial_answer_is_left(self):
        body = 'def solve(instance, time_limit_s):\n    return {"objective_value": float("nan"), "chosen": []}\n'
        code, data = run_composed(self, engine.compose(body))
        self.assertNotEqual(code, 0)  # allow_nan=False: NaN is not JSON
        self.assertIsNone(data)  # serialized before the output file is opened: nothing half-written

    def test_the_loader_binds_no_module_global_but_its_own_function(self):
        tree_ = ast.parse(engine.LOADER)
        guard = next(n for n in tree_.body if isinstance(n, ast.If))
        bound = {t.id for n in guard.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        defined = [n.name for n in guard.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        self.assertEqual((bound, defined), (set(), ["_fora_main"]))
        self.assertIn('separators=(",", ":")', engine.LOADER)
        self.assertIn("allow_nan=False", engine.LOADER)
        self.assertIn("default=plain", engine.LOADER)
        self.assertNotIn("indent", engine.LOADER)

    def test_earlier_releases_still_reproduce_byte_for_byte(self):
        self.assertEqual(sha(engine.compose(BODY, loader="legacy-2")), BEFORE_CURRENT)
        self.assertEqual(sha(engine.compose(BODY, loader="legacy-1")), BEFORE_LEGACY_1)
        self.assertEqual(sha(engine.LEGACY_LOADERS["legacy-2"]), BEFORE_LOADER_TEXT)
        self.assertNotEqual(sha(engine.compose(BODY)), BEFORE_CURRENT)  # a new candidate gets the compact loader
        for name in engine.LOADERS:
            text = engine.compose(BODY, loader=name)
            self.assertEqual(engine.loader_of(text), name)
            self.assertEqual(text.count(engine.MAIN_GUARD), 1)
            self.assertEqual(coordinator.recovered_body(text), BODY.rstrip())  # the mechanical recovery, every loader
        self.assertEqual(len(set(engine.LOADERS.values())), len(engine.LOADERS))
        self.assertEqual((engine.loader_version("current"), engine.loader_version("legacy-2")),
                         (engine.LOADER_VERSION, "legacy-2"))

    def test_seeded_reruns_work_with_the_compact_and_the_spaced_loader(self):
        body = 'def solve(instance, time_limit_s, seed=0):\n    return {"objective_value": seed, "chosen": []}\n'
        for name in ("current", "legacy-2"):
            text = engine.compose(body, seed=7, loader=name)
            self.assertIn("solution = solve(instance, int(args.time_limit), seed=7)", text)
            code, data = run_composed(self, text)
            self.assertEqual((code, json.loads(data)["objective_value"]), (0, 7))


class Registry:
    """One key of a temporary registry with helpers to record solvers and their failures."""

    def __init__(self, test: unittest.TestCase):
        os.environ.pop(registry.ENV_VAR, None)
        self.root = Path(tempfile.mkdtemp(prefix="fora-requalify-"))
        test.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.folder = registry.home(self.settings, self.key)

    def solver(self, tag: str, *, loader: str = "legacy-2", editable: bool = True, authors=(OPUS,)) -> str:
        """A released fora solver composed with `loader`, its candidate and formulation kept as its editable parent and
        a review binding naming its authors."""
        cand = Candidate(solver=tagged(tag), origin="A2", method="m1")
        text = engine.compose(cand.solver, None, loader=loader)
        seed = self.root / "seed" / tag
        seed.mkdir(parents=True, exist_ok=True)
        parent = {}
        if editable:
            (seed / "candidate.json").write_text(json.dumps(cand.to_dict()))
            (seed / "formulation.json").write_text(json.dumps(formulation().to_dict()))
            parent = {"candidate.json": seed / "candidate.json", "formulation.json": seed / "formulation.json"}
        reviews = []
        if authors:
            (seed / "C2-1.json").write_text(json.dumps({"checkpoint": "C2", "decision": PASS, "subject": cand.id}))
            (seed / "C2-1.binding.json").write_text(json.dumps({
                "checkpoint": "C2", "decision": PASS, "subject": cand.id, "author": "A2",
                "author_models_used": list(authors), "reviewer_models_used": [ASTRA]}))
            reviews = [seed / "C2-1.json"]
        registry.save_record(self.settings, self.key, text.encode(), parent=parent, reviews=reviews,
                             info={"origin": "A2", "candidate": cand.id, "run": "old/run", "method": "m1"})
        return releases.sha256(text)

    def case(self, tag: str, **expected) -> Case:
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        data["capacity"] += 1 + int(hashlib.sha256(tag.encode()).hexdigest()[:6], 16)
        path = self.root / "cases" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return Case(f"adv-{tag}", str(path), 5, REGRESSION, expected={"feasible": True, **expected})

    def fail(self, sha_: str, case: Case, status: str | None, *, suspend: bool = True) -> None:
        """A confirmed failure of `sha_` on `case`; `status`: the captured failure detail's status (None: no detail)."""
        item = case.to_dict()
        if status:
            item["failure"] = {"status": status, "output": {"bytes": 20709117 if status == TOO_LARGE else 10,
                                                            "over_limit": status == TOO_LARGE}}
        if suspend:
            registry.suspend(self.settings, self.key, sha_, why=f"failed {case.name}: {status}", witnesses=[item],
                             actor="test")
        else:
            registry.add_regressions(self.settings, self.key, [item], failed_by=sha_, why=f"failed: {status}",
                                     actor="test")


class RequalifyLoaderTests(unittest.TestCase):
    def setUp(self):
        r = self.r = Registry(self)
        self.big = r.solver("big")  # suspended: its answer was over the size limit
        r.fail(self.big, r.case("big"), TOO_LARGE)
        self.wrong = r.solver("wrong")  # suspended for an infeasible answer: not a loader matter
        r.fail(self.wrong, r.case("wrong"), "infeasible")
        archived = "import json\n\ndef solve(instance, t):\n    return {}\n\nprint(json.dumps(solve({}, 1)))\n"
        registry.import_candidate(r.settings, r.key, archived.encode(), provenance={"source": "an old archive"})
        self.foreign = releases.sha256(archived)  # not a fora composition: nothing to recompose
        r.fail(self.foreign, r.case("big"), None)  # the same input, no detail of its own and no class on the case
        self.compact = r.solver("compact", loader="current")  # already compact: serialization cannot be the cause
        r.fail(self.compact, r.case("compact"), TOO_LARGE)
        # a legacy-1 release without editable source, with a recorded (not suspending) failure: body recovered
        self.bare = r.solver("bare", loader="legacy-1", editable=False)
        r.fail(self.bare, r.case("bare"), TOO_LARGE, suspend=False)

    def rows(self, **kw) -> dict[str, dict]:
        return {row["sha256"]: row for row in registry.requalify_loader(self.r.settings, self.r.key, **kw)}

    def test_the_dry_run_lists_what_would_be_recorded_and_writes_nothing(self):
        r = self.r
        before = tree(registry.location(r.settings))
        rows = self.rows(dry_run=True)
        self.assertEqual(tree(registry.location(r.settings)), before)  # not one byte, not one new file
        self.assertEqual({s: row["outcome"] for s, row in rows.items()},
                         {self.big: "would record", self.compact: "current loader", self.bare: "would record"})
        self.assertNotIn(self.wrong, rows)  # an infeasible answer is not a size failure
        self.assertNotIn(self.foreign, rows)  # its failure carries no class (no detail, attachment or case class)
        big = rows[self.big]
        self.assertEqual((big["status"], big["loader_from"], big["source"]), ("suspended", "legacy-2",
                                                                              "recorded candidate"))
        self.assertEqual([(e["class"], e["source"]) for e in big["evidence"]], [(TOO_LARGE, "detail")])
        self.assertEqual(big["authorship"]["models"], [OPUS])  # inherited: the independent reviewer can be chosen
        self.assertEqual(big["new_sha256"], releases.sha256(engine.compose(tagged("big"))))
        bare = rows[self.bare]
        self.assertEqual((bare["status"], bare["loader_from"], bare["source"]), ("recorded", "legacy-1",
                                                                                 "recovered body"))
        self.assertEqual(bare["new_sha256"], releases.sha256(engine.compose(tagged("bare"))))

    def test_new_bytes_await_qualification_and_the_original_is_untouched(self):
        r = self.r
        view0 = registry.view(r.settings, r.key)
        failures0 = registry.failures(r.settings, r.key, self.big)
        rows = self.rows(actor="test-requalify")
        new = rows[self.big]["new_sha256"]
        self.assertEqual(rows[self.big]["outcome"], "recorded")
        text = registry.solver_bytes(r.settings, r.key, new).decode()
        old = registry.solver_bytes(r.settings, r.key, self.big).decode()
        self.assertEqual(text, engine.compose(tagged("big")))  # the current (compact) loader
        self.assertEqual(engine.loader_of(text), "current")
        self.assertEqual(text[:-len(engine.LOADER)], old[:-len(engine.LEGACY_LOADERS["legacy-2"])])  # only the loader
        # provenance: recomposed from <sha> with loader <name>, why; authorship inherited; editable source kept
        entry = registry.record(r.settings, r.key, new)
        info = entry["info"]
        self.assertEqual((info["recomposed_from"], info["loader"], info["loader_from"]),
                         (self.big, engine.LOADER_VERSION, "legacy-2"))
        self.assertIn("16,777,216-byte limit", info["why"])
        self.assertEqual((info["authorship"]["status"], info["authorship"]["models"]), ("known", [OPUS]))
        self.assertEqual(entry["reviews"], [])  # the new bytes were never reviewed: a comparison and C5 review them
        self.assertEqual(sorted(entry["parent"]), ["candidate.json", "formulation.json"])
        cand = Candidate.from_dict(json.loads((registry.record_dir(r.settings, r.key, new) / "parent" /
                                               "candidate.json").read_text()))
        self.assertEqual(releases.sha256(engine.compose(cand.solver, cand.strengthening)), new)
        evidence = json.loads((registry.record_dir(r.settings, r.key, new) / "evidence" /
                               registry.RECOMPOSED).read_text())
        self.assertEqual((evidence["recomposed_from"], evidence["identical_before_loader"]), (self.big, True))
        # awaiting qualification only: never eligible, qualified or the incumbent through recomposition
        view = registry.view(r.settings, r.key)
        self.assertIn(new, view["awaiting"])
        self.assertNotIn(new, view["eligible"] + view["qualified"] + [view["incumbent"]])
        candidate = registry._candidates(r.folder)[new]
        self.assertEqual((candidate["status"], candidate["recomposed_from"]), ("awaiting", self.big))
        with self.assertRaises(registry.Refused):
            registry.add_eligible(r.settings, r.key, new, why="by hand")
        with self.assertRaises(registry.Refused):
            registry.publish(r.settings, r.key, new, expected=view["token"], why="by hand")
        with self.assertRaises(registry.Refused):  # qualification needs a passing recheck of these bytes
            registry.qualify(r.settings, r.key, new, recheck={}, why="by hand")
        # the original stays exactly as it was: suspended, with its failures; the token did not move
        self.assertEqual(view["suspended"], view0["suspended"])
        self.assertEqual((view["generation"], view["token"]), (view0["generation"], view0["token"]))
        self.assertEqual(registry.failures(r.settings, r.key, self.big), failures0)
        self.assertEqual(registry.record(r.settings, r.key, self.big)["info"]["candidate"], cand.id)
        attached = sorted((registry.record_dir(r.settings, r.key, self.big) / "attachments").glob("*-recomposed.json"))
        self.assertEqual(json.loads(attached[-1].read_text())["sha256"], new)
        event = [e for e in registry.history(r.settings, r.key) if e.get("sha") == new and e["action"] == "awaiting"]
        self.assertEqual((event[0]["recomposed_from"], event[0]["actor"]), (self.big, "test-requalify"))
        # the rotation offers it to a comparison; a comparison never runs it before it qualifies
        self.assertIn(new, dict(registry.contenders(r.settings, r.key, awaiting=True)))
        self.assertNotIn(new, dict(registry.contenders(r.settings, r.key)))
        offered = {h["sha256"]: h for h in coordinator.archived_versions(r.settings, r.key, set())}
        self.assertEqual(offered[new]["authors"]["models"], [OPUS])
        self.assertNotIn("excluded", offered[new])
        # the mechanically recovered legacy-1 body is recorded too, its candidate built from that body
        bare = rows[self.bare]["new_sha256"]
        self.assertEqual(registry.solver_bytes(r.settings, r.key, bare).decode(), engine.compose(tagged("bare")))
        self.assertIn(bare, registry.view(r.settings, r.key)["awaiting"])

    def test_it_is_idempotent_and_a_suspended_recomposition_is_never_offered_again(self):
        r = self.r
        new = self.rows()[self.big]["new_sha256"]
        before = tree(registry.location(r.settings))
        again = self.rows()
        self.assertEqual(again[self.big]["outcome"], "already recorded")
        self.assertEqual(again[self.big]["new_status"], "awaiting")
        self.assertEqual(tree(registry.location(r.settings)), before)
        registry.suspend(r.settings, r.key, new, why="failed in a comparison", actor="test")  # its own verdict
        third = self.rows()
        self.assertEqual((third[self.big]["outcome"], third[self.big]["new_status"]), ("already recorded", "suspended"))
        self.assertEqual(registry._candidates(r.folder)[new]["status"], "suspended")
        self.assertIn(new, registry.view(r.settings, r.key)["suspended"])
        self.assertNotIn(new, dict(registry.contenders(r.settings, r.key, awaiting=True)))

    def test_failure_evidence_reads_the_detail_an_attachment_or_the_case_class(self):
        r = self.r
        replayed = r.solver("replayed")
        case = r.case("replayed")
        r.fail(replayed, case, None)
        row = next(x for x in registry.regression_rows(r.settings, r.key) if x["source"] == case.name)
        registry.attach(r.settings, r.key, replayed, "replay", {"rows": [{"case": row["name"], "status": TOO_LARGE}]})
        classed = r.solver("classed")
        r.fail(classed, r.case("classed", **{"class": TOO_LARGE}), None)  # A6's defeat class on the case
        self.assertEqual([(e["class"], e["source"]) for e in registry.failure_evidence(r.settings, r.key, self.big)],
                         [(TOO_LARGE, "detail")])
        found = registry.failure_evidence(r.settings, r.key, replayed)
        self.assertEqual(found[0]["class"], TOO_LARGE)
        self.assertTrue(found[0]["source"].startswith("attachment ") and found[0]["source"].endswith("-replay.json"))
        self.assertEqual([(e["class"], e["source"]) for e in registry.failure_evidence(r.settings, r.key, classed)],
                         [(TOO_LARGE, "case")])
        self.assertEqual([e["class"] for e in registry.failure_evidence(r.settings, r.key, self.foreign)], [None])
        rows = self.rows(dry_run=True)
        self.assertEqual((rows[replayed]["outcome"], rows[classed]["outcome"]), ("would record", "would record"))

    def test_the_command_line_dry_run_writes_nothing(self):
        r = self.r
        before = tree(registry.location(r.settings))
        out = io.StringIO()
        with mock.patch.object(config, "load", return_value=r.settings), contextlib.redirect_stdout(out):
            registry.main(["--data", str(FIXTURES), "requalify-loader", "toyknap", "--dry-run"])
        rows = {row["sha256"]: row for row in json.loads(out.getvalue())}
        self.assertEqual(rows[self.big]["outcome"], "would record")
        self.assertEqual(tree(registry.location(r.settings)), before)
        out = io.StringIO()
        with mock.patch.object(config, "load", return_value=r.settings), contextlib.redirect_stdout(out):
            registry.main(["--data", str(FIXTURES), "requalify-loader", "toyknap"])
        rows = {row["sha256"]: row for row in json.loads(out.getvalue())}
        self.assertEqual(rows[self.big]["outcome"], "recorded")
        self.assertIn(rows[self.big]["new_sha256"], registry.view(r.settings, r.key)["awaiting"])

    def test_the_pin_step_can_be_turned_off_and_never_stops_a_pin(self):
        r = self.r
        r.settings.extra["paired"] = dict(r.settings.paired, requalify_loader=False)  # fora.toml [paired]
        self.assertEqual(registry.requalify_at_pin(r.settings, r.key, actor="t", log=lambda m: None), [])
        self.assertEqual(registry.view(r.settings, r.key)["awaiting"], [])  # nothing recomposed
        r.settings.extra["paired"] = dict(r.settings.paired, requalify_loader=True)
        with mock.patch.object(registry, "requalify_loader", side_effect=OSError("disk")):
            rows = registry.requalify_at_pin(r.settings, r.key, actor="t", log=lambda m: None)
        self.assertEqual(rows[0]["outcome"], "error")


class PairedRequalificationTests(unittest.TestCase):
    """The whole path on the paired fixture: a suspended solver whose answer was over the size limit is recomposed
    at the pin, qualified only by the common comparison, and published only after C5 with the model opposite its
    authors approving it; the original stays suspended."""

    def test_a_too_large_solver_is_recomposed_qualified_by_the_comparison_and_released_after_c5(self):
        h = Paired(self)
        key = registry.key_of(h.problem, h.base)
        big = h.seed_incumbent("big", loader="legacy-2")  # authors: OPUS (its kept review binding)
        case = Case("adv-big", h.variant("adv-big"), 5, REGRESSION, expected=h.witnessed("adv-big"))
        registry.suspend(h.base, key, big, why="answer over the 16 MiB limit", actor="test", witnesses=[
            case.to_dict() | {"failure": {"status": TOO_LARGE, "output": {"bytes": 20709117, "over_limit": True}}}])
        inc = h.seed_incumbent("inc")  # the eligible incumbent, composed with the current loader
        regression = {c.name for c in registry.regression_cases(h.base, key)}
        fake = engine.evaluate  # the fixture's fake engine; a spaced answer is too large on the regression case

        def evaluate(source, cases, **kw):
            report = fake(source, cases, **kw)
            if SPACED_DUMP in source:
                for r in report.results:
                    if r.case in regression:
                        r.status, r.objective, r.message = TOO_LARGE, None, "over the 16 MiB limit"
            return report

        h.values = {"big": 12.0}  # the best contender once it can answer
        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            record = h.run()
        pinned = [r for r in h.pin["requalified"] if r["sha256"] == big]
        self.assertEqual(pinned[0]["outcome"], "recorded")
        new = pinned[0]["new_sha256"]
        name = f"arch/{new[:12]}"
        self.assertEqual(record["contenders"].count(name), 1)  # through the rotation, once
        self.assertEqual(row_of(record, new)["outcome"], "qualified", row_of(record, new)["why"])
        self.assertEqual((record["outcome"]["winner"], record["decision"]["released"]), (name, name))
        approved = bindings(h.run_dir / "final" / "historical" / new[:12], a5.APPROVAL)[0]
        self.assertEqual((approved["decision"], approved["author_models_used"], approved["reviewer_models_used"]),
                         (PASS, [OPUS], [ASTRA]))  # the model opposite the inherited authors
        self.assertEqual(approved["artifact_sha256"], new)
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], new)  # a comparison win and C5 published it
        self.assertIn(big, view["suspended"])  # never un-suspended
        self.assertNotIn(big, view["eligible"])
        self.assertEqual(engine.loader_of(registry.solver_bytes(h.base, key, new).decode()), "current")
        actions = [(e["action"], e.get("sha")) for e in registry.history(h.base, key)]
        self.assertIn(("qualified", new), actions)
        self.assertNotEqual(inc, view["incumbent"])


if __name__ == "__main__":
    unittest.main()
