"""Accepted changes and the approval of a solver written by both models (fora.changes), offline: the production ledger,
change reviews and release approval with only the model transport faked, on a temporary team folder and registry.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_changes.py' -v
"""

import json
import re
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import changes, combined, config, coordinator, engine, fallback, llm, paired, registry, submission
from fora.agents import a5_checker as a5
from fora.changes import Damaged, Ledger, Refused
from fora.tasks import Cast
from fora.types import (HOLD, OK, PASS, PUBLIC, STRESS, VALIDATION, Budget, Candidate, Context, Report, Review,
                        RunResult)
from tests.support import FIXTURES, algo_python, as_json
from tests.test_paired import Paired, approval, tagged

PAIR = {side: config.PAIRED[side] for side in config.SIDES}
OPUS, GPT = PAIR["opus"], PAIR["gpt"]
THIRD = "gemini-9-pro"
PROTOCOL = "f" * 64
SHOWN = re.compile(r"^@@ hunk ([0-9a-f]{16}) at parent line", re.M)


def solver(*lines: str) -> str:
    return tagged("team") + "".join(f"# {line}\n" for line in lines)


def sha_of(cand: Candidate) -> str:
    return changes.sha256(engine.compose(cand.solver, cand.strengthening))


def verdict(messages, *, decision: str = PASS, drop: int = 0, **changed) -> str:
    """A change reviewer's reply: the hash and the hunk ids its prompt shows, without the last `drop` ids."""
    text = "\n".join(m["content"] for m in messages)
    sha = re.search(r'"sha256": "([0-9a-f]{64})"', text.split("# The change under review", 1)[1]).group(1)
    ids = SHOWN.findall(text)
    return as_json({"decision": decision, "sha256": sha, "hunks": ids[:len(ids) - drop], "findings": [], "untested": [],
                    "summary": "reviewed"} | changed)


class Model:
    """The fake transport. `change(messages, model)` and `release(messages, model)` replace the default approvals;
    `answered` maps a requested model to the one that answers; `down` models are unavailable; `asked`: every call."""

    def __init__(self):
        self.change = lambda messages, model: verdict(messages)
        self.release = lambda messages, model: approval(messages)
        self.answered, self.down, self.asked = {}, set(), []

    def __call__(self, role, messages, model):
        self.asked.append((role, model, messages[-1]["content"]))
        if model in self.down:
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)
        text = self.change(messages, model) if role == changes.ROLE else \
            self.release(messages, model) if role == a5.APPROVAL_ROLE else "ok"
        return (text, {"answered_model": self.answered[model]}) if model in self.answered else text


class Team(Paired):
    """A combined run's team folder: its coordinator, casting and ledger, with accepted changes made through the
    production review."""

    def __init__(self, test, *, sets=(), launched: bool = False):
        super().__init__(test, sets=["combined.enabled=true", *sets])
        if launched:  # under a protocol frozen at launch, as fora.paired leaves it
            self.pin, _ = paired.prepare(self.base, self.problem, self.run_dir, python=algo_python(),
                                         log=lambda m: None)
            self.base = self.settings(combined.TEAM, self.run_dir / paired.PIN)  # no model outside a job
        self.model = Model()
        llm.set_responder(self.model)
        self.key = registry.key_of(self.problem, self.base)
        self.team = self.run_dir / combined.TEAM
        self.run_ = self.coordinator(self.team)
        self.cast = Cast(self.base, self.team)
        self.ledger = Ledger.of(self.run_)

    def coordinator(self, folder: Path) -> coordinator._Run:
        folder.mkdir(parents=True, exist_ok=True)
        ctx = Context(run_dir=folder, settings=self.base, python=algo_python(), log=lambda m: None,
                      budget=Budget({role: 100 for role in config.ROLES}), memory=mock.MagicMock())
        run = coordinator._Run(self.problem, ctx)
        run.kit = self.kit
        return run

    def job(self, side: str, *, ask: bool = True):
        """The context of a new writing task of `side`, after its one author call."""
        task = self.cast.queue.add(problem="toyknap", kind="build", role="a3", writer=side, required_version=1,
                                   strategy=f"s{len(self.model.asked)}", expected="a solver", parents=[])
        job = self.cast.context(self.run_.ctx, side, task=task)
        if ask:
            job.ask("a3", [{"role": "user", "content": "write"}])
        return job

    def review(self, side: str, cand: Candidate, *parents: str, job=None, **kw) -> tuple:
        job = job or self.job(side)
        return job, changes.review_change(self.run_, parents[0] if parents else None, cand, writer=side, ctx=job,
                                          merged=parents[1:], **kw)

    def accept(self, side: str, cand: Candidate, *parents: str, job, review, **kw) -> changes.Change:
        return self.ledger.accept(cand, **{"writer": side, "calls": job.calls, "review": review, "checkpoint": "C3",
                                           "evidence": {"passed": True}, "parents": parents} | kw)

    def change(self, side: str, cand: Candidate, *parents: str) -> str:
        """An accepted change by `side`: the hash of the result."""
        job, review = self.review(side, cand, *parents)
        return self.accept(side, cand, *parents, job=job, review=review).result

    def mixed(self) -> tuple[Candidate, str]:
        """A solver Opus wrote from nothing and GPT extended."""
        first = Candidate(solver=solver("one"), origin="A2")
        parent = self.change("opus", first)
        second = Candidate(solver=solver("one", "two"), origin="A3", parent=first.id)
        return second, self.change("gpt", second, parent)

    # --- the final step
    def final(self, cand: Candidate, found: changes.Coverage, name: str = "release") -> coordinator._Run:
        """The release step's coordinator on `cand`, as fora.paired._c5 sets it up."""
        run = self.coordinator(self.run_dir / "final" / name)
        run.st["incumbent"] = run.entry(cand, verified=True, released=False, checkpoint="C3", why="the finalist")
        run.accepted, run.author_models = found, list(found.models)
        return run

    def approve(self, cand: Candidate, found: changes.Coverage, **checks) -> tuple:
        """(review, binding) of the release approval alone."""
        run, source = self.final(cand, found, checks.pop("name", "release")), engine.compose(cand.solver, None)
        review, record = changes.approve_mixed(
            run, cand, source, sha_of(cand), Review("C5", PASS, cand.id), environment={"key_id": "k"},
            replay={"native": "n"}, checks_record="reviews/C5-1.json")
        path = run.ctx.run_dir / record
        return review, json.loads(path.with_name(path.stem + ".binding.json").read_text())

    def publish(self, sha_text: str, status: str | None, *, bundle: dict | None = None, incumbent: bool = True) -> str:
        """A recorded solver whose release approval says `status`."""
        info = {"origin": "A2", "candidate": "c", "run": "toy/r1", "provenance": {"review_status": status}}
        evidence = {changes.BUNDLE: bundle} if bundle else {}
        sha = registry.save_record(self.base, self.key, sha_text.encode(), info=info, evidence=evidence)["sha256"]
        if incumbent:
            registry.publish(self.base, self.key, sha, expected=self.view()["token"], why="test",
                             publication={"kind": "release", "info": info, "evidence": evidence})
        else:
            registry.add_eligible(self.base, self.key, sha, why="test")
        return sha

    def view(self) -> dict:
        return registry.view(self.base, self.key)


class HunkTests(unittest.TestCase):
    def test_the_hunks_are_the_complete_change(self):
        long = "\n".join("x" * 50 + str(i) for i in range(40))
        for before, after in ((None, "a\nb\n"), ("a\nb", "a\nc\nb\n"), ("", "a"), ("a\r\nb", "a\nb"),
                              (long, "q\n" + long[::-1]), ("a\n\n\n", "a\n")):
            hunks = changes.hunks_of(before, after, limit=300)
            self.assertEqual(changes.apply_hunks(before, hunks), after)
            self.assertTrue(all(len("".join(h["old"] + h["new"])) <= 300 for h in hunks))
        with self.assertRaises(ValueError):
            changes.apply_hunks("z", changes.hunks_of("a", "b"))


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.t = Team(self)
        self.cand = Candidate(solver=solver("one"), origin="A2", notes="RAW WRITER NOTES")

    def refused(self, pattern: str, side="opus", cand=None, *parents, job, review, **kw):
        with self.assertRaisesRegex(Refused, pattern):
            self.t.accept(side, cand or self.cand, *parents, job=job, review=review, **kw)
        self.assertEqual(self.t.ledger.rows(), [])

    def test_an_accepted_change_records_who_wrote_and_reviewed_exactly_what(self):
        cand, sha = self.t.mixed()
        first, second = self.t.ledger.rows()
        self.assertEqual((first.kind, second.kind), (changes.ROOT, changes.CHANGE))
        self.assertEqual((second.writer_models, second.reviewer_models), ((GPT,), (OPUS,)))
        self.assertEqual((second.parents, second.result, second.parent), ((first.result,), sha, cand.parent))
        self.assertEqual(second.protocol_digest, self.t.run_.approval_protocol())
        found = self.t.ledger.coverage(sha)
        self.assertEqual((found.status, found.families, found.problems),
                         (registry.CROSS_REVIEWED, ("claude", "gpt"), ()))
        self.assertEqual([c.result for c in found.chain], [first.result, sha])
        one = self.t.ledger.coverage(first.result)
        self.assertEqual((one.status, one.models), (registry.INDEPENDENT, (OPUS,)))

    def test_the_reviewer_sees_the_change_and_never_the_writers_notes_or_a_sealed_case(self):
        rows = [RunResult(name, kind, OK, "", 1.0, 1.0, 1.0, 5) for name, kind in
                (("shown-case", PUBLIC), ("sealed-case", STRESS), ("sealed-suite", VALIDATION))]
        self.t.review("opus", self.cand, evidence=Report(rows))
        role, model, prompt = self.t.model.asked[-1]
        self.assertEqual((role, model), (changes.ROLE, GPT))
        for part in (self.t.problem.spec_text()[:80], self.cand.solver, "shown-case"):
            self.assertIn(part, prompt)
        self.assertNotIn("RAW WRITER NOTES", prompt)
        self.assertNotIn("sealed-", prompt)
        self.t.review("opus", self.cand, evidence={"failed": ["stress-1"]})  # a sealed name inside free evidence
        self.assertNotIn("stress-1", self.t.model.asked[-1][2])

    def test_a_writer_never_reviews_its_own_change(self):
        with self.assertRaisesRegex(Refused, "alone as its reviewer"):
            changes.review_change(self.t.run_, None, self.cand, writer="opus", ctx=self.t.job("gpt"))
        job, review = self.t.review("opus", self.cand)  # reviewed by GPT, then presented as GPT's own change
        self.refused("not the writer's pinned", "gpt", job=job, review=review)
        mine = self.t.job("gpt")
        self.refused("unexpected model", "gpt", job=mine, review=review)

    def test_another_model_answering_the_review_holds_and_is_never_accepted(self):
        for answered in (OPUS, "gpt-1-mini", OPUS + "-20261201"):
            with self.subTest(answered=answered):
                self.t.model.answered = {GPT: answered}
                job, review = self.t.review("opus", self.cand)
                self.assertEqual(review.decision, HOLD)
                self.refused("unexpected model|not PASS", job=job, review=review)
        self.t.model.answered = {GPT: GPT + "-20261201"}  # a dated alias of the pinned model is that model
        job, review = self.t.review("opus", self.cand)
        self.assertEqual(self.t.accept("opus", self.cand, job=job, review=review).reviewer_models, (GPT + "-20261201",))

    def test_the_writer_is_who_answered_its_calls(self):
        self.t.model.answered = {OPUS: GPT}
        job, review = self.t.review("opus", self.cand)
        self.refused("answered, not the writer's pinned", job=job, review=review)
        self.t.model.answered = {}
        job, review = self.t.review("opus", self.cand)
        self.refused("no answer", job=job, review=review, calls=[*job.calls, "0" * 32])
        self.refused("no author call", job=job, review=review, calls=job.calls[1:])  # only its review
        loose = self.t.cast.context(self.t.run_.ctx, "opus")  # no task: nobody can say who else worked on it
        loose.ask("a3", [{"role": "user", "content": "write"}])
        self.refused("belongs to no task", job=loose, review=review)
        other = replace(job, side="gpt", calls=[], settings=self.t.job("gpt").settings)
        other.ask("a2:repair", [{"role": "user", "content": "glue"}])  # the other model, on the same task
        self.refused("one writer", job=job, review=review)

    def test_a_review_covers_exactly_its_bytes_parent_and_diff(self):
        job, review = self.t.review("opus", self.cand)
        edited = replace(self.cand, solver=self.cand.solver + "# edited after the review\n")
        self.refused("did not show", cand=edited, job=job, review=review)
        first = self.t.change("opus", self.cand)
        child = Candidate(solver=solver("one", "two"), origin="A3", parent=self.cand.id)
        job, review = self.t.review("gpt", child)  # reviewed as from nothing, presented as a change of `first`
        with self.assertRaisesRegex(Refused, "did not show"):
            self.t.accept("gpt", child, first, job=job, review=review)
        job, review = self.t.review("gpt", child, first)
        with self.assertRaisesRegex(Refused, "names parent"):
            self.t.accept("gpt", replace(child, parent="draft"), first, job=job, review=review)
        path = self.t.team / review.evidence["record"]
        binding = path.with_name(path.stem + ".binding.json")
        binding.write_text(json.dumps(json.loads(binding.read_text()) | {"diff_sha256": "0" * 64}))
        with self.assertRaisesRegex(Refused, "bound to other bytes"):
            self.t.accept("gpt", child, first, job=job, review=review)
        job, review = self.t.review("gpt", child, first)
        path = self.t.team / review.evidence["record"]
        binding = path.with_name(path.stem + ".binding.json")
        binding.write_text(json.dumps(json.loads(binding.read_text()) | {"protocol_digest": PROTOCOL}))
        with self.assertRaisesRegex(Refused, "under another protocol"):
            self.t.accept("gpt", child, first, job=job, review=review)

    def test_a_forged_pass_is_checked_against_the_recorded_reply(self):
        self.t.model.change = lambda messages, model: verdict(messages, decision="REVISE")
        job, review = self.t.review("opus", self.cand)
        self.assertEqual(review.evidence["objection"]["decision"], "REVISE")  # nothing demonstrated: beside a PASS
        path = self.t.team / review.evidence["record"]
        for file in (path, path.with_name(path.stem + ".binding.json")):  # without the record of what was tested
            data = json.loads(file.read_text())
            data.pop("objection", None), (data.get("evidence") or {}).pop("objection", None)
            file.write_text(json.dumps(data))
        self.refused("reply is REVISE", job=job, review=review)

    def test_failed_checks_hidden_characters_and_an_unavailable_reviewer_hold(self):
        job, review = self.t.review("opus", self.cand)
        for evidence in ({}, {"passed": False}, {"passed": "yes"}):
            self.refused("development checks", job=job, review=review, evidence=evidence)
        hidden = replace(self.cand, solver=self.cand.solver + "x = 1 # \u202e\n")
        job, review = self.t.review("opus", hidden)
        self.assertEqual(review.decision, HOLD)
        self.refused(".", cand=hidden, job=job, review=review)
        job = self.t.job("opus")
        self.t.model.down = {GPT}
        _, review = self.t.review("opus", self.cand, job=job)
        self.assertEqual(review.decision, HOLD)
        self.refused(".", job=job, review=review)

    def test_an_oversized_change_is_reviewed_in_parts_that_cover_every_hunk(self):
        big = replace(self.cand, solver=solver(*("y" * 1200 + str(i) for i in range(40))))
        with mock.patch.object(changes, "MAX_PARTS", 1):
            _, huge = self.t.review("opus", big)
        self.assertIn("split it", huge.findings[0].observation)
        job, review = self.t.review("opus", big)
        self.assertEqual(review.evidence["parts"], 2)
        path = self.t.team / review.evidence["record"]
        path = path.with_name(path.stem + ".binding.json")
        whole = json.loads(path.read_text())
        path.write_text(json.dumps(whole | {"requests": whole["requests"][:-1]}))
        self.refused("unreviewed hunk|did not show", cand=big, job=job, review=review)
        *others, last = whole["requests"]
        lie = [*others, {"calls": others[0]["calls"], "hunks": last["hunks"]}]
        path.write_text(json.dumps(whole | {"requests": lie}))
        self.refused("did not show", cand=big, job=job, review=review)
        path.write_text(json.dumps(whole))
        self.t.accept("opus", big, job=job, review=review)
        self.t.model.change = lambda messages, model: verdict(messages, drop=1)
        _, partial = self.t.review("opus", replace(big, solver=big.solver + "#\n"))
        self.assertEqual(partial.decision, HOLD)  # a reviewer that leaves a hunk out has not reviewed it


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.t = Team(self)
        self.cand, self.sha = self.t.mixed()
        self.file, self.head = (self.t.ledger.folder / n for n in (changes.LEDGER, changes.HEAD))

    def forge(self, k: int, **changed) -> None:
        """Rewrite row k with a consistent chain and head: only what the row claims can now give it away."""
        rows, prev = self.t.ledger.rows(), None
        for i, row in enumerate(rows):
            rows[i] = replace(row, prev=prev, **changed if i == k else {}).sealed()
            prev = rows[i].digest
        self.file.write_text("".join(json.dumps(r.to_dict()) + "\n" for r in rows))
        self.head.write_text(json.dumps({"count": len(rows), "digest": prev}))

    def test_a_changed_cut_or_missing_ledger_is_refused_and_covers_nothing(self):
        text = self.file.read_text()
        lines = text.splitlines(keepends=True)
        for damaged in (text.replace('"checkpoint": "C3"', '"checkpoint": "C9"', 1), text[:-20], lines[0], lines[1], "",
                        text + "{}\n", text + lines[1], "not json\n"):
            self.file.write_text(damaged)
            with self.assertRaises(Damaged):
                self.t.ledger.rows()
            self.assertFalse(self.t.ledger.coverage(self.sha).ok)
            with self.assertRaises(Damaged):
                self.t.ledger.recompose(self.sha, self.cand)
        self.file.unlink()
        self.assertFalse(self.t.ledger.coverage(self.sha).ok)
        self.file.write_text(text)
        self.assertTrue(self.t.ledger.coverage(self.sha).ok)
        # killed between the row and the head
        self.head.write_text(json.dumps({"count": 1, "digest": json.loads(lines[0])["digest"]}))
        self.assertEqual(len(self.t.ledger.rows()), 2)

    def test_a_consistently_forged_row_still_needs_its_evidence(self):
        for forged, why in (({"reviews": ()}, "0 reviews"), ({"reviewer_models": (GPT,)}, "its reviewer"),
                            ({"writer": "opus"}, "its writer"), ({"evidence": {"passed": False}}, "checks"),
                            ({"parents": ("0" * 64,)}, "no accepted change"), ({"call_ids": ()}, "no writer call")):
            with self.subTest(forged=forged):
                keep = self.file.read_text(), self.head.read_text()
                self.forge(1, **forged)
                found = self.t.ledger.coverage(self.sha)
                self.assertIsNone(found.status)
                self.assertIn(why, " ".join(found.problems))
                self.file.write_text(keep[0])
                self.head.write_text(keep[1])

    def test_changed_programs_and_reviews_are_seen(self):
        rows = self.t.ledger.rows()
        folder = self.t.ledger.folder
        for file in (folder / "programs" / f"{rows[0].result}.json", folder / "objects" / f"{rows[0].reviews[0]}.json",
                     folder / "objects" / f"{rows[1].diff_sha256}.json"):
            text = file.read_text()
            file.write_text(text.replace("one", "0ne").replace("PASS", "PA5S").replace("two", "tw0"))
            self.assertFalse(self.t.ledger.coverage(self.sha).ok, file)
            if file.parent.name == "programs":
                with self.assertRaisesRegex(Damaged, "does not have that hash"):
                    self.t.ledger.text(file.stem)
            file.unlink()
            self.assertFalse(self.t.ledger.coverage(self.sha).ok, file)
            file.write_text(text)
        self.assertTrue(self.t.ledger.coverage(self.sha).ok)

    def test_a_missing_parent_and_a_merge_with_one_uncovered_parent_are_refused(self):
        stranger = Candidate(solver=solver("other"), origin="A2")
        merge = Candidate(solver=solver("one", "two", "other"), origin="A2", parent=self.cand.id)
        with self.assertRaises(Damaged):
            self.t.review("opus", replace(merge, parent=stranger.id), sha_of(stranger))
        self.t.ledger._keep("programs", sha_of(stranger), {"solver": stranger.solver, "strengthening": None})
        job, review = self.t.review("opus", merge, self.sha, sha_of(stranger))
        with self.assertRaisesRegex(Refused, "no accepted change"):
            self.t.accept("opus", merge, self.sha, sha_of(stranger), job=job, review=review)
        other = self.t.change("gpt", stranger)
        merged = self.t.accept("opus", merge, self.sha, other, job=job, review=review)
        self.assertEqual(merged.kind, changes.MERGE)
        self.assertEqual({c.result for c in self.t.ledger.coverage(merged.result).chain} >= {other, self.sha}, True)
        with self.assertRaisesRegex(Refused, "bound to other bytes"):  # its review named both parents
            self.t.accept("opus", merge, self.sha, job=job, review=review)

    def test_code_of_both_models_never_becomes_one_models_by_entering_again(self):
        self.t.change("gpt", replace(self.cand, parent=None))
        found = self.t.ledger.coverage(self.sha)
        self.assertEqual(found.status, registry.CROSS_REVIEWED)

    def test_going_back_to_an_ancestor_is_refused(self):
        first = self.t.ledger.rows()[0]
        back = Candidate(solver=solver("one"), origin="A2", parent=self.cand.id)
        job, review = self.t.review("opus", back, self.sha)
        with self.assertRaisesRegex(Refused, "ancestor"):
            self.t.accept("opus", back, self.sha, job=job, review=review)
        self.assertTrue(self.t.ledger.coverage(first.result).ok)

    def test_only_the_fixed_loader_may_change_without_a_review(self):
        with self.assertRaisesRegex(Refused, "more than the fixed loader"):
            self.t.ledger.recompose(self.sha, replace(self.cand, solver=self.cand.solver + "#\n"))

    def test_changes_of_two_protocols_never_mix(self):
        other = Ledger(self.t.team, PAIR, PROTOCOL)
        with self.assertRaisesRegex(Refused, "another protocol"):
            other.recompose(self.sha, self.cand)
        with self.assertRaisesRegex(Refused, "no authenticated protocol"):
            Ledger(self.t.team, PAIR).recompose(self.sha, self.cand)

    def test_the_bundle_proves_the_same_and_nothing_else(self):
        found = self.t.ledger.coverage(self.sha)
        data = json.loads(json.dumps(found.bundle))
        self.assertEqual(changes.from_bundle(data, self.sha).summary(), found.summary())
        for broken in (None, {}, data | {"rows": data["rows"][1:]}, data | {"objects": {}},
                       data | {"pair": {"opus": GPT, "gpt": GPT}}, data | {"pair": {"opus": GPT, "gpt": OPUS}}):
            self.assertFalse(changes.from_bundle(broken, self.sha).ok)
        self.assertFalse(changes.from_bundle(data, "0" * 64).ok)
        self.assertIn("one model family", changes.from_bundle(data | {"pair": {"opus": GPT, "gpt": GPT}},
                                                              self.sha).problems[0])

    def test_the_review_of_one_change_never_names_the_authors_of_the_whole_program(self):
        record = self.t.team / self.t.ledger.rows()[1].review_record
        binding = record.with_name(record.stem + ".binding.json")
        self.assertEqual(json.loads(binding.read_text())["author_models_used"], [GPT])
        self.assertEqual(registry.authorship_from_bindings([binding], self.sha, self.cand.id)["models"], [])


class RootTests(unittest.TestCase):
    def setUp(self):
        self.t = Team(self)

    def seed_review(self, sha: str, side: str) -> Review:
        ctx = self.t.job(combined.opposite(side), ask=False)
        return changes.review_seed(self.t.run_, self.t.key, sha, side=side, ctx=ctx)

    def root(self, sha: str, *reviews) -> changes.Change:
        return self.t.ledger.root(self.t.base, self.t.key, sha, reviews=reviews)

    def test_unknown_authorship_is_never_a_root(self):
        sha = self.t.seed_incumbent("old", authors=())
        for enter in (lambda: self.root(sha), lambda: self.seed_review(sha, "gpt")):
            with self.assertRaisesRegex(Refused, "authors .* unknown"):
                enter()

    def test_a_seed_without_an_approval_needs_a_complete_review_outside_its_authors(self):
        sha = self.t.seed_incumbent("old", authors=(OPUS,))
        with self.assertRaisesRegex(Refused, "needs the complete review of gpt"):
            self.root(sha)
        with self.assertRaisesRegex(Refused, "needs the complete review of gpt"):
            self.root(sha, self.seed_review(sha, "opus"))
        entered = self.root(sha, self.seed_review(sha, "gpt"))
        self.assertEqual((entered.authors, entered.approval), ((OPUS,), None))
        self.assertEqual(self.t.ledger.coverage(sha).status, registry.INDEPENDENT)

    def test_a_seed_of_both_families_needs_both(self):
        sha = self.t.seed_incumbent("old", authors=(OPUS, GPT))
        first = self.seed_review(sha, "gpt")
        with self.assertRaisesRegex(Refused, "opus and gpt"):
            self.root(sha, first)
        self.root(sha, first, self.seed_review(sha, "opus"))
        self.assertEqual(self.t.ledger.coverage(sha).status, registry.CROSS_REVIEWED)

    def test_a_recorded_approval_is_a_root_until_the_solver_is_suspended(self):
        sha = self.t.seed_incumbent("old", authors=(OPUS,))
        with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
            registry.suspend(self.t.base, self.t.key, sha, why="a confirmed failure")
            with self.assertRaisesRegex(Refused, "complete review"):
                self.root(sha)
            other = self.t.seed_incumbent("new", authors=(OPUS,))
            self.assertEqual(self.root(other).approval, registry.INDEPENDENT)


class ApprovalTests(unittest.TestCase):
    """C5A of a combined run's finalist."""

    def setUp(self):
        self.t = Team(self)
        self.cand, self.sha = self.t.mixed()
        self.found = self.t.ledger.coverage(self.sha)

    def held(self, pattern: str, cand=None, found=None, name="release") -> dict:
        review, binding = self.t.approve(cand or self.cand, found or self.found, name=name)
        self.assertEqual((review.decision, binding["decision"]), (HOLD, HOLD))
        self.assertNotIn(binding["review_status"], (registry.INDEPENDENT, registry.CROSS_REVIEWED))
        self.assertFalse(binding["independent"])
        self.assertRegex(" ".join(f.observation for f in review.findings), pattern)
        return binding

    def test_both_models_critique_the_whole_program_and_the_result_is_cross_reviewed(self):
        review, binding = self.t.approve(self.cand, self.found)
        self.assertEqual((review.decision, binding["review_status"], binding["independent"]),
                         (PASS, registry.CROSS_REVIEWED, False))
        self.assertEqual({c["model"] for c in binding["critiques"]}, {OPUS, GPT})
        prompts = [(model, text) for role, model, text in self.t.model.asked if role == a5.APPROVAL_ROLE]
        self.assertEqual({m for m, _ in prompts}, {OPUS, GPT})
        self.assertTrue(all(self.cand.solver in text and "written by both models" in text for _, text in prompts))
        self.assertEqual(binding["changes"], self.found.summary())

    def test_either_model_may_veto(self):
        for k, (model, decision) in enumerate(((OPUS, "REVISE"), (GPT, HOLD), (GPT, "REVISE"))):
            self.t.model.release = lambda messages, asked, m=model, d=decision: approval(
                messages, decision=d if asked == m else PASS)
            self.held(model, name=f"r{k}")

    def test_a_missing_substituted_or_misbound_critique_holds(self):
        self.t.model.down = {OPUS}
        self.held(OPUS, name="down")
        self.t.model.down = set()
        self.t.model.answered = {GPT: OPUS}  # one model answers for both
        self.held(GPT, name="substitute")
        self.t.model.answered = {}
        self.t.model.release = lambda messages, model: approval(messages, sha="0" * 64 if model == GPT else None)
        self.held(GPT, name="bytes")

    def test_passed_checks_never_make_up_for_missing_coverage_or_a_stale_parent(self):
        asked = len(self.t.model.asked)
        self.held("not covered", found=self.t.ledger.coverage("0" * 64), name="none")
        self.held("other bytes", cand=replace(self.cand, solver=self.cand.solver + "#\n"), name="edited")
        self.held("names parent", cand=replace(self.cand, parent="stale"), name="stale")
        self.assertEqual(len(self.t.model.asked), asked)  # nobody is asked to approve what cannot be approved

    def test_one_family_gets_one_complete_outside_review_and_stays_independent(self):
        first = self.found.chain[0]
        cand = Candidate(solver=solver("one"), origin="A2")
        review, binding = self.t.approve(cand, self.t.ledger.coverage(first.result))
        self.assertEqual((review.decision, binding["review_status"], binding["reviewer_models_used"]),
                         (PASS, registry.INDEPENDENT, [GPT]))
        self.t.model.answered = {GPT: OPUS}
        review, binding = self.t.approve(cand, self.t.ledger.coverage(first.result), name="self")
        self.assertEqual(review.decision, HOLD)
        self.assertNotEqual(binding["review_status"], registry.INDEPENDENT)

    def test_a_third_reviewer_outside_both_families_makes_it_independent(self):
        t = self.t = Team(self, sets=[f'combined.third_reviewer="{THIRD}"'])
        cand, sha = t.mixed()
        found = t.ledger.coverage(sha)
        self.assertEqual(changes.attainable(t.base, found), registry.INDEPENDENT)
        review, binding = t.approve(cand, found)
        self.assertEqual((review.decision, binding["review_status"], binding["reviewer_models_used"]),
                         (PASS, registry.INDEPENDENT, [THIRD]))
        t.model.release = lambda messages, model: approval(messages, decision="REVISE" if model == GPT else PASS)
        self.held(GPT, cand, found, "veto")  # the third reviewer does not overrule a veto
        t.model.release = lambda messages, model: approval(messages)
        t.model.answered = {THIRD: GPT}
        review, binding = t.approve(cand, found, name="alias")
        self.assertEqual((review.decision, binding["independent"]), (HOLD, False))

    def test_a_required_independent_review_is_not_met_by_two_authors(self):
        self.t.base = replace(self.t.base, extra=self.t.base.extra | {"sections": self.t.base.extra["sections"] | {
            "release": {"independent_review": "require"}}})
        self.held("no third reviewer")
        self.assertTrue(changes.displaces(self.t.base, self.t.key, registry.CROSS_REVIEWED, None))


class ReleaseTests(unittest.TestCase):
    """From C5 to the registry, a recheck and the submission."""

    def setUp(self):
        self.t = Team(self)

    def release(self, name: str = "release") -> tuple[str, dict]:
        cand, sha = self.t.mixed()
        self.t.values = {"team": 12.0}
        return sha, self.t.final(cand, self.t.ledger.coverage(sha), name).release(grace=True)

    def test_a_mixed_solver_is_released_as_cross_reviewed_with_its_changes(self):
        sha, result = self.release()
        self.assertEqual((result["passed"], self.t.view()["incumbent"]), (True, sha), result.get("why"))
        settings, key = self.t.base, self.t.key
        self.assertEqual(registry.review_status(settings, key, sha), registry.CROSS_REVIEWED)
        kept = changes.recorded(settings, key, sha)
        self.assertEqual((kept.status, set(kept.models)), (registry.CROSS_REVIEWED, {OPUS, GPT}))
        self.assertEqual(set(coordinator.recorded_authors(settings, key, sha)["models"]), {OPUS, GPT})
        shown, flags = submission.provenance_of(settings, key, sha)
        self.assertEqual((shown["review_status"], shown["changes"]["problems"]), (registry.CROSS_REVIEWED, []))
        self.assertTrue(any("NOT independently verified" in f for f in flags))
        self.assertEqual(self.t.ledger.root(settings, key, sha).approval, registry.CROSS_REVIEWED)
        bundle = registry.record_dir(settings, key, sha) / "evidence" / changes.BUNDLE
        pub = registry.publication(settings, key, sha)
        for path in (bundle, registry.record_dir(settings, key, sha) / registry.PUBLICATIONS / pub["id"] / "evidence"
                     / changes.BUNDLE):
            if path.is_file():
                path.chmod(0o644)
                path.write_text("{}")
        _, flags = submission.provenance_of(settings, key, sha)
        self.assertTrue(any("cannot be verified" in f for f in flags))

    def test_a_veto_at_c5_releases_nothing(self):
        self.t.model.release = lambda messages, model: approval(messages, decision="REVISE" if model == OPUS else PASS)
        _, result = self.release()
        self.assertEqual((result["passed"], self.t.view()["incumbent"]), (False, None))

    def test_a_historical_recheck_asks_both_models_again(self):
        sha, _ = self.release()
        entry = {"sha256": sha, "text": registry.solver_bytes(self.t.base, self.t.key, sha).decode(), "name": "h"}
        for name, veto, outcome in (("again", None, True), ("veto", GPT, False)):
            self.t.model.release = lambda messages, model, v=veto: approval(
                messages, decision="REVISE" if model == v else PASS)
            asked = len(self.t.model.asked)
            result = coordinator.historical_release(
                self.t.problem, self.t.base, self.t.run_dir / "final" / name, entry, kit=self.t.kit, formulation=None,
                python=algo_python(), log=lambda m: None, workers=1, deadline=None, token=self.t.view()["token"],
                anchor=None, why="recheck")
            self.assertEqual(result["passed"], outcome, result.get("why"))
            roles = {m for r, m, _ in self.t.model.asked[asked:] if r == a5.APPROVAL_ROLE}
            self.assertEqual(roles, {OPUS, GPT})

    def test_an_older_solver_is_approved_whole_or_not_at_all(self):
        """A recorded solver without a bundle gets the outside review: of the whole program, never of a clipped one."""
        settings = replace(self.t.base, models_by_role=dict(self.t.base.models_by_role) | {"a5": [GPT]})
        half = "# filler\n" * (a5.CODE_CHARS // 9)
        for name, padding, whole in (("large", half, True), ("huge", "# filler\n" * (changes.FINAL_CHARS // 9), False)):
            text = tagged(name) + half + "# THE MIDDLE\n" + padding
            info = {"origin": "A2", "candidate": name, "run": "old/run",
                    "authorship": {"models": [OPUS], "families": ["claude"], "status": "known", "sources": ["test"]}}
            sha = registry.save_record(settings, self.t.key, text.encode(), info=info)["sha256"]
            registry.add_eligible(settings, self.t.key, sha, why="test")
            asked = len(self.t.model.asked)
            result = coordinator.historical_release(
                self.t.problem, settings, self.t.run_dir / "final" / name, {"sha256": sha, "text": text, "name": name},
                kit=self.t.kit, formulation=None, python=algo_python(), log=lambda m: None, workers=1, deadline=None,
                token=self.t.view()["token"], anchor=None, why="recheck", decision={"qualified": True})
            prompts = [text for role, _, text in self.t.model.asked[asked:] if role == a5.APPROVAL_ROLE]
            self.assertEqual([("# THE MIDDLE" in p, "characters omitted" in p) for p in prompts],
                             [(True, False)] if whole else [])
            self.assertEqual(result["approval"]["decision"], PASS if whole else HOLD, result["why"])

    def build(self, name: str) -> tuple[Path, dict]:
        out = self.t.tmp / name
        return out, submission.build(self.t.base, ["toyknap"], out, data_dir=FIXTURES, log=lambda m: None)

    def damage(self, sha: str) -> None:
        for path in registry.record_dir(self.t.base, self.t.key, sha).rglob(changes.BUNDLE):
            path.chmod(0o644)
            path.write_text("{}")

    def test_an_incumbent_whose_changes_cannot_be_verified_is_not_packaged(self):
        for third in (False, True):  # cross-reviewed, and made independent by a third reviewer
            with self.subTest(third=third):
                self.t = Team(self, sets=[f'combined.third_reviewer="{THIRD}"'] if third else [])
                sha, result = self.release()
                self.assertTrue(result["passed"], result.get("why"))
                self.assertEqual(registry.review_status(self.t.base, self.t.key, sha),
                                 registry.INDEPENDENT if third else registry.CROSS_REVIEWED)
                out, manifest = self.build("clean")
                self.assertEqual(manifest["counts"]["incumbent"], 1)
                self.assertEqual(submission.verify(self.t.base, out), {"ok": True, "problems": []})
                self.damage(sha)
                self.assertRegex(" ".join(submission.verify(self.t.base, out)["problems"]), "cannot be verified")
                with self.assertRaisesRegex(submission.Refused, "cannot be verified.*suspend it"):
                    self.build("damaged")
                registry.suspend(self.t.base, self.t.key, sha, why="its changes cannot be verified")  # as advised
                out, manifest = self.build("suspended")
                self.assertEqual((manifest["counts"]["incumbent"], manifest["fallback_entries"]), (0, ["toyknap"]))
                self.assertEqual(submission.verify(self.t.base, out), {"ok": True, "problems": []})

    def test_a_release_outlives_a_change_of_the_fixed_loader(self):
        sha, _ = self.release()
        settings, key = self.t.base, self.t.key
        loaders = {"current": engine.LOADER + "# the next loader\n", "compact-1": engine.LOADER,
                   **engine.LEGACY_LOADERS}
        with mock.patch.object(engine, "LOADERS", loaders):
            self.assertIsNone(changes.unverified(settings, key, sha))
            out, manifest = self.build("later")
            self.assertEqual(manifest["counts"]["incumbent"], 1)
            self.assertEqual(submission.verify(settings, out), {"ok": True, "problems": []})
            newer = self.t.publish("newer = 1\n", registry.INDEPENDENT)
            registry.suspend(settings, key, newer, why="a confirmed failure")
            with mock.patch.object(registry, "_check_recheck"):
                registry.rollback(settings, key, sha, expected=self.t.view()["token"], recheck={}, why="back")
            self.assertEqual(self.t.view()["incumbent"], sha)
            for path in registry.record_dir(settings, key, sha).rglob(changes.BUNDLE):  # one edited program
                bundle = json.loads(path.read_text())
                bundle["programs"][sha]["solver"] += "# edited\n"
                path.chmod(0o644)
                path.write_text(json.dumps(bundle))
            with self.assertRaisesRegex(submission.Refused, "does not have that hash"):
                self.build("damaged")

    def test_the_kept_changes_are_the_ones_the_approval_was_given_for(self):
        sha, _ = self.release()
        self.assertIsNone(changes.unverified(self.t.base, self.t.key, sha))
        pub = registry.publication(self.t.base, self.t.key, sha)
        pub["info"]["provenance"]["changes"]["digest"] = "0" * 64
        with mock.patch.object(registry, "publication", return_value=pub):
            self.assertIn("not the changes its approval names", changes.unverified(self.t.base, self.t.key, sha))

    def test_a_solver_whose_changes_cannot_be_verified_never_returns_but_may_be_the_flagged_fallback(self):
        sha, _ = self.release()
        settings, key = self.t.base, self.t.key
        self.damage(sha)
        newer = self.t.publish("newer = 1\n", registry.INDEPENDENT)
        registry.suspend(settings, key, newer, why="a confirmed failure")
        before = self.t.view()
        with mock.patch.object(registry, "_check_recheck"), \
                self.assertRaisesRegex(registry.Refused, "cannot be verified"):
            registry.rollback(settings, key, sha, expected=before["token"], recheck={}, why="back")
        self.assertEqual(self.t.view(), before)
        registry.set_fallback(settings, key, sha, tier="fallback", why="test")
        out, manifest = self.build("fallback")
        self.assertEqual((manifest["counts"]["incumbent"], manifest["fallback_entries"]), (0, ["toyknap"]))
        self.assertTrue(any("cannot be verified" in f for f in manifest["problems"][0]["flags"]))
        self.assertTrue(submission.verify(settings, out)["ok"])


class ProtectionTests(unittest.TestCase):
    """A cross-reviewed solver never takes the place of an independently approved one; identical bytes keep the
    stronger approval."""

    def setUp(self):
        self.t = Team(self)
        self.args = self.t.base, self.t.key

    def test_the_final_step_and_the_registry_apply_one_rule(self):
        strong = self.t.publish("strong = 1\n", registry.INDEPENDENT)
        self.assertTrue(changes.displaces(*self.args, registry.CROSS_REVIEWED, strong))
        self.assertIsNone(changes.displaces(*self.args, registry.INDEPENDENT, strong))
        self.assertIsNone(changes.displaces(*self.args, registry.CROSS_REVIEWED, None))
        for unknown in (None, "unverified", "same-family", "0" * 64):  # missing, unknown, or bytes never recorded
            self.assertIn("cannot be judged", changes.displaces(*self.args, unknown, strong))
        with self.assertRaisesRegex(registry.Refused, "never displaces"):
            self.t.publish("mixed = 1\n", registry.CROSS_REVIEWED)
        mixed = self.t.publish("mixed = 1\n", registry.CROSS_REVIEWED, incumbent=False)
        self.assertTrue(changes.displaces(*self.args, mixed, strong))
        self.assertIsNone(changes.displaces(*self.args, strong, strong))
        with mock.patch.object(registry, "_check_recheck"), self.assertRaisesRegex(registry.Refused, "never displaces"):
            registry.rollback(*self.args, mixed, expected=self.t.view()["token"], recheck={}, why="back")
        self.assertEqual(self.t.view()["incumbent"], strong)

    def test_a_required_independent_review_also_holds_in_the_registry(self):
        mixed = self.t.publish("mixed = 1\n", registry.CROSS_REVIEWED, incumbent=False)
        older = self.t.publish("older = 1\n", None, incumbent=False)
        strict = replace(self.t.base, extra=self.t.base.extra | {"sections": self.t.base.extra["sections"] | {
            "release": {"independent_review": "require"}}})
        before = self.t.view()
        with mock.patch.object(registry, "_check_recheck"):
            for write in (lambda: registry.rollback(strict, self.t.key, mixed, expected=before["token"], recheck={},
                                                    why="back"),
                          lambda: registry.publish(strict, self.t.key, mixed, expected=before["token"], why="again")):
                with self.assertRaisesRegex(registry.Refused, "independent_review"):
                    write()
                self.assertEqual(self.t.view(), before)
            self.assertEqual(registry.authorizations(*self.args, mixed), [])
            # a solver released before review statuses were recorded can still return after a confirmed failure
            registry.rollback(strict, self.t.key, older, expected=before["token"], recheck={}, why="back")
        self.assertEqual(self.t.view()["incumbent"], older)

    def test_it_may_replace_another_cross_reviewed_or_an_unrecorded_incumbent(self):
        for status in (registry.CROSS_REVIEWED, None):
            self.t.publish(f"old = {status!r}\n", status)
            new = self.t.publish(f"new = {status!r}\n", registry.CROSS_REVIEWED)
            self.assertEqual(self.t.view()["incumbent"], new)

    def test_identical_bytes_keep_the_stronger_approval(self):
        sha = self.t.publish("same = 1\n", registry.INDEPENDENT)
        self.assertEqual(self.t.publish("same = 1\n", registry.CROSS_REVIEWED), sha)  # a later, weaker review
        self.assertEqual(registry.review_status(*self.args, sha), registry.INDEPENDENT)
        self.assertEqual(submission.provenance_of(*self.args, sha)[0]["review_status"], registry.INDEPENDENT)
        self.assertTrue(changes.displaces(*self.args, registry.CROSS_REVIEWED, sha))

    def test_a_cross_review_never_reads_as_independent_and_a_later_independent_approval_counts(self):
        sha = self.t.publish("weak = 1\n", registry.CROSS_REVIEWED)
        self.t.publish("weak = 1\n", registry.CROSS_REVIEWED)
        self.assertEqual(registry.review_status(*self.args, sha), registry.CROSS_REVIEWED)
        self.t.publish("weak = 1\n", registry.INDEPENDENT)
        self.assertEqual(registry.review_status(*self.args, sha), registry.INDEPENDENT)

    def test_a_fallback_designation_names_the_missing_independence(self):
        self.assertIn("cross-reviewed", changes.fallback_label(*self.args, self.t.publish(
            "f = 1\n", registry.CROSS_REVIEWED))[0])
        self.assertIn("NOT approved", changes.fallback_label(*self.args, self.t.publish("g = 1\n", None))[0])
        self.assertEqual(changes.fallback_label(*self.args, self.t.publish("h = 1\n", registry.INDEPENDENT)), [])
        with mock.patch.object(registry, "set_fallback") as put:
            sha = self.t.publish("i = 1\n", registry.CROSS_REVIEWED, incumbent=False)
            fallback.designate(*self.args, {"sha256": sha, "tier": 1, "unresolved": ["docker"]}, why="test")
        self.assertEqual(put.call_args.kwargs["unresolved"][0], "docker")
        self.assertIn("NOT independently verified", put.call_args.kwargs["unresolved"][1])


class NomineeTests(unittest.TestCase):
    def test_a_nominee_needs_covered_changes_under_the_launch_protocol(self):
        t = Team(self)
        cand, sha = t.mixed()
        pin = {"experiment": {"pair": PAIR}}

        def reasons(sha=sha, digest=t.run_.approval_protocol(), problems=(), **claims):
            with mock.patch.object(paired, "authenticate", return_value=({"digest": digest}, list(problems))):
                return changes.nominee_reasons(t.team, claims, sha, pin, t.base)

        self.assertEqual(reasons(), [])
        self.assertEqual(reasons(review_status=registry.CROSS_REVIEWED), [])
        self.assertIn("it claims to be independent", reasons(review_status=registry.INDEPENDENT)[0])
        self.assertIn("authenticated protocol", reasons(digest=PROTOCOL)[0])
        self.assertIn("authenticated protocol", reasons(problems=["changed"])[0])
        self.assertIn("not covered", reasons(sha="0" * 64)[0])


class LaunchedRunTests(unittest.TestCase):
    """The hooks of fora.paired and _Run.review, under a protocol frozen at launch."""

    def setUp(self):
        self.t = Team(self, launched=True)

    def nominee(self, cand: Candidate, sha: str) -> dict:
        path = self.t.team / "nominee.json"
        path.write_text(json.dumps(cand.to_dict()))
        return {"path": path.name, "id": cand.id, "sha256": sha, "parent": cand.parent, "track": combined.TEAM,
                "line": "n1", "variant": "B", "name": "T/n1", "_cand": cand,
                "review_record": self.t.ledger.rows()[-1].review_record}

    def reasons(self, nominee: dict) -> list[str]:
        track_rec = {"experiment": self.t.pin["experiment"]["id"], "audit": {"decision": PASS}}
        return paired.check_nominee(self.t.team, nominee, pin=self.t.pin, settings=self.t.base, track_rec=track_rec)

    def test_a_nominee_enters_with_every_change_covered_and_not_otherwise(self):
        cand, sha = self.t.mixed()
        nominee = self.nominee(cand, sha)
        self.assertEqual(self.reasons(nominee), [])
        (self.t.ledger.folder / changes.HEAD).unlink()
        self.assertTrue(any("not covered" in r for r in self.reasons(nominee)))

    def test_the_final_step_releases_and_republishes_a_mixed_solver_only_with_both_critiques(self):
        t, (cand, sha) = self.t, self.t.mixed()
        nominee, kits = self.nominee(cand, sha), {name: t.kit for name in combined.VERIFIERS.values()}
        overrides = coordinator.parse_sets(t.sets)
        overrides["run"]["paired"] = str(t.run_dir / paired.PIN)
        common = dict(python=algo_python(), log=lambda m: None, overrides=overrides, root=t.tmp, deadline=0.0,
                      control=None, decision_record={"qualified": True})
        decision = {"outcome": "promote", "why": "test"}

        def verdicts(veto: str | None) -> None:
            t.model.release = lambda messages, model: approval(messages, decision="REVISE" if model == veto else PASS)

        for veto in (OPUS, GPT, None):
            verdicts(veto)
            result = paired._c5(t.problem, t.run_dir, t.run_dir / "final" / f"release-{veto}", nominee, decision,
                                t.pin, kits, **common)
            self.assertEqual((result["passed"], t.view()["incumbent"]), (not veto, None if veto else sha),
                             result.get("why"))
        self.assertEqual(registry.review_status(t.base, t.key, sha), registry.CROSS_REVIEWED)
        entry = {"sha256": sha, "name": "hist/x", "text": registry.solver_bytes(t.base, t.key, sha).decode()}
        for veto, given in ((GPT, kits), (None, kits), (None, kits | {combined.VERIFIERS["opus"]: None})):
            verdicts(veto)
            asked = len(t.model.asked)
            result = paired._republish(t.problem, t.base, t.key, entry, decision, t.pin, given, workers=1,
                                       folder=t.run_dir / f"again-{asked}", token=t.view()["token"], **common)
            self.assertEqual(result["c5"]["passed"], not veto, result)
            self.assertEqual({m for role, m, _ in t.model.asked[asked:] if role == a5.APPROVAL_ROLE}, {OPUS, GPT})
        self.assertEqual(registry.review_status(t.base, t.key, sha), registry.CROSS_REVIEWED)

    def test_a_jobs_review_names_its_own_reviewer_while_other_jobs_are_reviewed(self):
        cand = Candidate(solver=solver("one"), origin="A2")
        job, other = self.t.job("opus"), self.t.job("gpt")

        def review(ctx):
            mine = Review("C3", PASS, cand.id, untested=["mine"])
            ctx.ask("a5:critique", [{"role": "user", "content": "this review"}])
            a5._reserve(ctx, "C3")[1].write_text(json.dumps(mine.to_dict()))
            other.ask("a5:critique", [{"role": "user", "content": "a parallel review"}])  # answered by Opus
            a5._reserve(ctx, "C3")[1].write_text(json.dumps(Review("C3", HOLD, "another").to_dict()))
            return mine

        def binding(ctx, **kw) -> dict:
            found = self.t.run_.review("C3", review, ctx, subject=cand.id, author="A2", artifact=cand, **kw)
            path = self.t.team / self.t.run_.last_record
            facts = json.loads(path.with_name(path.stem + ".binding.json").read_text())
            self.assertEqual(found.decision, facts["decision"])
            self.assertEqual(json.loads(path.read_text())["untested"], ["mine"])
            return facts

        good = binding(job, authors=[OPUS])
        self.assertEqual((good["decision"], good["reviewer_models_used"], good["scope"]), (PASS, [GPT], changes.SCOPE))
        self.assertEqual(good["reviewer_calls"], job.calls[-1:])
        self.assertIn("no author identity", binding(job)["not_independent"])
        self.assertIn("self-review", binding(job, authors=[GPT])["not_independent"])
        self.t.model.answered = {GPT: OPUS}
        self.assertEqual(binding(job, authors=[OPUS])["decision"], HOLD)


class OtherModesTests(unittest.TestCase):
    def test_a_paired_run_never_reaches_this_module(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.5}
        untouched = {name: mock.DEFAULT for name in ("approve_mixed", "team_coverage", "nominee_reasons", "recorded",
                                                     "own_record", "reviewer_facts", "review_change")}
        with mock.patch.multiple(changes, **untouched) as called:
            record = h.run()
        self.assertEqual(record["decision"]["released"], "O/fresh")
        self.assertFalse([name for name, fake in called.items() if fake.called])
        self.assertFalse(list(h.run_dir.rglob(changes.FOLDER)))
        bindings = [json.loads(p.read_text()) for p in h.run_dir.rglob("*.binding.json")]
        self.assertTrue(bindings)
        self.assertFalse([b for b in bindings if {"scope", "changes", "reviewer_expected", "reviewer_calls"} & set(b)])
        kept = registry.record(h.base, registry.key_of(h.problem, h.base), record["decision"]["sha256"])
        self.assertNotIn("changes", kept["info"]["provenance"])


if __name__ == "__main__":
    unittest.main()
