"""Skipped cut checks are never counted as checked (reviewer bug 6, P1; issue 15's admission chain). Offline on the toy
knapsack MIP: the real fixed validator (fora/agents/cut_validator.py) runs, with its deadline forced; A5's C4 review is
a test double.

    starter/.venv/bin/python -B -m unittest tests.test_trust_cut_counts -v

Before: a cut the validator skipped because its deadline was near ("open"), or left unchecked, still counted in
`checked` (= every distinct cut), a4_research.certify did not count "open" cuts as missing checks, so a family whose
ninth cut was never certified stayed "open" for C4 and a reviewed proof admitted it (the ninth cut, given the time,
removes a feasible solution). Now `checked` counts only definitive verdicts (certified or refuted), open and unchecked
cuts are recorded apart, and such a family is "incomplete": rejected before C4, and Strengthening.admitted() refuses
a row whose checks left any cut open or unchecked.
"""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, engine
from fora.agents import a4_research
from fora.types import OK, Candidate, Strengthening
from tests.search_fixtures import KNOWN_TINY, SearchCase, read
from tests.support import algo_python, toy_problem
from tests.test_coord_flow import Harness
from tests.test_search_cut_proof import NINTH, VALID_EIGHT
from tests.test_trust_cuts import REAL_CERTIFY, accept, module_of, sound_review

VALIDATOR = Path(__file__).resolve().parent.parent / "fora" / "agents" / "cut_validator.py"

# The real validator with its clock forced past the deadline once `after` cuts were certified: the next cuts are
# skipped for time exactly as on a slow instance (its `left <= 0.5` branch). Nothing else is changed.
FORCED_DEADLINE = '''import importlib.util
import sys
import time

spec = importlib.util.spec_from_file_location("cut_validator", {validator!r})
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class Clock:
    offset = 0.0

    def time(self):
        return time.time() + self.offset


clock, certify_cut, calls = Clock(), validator.certify_cut, []


def counted(*args, **kw):
    calls.append(1)
    out = certify_cut(*args, **kw)
    if len(calls) >= {after}:
        clock.offset = 1e6  # the deadline has passed
    return out


validator.time, validator.certify_cut = clock, counted
sys.exit(validator.main(sys.argv[1:]))
'''

# Separation itself uses up the time before any certificate: every one of the nine cuts is skipped for time (the
# reviewer's case: "nine skipped cut checks were recorded as checked").
SLOW_SEPARATION = "    import time\n    time.sleep(2.8)\n"


def validator_script(tmp: Path, after: int | None) -> Path:
    if after is None:
        return VALIDATOR
    path = tmp / f"forced_deadline_{after}.py"
    path.write_text(FORCED_DEADLINE.format(validator=str(VALIDATOR), after=after))
    return path


def run_validator(tmp: Path, module: Strengthening, *, after: int | None = None, seconds: float = 30) -> dict:
    """The validator's whole output for the toy knapsack MIP composed with `module` on the tiny instance (--certify,
    the two known solutions), with the deadline forced after `after` certificates (None: the real clock only)."""
    problem = toy_problem()
    tiny = next(c for c in problem.public if c.name == "tiny_instance")
    program = tmp / f"program{len(list(tmp.glob('program*')))}.py"
    program.write_text(engine.compose(read("knapsack_mip.py"), module.code))
    out = program.with_suffix(".json")
    run = engine.run_helper(algo_python(), validator_script(tmp, after),
                            [str(program), tiny.path, str(out), "--time-limit", str(seconds), "--known", *KNOWN_TINY,
                             "--certify"], timeout=seconds + 60)
    assert not run["timed_out"], run["output"]
    result = json.loads(out.read_text())
    assert result["ok"], result.get("error")
    return result


def counts(row: dict) -> tuple:
    return tuple(row[k] for k in ("distinct", "checked", "certified", "refuted", "open", "unchecked"))


class ValidatorCounts(SearchCase, unittest.TestCase):
    """The validator's JSON: only a definitive verdict (certified or refuted) counts as checked."""

    def test_eight_certified_and_a_ninth_skipped_for_time_record_eight_checked_one_open(self):
        """Before: checked 9 (every distinct cut), although the ninth was never certified."""
        pack = run_validator(self.tmp, module_of(VALID_EIGHT + [NINTH]), after=8)["families"]["pack"]
        self.assertEqual(counts(pack), (9, 8, 8, 0, 1, 0), pack)
        self.assertEqual(pack["status"], "open")  # neither refuted nor a certificate of this use
        self.assertNotEqual(pack["scope"], "instance")
        self.assertTrue(any("not fully checked" in n for n in pack["notes"]), pack["notes"])

    def test_nine_cuts_skipped_for_time_are_open_never_checked(self):
        """The reviewer's case. Before: nine skipped checks were recorded as nine checked cuts."""
        module = module_of(VALID_EIGHT + [NINTH], extra=SLOW_SEPARATION)
        pack = run_validator(self.tmp, module, seconds=3)["families"]["pack"]
        self.assertEqual(counts(pack), (9, 0, 0, 0, 9, 0), pack)
        self.assertEqual((pack["status"], pack["scope"]), ("open", None))

    def test_with_enough_time_the_ninth_cut_is_refuted(self):
        pack = run_validator(self.tmp, module_of(VALID_EIGHT + [NINTH]))["families"]["pack"]
        self.assertEqual(pack["status"], "refuted")
        self.assertEqual(counts(pack), (9, 9, 8, 1, 0, 0), pack)  # eight certified and one refuted: all definitive
        self.assertEqual(pack["refuted_cuts"][0]["index"], 8)

    def test_a_fully_certified_family_counts_every_cut_checked(self):
        pack = run_validator(self.tmp, module_of(VALID_EIGHT))["families"]["pack"]
        self.assertEqual((pack["status"], pack["scope"]), ("certified", "instance"))
        self.assertEqual(counts(pack), (8, 8, 8, 0, 0, 0), pack)


class CertificationRecord(SearchCase, unittest.TestCase):
    """a4_research.certify with the real validator, then the final check Strengthening.admitted()."""

    def setUp(self):
        super().setUp()
        self.problem = toy_problem()
        self.tiny = next(c for c in self.problem.public if c.name == "tiny_instance")
        self.baseline = Candidate(solver=read("knapsack_mip.py"), origin="A2", method="mip", uses_mip=True,
                                  exports_model=True, formulation_version=1)

    def certify(self, module: Strengthening, after: int | None = None) -> Strengthening:
        with mock.patch.object(a4_research, "VALIDATOR", validator_script(self.tmp, after)):
            return a4_research.certify(self.problem, self.baseline, module, [self.tiny],
                                       {"tiny_instance": list(KNOWN_TINY)}, self.ctx())

    def test_a_ninth_cut_skipped_for_time_leaves_the_family_incomplete_and_the_module_not_admitted(self):
        """Before: the row was "open" (reviewable), recorded 9 checked, and a reviewed proof admitted the module."""
        module = self.certify(module_of(VALID_EIGHT + [NINTH]), after=8)
        row = module.admission["pack"]
        self.assertEqual(row["status"], "incomplete", row)
        check = row["checks"]["instances"]["tiny_instance"]
        self.assertEqual((check["checked"], check["certified"], check["open"], check["unchecked"]), (8, 8, 1, 0))
        self.assertIn("1 open", " ".join(row["incomplete"]))
        self.assertEqual(row["certificates"], {})
        self.assertFalse(module.admitted())
        self.assertFalse(accept(module).admitted())  # not even with a reviewed general proof

    def test_with_enough_time_the_ninth_cut_refutes_the_family(self):
        module = self.certify(module_of(VALID_EIGHT + [NINTH]))
        row = module.admission["pack"]
        self.assertEqual(row["status"], "refuted")
        self.assertEqual(row["refuted_cuts"][0]["index"], 8)
        self.assertFalse(accept(module).admitted())

    def test_a_fully_certified_family_with_a_reviewed_proof_is_admitted(self):
        module = self.certify(module_of(VALID_EIGHT))
        row = module.admission["pack"]
        self.assertEqual(row["status"], "open")
        self.assertNotIn("incomplete", row)
        self.assertEqual(row["checks"]["instances"]["tiny_instance"]["checked"], 8)
        self.assertFalse(module.admitted())  # checks alone never approve
        self.assertTrue(accept(module).admitted())


def recorded_row(**check) -> dict:
    """A "proved" admission row whose checks record cuts without a definitive verdict (a record written before the
    fix, e.g. a module-N.json a paired comparison reloads)."""
    counts_ = {"status": "open", "scope": "sample", "distinct": 9, "checked": 9, "certified": 8, "open": 0,
               "unchecked": 0, "unmapped": 0, "malformed": 0} | check
    return {"status": "open", "instances": {"tiny_instance": "open"},
            "checks": {"kind": "sample", "instances": {"tiny_instance": counts_}}, "certificates": {}, "proof": None}


class AdmittedRecord(unittest.TestCase):
    """Strengthening.admitted() on stored rows: any open or unchecked cut, or missing counts, is not fully checked."""

    def module(self, row: dict) -> Strengthening:
        return accept(replace(module_of(VALID_EIGHT), admission={"pack": row}))

    def test_a_proved_row_with_an_open_cut_is_not_admitted(self):
        """Before: admitted (the proof alone was looked at)."""
        self.assertFalse(self.module(recorded_row(open=1)).admitted())
        self.assertFalse(self.module(recorded_row(open=9, certified=0)).admitted())

    def test_a_proved_row_with_an_unchecked_cut_or_missing_counts_is_not_admitted(self):
        self.assertFalse(self.module(recorded_row(unchecked=1)).admitted())
        self.assertFalse(self.module(recorded_row(open=None)).admitted())  # unreadable evidence fails closed
        no_checks = {k: v for k, v in recorded_row(certified=9).items() if k != "checks"}
        self.assertFalse(self.module(no_checks).admitted())

    def test_a_proved_row_whose_every_cut_was_certified_is_admitted(self):
        self.assertTrue(self.module(recorded_row(certified=9)).admitted())


class CoordinatorChain(unittest.TestCase):
    """_Run.admit (C4) on the real validator's JSON through the real a4_research.certify (the coordinator harness)."""

    def setUp(self):
        self.h = Harness(self)
        state = coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.assertEqual(state["status"], "released")
        self.h.order.clear()
        self.h.evaluations.clear()

    def run_with(self, module: Strengthening, certify, reviews: list) -> dict:
        h = self.h
        h.applicable = True
        h.modules = [module]
        h.mock_certify.side_effect = certify
        h.reviews["V"] = list(reviews)
        h.outcome = lambda tag, c: (OK, 12.0) if tag.startswith("m1b1+cuts") else (OK, 10.0)
        return coordinator.improve_phase(h.problem, h.ctx)

    def run_on_output(self, module: Strengthening, output: dict, reviews: list) -> dict:
        """The coordinator's certify of `module`, its validator replaced by `output` (the real validator's JSON)."""
        with mock.patch.object(a4_research, "_validate", side_effect=lambda ctx, source, items, **kw: [
                dict(json.loads(json.dumps(output)), case=i["case"]) for i in items]):
            return self.run_with(module, REAL_CERTIFY, reviews)

    def module_record(self) -> dict:
        return json.loads(next((self.h.ctx.run_dir / "research").rglob("module-1.json")).read_text())

    def assert_excluded(self, state: dict):
        self.assertNotEqual(state["incumbent"]["origin"], "A2+A4")
        self.assertEqual(len(state["hypotheses"]), 1, state["hypotheses"])
        comparison = json.loads((self.h.ctx.run_dir / "comparison.json").read_text())
        self.assertEqual({r["variant"]: r for r in comparison["rows"]}["C"]["skipped"], "no admitted A4 module")

    def test_a_ninth_cut_skipped_for_time_rejects_the_module_before_c4(self):
        """Before: the family was "open", A5 reviewed its proof and the module entered the solver."""
        module = module_of(VALID_EIGHT + [NINTH])
        output = run_validator(self.h.tmp, module, after=8)
        state = self.run_on_output(module, output, [sound_review()])
        self.assert_excluded(state)
        self.assertNotIn("review_validity", self.h.names())
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "incomplete"})
        checks = self.module_record()["admission"]["pack"]["checks"]["instances"]
        self.assertTrue(all((c["checked"], c["open"]) == (8, 1) for c in checks.values()), checks)

    def test_a_proved_row_whose_checks_left_a_cut_open_is_rejected(self):
        """A certification record that reached the coordinator as "proved" with an open cut is not reviewed or
        admitted. Before: admitted without a look at its checks."""
        rows = lambda p, b, m, cases, known, ctx: replace(m, admission={"pack": accept(
            replace(m, admission={"pack": recorded_row(open=1)})).admission["pack"]})
        state = self.run_with(module_of(VALID_EIGHT), rows, [sound_review()])
        self.assert_excluded(state)
        self.assertEqual(state["hypotheses"][0]["families"], {"pack": "incomplete"})

    def test_a_fully_certified_family_with_a_reviewed_proof_is_admitted(self):
        module = module_of(VALID_EIGHT)
        state = self.run_on_output(module, run_validator(self.h.tmp, module), [sound_review()])
        self.assertEqual(state["hypotheses"], [])
        self.assertEqual(state["incumbent"]["origin"], "A2+A4")
        self.assertEqual(self.module_record()["admission"]["pack"]["status"], "proved")


if __name__ == "__main__":
    unittest.main()
