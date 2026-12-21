"""Issue 21 at the pin and after a release: a failed pin qualification suspends the incumbent WITH its exact failed
cases (one failed_by per case: canonical input, checker version, captured detail), and the captured details (kept
output, digest, size, checker message) stay in the run folder; a failed post-release check names its failed public
cases. Offline: no model, no Docker; the toy checker and the algorithm interpreter run for real.

    starter/.venv/bin/python -m unittest tests.test_failure_pin -v
"""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fora import engine, failures, paired, registry, release
from fora.types import REGRESSION, Case
from tests.support import algo_python, toy_problem
from tests.test_failure_details import CRASHER
from tests.test_registry_evidence import TRAP, knap
from tests.test_registry_submission import complete, settings_at


class PinCaptureTests(unittest.TestCase):
    """Issue 21 at the pin: a failed qualification suspends the incumbent WITH its exact failed cases (failed_by per
    case), and the captured details (kept output, digest, size, checker message) stay in the run folder."""

    def test_a_failed_pin_qualification_records_each_failed_case_and_its_evidence(self):
        root = Path(tempfile.mkdtemp(prefix="fora-pin-"))
        self.addCleanup(shutil.rmtree, root, True)
        settings, problem = settings_at(root), toy_problem()
        sha = complete(settings, problem, engine.compose(TRAP), root)
        key = registry.key_of(problem, settings)
        w = root / "witness"
        w.mkdir()
        (w / "seven.json").write_text(json.dumps(knap(7, [3, 4, 5], [5, 6, 9])))
        (w / "seven.sol.json").write_text(json.dumps({"objective_value": 11.0, "chosen": [0, 1]}))
        case = Case("block-seven", str(w / "seven.json"), 5, REGRESSION,
                    expected={"feasible": True, "witness": str(w / "seven.sol.json"), "witness_objective": 11.0})
        registry.add_regressions(settings, key, [case], why="an earlier hash failed it")  # no failed_by for `sha`
        self.assertEqual(registry.failures(settings, key, sha), [])
        run_dir = root / "runs" / "toyknap" / "r1"
        pin = paired.pin_incumbent(settings, problem, run_dir, python=algo_python(), log=lambda m: None)
        self.assertTrue(pin["suspended"])
        name = pin["qualification"]["failed"][0]
        self.assertTrue(name.startswith("reg-"))
        recorded = registry.failures(settings, key, sha)  # base: [] (the pin suspended without the cases)
        self.assertEqual([f["name"] for f in recorded], [name])
        detail = pin["qualification"]["details"][name]
        self.assertEqual((detail["solver"]["outcome"], detail["checker"]["outcome"]), ("exited", "infeasible"))
        kept = Path(detail["output"]["path"])
        self.assertTrue(kept.is_file() and str(kept).startswith(str(run_dir)))
        self.assertEqual(detail["output"]["sha256"], hashlib.sha256(kept.read_bytes()).hexdigest())
        self.assertEqual(detail["output"]["bytes"], kept.stat().st_size)
        self.assertEqual(detail["checker"]["version"], key["checker"])
        self.assertIn("weight 12 exceeds capacity 7", detail["checker"]["first_line"])
        self.assertEqual(json.loads((run_dir / "pin.json").read_text())["qualification"]["witnesses"], [name])
        # the suspension and its failure record agree; a second pin (a replay of the same failure) adds nothing
        rows = registry.regression_rows(settings, key)
        self.assertEqual([len(r["failed_by"]) for r in rows], [1])
        self.assertIn(sha, registry.view(settings, key)["suspended"])
        release_result = release.replay(settings, "toyknap", problem, algo_python(), engine.compose(TRAP),
                                        registry.regression_cases(settings, key))
        registry.add_regressions(settings, key, failures.witnesses(release_result, registry.regression_cases(settings, key)),
                                 failed_by=sha, why="replayed")
        self.assertEqual([len(r["failed_by"]) for r in registry.regression_rows(settings, key)], [1])


class PostCheckTests(unittest.TestCase):
    def test_a_failed_post_release_check_names_its_exact_failed_public_cases(self):
        root = Path(tempfile.mkdtemp(prefix="fora-post-"))
        self.addCleanup(shutil.rmtree, root, True)
        settings, problem = settings_at(root), toy_problem()
        release.publish(settings, "toyknap", engine.compose(CRASHER), info={"candidate": "c1", "run": "toyknap/r1"})
        check = release.post_check(settings, "toyknap", problem, algo_python())
        self.assertFalse(check["ok"])
        names = sorted(c.name for c in problem.public)
        self.assertEqual(sorted(check["failed"]), names)  # base: no "failed" (the suspension named no case)
        self.assertEqual(check["details"][names[0]]["solver"]["outcome"], "crash")
        self.assertEqual(sorted(w["name"] for w in failures.witnesses(check, list(problem.public))), names)


if __name__ == "__main__":
    unittest.main()
