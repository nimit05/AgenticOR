"""A5 validation quality is decided before any contender is run."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import generator_quality as quality
from fora.agents import a5_checker as a5
from fora.types import Case, STRESS, VALIDATION
from tests.support import make_ctx, toy_problem


class QualityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def case(self, data, name="x", witness=None):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(data))
        out = self.root / f"{name}-witness.json"
        out.write_text(json.dumps(witness or {}))
        return Case(name, str(path), 60, VALIDATION, expected={
            "feasible": True, "witness_objective": 1, "witness": str(out)})

    def test_duplicates_and_missing_evidence(self):
        one = self.case({"seed": 1, "a": 1})
        two = self.case({"a": 1, "seed": 2}, "y")
        for cases in ([], [one, two], [replace(one, expected=None)], [replace(one, path="does-not-exist")]):
            self.assertEqual(quality.assess("unknown", cases)["status"], "reject")
        self.assertEqual(quality.assess("unknown", [one])["status"], "basic")

    def test_barnhart_requires_an_alternate_route_that_can_carry_the_demand(self):
        arcs = [dict(from_node=a, to_node=b, capacity=3, arc_id=i)
                for i, (a, b) in enumerate([(0, 1), (1, 3), (0, 2), (2, 3)])]
        data = {"network": {"arcs": arcs}, "commodities": {"commodity_list": [dict(origin=0, destination=3, demand=3)]}}
        self.assertEqual(quality.assess("barnhart2000", [self.case(data)])["status"], "pass")
        arcs[2]["capacity"] = 2
        self.assertEqual(quality.assess("barnhart2000", [self.case(data)])["status"], "reject")

    def test_hoffman_requires_a_cost_difference_and_respects_base_hours(self):
        data = dict(constraint_matrix_A=dict(columns=[[0, 1], [2, 3], [0, 2], [1, 3]]),
                    cost_vector=[2, 2, 1, 3], has_base_constraints=False)
        def status():
            case = self.case(data, witness={"selected_rotations": [0, 1]})
            return quality.assess("hoffman1993", [case])["status"]
        self.assertEqual(status(), "reject")
        data["cost_vector"][3] = 2
        self.assertEqual(status(), "pass")
        data.update(has_base_constraints=True, base_constraints=dict(
            D_matrix={"rows": [[1, 1, 2, 2]]}, lower_bounds_d1=[1], upper_bounds_d2=[3]))
        self.assertEqual(status(), "reject")

    def test_wang_requires_competing_routes_for_actual_demand(self):
        data = dict(fleet_size=1, capacity=4, arrivals=[dict(time=t, counts=[4, 0]) for t in (0, 10)],
                    routes=[dict(stops=s) for s in ([0, 1], [1])])
        self.assertEqual(quality.assess("wang2019_lmts", [self.case(data)])["status"], "reject")
        data["routes"][1]["stops"] = [1, 0]
        self.assertEqual(quality.assess("wang2019_lmts", [self.case(data)])["status"], "pass")
        data["arrivals"][1]["time"] = 0
        self.assertEqual(quality.assess("wang2019_lmts", [self.case(data)])["status"], "reject")

    def test_nagy_measures_realized_counts_and_compatibility(self):
        def data(n, high=9):
            return dict(vehicle_capacity=10, clustered=False, customers=[
                dict(delivery_demand=v, pickup_demand=v) for v in [2]*(n-1)+[high]])
        cases = [self.case(data(4, h), str(h)) for h in [9, 10]]
        cases.append(self.case(data(4) | dict(clustered=True), "third"))
        self.assertIn("Vary the realized", quality.assess("nagy2015", cases)["problems"][0])
        cases[-1] = self.case(data(5), "third")
        self.assertEqual(quality.assess("nagy2015", cases)["status"], "pass")
        self.assertEqual(quality.assess("nagy2015", [self.case(data(5, 2))])["status"], "reject")

    def test_other_four_tasks_reject_flat_structures(self):
        examples = {
            "bodur2017": dict(facilities=[dict(opening_cost=5)], customers=[{}]),
            "cordeau2006": dict(nodes=[dict(earliest_time=0, latest_time=1)], num_users=5, num_vehicles=1),
            "fischetti1998": dict(n=2, t0=2, prizes={"1": 0, "2": 3}),
            "stocksim2026": dict(days=2, items=[dict(regular=2, express=4)], demand=[[1], [1]]),
        }
        for slug, data in examples.items():
            with self.subTest(slug=slug):
                self.assertEqual(quality.assess(slug, [self.case(data)])["status"], "reject")

    def test_existing_generator_withholds_a_flat_batch_only_in_combined_validation(self):
        ctx = make_ctx(tmp=self.root, overrides={"combined": {"enabled": True}})
        generator = self.root / "a5_private/suites/validation/generator.py"
        generator.parent.mkdir(parents=True)
        generator.write_text("# prebuilt")
        cases = [self.case({"seed": n, "x": 1}, str(n)) for n in (1, 2)]
        with mock.patch.object(a5.instances, "generate", return_value=(cases, [])):
            def draw(**kwargs):
                return a5.draw_suite(toy_problem(), None, ctx, VALIDATION, draw=2, write=False, **kwargs)
            result, info = draw()
            self.assertEqual(result, [])
            self.assertEqual(info["quality"]["status"], "reject")
            self.assertEqual(draw(as_kind=STRESS)[0], cases)
            ctx.settings.extra["sections"]["combined"]["enabled"] = False
            self.assertEqual(draw()[0], cases)
            self.assertEqual(draw(neutral_pilot=True)[0], [])

    def test_new_generator_receives_repair_feedback_before_acceptance(self):
        ctx = make_ctx(tmp=self.root, overrides={"combined": {"enabled": True}})
        good = [self.case({"x": n}, str(n)) for n in (1, 2)]
        def make(*args, assess, **kwargs):
            self.assertIn("distinct inputs", assess([good[0], good[0]])[0])
            self.assertEqual(assess(good), [])
            return good
        with mock.patch.object(a5.instances, "make", side_effect=make), \
                mock.patch.object(a5.coverage, "schema_features", return_value=[]):
            found, info = a5.draw_suite(toy_problem(), None, ctx, VALIDATION, draw=0)
        self.assertEqual(found, good)
        self.assertEqual(info["quality"]["status"], "basic")
