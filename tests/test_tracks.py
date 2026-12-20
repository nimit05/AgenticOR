"""Two-track mode and the cross-track verification (fora/tracks.py), offline: fake model, real engine on the
toy fixture where the cross step runs solvers, no Docker.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_tracks.py' -v
"""

import json
import re
import shutil
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, llm, tracks
from fora import release as releases
from fora import run as runner
from fora.types import HOLD, PASS, REVISE, Budget, Candidate, Context, Kit, Review
from tests.support import algo_python, as_json, make_ctx, toy_problem

OPUS, ASTRA, SOL = "claude-opus-5-5", "gpt-6.3-astra", "gpt-6.2-sol"

RATIO = (
    "def solve(instance, time_limit_s):\n"
    "    items = sorted(instance['items'], key=lambda it: -it['value'] / max(it['weight'], 1))\n"
    "    room, chosen, value = instance['capacity'], [], 0\n"
    "    for it in items:\n"
    "        if it['weight'] <= room:\n"
    "            room -= it['weight']\n"
    "            chosen.append(it['id'])\n"
    "            value += it['value']\n"
    "    return {'objective_value': float(value), 'chosen': chosen}\n"
)
IN_ORDER = RATIO.replace("sorted(instance['items'], key=lambda it: -it['value'] / max(it['weight'], 1))",
                         "list(instance['items'])")
CRASHES_ON_LARGE = RATIO.replace("    items = sorted(", "    if len(instance['items']) > 12:\n"
                                                    "        raise RuntimeError('too many items')\n"
                                                    "    items = sorted(")
# Equal weights: the ratio greedy (RATIO) is optimal and the in-order greedy (IN_ORDER) is exactly the planted
# witness, whose checked objective is each case's fixed reference (IN_ORDER scores 1, RATIO above 1).
GENERATOR = (
    "import random\n"
    "SIZE_MAX = 2.0\n"
    "def generate(seed, knobs):\n"
    "    rng = random.Random(seed)\n"
    "    n = max(16, round(20 * knobs['size']))\n"
    "    items = [{'id': i, 'weight': 10, 'value': rng.randint(12, 99)} for i in range(n)]\n"
    "    chosen = list(range(n // 2))\n"
    "    value = float(sum(items[i]['value'] for i in chosen))\n"
    "    return {'instance': {'capacity': 10 * (n // 2), 'items': items},\n"
    "            'witness': {'objective_value': value, 'chosen': chosen}, 'measures': {'items': n}}\n"
)
VERIFIER = (
    "def verify(instance, solution):\n"
    "    try:\n"
    "        items = {it['id']: it for it in instance['items']}\n"
    "        chosen = solution.get('chosen')\n"
    "        if not isinstance(chosen, list) or len(set(chosen)) != len(chosen) or any(c not in items for c in chosen):\n"
    "            return {'feasible': False, 'objective': None, 'violations': ['I2 chosen ids']}\n"
    "        weight = sum(items[c]['weight'] for c in chosen)\n"
    "        value = float(sum(items[c]['value'] for c in chosen))\n"
    "        if weight > instance['capacity']:\n"
    "            return {'feasible': False, 'objective': value, 'violations': ['I1 weight over capacity']}\n"
    "        return {'feasible': True, 'objective': value, 'violations': []}\n"
    "    except Exception as error:\n"
    "        return {'feasible': False, 'objective': None, 'violations': ['error ' + str(error)]}\n"
)
CRITIQUE_PASS = as_json({"decision": "PASS", "attributions": {}, "findings": [],
                         "feedback": {o: "none" for o in ("A1", "A2", "A3", "A4")},
                         "untested": ["larger instances"], "summary": "Looks right."})


class ConfigTests(unittest.TestCase):
    def test_track_maps_replace_author_and_checker_models(self):
        s = config.load(track="opus-author")
        for role in ("a1", "a2", "a3", "a4", "a6", "generator", "literature", "a3:phase"):
            self.assertEqual(s.models(role), [OPUS], role)
        self.assertEqual(s.models("a5"), [ASTRA, SOL])
        self.assertEqual(s.track, "opus-author")
        self.assertEqual(s.algorithms_dir, s.runs_dir / "_tracks" / "opus-author" / "algorithms")
        g = config.load(overrides={"run": {"track": "gpt-author"}})
        self.assertEqual((g.models("a2"), g.models("a5")), ([ASTRA, SOL], [OPUS]))

    def test_default_stays_single_track(self):
        s = config.load()
        self.assertIsNone(s.track)
        self.assertEqual(s.algorithms_dir, s.root / "algorithms")
        self.assertEqual(s.models("a5"), s.models("a2"))
        self.assertFalse(s.tracks.get("enabled"))
        self.assertEqual(tracks.track_names(s), ["opus-author", "gpt-author"])

    def test_overlapping_or_unknown_tracks_are_refused(self):
        bad = {"tracks": {"t": {"authors": [OPUS], "checker": [ASTRA], "models": {"a3": [ASTRA]}}}}
        with self.assertRaisesRegex(ValueError, "shares"):
            config.load(overrides=bad, track="t")
        with self.assertRaisesRegex(ValueError, "unknown track"):
            config.load(track="nope")

    def test_cross_reviewer_modes(self):
        s = config.load()
        names = tracks.track_names(s)
        self.assertEqual(tracks.reviewer_of(s, names, "opus-author"), ("gpt-author", "gpt-author"))
        s = config.load(overrides={"tracks": {"cross_reviewer": "opposite"}})
        self.assertEqual(tracks.reviewer_of(s, names, "opus-author"), ("gpt-author", "opus-author"))


class FallbackTests(unittest.TestCase):
    def setUp(self):
        llm._cooldown.clear()
        self.addCleanup(llm.set_responder, None)
        self.addCleanup(llm._cooldown.clear)
        sleep = mock.patch.object(llm.time, "sleep")
        self.sleeps = sleep.start()
        self.addCleanup(sleep.stop)

    @staticmethod
    def limited(retry_after: str | None):
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        return urllib.error.HTTPError("http://proxy", 429, "Too Many Requests", headers, None)

    def test_long_rate_limit_falls_back_at_once_and_orders_later_calls(self):
        asked = []

        def fake(role, messages, model):
            asked.append(model)
            if model == ASTRA:
                raise self.limited("600")
            return "ok"

        llm.set_responder(fake)
        self.assertEqual(llm.chat("a5", [], models=[ASTRA, SOL]), ("ok", SOL))
        self.assertEqual(asked, [ASTRA, SOL])  # no waiting and retrying a model that asked for 10 minutes
        asked.clear()
        self.assertEqual(llm.chat("a5", [], models=[ASTRA, SOL]), ("ok", SOL))
        self.assertEqual(asked, [SOL])  # still cooling down: tried last
        self.sleeps.assert_not_called()

    def test_short_rate_limit_is_retried_on_the_same_model(self):
        answers = iter([self.limited("2"), "ok"])

        def fake(role, messages, model):
            item = next(answers)
            if isinstance(item, Exception):
                raise item
            return item

        llm.set_responder(fake)
        self.assertEqual(llm.chat("a1", [], models=[OPUS]), ("ok", OPUS))
        self.assertEqual(self.sleeps.call_args[0][0], 5)  # max(backoff, Retry-After)

    def test_unavailable_model_list_raises(self):
        def fake(role, messages, model):
            raise urllib.error.HTTPError("http://proxy", 503, "down", {}, None)

        llm.set_responder(fake)
        with self.assertRaises(llm.LLMError):
            llm.chat("a1", [], models=[OPUS], retries=1)

    def test_claude_requests_carry_an_output_cap(self):
        sent = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                   "usage": {"total_tokens": 3}}).encode()

        def urlopen(request, timeout):
            sent.update(json.loads(request.data))
            return Response()

        with mock.patch.object(llm.urllib.request, "urlopen", urlopen):
            text, usage = llm._post(OPUS, [{"role": "user", "content": "x"}], "medium", 10)
            self.assertEqual((text, usage["finish_reason"]), ("hi", "stop"))
            self.assertEqual(sent["max_tokens"], llm.CLAUDE_MAX_TOKENS)
            self.assertNotIn("reasoning_effort", sent)
            sent.clear()
            llm._post(ASTRA, [], "medium", 10)
            self.assertNotIn("max_tokens", sent)
            self.assertEqual(sent["reasoning_effort"], "medium")


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-tracks-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(llm.set_responder, None)

    def track_run(self, track: str | None):
        ctx = make_ctx(lambda role, messages, model: "reply", tmp=self.tmp / track if track else self.tmp / "single",
                       overrides={"run": {"literature": False, "docker": False, "track": track or ""}})
        self.assertEqual(ctx.settings.track, track)
        return coordinator._Run(toy_problem(), ctx, state=coordinator.new_state("toyknap", "r1"))

    def reviewed(self, run, decision=PASS) -> tuple[Review, dict]:
        run.ctx.ask("a2", [{"role": "user", "content": "build"}])
        time.sleep(0.01)

        def a5(*_):
            run.ctx.ask("a5:c1", [{"role": "user", "content": "review"}])
            return Review("C1", decision, "cand")

        review = run.review("C1", a5, subject="cand", author="A2")
        binding = json.loads((run.ctx.run_dir / "reviews" / "C1-1.binding.json").read_text())
        return review, binding

    def test_track_binding_records_the_models_that_answered(self):
        review, binding = self.reviewed(self.track_run("opus-author"))
        self.assertEqual(review.decision, PASS)
        self.assertEqual(binding["track"], "opus-author")
        self.assertEqual(binding["author_models_used"], [OPUS])
        self.assertEqual(binding["reviewer_models_used"], [ASTRA])
        self.assertFalse(binding["same_model"])
        self.assertFalse(binding["same_family"])

    def test_single_track_binding_is_same_model(self):
        _, binding = self.reviewed(self.track_run(None))
        self.assertIsNone(binding["track"])
        self.assertTrue(binding["same_model"])

    def test_a_same_model_pass_in_a_track_becomes_hold(self):
        run = self.track_run("gpt-author")
        llm.set_responder(lambda role, messages, model: "reply")
        with mock.patch.object(run.ctx.settings, "models_by_role",
                               dict(run.ctx.settings.models_by_role) | {"a2": [OPUS]}):  # an author fell back to Opus
            review, binding = self.reviewed(run)
        self.assertEqual(review.decision, HOLD)
        self.assertTrue(binding["same_model"] and binding["same_model_rejected"])
        self.assertIn("Same-model review rejected", review.findings[-1].observation)


class CrossTests(unittest.TestCase):
    """The cross step on a hand-made two-track run folder; solvers really run on the toy fixture."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-cross-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(llm.set_responder, None)
        sleep = mock.patch.object(llm.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        self.problem = toy_problem()
        self.run_dir = self.tmp / "runs" / "toyknap" / "R1"
        self.asked: list[tuple[str, str]] = []
        self.down: set[str] = set()
        llm.set_responder(self.respond)

    def respond(self, role, messages, model):
        self.asked.append((role, model))
        if model in self.down:
            raise urllib.error.HTTPError("http://proxy", 401, "unavailable", {}, None)
        if role.startswith("a5:x5"):
            return CRITIQUE_PASS
        if role == "a5:release":  # the final C5's independent approval: it copies the package hash it was shown
            named = re.search(r'"sha256": "([0-9a-f]{64})"', messages[-1]["content"]).group(1)
            return as_json({"decision": "PASS", "sha256": named, "parent": None, "findings": [],
                            "untested": ["larger instances"], "summary": "approved"})
        raise AssertionError(f"unexpected call {role}")

    def track(self, name: str, solver: str | None, *, authors: str):
        folder = self.run_dir / name
        folder.mkdir(parents=True)
        kit = Kit(invariants=["I1 weight within capacity"], verifier=VERIFIER, tiny=[], stress=[], generator=GENERATOR)
        (folder / "a5_private").mkdir()
        (folder / coordinator.KIT).write_text(json.dumps(kit.to_dict()))
        (folder / "calls.jsonl").write_text(json.dumps({"time": 1.0, "role": "a2", "model": authors, "messages": [],
                                                        "reply": "x", "usage": {"total_tokens": 7}}) + "\n")
        state = coordinator.new_state("toyknap", name)
        if solver is None:
            state |= {"status": "unresolved", "unresolved": ["no method produced a verified baseline"]}
        else:
            cand = Candidate(solver=solver, origin="A2", method="greedy")
            path = f"solutions/{cand.id}/candidate.json"
            (folder / path).parent.mkdir(parents=True)
            (folder / path).write_text(json.dumps(cand.to_dict()))
            state |= {"status": "released", "incumbent": {"id": cand.id, "origin": "A2", "method": "greedy",
                                                          "path": path, "verified": True, "released": True,
                                                          "why": "C2 PASS"},
                      "release": {"review_record": "reviews/C5-1.json"}}
        coordinator.save_state(folder, state)

    def cross(self, *sets: str) -> dict:
        return tracks.cross(self.problem, self.run_dir, python=algo_python(), root=self.tmp, log=lambda m: None,
                            sets=["run.docker=false", "tracks.cross_validation=2", "tracks.cross_stress=1", *sets])

    def binding(self, record: dict, name: str) -> dict:
        path = self.run_dir / "cross" / record["reviews"][name]["record"]
        return json.loads(path.with_name(path.stem + ".binding.json").read_text())

    def test_better_reviewed_finalist_is_released_with_bindings(self):
        self.track("opus-author", RATIO, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        record = self.cross()
        self.assertEqual(record["decision"]["track"], "opus-author", record.get("rejected"))
        released = (self.tmp / "algorithms" / "toyknap" / "solve.py").read_text()
        self.assertIn("-it['value'] / max(it['weight'], 1)", released)
        self.assertEqual(record["order"], ["opus-author", "gpt-author"])
        kinds = [c["kind"] for c in record["evidence"]["cases"]]
        # from each track's A5 generator: two ordinary and one adversarial validation case, witnessed
        self.assertEqual((kinds.count("validation"), kinds.count("adversarial_validation")), (4, 2))
        self.assertEqual(len(record["references"]), 6)  # every scored case has its witness objective
        self.assertEqual(record["outcome"]["outcome"], "first")  # no published version: no improvement claimed
        self.assertEqual({r["track"] for r in record["head_to_head"]}, {"opus-author", "gpt-author"})
        # "other-track": each finalist is re-checked by the other track's A5 model and kit
        opus = self.binding(record, "opus-author")
        self.assertEqual((opus["reviewer_models_used"], opus["author_models_used"]), ([OPUS], [OPUS]))
        self.assertTrue(opus["same_model"])  # a second opinion of the author's model, blocking only
        gpt = self.binding(record, "gpt-author")
        self.assertEqual(gpt["reviewer_models_used"], [ASTRA])
        self.assertEqual(sorted(m for r, m in self.asked if r.startswith("a5:x5")), sorted([ASTRA, OPUS]))
        self.assertEqual([m for r, m in self.asked if r == "a5:release"], [ASTRA])  # C5 approval: opposite its authors
        release = json.loads((self.run_dir / "cross" / "release" / "release.json").read_text())
        self.assertTrue(release["passed"])
        self.assertEqual(release["models"]["a1"], [OPUS])
        self.assertTrue((self.run_dir / "cross" / "cross.json").is_file())

    def test_opposite_mode_reviews_with_the_model_opposite_the_authors(self):
        self.track("opus-author", RATIO, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        record = self.cross("tracks.cross_reviewer=opposite")
        for name, reviewer in (("opus-author", ASTRA), ("gpt-author", OPUS)):
            binding = self.binding(record, name)
            self.assertEqual(binding["reviewer_models_used"], [reviewer])
            self.assertFalse(binding["same_model"] or binding["same_family"])
            self.assertEqual(binding["reviewer_kit"], "gpt-author" if name == "opus-author" else "opus-author")

    def test_a_finalist_failing_shared_sealed_cases_is_not_released(self):
        self.track("opus-author", CRASHES_ON_LARGE, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        record = self.cross()
        self.assertEqual(record["decision"]["track"], "gpt-author")
        self.assertIn("opus-author", record["rejected"])
        self.assertEqual(record["reviews"]["opus-author"]["decision"], REVISE)
        self.assertTrue(record["reviews"]["opus-author"]["failed"])

    def test_unavailable_reviewer_leaves_a_finalist_unreviewed_and_ranked_last(self):
        self.track("opus-author", RATIO, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        self.down = {OPUS}  # e.g. rate-limited for long: Opus cannot re-check the Opus finalist
        record = self.cross()
        self.assertTrue(record["reviews"]["opus-author"]["unreviewed"])
        self.assertFalse(record["reviews"]["opus-author"]["failed"])
        self.assertEqual(record["order"], ["gpt-author", "opus-author"])
        # issue 01: the GPT finalist's release approval must come from the model opposite its authors, Opus, which
        # is down: its C5 holds (deterministic checks alone never approve) and a flagged fallback is designated
        self.assertEqual(record["release_attempts"][0]["track"], "gpt-author")
        self.assertIsNone(record["decision"]["released"])
        self.assertIn("independent release approval", record["decision"]["why"])
        self.assertEqual(record["fallback"]["tier"], "fallback")

    def test_a_track_without_finalist_leaves_the_other_to_release(self):
        self.track("opus-author", None, authors=OPUS)
        self.track("gpt-author", RATIO, authors=ASTRA)
        record = self.cross()
        self.assertEqual(record["decision"]["track"], "gpt-author")
        self.assertIn("no verified baseline", record["tracks"]["opus-author"]["unresolved"][0])
        self.assertEqual(self.binding(record, "gpt-author")["reviewer_models_used"], [ASTRA])

    def test_no_finalist_in_any_track_still_designates_a_fallback(self):
        """Decision 3: the cross step never ends unresolved. Neither track has a finalist, but one kept a runnable
        candidate on HOLD: it is ranked by the fallback criteria (real engine) and designated in the registry."""
        self.track("opus-author", None, authors=OPUS)
        self.track("gpt-author", None, authors=ASTRA)
        folder = self.run_dir / "gpt-author"
        cand = Candidate(solver=RATIO, origin="A2", method="greedy")
        path = f"solutions/{cand.id}/candidate.json"
        (folder / path).parent.mkdir(parents=True)
        (folder / path).write_text(json.dumps(cand.to_dict()))
        state = coordinator.load_state(folder)
        state["held"] = [{"id": cand.id, "origin": "A2", "method": "greedy", "path": path, "checkpoint": "C2"}]
        coordinator.save_state(folder, state)
        record = self.cross()
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["fallback"]["tier"], "fallback")
        self.assertEqual(record["fallback"]["candidate"], cand.id)
        from fora import engine, registry
        settings = tracks._load({}, None, self.tmp)
        key = registry.key_of(self.problem, settings)
        designated = registry.fallback(settings, key)
        self.assertEqual(designated["sha256"], registry.sha256(engine.compose(RATIO)))
        self.assertIsNone(registry.view(settings, key)["incumbent"])  # never eligible

    def test_a_repeated_cross_step_keeps_the_earlier_record(self):
        self.track("opus-author", None, authors=OPUS)
        self.track("gpt-author", RATIO, authors=ASTRA)
        first = self.cross()
        self.assertEqual(first["decision"]["track"], "gpt-author")
        second = self.cross()
        kept = json.loads((self.run_dir / "cross" / "cross-1.json").read_text())
        self.assertEqual(kept["time"], first["time"])
        # the finalist is now the published (eligible) incumbent: kept, not released again
        self.assertEqual(second["published"]["finalist"], "gpt-author")
        self.assertIsNone(second["decision"]["released"])
        self.assertEqual(second["decision"]["kept"], "v1")
        self.assertEqual(second["release_attempts"], [])
        state = json.loads((self.run_dir / "cross" / "state.json").read_text())
        self.assertEqual([r["attempt"] for r in state["releases"]], [1])  # the earlier C5 stays recorded
        self.assertEqual([d["kind"] for d in state["decisions"]], ["cross", "cross"])  # one decision per step
        self.assertEqual([d["outcome"] for d in state["decisions"]], ["first", "keep"])

    def published(self, solver: str) -> dict:
        settings = config.load()
        settings.root = self.tmp
        return releases.publish(settings, "toyknap", engine.compose(solver), info={"origin": "earlier run"})

    def ledger(self) -> dict:
        settings = config.load()
        settings.root = self.tmp
        return releases.load(settings, "toyknap")

    def test_a_finalist_must_beat_the_published_version_and_is_released_through_the_ledger(self):
        self.published(IN_ORDER)  # v1, published before this run; the gpt finalist is the same solver
        self.track("opus-author", RATIO, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        record = self.cross()
        self.assertEqual(record["published"]["version"], "v1")
        self.assertEqual(record["published"]["finalist"], "gpt-author")  # the published version is a finalist
        rows = {r["track"]: r for r in record["head_to_head"]}
        self.assertTrue(rows["opus-author"]["versus_published"]["accept"], rows["opus-author"]["versus_published"])
        self.assertEqual(record["decision"]["track"], "opus-author")
        self.assertEqual(record["decision"]["version"], "v2")
        ledger = self.ledger()
        self.assertEqual([(v["version"], v["status"]) for v in ledger["versions"]], [("v1", "superseded"), ("v2", "current")])
        self.assertEqual(ledger["versions"][1]["head_to_head"]["decision"], "won")
        self.assertTrue(ledger["versions"][1]["post_checks"][0]["ok"])
        self.assertIn("-it['value'] / max(it['weight'], 1)", (self.tmp / "algorithms" / "toyknap" / "solve.py").read_text())

    def test_a_published_version_better_than_every_finalist_stays(self):
        self.published(RATIO)
        self.track("opus-author", IN_ORDER, authors=OPUS)
        self.track("gpt-author", None, authors=ASTRA)
        record = self.cross()
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(record["decision"]["kept"], "v1")
        self.assertIn("published v1 kept", record["rejected"]["opus-author"])
        self.assertEqual(record["published"]["head_to_head"]["runs"], 2)  # the same full run and rerun as a finalist
        self.assertEqual(len(self.ledger()["versions"]), 1)
        self.assertEqual(record["release_attempts"], [])

    def test_a_track_incumbent_suspended_in_its_track_is_no_finalist(self):
        self.track("opus-author", RATIO, authors=OPUS)
        self.track("gpt-author", IN_ORDER, authors=ASTRA)
        folder = self.run_dir / "opus-author"
        state = coordinator.load_state(folder)
        state["suspended"] = [{"candidate": state["incumbent"]["id"], "why": "unresolved repair of block-x"}]
        coordinator.save_state(folder, state)
        record = self.cross()
        self.assertIn("is suspended", record["tracks"]["opus-author"]["unresolved"][0])
        self.assertEqual(record["decision"]["track"], "gpt-author")

    def test_no_finalist_releases_nothing(self):
        self.track("opus-author", None, authors=OPUS)
        self.track("gpt-author", None, authors=ASTRA)
        record = self.cross()
        self.assertIsNone(record["decision"]["released"])
        self.assertFalse((self.tmp / "algorithms").exists())


class RunnerTests(unittest.TestCase):
    def test_every_track_runs_each_phase_then_the_cross_step(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-tracks-run-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        settings = config.load()
        settings.root = tmp
        launched, crossed = [], []

        def coordinator_run(slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
            launched.append((slug, phase, run_id, [s for s in sets if s.startswith("run.track=")]))
            folder = tmp / "runs" / slug / run_id
            folder.mkdir(parents=True, exist_ok=True)
            coordinator.save_state(folder, coordinator.new_state(slug, run_id) | {"status": "released"})
            return 0

        def cross_run(slug, run_id, **kw):
            crossed.append((slug, run_id, len(launched)))
            return 0

        with mock.patch.object(runner, "run_coordinator", coordinator_run), \
                mock.patch.object(tracks, "_run_cross_process", cross_run), mock.patch.object(runner, "_say"):
            summary = tracks.run_all(["toyknap"], phases=["baseline", "improve"], root=tmp, settings=settings,
                                     python="py", data=None, sets=["run.docker=false"], concurrency=3, stamp="S1")
        self.assertEqual(sorted(launched), sorted(
            ("toyknap", phase, f"S1/{name}", [f"run.track={name}"])
            for phase in ("baseline", "improve") for name in ("opus-author", "gpt-author")))
        for name in ("opus-author", "gpt-author"):  # each (problem, track) runs its phases in order, no barrier
            own = [p for _, p, rid, _ in launched if rid.endswith(name)]
            self.assertEqual(own, ["baseline", "improve"])
        self.assertEqual(crossed, [("toyknap", "S1", 4)])  # once, after both tracks ended
        self.assertEqual(set(summary["problems"][0]["tracks"]), {"opus-author", "gpt-author"})
        self.assertTrue((tmp / "runs" / "summary-S1-tracks.json").is_file())
        self.assertEqual(tracks.latest(tmp / "runs", "toyknap", ["opus-author", "gpt-author"]), "S1")


if __name__ == "__main__":
    unittest.main()
