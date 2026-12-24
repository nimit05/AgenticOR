"""The combined mode's queue, pools, casting, stall rule and call accounting (fora.tasks)."""

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fora import combined, config, evolve_run, llm, tasks
from fora.tasks import Attempt, Cast, Pools, Queue
from fora.types import BudgetExceeded
from tests.support import ROOT, make_ctx

OPUS, GPT = (config.PAIRED[s] for s in config.SIDES)
A, B = "a" * 64, "b" * 64
JOB = dict(problem="toy", kind="build", role="a2", strategy="exact", writer="opus", required_version=1,
           expected="a solver", parents=[A])


def in_process(code: str, folder: Path) -> subprocess.Popen:
    """Python code in another process that imports this worktree (argv[1]: `folder`); it has started when this returns
    and runs once told to go()."""
    code = "import sys\nfrom fora import combined, tasks\nprint('up', flush=True); sys.stdin.readline()\n" + code
    child = subprocess.Popen([sys.executable, "-c", code, str(folder)], cwd=ROOT, text=True, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE)
    child.stdout.readline()
    return child


def go(*children) -> None:
    for child in children:
        child.stdin.write("\n")
        child.stdin.flush()


def limited(*_):
    raise urllib.error.HTTPError("http://x", 401, "no login", {}, None)


class Folder(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(llm.set_responder, None)
        self.dir = Path(self._tmp.name)

    def cast(self, **values) -> Cast:
        return Cast(config.load(overrides={"combined": {"enabled": True} | values}), self.dir)


class QueueTest(Folder):
    def setUp(self):
        super().setUp()
        self.queue = Queue(self.dir)

    def status(self, task):
        return self.queue.board().entries[task.id].status

    def test_a_task_is_declared_run_and_committed(self):
        added = self.queue.add(**JOB, inputs=["public"], pool="build", deadline=time.time() + 60)
        self.assertEqual((added.reviewer, added.side, added.parents), ("gpt", "opus", (A,)))
        self.assertEqual(self.queue.take(), added)
        self.queue.commit(added, result={"sha256": B}, parents=[A], required_version=1)
        entry = Queue(self.dir).board().entries[added.id]  # another reader sees the same record
        self.assertEqual((entry.task, entry.status, entry.result), (added, tasks.DONE, {"sha256": B}))
        self.assertIsNone(self.queue.take())
        with self.assertRaises(tasks.Stale):  # once
            self.queue.commit(added, result={}, parents=[A], required_version=1)

    def test_a_result_against_a_moved_parent_or_required_list_is_stale(self):
        for now in ({"parents": [B], "required_version": 1}, {"parents": [A], "required_version": 2},
                    {"parents": [], "required_version": 1}):
            with self.subTest(now):
                task = self.queue.add(**JOB)
                self.queue.take()
                with self.assertRaises(tasks.Stale):
                    self.queue.commit(task, result={"draft": 1}, **now)
                self.assertEqual(self.status(task), tasks.STALE)
                again = self.queue.reissue(task, "rebase", **now)
                self.assertEqual((again.replaces, again.parents, again.required_version, again.strategy),
                                 (task.id, tuple(now["parents"]), now["required_version"], "exact"))
                old = self.queue.board().entries[task.id]
                self.assertEqual((old.status, old.replaced_by, old.result), (tasks.STALE, again.id, {"draft": 1}))
                with self.assertRaises(ValueError):  # one successor
                    self.queue.reissue(task, "rebase")
                self.assertEqual(self.queue.take(), again)

    def test_threads_and_processes_never_take_a_task_twice(self):
        for _ in range(40):
            self.queue.add(**JOB)
        code = ("q = tasks.Queue(sys.argv[1])\n"
                "while (t := q.take()): print(t.id, flush=True)")
        others = [in_process(code, self.dir) for _ in range(2)]

        def drain(_):
            found = []
            while task := Queue(self.dir).take():
                found.append(task.id)
            return found

        go(*others)
        with ThreadPoolExecutor(4) as pool:
            taken = [i for found in pool.map(drain, range(4)) for i in found]
        for other in others:
            taken += other.communicate(timeout=30)[0].split()
        self.assertEqual(sorted(taken), [f"t{n:04d}" for n in range(1, 41)])

    def test_a_killed_process_leaves_its_task_to_be_reopened_once(self):
        self.queue.add(**JOB)
        code = "t = tasks.Queue(sys.argv[1]).take(); print(t.id, flush=True); import time; time.sleep(60)"

        def killed():
            child = in_process(code, self.dir)
            go(child)
            child.stdout.readline()
            child.kill()
            child.communicate()

        killed()
        self.assertIsNone(self.queue.take())
        self.assertEqual([t.id for t in self.queue.recover()], ["t0001"])
        self.assertEqual(self.queue.recover(), [])
        self.assertEqual(self.queue.board().entries["t0001"].reopened, 1)
        killed()
        self.assertEqual(self.queue.recover(), [])
        entry = self.queue.board().entries["t0001"]
        self.assertEqual((entry.status, entry.cause), (tasks.FAILED, "interrupted"))

    def test_the_process_a_task_was_reopened_from_can_no_longer_commit(self):
        self.queue.add(**JOB)
        with mock.patch.object(tasks, "_owner", return_value="1-earlier"):
            task = self.queue.take()
        self.queue.recover()
        self.queue.take()
        with mock.patch.object(tasks, "_owner", return_value="1-earlier"), self.assertRaises(tasks.Stale):
            self.queue.commit(task, result={}, parents=[A], required_version=1)
        self.assertEqual(self.queue.recover(), [])  # this process's own running task stays
        self.queue.commit(task, result={}, parents=[A], required_version=1)

    def test_reviews_come_first_and_an_expired_task_is_closed(self):
        late = self.queue.add(**JOB | {"deadline": time.time() - 1})
        self.queue.add(**JOB)
        review = self.queue.add(**JOB | {"kind": tasks.REVIEW})
        self.assertEqual((review.writer, review.side), ("opus", "gpt"))
        self.assertEqual(self.queue.take(), review)
        self.queue.take()
        self.assertEqual(self.queue.board().entries[late.id].cause, "deadline")

    def test_a_damaged_journal_is_refused(self):
        self.queue.add(**JOB)
        path = self.dir / tasks.TASKS
        good = path.read_bytes()
        row = json.loads(good)
        for bad in (good[:-1], good[:20], b"{}\n", good + good, b"[]\n", b"",
                    good + json.dumps({"seq": 2, "event": "commit", "id": "t0009", "result": {}}).encode() + b"\n",
                    json.dumps(row | {"event": "other"}).encode() + b"\n"):
            with self.subTest(bad[:60]):
                path.write_bytes(bad)
                with self.assertRaises(tasks.Damaged):
                    self.queue.take()
                self.assertEqual(path.read_bytes(), bad)

    def test_a_failed_write_leaves_the_journal_whole(self):
        self.queue.add(**JOB)
        with mock.patch.object(tasks.os, "fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.queue.add(**JOB)
        self.assertEqual(self.queue.add(**JOB).id, "t0002")


class PoolsTest(Folder):
    def pools(self) -> Pools:
        return Pools(self.dir, combined.Policy())

    def test_borrowing(self):
        table = {
            ("build", False): ("build", "flexible", "alternative", "integrate"), ("build", True): ("build", "flexible"),
            ("alternative", False): ("alternative",), ("alternative", True): ("alternative", "build", "flexible"),
            ("integrate", False): ("integrate",), ("integrate", True): ("integrate", "build", "flexible"),
        }
        for (purpose, feasible), order in table.items():
            self.assertEqual(tasks.pool_order(purpose, feasible), order)
        with self.assertRaises(ValueError):
            tasks.pool_order("flexible", True)

    def test_feasibility_takes_every_pool_until_a_baseline_exists(self):
        pools = self.pools()
        self.assertEqual((pools.left("build"), pools.left("integrate")), (32, 8))
        charged = [pools.charge("build") for _ in range(20)]
        self.assertEqual([charged.count(p) for p in combined.A2_POOLS], [12, 4, 0, 4])
        pools.baseline(True, "C2 passed")
        self.assertEqual((self.pools().left("build"), self.pools().left("integrate")), (0, 8))
        with self.assertRaises(BudgetExceeded):
            pools.charge("build")
        pools.baseline(False, "a blocker defeats it")
        self.assertEqual(pools.left("build"), 12)

    def test_unused_build_calls_serve_optional_work_before_the_flexible_ones(self):
        pools = self.pools()
        pools.baseline(True, "C2 passed")
        charged = [pools.charge("alternative") for _ in range(24)]
        self.assertEqual(charged, ["alternative"] * 8 + ["build"] * 12 + ["flexible"] * 4)

    def test_threads_and_processes_never_charge_above_the_total(self):
        code = ("p = tasks.Pools(sys.argv[1], combined.Policy()); n = 0\n"
                "try:\n    while True: p.charge('build'); n += 1\nexcept tasks.BudgetExceeded: print(n)")
        others = [in_process(code, self.dir) for _ in range(2)]

        def drain(_):
            pools, n = self.pools(), 0
            try:
                while True:
                    pools.charge("build")
                    n += 1
            except BudgetExceeded:
                return n

        go(*others)
        with ThreadPoolExecutor(4) as pool:
            total = sum(pool.map(drain, range(4)))
        total += sum(int(other.communicate(timeout=30)[0]) for other in others)
        self.assertEqual(total, 32)
        self.assertEqual(self.pools().summary()["charged"], combined.A2_POOLS)

    def test_refunds_are_bounded_and_given_once_per_call(self):
        pools = self.pools()
        for n in range(tasks.REFUNDS + 2):
            pools.charge("build", call=f"c{n}")
        granted = [pools.refund("a2:build", f"c{n}", "503") for n in range(tasks.REFUNDS + 2)]
        self.assertEqual(granted, [True] * tasks.REFUNDS + [False] * 2)
        self.assertFalse(pools.refund("a2", "c0", "again"))
        summary = self.pools().summary()
        self.assertEqual((summary["charged"]["build"], summary["refunded"], summary["refund_refused"]),
                         (2, {"a2": tasks.REFUNDS}, {"a2": 2}))
        self.assertTrue(pools.refund("a5", "other", "503"))  # each role has its own bound

    def test_another_policy_or_a_damaged_ledger_is_refused(self):
        self.pools().charge("build")
        with self.assertRaises(tasks.Damaged):
            Pools(self.dir, combined.Policy(a2_pools=combined.A2_POOLS | {"build": 13})).left("build")
        with (self.dir / tasks.POOLS).open("a") as handle:
            handle.write('{"seq": 3, "ev')
        with self.assertRaises(tasks.Damaged):
            self.pools().charge("build")

    def test_ceilings_are_the_two_tracks_together(self):
        self.assertEqual(tasks.ceilings(config.load()), {"a1": 20, "a2": 32, "a3": 80, "a4": 60, "a5": 60, "a6": 16,
                                                        "generator": 12, "literature": 8, "audit": 4})


class CastTest(Folder):
    def test_writers_alternate_by_role_and_a3_and_a4_start_apart(self):
        cast = self.cast()
        self.assertEqual([cast.writer(r) for r in ("a1", "a2", "a3", "a4")], ["opus", "gpt", "opus", "gpt"])
        cast.queue.add(**JOB | {"writer": "gpt"})
        self.assertEqual(self.cast().writer("a2"), "opus")
        self.assertEqual(cast.writer("a2", prefer="gpt"), "gpt")
        self.assertEqual(cast.writer("a2", prefer="gpt", avoid=["gpt"]), "opus")

    def test_an_outage_prefers_the_available_side_and_survives_a_restart(self):
        self.cast().outage("opus", time.time() + 60, "503")
        cast = self.cast()
        self.assertFalse(cast.available("opus"))
        self.assertEqual(cast.writer("a1", prefer="opus"), "gpt")
        self.assertEqual(cast.writer("a1", avoid=["gpt"]), "gpt")  # no choice: the caller changes the strategy
        cast.outage("gpt", time.time() + 30)
        with self.assertRaises(tasks.NoWriter) as caught:
            cast.writer("a1")
        self.assertLess(caught.exception.until, time.time() + 31)
        cast.answered("opus")
        self.assertTrue(cast.available("opus"))
        cast.outage("gpt", time.time() - 1)  # an earlier end never shortens a recorded outage
        self.assertFalse(cast.available("gpt"))

    def test_writing_is_handed_over_and_reviews_wait_bounded_and_come_first(self):
        cast = self.cast()
        write = cast.queue.add(**JOB)
        stalled = cast.queue.add(**JOB | {"avoid": ["gpt"]})
        checks = cast.queue.add(**JOB | {"role": "a5", "kind": "verify"})
        review = cast.queue.add(**JOB | {"writer": "gpt", "kind": tasks.REVIEW})
        cast.outage("opus", time.time() + 60)
        moved, = cast.hand_over()
        self.assertEqual((moved.replaces, moved.writer, moved.reviewer), (write.id, "gpt", "opus"))
        self.assertEqual({t.id for t in cast.queue.open()}, {stalled.id, checks.id, review.id, moved.id})
        self.assertEqual(cast.hand_over(), [])
        self.assertEqual(cast.pending, [review])
        self.assertEqual(cast.queue.take(cast.ready), moved)  # one review waits, this draft will be the second
        cast.queue.add(**JOB | {"writer": "gpt"})
        self.assertIsNone(cast.queue.take(cast.ready))  # pending_reviews = 2
        cast.queue.commit(moved, result={}, parents=[A], required_version=1)
        second = cast.queue.add(**JOB | {"writer": "gpt", "kind": tasks.REVIEW})
        self.assertIsNone(cast.queue.take(cast.ready))
        cast.answered("opus")
        self.assertEqual([cast.queue.take(cast.ready) for _ in range(2)], [review, second])
        self.assertEqual(cast.pending, [])

    def test_two_threads_with_different_sides_get_the_right_models(self):
        both = threading.Barrier(2)

        def responder(role, messages, model):
            if role == "a3":
                both.wait(10)
            return f"{role} {messages[0]['content']} {model}"

        ctx = make_ctx(responder, tmp=self.dir)
        cast = self.cast()

        def job(side):
            mine = cast.context(ctx, side)
            replies = [mine.ask(role, [{"role": "user", "content": side}]) for role in ("a3", "a5:c3", "audit")]
            return mine, replies

        with ThreadPoolExecutor(2) as pool:
            (opus, by_opus), (gpt, by_gpt) = pool.map(job, config.SIDES)
        self.assertEqual(by_opus, [f"a3 opus {OPUS}", f"a5:c3 opus {GPT}", f"audit opus {OPUS}"])
        self.assertEqual(by_gpt, [f"a3 gpt {GPT}", f"a5:c3 gpt {OPUS}", f"audit gpt {GPT}"])
        self.assertEqual(ctx.budget.used, {"a3": 2, "a5": 2, "audit": 2})  # one shared budget
        found = tasks.answers(self.dir, opus.calls)
        self.assertEqual([found[c]["answered"] for c in opus.calls], [OPUS, GPT, OPUS])
        self.assertEqual([found[c]["side"] for c in opus.calls], ["opus", "gpt", "opus"])
        self.assertFalse(set(opus.calls) & set(gpt.calls))
        self.assertEqual(tasks.answers(self.dir, ["unknown"]), {})
        self.assertEqual(ctx.settings.models("a3"), config.load().models("a3"))  # the shared context keeps its own

    def test_a_job_has_its_own_deadline_and_pool(self):
        ctx = make_ctx(lambda *_: "x = 1", tmp=self.dir, calls={"a2": 1})
        ctx.budget.deadline = time.time() + 600
        cast = self.cast()
        task = cast.queue.add(**JOB | {"deadline": time.time() + 60, "pool": "integrate"})
        job = cast.context(ctx, "opus", task=task)
        self.assertEqual((job.budget.deadline, job.budget.left("a2")), (task.deadline, 8))
        job.budget.deadline = time.time() + 5
        self.assertGreater(ctx.budget.remaining_s(), 500)
        for _ in range(2):  # the pools decide, not the role's budget, which only counts
            job.ask("a2:integrate", [])
        self.assertEqual((cast.pools.summary()["charged"]["integrate"], ctx.budget.used["a2"]), (2, 2))
        row = json.loads((self.dir / tasks.POOLS).read_text().splitlines()[-1])
        self.assertEqual((row["task"], row["side"], row["call"]), (task.id, "opus", job.calls[-1]))
        chain = cast.context(ctx, "opus")  # outside the pools: the guaranteed chain's extra calls
        with self.assertRaises(BudgetExceeded):
            chain.ask("a2", [])
        ctx.budget.calls["a2"] = 3
        chain.ask("a2", [])
        self.assertEqual(cast.pools.summary()["charged"]["integrate"], 2)
        job.budget.deadline = time.time() - 1
        with self.assertRaises(BudgetExceeded):
            job.ask("a2", [])
        self.assertEqual(cast.pools.summary()["charged"]["integrate"], 2)

    def test_an_unanswered_call_marks_the_side_out_and_is_refunded_a_useless_reply_is_not(self):
        ctx = make_ctx(limited, tmp=self.dir)
        cast = self.cast()
        job = cast.context(ctx, "gpt", pool="build")
        with self.assertRaises(llm.LLMError):
            job.ask("a2:build", [])
        self.assertEqual((cast.available("gpt"), cast.available("opus")), (False, True))
        self.assertEqual((ctx.budget.used["a2"], cast.pools.left("build"), job.calls), (0, 32, []))
        with self.assertRaises(llm.LLMError):
            job.ask("a5:c2", [])  # the opposite side's model
        self.assertFalse(cast.available("opus"))
        self.assertEqual(cast.pools.summary()["refunded"], {"a2": 1, "a5": 1})
        llm.set_responder(lambda *_: "x = 1")
        job.ask("a2:build", [])
        self.assertTrue(cast.available("gpt"))
        llm.set_responder(lambda *_: "")
        with mock.patch.object(llm.time, "sleep"), self.assertRaises(llm.LLMError):
            job.ask("a2:build", [])
        self.assertTrue(cast.available("gpt"))
        self.assertEqual((ctx.budget.used["a2"], cast.pools.left("build")), (2, 30))

    def test_an_outage_cannot_loop(self):
        ctx = make_ctx(limited, tmp=self.dir)
        job = self.cast(a2_pools={"build": 2, "alternative": 0, "integrate": 0, "flexible": 1}).context(
            ctx, "opus", pool="build")
        attempts = 0
        while True:
            attempts += 1
            try:
                job.ask("a2", [])
            except llm.LLMError:
                continue
            except BudgetExceeded:
                break
        self.assertEqual(attempts, tasks.REFUNDS + 3 + 1)

    def test_resume_counts_the_ledgers_calls_and_reopens_tasks(self):
        cast = self.cast()
        for _ in range(3):
            cast.pools.charge("build")
        cast.queue.add(**JOB)
        with mock.patch.object(tasks, "_owner", return_value="1-earlier"):
            cast.queue.take()
        budget = make_ctx(tmp=self.dir).budget
        self.assertEqual([t.id for t in self.cast().resume(budget)], ["t0001"])
        self.assertEqual(budget.used["a2"], 3)

    def test_a_restart_counts_every_recorded_call_of_every_role_once(self):
        """state.json is saved less often than calls are made: a kill in between must not grant them again."""
        ctx = make_ctx(lambda *_: "yes", tmp=self.dir / combined.TEAM)
        cast = Cast(ctx.settings, ctx.run_dir)
        job = cast.context(ctx, "opus")
        for role in ("a1", "a3", "a3", "a5:c2"):
            job.ask(role, [])
        llm.chat("a3", [], models=[OPUS], record=ctx.record, tags=job.tags)  # a search worker's, not settled yet
        llm.set_responder(limited)
        with self.assertRaises(llm.LLMError):
            job.ask("a3", [])  # refunded: the ledger says so
        llm.set_responder(lambda *_: "yes")
        session = self.dir / combined.VERIFIERS["opus"] / "calls.jsonl"
        llm.chat("a5:verifier", [], models=[OPUS], tags={}, record=session)
        cast.pools.charge("build")  # on disk before the request was sent
        for saved in ({}, {"a3": 1}):
            with self.subTest(saved=saved):
                budget = make_ctx(tmp=self.dir / "x", calls={"a3": 3}).budget
                budget.used = dict(saved)
                for _ in range(2):
                    Cast(ctx.settings, ctx.run_dir).resume(budget)
                    self.assertEqual(budget.used, {"a1": 1, "a2": 1, "a3": 3, "a5": 2})
                self.assertEqual(budget.left("a3"), 0)

    def test_a_restart_keeps_the_calls_that_a3_took_over_from_a4(self):
        budget = make_ctx(tmp=self.dir, calls={"a3": 4, "a4": 4}).budget
        budget.used = {"a3": 6}
        for _ in range(2):
            self.cast().resume(budget)
            self.assertEqual((budget.calls, budget.left("a3"), budget.left("a4")), ({"a3": 6, "a4": 2}, 0, 2))

    def test_a_journal_emptied_between_phases_is_refused(self):
        ctx = make_ctx(lambda *_: "x = 1", tmp=self.dir)
        cast = self.cast()
        cast.context(ctx, "opus", task=cast.queue.add(**JOB | {"pool": "build"})).ask("a2", [])
        self.assertEqual(self.cast().resume(ctx.budget), [])
        for name in (tasks.TASKS, tasks.POOLS):
            kept = (self.dir / name).read_bytes()
            (self.dir / name).write_bytes(b"")
            with self.subTest(name), self.assertRaises(tasks.Damaged):
                self.cast().resume(ctx.budget)
            (self.dir / name).write_bytes(kept)

    def test_a_search_worker_is_tagged_and_its_unanswered_calls_settled(self):
        ctx = make_ctx(tmp=self.dir)
        cast = self.cast()
        job = cast.context(ctx, "opus", task=cast.queue.add(**JOB | {"role": "a3"}))
        spec = {"out": str(self.dir / "out"), "role": "a3", "screen": {}, "seed_program": "x = 0"}

        class Worker:
            """Stands in for the worker process: one answered call, then one that got no reply."""

            pid, returncode = 0, 0

            def __init__(self, command, **_):
                written = json.loads(Path(command[-1]).read_text())
                for responder in (lambda *_: "x = 1", limited):
                    llm.set_responder(responder)
                    try:
                        llm.chat("a3", [], models=[OPUS], record=ctx.record, tags=written["tags"])
                    except llm.LLMError:
                        pass

            def wait(self, timeout=None):
                return 0

            poll = wait

        with mock.patch.object(evolve_run.subprocess, "Popen", Worker), \
                mock.patch.object(evolve_run.evolve_store, "calls_made", return_value=2):
            evolve_run.run_job(spec, job, timeout=60)
        self.assertEqual((ctx.budget.used["a3"], len(job.calls), cast.available("opus")), (1, 1, False))
        self.assertEqual(tasks.answers(self.dir, job.calls)[job.calls[0]]["task"], job.task)


class StallTest(unittest.TestCase):
    def attempt(self, writer, *failures, strategy="alns", progress=False):
        return Attempt(writer, strategy, frozenset(failures), progress)

    def test_the_rule(self):
        one, other = (A, "infeasible"), (B, "infeasible")
        opus, gpt = self.attempt("opus", one), self.attempt("gpt", one)
        for name, attempts, switch in (
                ("one occurrence", [opus], None),
                ("two by one writer", [opus, opus], "writer"),
                ("the new writer gets as many tries", [opus, opus, gpt], None),
                ("both writers stalled", [opus, opus, gpt, gpt], "strategy"),
                ("both writers once each", [opus, gpt], "strategy"),
                ("another case", [opus, self.attempt("opus", other)], None),
                ("another failure class", [opus, self.attempt("opus", (A, "timeout"))], None),
                ("not consecutive", [opus, self.attempt("opus", other), opus], "writer"),
                ("progress between", [opus, self.attempt("opus", one, progress=True)], None),
                ("a new strategy", [opus, self.attempt("opus", one, strategy="exact")], None),
                ("resolved since", [opus, opus, self.attempt("gpt")], None)):
            with self.subTest(name):
                found = tasks.stall(attempts, 2)
                self.assertEqual(found and found.switch, switch)
        self.assertEqual(tasks.stall([opus, opus], 2).avoid, ("opus",))
        self.assertIsNone(tasks.stall([opus, opus], 3))

    def test_what_is_not_the_solvers_failure_never_counts(self):
        for status in ("checker_error", "host_slept", "outage", "not_run", "verifier_defect"):
            self.assertIsNone(tasks.stall([self.attempt("opus", (A, status))] * 3, 2), status)


class RecordTest(Folder):
    def test_rows_without_tags_are_unchanged(self):
        llm.set_responder(lambda *_: "yes")
        llm.chat("a1", [], models=[OPUS], record=self.dir / "calls.jsonl")
        self.assertEqual(set(json.loads((self.dir / "calls.jsonl").read_text())),
                         {"time", "role", "model", "messages", "max_tokens", "reply", "usage", "seconds", "answered"})

    def test_accounting_per_role_and_side(self):
        replies = iter([TimeoutError("slow"), ("", {"completion_tokens": 7}), ("yes", {"prompt_tokens": 3,
                                                                                    "completion_tokens": 5}), "yes"])

        def responder(*_):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        ctx = make_ctx(responder, tmp=self.dir)
        cast = self.cast()
        cast.pools.charge("build")  # the pools' ledger is no call record
        job = cast.context(ctx, "opus")
        with mock.patch.object(llm.time, "sleep"):
            job.ask("a1", [])
        job.ask("a5:c0", [])
        table = tasks.accounting(self.dir, ctx.settings)["roles"]
        self.assertEqual({r: list(sides) for r, sides in table.items()}, {"a1": ["opus"], "a5": ["gpt"]})
        row = table["a1"]["opus"]
        self.assertEqual({k: row[k] for k in row if not k.endswith("_s")},
                         {"requests": 3, "answers": 1, "rejected": 1, "unanswered": 1, "retries": 2, "prompt_tokens": 3,
                          "completion_tokens": 12})
        with (self.dir / "calls.jsonl").open("a") as handle:
            handle.write("{torn\n")
        self.assertEqual(tasks.accounting(self.dir, ctx.settings), {"roles": table, "unreadable": 1})

    def test_an_outage_is_only_what_the_provider_never_answered(self):
        def code(n):
            error = urllib.error.HTTPError("http://x", n, "", {}, None)
            self.addCleanup(error.close)
            return error

        for error, silent in ((code(429), True), (code(503), True), (code(401), True), (code(400), False),
                              (TimeoutError(), True), (urllib.error.URLError("refused"), True),
                              (KeyError("choices"), False), (json.JSONDecodeError("", "", 0), False),
                              (llm.LLMError("empty reply"), False)):
            with self.subTest(repr(error)):
                self.assertEqual(llm._silent(error), silent)
        with self.assertRaises(llm.LLMError) as caught:  # nothing was sent: no evidence about the provider
            llm.chat("a1", [], models=[OPUS], deadline=time.time() - 1)
        self.assertFalse(caught.exception.outage)


if __name__ == "__main__":
    unittest.main()
