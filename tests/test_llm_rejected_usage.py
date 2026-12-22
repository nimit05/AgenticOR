"""fora.llm keeps the usage of a response it rejects (22 December 2026 review: responses cut at the output cap, 39 of
them and 1,312,000 completion tokens in the paired runs of 21 and 22 December, were missing from the usage totals
because their call rows kept only the error). Their tokens count in every token total; they never count as answers."""
import io
import json
import shutil
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from fora import coordinator, llm, paired, run, tracks

OPUS = "claude-opus-5-5"
CUT = {"finish_reason": "length", "prompt_tokens": 1000, "completion_tokens": 32000, "total_tokens": 33000}
CUT_64 = {"finish_reason": "length", "prompt_tokens": 1000, "completion_tokens": 64000, "total_tokens": 65000}
DONE = {"finish_reason": "stop", "prompt_tokens": 1000, "completion_tokens": 5000, "total_tokens": 6000,
        "answered_model": OPUS}


class Post:
    """A fake _post: answers (text, usage) pairs, or raises exceptions, in order."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def __call__(self, model, messages, reasoning, timeout, **kw):
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


class Base(unittest.TestCase):
    def setUp(self):
        llm._cooldown.clear()
        llm.set_responder(None)
        self.addCleanup(llm._cooldown.clear)
        self.folder = Path(tempfile.mkdtemp(prefix="fora-llm-rejected-"))
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.record = self.folder / "run" / "calls.jsonl"
        self.ledger = self.folder / "state" / "usage.jsonl"
        for patch in (mock.patch.object(llm, "LEDGER", self.ledger),  # never the real state/usage.jsonl
                      mock.patch.object(llm.time, "sleep")):
            patch.start()
            self.addCleanup(patch.stop)

    def chat(self, post, role="a2:build", model=OPUS, **kw):
        with mock.patch.object(llm, "_post", post):
            return llm.chat(role, [{"role": "user", "content": "x"}], models=[model], record=self.record, **kw)


class RejectedResponsesKeepTheirUsage(Base):
    def test_a_reply_cut_at_the_cap_keeps_its_usage_in_the_record_and_the_ledger(self):
        self.assertEqual(self.chat(Post(("partial", CUT), ("code", DONE)), whole=True)[0], "code")
        cut, answered = rows(self.record)
        self.assertEqual(cut["usage"], CUT)
        self.assertIn("output cap", cut["rejected"])
        self.assertTrue(cut["truncated"])
        self.assertIn("error", cut)  # a failed call: counts of answered calls leave it out
        self.assertNotIn("answered", cut)
        self.assertNotIn("reply", cut)
        self.assertNotIn("truncated", answered)
        ledger = rows(self.ledger)
        self.assertEqual([r.get("rejected") is not None for r in ledger], [True, False])
        self.assertEqual(sum(r["usage"]["completion_tokens"] for r in ledger), 37000)  # every token spent
        self.assertEqual((ledger[0]["truncated"], ledger[1]["answered"]), (True, OPUS))
        self.assertEqual(ledger[0]["record"], str(self.record))

    def test_an_empty_or_too_large_reply_keeps_its_usage(self):
        stop = {"finish_reason": "stop", "completion_tokens": 7}
        self.chat(Post(("  ", stop), ("x" * (llm.MAX_REPLY_BYTES + 1), stop), ("code", DONE)))
        empty, large, _ = rows(self.record)
        self.assertEqual((empty["rejected"], empty["usage"]), ("empty reply", stop))
        self.assertEqual((large["rejected"], large["usage"]), ("reply too large", stop))
        self.assertNotIn("truncated", empty)
        self.assertEqual(len(rows(self.ledger)), 3)

    def test_a_failure_without_a_response_records_no_usage(self):
        refused = urllib.error.HTTPError("http://proxy", 500, "error", {}, io.BytesIO(b"{}"))
        self.chat(Post(refused, TimeoutError("timed out"), ("code", DONE)))
        failed = rows(self.record)[:2]
        self.assertTrue(all("error" in r and "usage" not in r and "rejected" not in r for r in failed))
        self.assertEqual(len(rows(self.ledger)), 1)  # only the answer reached the ledger

    def test_a_cut_reply_a_caller_keeps_is_marked_truncated(self):
        self.assertEqual(self.chat(Post(("partial", CUT)), role="a6")[0], "partial")
        (row,) = rows(self.record)
        self.assertEqual((row["reply"], row["truncated"], row["answered"]), ("partial", True, OPUS))
        self.assertNotIn("error", row)
        self.assertTrue(rows(self.ledger)[0]["truncated"])

    def test_a_cut_reply_at_the_ceiling_is_a_rejected_attempt_for_a_whole_caller(self):
        ceiling = CUT | {"completion_tokens": 128000}
        with self.assertRaises(llm.LLMError):
            self.chat(Post(("p", CUT), ("p", CUT_64), ("p", ceiling), ("p", ceiling)), whole=True, retries=1)
        found = rows(self.record)
        self.assertEqual([r["max_tokens"] for r in found], [32_000, 64_000, 128_000, 128_000])
        self.assertTrue(all(r["truncated"] and r["rejected"] and "reply" not in r for r in found))
        self.assertEqual(sum(r["usage"]["completion_tokens"] for r in rows(self.ledger)), 352000)

    def test_test_responder_calls_stay_out_of_the_ledger(self):
        llm.set_responder(lambda role, messages, model: ("", CUT))
        self.addCleanup(llm.set_responder, None)
        with self.assertRaises(llm.LLMError):
            llm.chat("a6", [], models=["gpt-6.3-astra"], record=self.record, retries=0)
        self.assertEqual(rows(self.record)[0]["usage"], CUT)
        self.assertFalse(self.ledger.exists())


class ConsumersCountTokensNotAnswers(Base):
    """Token totals count a rejected response; counts of answered calls and answering models do not."""

    def setUp(self):
        super().setUp()
        self.chat(Post(("", CUT), ("partial", CUT_64), ("code", DONE)), whole=True)
        with self.assertRaises(llm.LLMError):  # a role whose only response was rejected
            self.chat(Post(("", {"finish_reason": "stop", "completion_tokens": 9, "total_tokens": 9})),
                      role="a5:release", model="gpt-6.3-astra", retries=0)
        self.run_dir = self.record.parent

    def test_token_totals_count_rejected_responses(self):
        a2 = run.usage(self.run_dir)["a2"]
        self.assertEqual((a2["calls"], a2["errors"], a2["rejected"]), (1, 2, 2))
        self.assertEqual(a2["completion_tokens"], 32000 + 64000 + 5000)
        self.assertEqual(a2["total_tokens"], 33000 + 65000 + 6000)
        a5 = run.usage(self.run_dir)["a5"]
        self.assertEqual((a5["calls"], a5["rejected"], a5["total_tokens"]), (0, 1, 9))
        by_model = tracks.usage_by_model(self.run_dir)
        self.assertEqual((by_model[OPUS]["calls"], by_model[OPUS]["errors"], by_model[OPUS]["rejected"]), (1, 2, 2))
        self.assertEqual(by_model[OPUS]["total_tokens"], 104000)
        self.assertEqual(by_model["gpt-6.3-astra"]["calls"], 0)

    def test_a_plain_failure_adds_no_rejected_count(self):
        refused = urllib.error.HTTPError("http://proxy", 400, "error", {}, io.BytesIO(b"{}"))
        with self.assertRaises(llm.LLMError):
            self.chat(Post(refused), role="a1")
        self.assertEqual(run.usage(self.run_dir)["a1"], {"calls": 0, "errors": 1, "prompt_tokens": 0,
                                                         "completion_tokens": 0, "total_tokens": 0})

    def test_answer_counts_leave_rejected_responses_out(self):
        self.assertEqual(paired.answered_models(self.run_dir), {OPUS: {OPUS: 1}})
        self.assertEqual(paired._calls_by_role(self.run_dir), {"a2": 1})
        self.assertEqual(tracks.models_used(self.run_dir, ["a2"]), [OPUS])
        self.assertEqual(tracks.models_used(self.run_dir, ["a5"]), [])  # a rejected reviewer reply is no review
        self.assertEqual(coordinator.role_models(self.run_dir, "a5:release", since=0.0), [])
        self.assertEqual(coordinator.role_models(self.run_dir, "a2:build", since=0.0), [OPUS])


if __name__ == "__main__":
    unittest.main()
