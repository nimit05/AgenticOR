"""fora.llm asks again with a higher output cap when a claude-* reply stops at the cap without the answer
(22 December 2026 paired run: claude-opus-5-5 spent A2's whole 32000-token cap thinking and answered nothing,
nine builds in a row on Bodur, five minutes each; others were cut mid-program and needed fix rounds)."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import llm

CUT = {"finish_reason": "length", "completion_tokens": 32000}


class Post:
    """A fake _post: answers the listed (text, usage) pairs in order and records each request's cap and timeout."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.caps, self.timeouts = [], []

    def __call__(self, model, messages, reasoning, timeout, **kw):
        self.caps.append(kw.get("max_tokens"))
        self.timeouts.append(timeout)
        return self.answers.pop(0)


class AsksAgainWithAHigherCap(unittest.TestCase):
    def setUp(self):
        llm._cooldown.clear()
        llm.set_responder(None)
        self.sleeps = []
        patch = mock.patch.object(llm.time, "sleep", side_effect=self.sleeps.append)
        patch.start()
        self.addCleanup(patch.stop)
        folder = Path(tempfile.mkdtemp(prefix="fora-llm-cap-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        ledger = mock.patch.object(llm, "LEDGER", folder / "usage.jsonl")  # never the real state/usage.jsonl
        ledger.start()
        self.addCleanup(ledger.stop)

    def chat(self, post, model="claude-opus-5-5", **kw):
        with mock.patch.object(llm, "_post", post):
            return llm.chat("a2:build", [{"role": "user", "content": "x"}], models=[model], **kw)

    def test_an_empty_reply_at_the_cap_is_asked_again_with_twice_the_cap(self):
        post = Post(("", CUT), ("code", {"finish_reason": "stop"}))
        self.assertEqual(self.chat(post), ("code", "claude-opus-5-5"))
        self.assertEqual(post.caps, [llm.CLAUDE_MAX_TOKENS, 2 * llm.CLAUDE_MAX_TOKENS])
        self.assertEqual(self.sleeps, [])  # a different request, not a backoff

    def test_the_cap_grows_to_the_ceiling_and_the_timeout_with_it(self):
        post = Post(("", CUT), ("", CUT), ("code", {"finish_reason": "stop"}))
        self.chat(post, retries=0)  # escalation does not use up an attempt
        self.assertEqual(post.caps, [32_000, 64_000, 128_000])
        self.assertEqual(post.timeouts[:2], [900, 900])
        self.assertAlmostEqual(post.timeouts[2], 128_000 * llm.SECONDS_PER_OUTPUT_TOKEN)

    def test_the_deadline_still_bounds_the_timeout(self):
        post = Post(("", CUT), ("code", {"finish_reason": "stop"}))
        deadline = llm.time.time() + 300
        self.chat(post, deadline=deadline)
        self.assertLessEqual(max(post.timeouts), 301)

    def test_an_empty_reply_at_the_ceiling_is_an_ordinary_failure(self):
        post = Post(*[("", CUT)] * 6)
        with self.assertRaises(llm.LLMError) as caught:
            self.chat(post, retries=1)
        self.assertIn("empty reply", str(caught.exception))
        self.assertEqual(post.caps, [32_000, 64_000, 128_000, 128_000])

    def test_a_cut_reply_is_kept_unless_the_caller_needs_it_whole(self):
        post = Post(("partial", CUT))
        self.assertEqual(self.chat(post)[0], "partial")
        post = Post(("partial", CUT), ("whole program", {"finish_reason": "stop"}))
        self.assertEqual(self.chat(post, whole=True)[0], "whole program")
        self.assertEqual(post.caps, [32_000, 64_000])

    def test_a_cap_the_caller_set_is_left_alone(self):
        post = Post(("", CUT), ("", CUT), ("", CUT))
        with self.assertRaises(llm.LLMError):
            self.chat(post, max_tokens=500)
        self.assertEqual(post.caps, [500, 500, 500])

    def test_other_models_are_not_capped_but_a_cut_reply_is_never_whole(self):
        post = Post(("partial", CUT))
        self.assertEqual(self.chat(post, model="gpt-6.3-astra")[0], "partial")
        self.assertEqual(post.caps, [None])
        post = Post(("partial", CUT), ("whole program", {"finish_reason": "stop"}))
        self.assertEqual(self.chat(post, model="gpt-6.3-astra", whole=True)[0], "whole program")
        self.assertEqual(post.caps, [None, None])
        self.assertEqual(len(self.sleeps), 1)  # an ordinary retry: it used up an attempt

    def test_a_reply_cut_at_the_ceiling_is_never_returned_to_a_whole_caller(self):
        post = Post(*[("partial program", CUT)] * 4)
        with self.assertRaises(llm.LLMError) as caught:
            self.chat(post, whole=True, retries=1)
        self.assertIn("the caller needs the whole reply", str(caught.exception))
        self.assertEqual(post.caps, [32_000, 64_000, 128_000, 128_000])  # each try at the ceiling uses an attempt
        post = Post(("partial", CUT), ("partial", CUT), ("partial", CUT), ("whole program", {"finish_reason": "stop"}))
        self.assertEqual(self.chat(post, whole=True)[0], "whole program")

    def test_a_reply_cut_at_the_ceiling_is_kept_for_other_callers(self):
        post = Post(("", CUT), ("", CUT), ("partial", CUT))
        self.assertEqual(self.chat(post)[0], "partial")
        self.assertEqual(post.caps, [32_000, 64_000, 128_000])

    def test_the_cap_env_override_is_the_starting_cap(self):
        post = Post(("", CUT), ("code", {"finish_reason": "stop"}))
        with mock.patch.dict(llm.os.environ, {"FORA_CLAUDE_MAX_TOKENS": "40000"}):
            self.chat(post)
        self.assertEqual(post.caps, [40_000, 80_000])


class A2AsksForWholeReplies(unittest.TestCase):
    def test_context_ask_sets_whole_for_a2_only(self):
        from fora import types

        seen = {}

        def chat(role, messages, **kw):
            seen[role] = kw.get("whole")
            return "ok", "m"

        ctx = mock.MagicMock()
        ctx.settings.models.return_value = ["claude-opus-5-5"]
        ctx.budget.deadline = None
        with mock.patch.object(llm, "chat", chat):
            types.Context.ask(ctx, "a2:build", [])
            types.Context.ask(ctx, "a6", [])
        self.assertEqual(seen, {"a2:build": True, "a6": None})


if __name__ == "__main__":
    unittest.main()
