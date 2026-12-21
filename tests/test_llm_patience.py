"""fora.llm waits out rate limits and cooling logins instead of failing the call (21 December 2026 paired run:
the proxy answered 503 auth_unavailable for minutes while its Claude logins cooled down, and every stage that
called the model in that window failed after three attempts 5 and 10 s apart)."""
import io
import unittest
import urllib.error
from unittest import mock

from fora import llm

COOLING = (b'{"error":{"message":"auth_unavailable: no auth available (providers=claude, model=claude-opus-5-5; '
           b'last upstream error: rate_limit_error: This request would exceed your account\'s rate limit."}}')


def http(code: int, body: bytes = b"{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://proxy/v1/chat/completions", code, "error", {}, io.BytesIO(body))


class Script:
    """A responder that raises the listed errors in order, then answers."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = []

    def __call__(self, role, messages, model):
        self.calls.append(model)
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


class WaitsOutRateLimits(unittest.TestCase):
    def setUp(self):
        llm._cooldown.clear()
        self.addCleanup(llm.set_responder, None)
        self.addCleanup(llm._cooldown.clear)
        self.sleeps = []
        patch = mock.patch.object(llm.time, "sleep", side_effect=self.sleeps.append)
        patch.start()
        self.addCleanup(patch.stop)

    def ask(self, script, models=("claude-opus-5-5",), **kw):
        llm.set_responder(script)
        return llm.chat("a1:formulate", [{"role": "user", "content": "x"}], models=list(models), **kw)

    def test_a_cooling_login_is_waited_out_beyond_the_ordinary_retries(self):
        # five 503 auth_unavailable answers: more than retries=2 allows, all within the patience window
        script = Script(*[http(503, COOLING) for _ in range(5)])
        text, model = self.ask(script)
        self.assertEqual((text, model), ("ok", "claude-opus-5-5"))
        self.assertEqual(self.sleeps, [15.0, 30.0, 60.0, 120.0, 120.0])

    def test_a_proxy_stream_timeout_is_transient(self):
        script = Script(http(408, b'{"error":{"message":"stream error: stream disconnected"}}'))
        self.assertEqual(self.ask(script)[0], "ok")
        self.assertEqual(len(script.calls), 2)

    def test_patience_ends_and_the_call_fails(self):
        script = Script(*[http(503, COOLING) for _ in range(100)])
        with self.assertRaises(llm.LLMError):
            self.ask(script)
        self.assertLessEqual(sum(self.sleeps), llm.RATE_LIMIT_PATIENCE_S + 60 * 3)
        self.assertGreaterEqual(sum(self.sleeps), llm.RATE_LIMIT_PATIENCE_S)

    def test_never_waits_past_the_deadline(self):
        script = Script(*[http(503, COOLING) for _ in range(100)])
        now = [1000.0]
        with mock.patch.object(llm.time, "time", side_effect=lambda: now[0]), \
                mock.patch.object(llm.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            with self.assertRaises(llm.LLMError):
                self.ask(script, deadline=1100.0)
        self.assertLessEqual(now[0], 1100.0)

    def test_another_model_of_the_role_is_asked_at_once(self):
        script = Script(http(503, COOLING))
        text, model = self.ask(script, models=("gpt-6.3-astra", "gpt-6.2-sol"))
        self.assertEqual(model, "gpt-6.2-sol")
        self.assertEqual(self.sleeps, [])

    def test_an_ordinary_503_still_uses_the_ordinary_retries(self):
        script = Script(*[http(503, b'{"error":{"message":"upstream exploded"}}') for _ in range(5)])
        with self.assertRaises(llm.LLMError):
            self.ask(script)
        self.assertEqual(len(script.calls), 3)


if __name__ == "__main__":
    unittest.main()
