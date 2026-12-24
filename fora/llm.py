"""Model access through the local OpenAI-compatible proxy. Standard library only (also used by the
OpenEvolve workers on Python 3.12). Owner: lead.

Endpoint: FORA_LLM_BASE (default http://127.0.0.1:8317/v1); key: FORA_LLM_KEY (never written to files).
Every request is appended to the run's calls.jsonl; every response that arrived is also appended to the shared usage
ledger (state/usage.jsonl). Tests replace the network with set_responder() (their calls stay out of the ledger).

Every answered call records the model the endpoint says answered ("answered", from the reply's `model`), so a
review binding can see an alias or a server-side fallback (fora.tracks.binding_models).

Rejected responses: a response that arrived but is not an answer (an empty reply, one too large, one cut at the
output cap when the caller needs it whole) is a failed call like any other: its row carries "error", and no
"answered" or "reply", so counts of answered calls (rows without "error": fora.paired.answered_models and
_calls_by_role, fora.tracks.models_used, fora.coordinator.role_models) leave it out. Its tokens were spent all the
same, so the row (and its ledger row) also carries the response's "usage" and "rejected" (why); token totals
(fora.run.usage, fora.tracks.usage_by_model) count them. A reply that stopped at an output cap (finish_reason
"length") is marked "truncated": true, answered or rejected. (22 December 2026: 39 responses cut at the cap, 1,312,000
completion tokens, were missing from the usage totals because their rows kept only the error.)

Fallback: each model of a role's list is retried with backoff, then the next is tried. A 429 starts a
per-process cool-down from its Retry-After (a cooling model goes last in later calls; a wait over
RATE_LIMIT_WAIT_S moves to the next model at once). claude-* requests carry an explicit output cap.

Rate limits are waited out, not failed: a rate-limited or temporarily unauthenticated endpoint (429, 529, or a 503
whose body says rate limit, auth unavailable or overloaded, as the proxy answers while its logins cool down) moves
to the role's next model when one is not cooling down, else the call waits (RATE_LIMIT_PAUSES_S, growing) for up to
RATE_LIMIT_PATIENCE_S in all before the failure counts as an ordinary attempt; never past the caller's deadline.
A 408 (the proxy's stream timeout) is transient like a 5xx. (21 December 2026: the paired run lost whole stages
to proxy cool-downs of minutes, because three attempts 5 and 10 s apart all fell inside one.)

Output cap: claude-opus-5-5 always thinks, its thinking counts against max_tokens and is not returned, so a hard
request can spend the whole cap thinking and answer nothing. A claude-* reply that stops at the cap
(finish_reason "length") with no text, or with text when the caller needs the whole reply (`whole`, A2's code),
is asked again at once with twice the cap (up to CLAUDE_MAX_TOKENS_CEILING, the model's limit), and the request
timeout grows with the cap; never past the caller's deadline. This does not use up an attempt. (22 December 2026:
A2's builds on Bodur and Cordeau answered nothing after 5 minutes at 32000 tokens, nine times in a row.)
A reply cut where the cap cannot grow (at the ceiling, at a cap the caller set, or from a model whose cap is not ours:
gpt-* replies carry the proxy's finish_reason too, though none said "length" in the December runs) is never returned
to a `whole` caller: it is a rejected response that uses up an attempt, like an empty one. Any other caller gets a cut
reply that has text, marked truncated (a Reply, plan task 7): no code is ever taken from it (extract_code and every
other code extractor call refuse_cut), so truncated output never becomes executable.
"""

from __future__ import annotations

import ast
import fcntl
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path(os.environ.get("FORA_STATE_DIR", ROOT / "state")) / "usage.jsonl"
MAX_REPLY_BYTES = 400_000
_responder: Callable[[str, list[dict], str], str] | None = None
_lock = threading.Lock()


class LLMError(RuntimeError):
    """Every model of the role failed. `outage`: requests were sent and the provider answered none of them (_silent),
    so the call is no evidence about the prompt or the model."""

    outage = False


class _CutAtCap(LLMError):
    """A reply stopped at the output cap without the answer the caller needs: ask again with a higher cap."""


class Reply(str):
    """A reply cut at an output cap that chat() still returns to a caller that does not need the whole reply (plan task
    7): the text is marked, so no code is ever taken from it (extract_code, refuse_cut). An answer that was not cut is
    a plain str."""

    truncated = True


def cut(text) -> bool:
    """The reply was cut at an output cap (a Reply)."""
    return bool(getattr(text, "truncated", False))


def refuse_cut(text) -> None:
    """Plan task 7: truncated output never becomes executable. Raises ValueError for a reply cut at an output cap
    (every code extractor calls this first; the callers treat it as a malformed reply and ask again)."""
    if cut(text):
        raise ValueError("the reply was cut at the output cap: its code is incomplete and is never run. Reply again, "
                         "complete and shorter")


def set_responder(fn: Callable[[str, list[dict], str], str] | None) -> None:
    """Tests: fn(role, messages, model) -> reply text replaces the HTTP call (None restores it)."""
    global _responder
    _responder = fn


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row) + "\n")


def _post(model: str, messages: list[dict], reasoning: str | None, timeout: float, **kw) -> tuple[str, dict]:
    base = os.environ.get("FORA_LLM_BASE", "http://127.0.0.1:8317/v1").rstrip("/")
    key = os.environ.get("FORA_LLM_KEY", "")
    payload = {"model": model, "messages": messages}
    if reasoning and not model.startswith("claude"):
        payload["reasoning_effort"] = reasoning
    for name in ("temperature", "max_tokens"):
        if kw.get(name) is not None:
            payload[name] = kw[name]
    if model.startswith("claude") and "max_tokens" not in payload:  # Anthropic models need an explicit output cap
        payload["max_tokens"] = int(os.environ.get("FORA_CLAUDE_MAX_TOKENS", CLAUDE_MAX_TOKENS))
    request = urllib.request.Request(
        base + "/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    choice = body["choices"][0]
    message = choice["message"]
    text = message.get("content") or message.get("reasoning_content") or ""
    usage = dict(body.get("usage") or {})
    if body.get("model"):
        usage["answered_model"] = str(body["model"])  # the model id the endpoint says answered (alias, fallback)
    if choice.get("finish_reason"):
        usage["finish_reason"] = choice["finish_reason"]  # "length": the reply was cut at the output cap
    return text, usage


MIN_CALL_S = 30.0  # the shortest request timeout worth sending when a deadline is near
CLAUDE_MAX_TOKENS = 32_000  # output cap sent with claude-* requests (FORA_CLAUDE_MAX_TOKENS overrides)
CLAUDE_MAX_TOKENS_CEILING = 128_000  # the highest cap a reply cut at the cap is asked again with (the model's limit)
SECONDS_PER_OUTPUT_TOKEN = 0.012  # a request's timeout covers this much per token of its cap (about 83 tokens/s)
RATE_LIMIT_WAIT_S = 90.0  # the longest pause before retrying a model that answered 429
RATE_LIMIT_PATIENCE_S = 900.0  # how long one call waits out a rate limit / unavailable auth in all
RATE_LIMIT_PAUSES_S = (15.0, 30.0, 60.0, 120.0)  # pauses between those waits (the last one repeats)
TRANSIENT_CODES = (408, 429, 500, 502, 503, 504, 529)
_cooldown: dict[str, float] = {}  # model -> time until which it asked us to wait (429 Retry-After), this process


def _silent(error: Exception) -> bool:
    """The provider never answered this request: a rate limit, a server or login failure, a timeout or no connection.
    A refused request (another 4xx) and a useless or malformed reply are answers."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in TRANSIENT_CODES or error.code in (401, 403)
    return isinstance(error, (urllib.error.URLError, TimeoutError, OSError))


def _failed(message: str, silent: list[bool]) -> LLMError:
    error = LLMError(message)
    error.outage = bool(silent) and all(silent)
    return error


def _retry_after(error: Exception) -> float | None:
    """Seconds from a 429's Retry-After header (None when absent or not a number of seconds)."""
    try:
        value = float(error.headers.get("Retry-After"))  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return None
    return max(0.0, value)


def _rate_limited(error: Exception, detail: str) -> bool:
    """A rate limit or a temporarily unavailable login: worth waiting out (not a defect of the request)."""
    if not isinstance(error, urllib.error.HTTPError):
        return False
    if error.code in (429, 529):
        return True
    text = detail.lower()
    return error.code == 503 and any(k in text for k in ("rate_limit", "rate limit", "auth_unavailable",
                                                         "overloaded", "cooldown"))


def _order(models: list[str]) -> list[str]:
    """The role's models in order, those still rate-limited (429 with a Retry-After in the future) last."""
    now = time.time()
    return sorted(models, key=lambda m: _cooldown.get(m, 0.0) > now)


def _claude_cap(model: str, kw: dict) -> int | None:
    """The output cap a claude-* request is sent with when the caller sets none (None: not ours to raise)."""
    if not model.startswith("claude") or kw.get("max_tokens") is not None:
        return None
    return int(os.environ.get("FORA_CLAUDE_MAX_TOKENS", CLAUDE_MAX_TOKENS))


def chat(role: str, messages: list[dict], *, models: list[str], record: Path | None = None,
         reasoning: str | None = None, timeout: float = 900, retries: int = 2, deadline: float | None = None,
         whole: bool = False, tags: dict | None = None, **kw) -> tuple[str, str]:
    """Ask the first model that answers. Returns (reply, model). Raises LLMError if all fail.
    `deadline` (epoch seconds): no attempt starts after it and each request's timeout ends at it (at least
    MIN_CALL_S), so a slow or hung endpoint cannot hold the caller past its budget.
    `whole`: a reply cut at the output cap is not an answer (code): a claude-* model is asked again with a higher
    cap (see the module notes), and a reply cut where the cap cannot grow is never returned; an empty reply cut at
    the cap is asked again so for every caller.
    `tags` (a combined run's jobs, fora.tasks): fields copied into every row of this call, with its id ("call", made
    here when not given), the request's number in it ("request"), the seconds waited before the request ("waited") and
    "outage" on a request the provider never answered. Without tags the rows are unchanged."""
    errors: list[str] = []
    silent: list[bool] = []  # per failed request: the provider never answered it
    if tags is not None:
        tags = {"call": uuid.uuid4().hex} | tags
    ended = None  # when the previous request of this call ended
    order = _order(list(models))
    for position, model in enumerate(order):
        attempt, waited, limited = 0, 0.0, 0
        cap = _claude_cap(model, kw)
        while attempt <= retries:
            start = time.time()
            if deadline is not None and start >= deadline:
                raise _failed(f"{role}: deadline reached before a model answered" +
                              (": " + " | ".join(errors[-4:]) if errors else ""), silent)
            wanted = timeout if cap is None else max(timeout, cap * SECONDS_PER_OUTPUT_TOKEN)
            limit = wanted if deadline is None else min(wanted, max(MIN_CALL_S, deadline - start))
            row = {"time": start, "role": role, "model": model, "messages": messages}
            if cap is not None:
                row["max_tokens"] = cap
            if tags is not None:
                row |= tags | {"request": len(errors) + 1, "waited": round(start - (ended or start), 2)}
            usage: dict | None = None  # set once a response arrived: kept even when the reply is rejected
            try:
                if _responder is not None:  # a test responder may return (text, usage) to fake the answered id
                    text, usage = _responder(role, messages, model), {}
                    if isinstance(text, tuple):
                        text, usage = text[0], dict(text[1] or {})
                else:
                    text, usage = _post(model, messages, reasoning, limit,
                                        **(kw if cap is None else kw | {"max_tokens": cap}))
                empty = not isinstance(text, str) or not text.strip()
                if _cut(usage):
                    at = cap or kw.get("max_tokens")
                    where = (f"at the {at}-token output cap" if at else "at the model's output limit") + \
                        f" ({usage.get('completion_tokens', '?')} tokens)"
                    if (empty or whole) and cap is not None and cap < CLAUDE_MAX_TOKENS_CEILING:
                        raise _CutAtCap(f"{'empty reply' if empty else 'reply cut'} {where}")
                    if empty:
                        raise LLMError(f"empty reply {where}")
                    if whole:  # never hand on a cut program: a rejected response that uses up an attempt
                        raise LLMError(f"reply cut {where}: the caller needs the whole reply")
                if empty:
                    raise LLMError("empty reply")
                if len(text.encode()) > MAX_REPLY_BYTES:
                    raise LLMError("reply too large")
            except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, LLMError) as error:
                detail = f"{type(error).__name__}: {str(error)[:300]}"
                if isinstance(error, urllib.error.HTTPError):
                    try:
                        detail += " " + error.read().decode(errors="replace")[:300]
                    except Exception:
                        pass
                    finally:
                        error.close()
                errors.append(f"{model}: {detail}")
                silent.append(_silent(error))
                ended = time.time()
                row |= {"error": detail, "seconds": round(ended - start, 2)}
                if tags is not None and silent[-1]:
                    row["outage"] = True
                if usage is not None:  # a response arrived and was rejected: not an answer, but its tokens were spent
                    row |= {"usage": usage, "rejected": str(error)[:300]} | ({"truncated": True} if _cut(usage) else {})
                    _spent(row, record)
                if record:
                    _append(record, row)
                if isinstance(error, _CutAtCap):  # a different request, not a retry of the same one
                    cap = min(CLAUDE_MAX_TOKENS_CEILING, 2 * cap)
                    continue
                transient = not isinstance(error, urllib.error.HTTPError) or error.code in TRANSIENT_CODES
                if not transient:
                    break
                pause = min(60, 5 * 2**attempt)
                if _rate_limited(error, detail):  # a rate limit or a cooling login: wait it out, do not fail
                    wait = _retry_after(error) if error.code == 429 else None
                    _cooldown[model] = time.time() + (wait if wait is not None else RATE_LIMIT_PAUSES_S[0])
                    later = [m for m in order[position + 1:] if _cooldown.get(m, 0.0) <= time.time()]
                    if later:
                        break  # another model of the role is not cooling down: ask it now
                    if waited < RATE_LIMIT_PATIENCE_S:
                        pause = max(wait, 5.0) if wait is not None else \
                            RATE_LIMIT_PAUSES_S[min(limited, len(RATE_LIMIT_PAUSES_S) - 1)]  # a hint wins
                        pause = min(pause, RATE_LIMIT_PATIENCE_S - waited)
                        if deadline is not None:
                            pause = min(pause, max(0.0, deadline - time.time()))
                        limited += 1
                        waited += pause
                        time.sleep(pause)
                        continue  # waiting out a limit does not use up an attempt
                    pause = min(RATE_LIMIT_WAIT_S, max(pause, wait or 0.0))
                if deadline is not None:
                    pause = min(pause, max(0.0, deadline - time.time()))
                attempt += 1
                time.sleep(pause)
                continue
            _cooldown.pop(model, None)
            row |= {"reply": text, "usage": usage, "seconds": round(time.time() - start, 2),
                    "answered": str(usage.get("answered_model") or model)}
            if _cut(usage):  # a caller that does not need the whole reply gets a cut one, marked
                row["truncated"] = True
            if record:
                _append(record, row)
            _spent(row, record)
            return (Reply(text) if _cut(usage) else text), model
    raise _failed(f"{role}: no model answered: " + " | ".join(errors[-4:]), silent)


def _cut(usage: dict) -> bool:
    """The reply stopped at an output cap (the endpoint's finish_reason "length"), whatever the model."""
    return usage.get("finish_reason") == "length"


def _spent(row: dict, record: Path | None) -> None:
    """The usage ledger row of a response that arrived, answered or rejected (fake test calls stay out of it)."""
    if _responder is not None:
        return
    _append(LEDGER, {"time": row["time"], "role": row["role"], "model": row["model"], "usage": row["usage"],
                     "seconds": row["seconds"], "record": str(record) if record else None}
            | {k: row[k] for k in ("answered", "rejected", "truncated") if k in row})


_FENCE = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)


def blocks(text: str) -> list[tuple[str, str]]:
    """Fenced blocks of a reply in order, as (language tag lowercased, body). Fences pair up from the
    start, so a python block followed by a json block yields both."""
    return [(lang.lower(), body) for lang, body in _FENCE.findall(text)]


def extract_json(text: str) -> dict:
    """The JSON object in a reply: a ```json block first, then untagged blocks, then the outermost {...}
    of the text outside any code block."""
    found = blocks(text)
    candidates = [b for lang, b in found if lang == "json"] + [b for lang, b in found if lang == ""]
    outside = _FENCE.sub("", text)
    if "{" in outside:
        candidates.append(outside[outside.find("{"): outside.rfind("}") + 1])
    for chunk in candidates:
        try:
            value = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object in the reply")


def extract_code(text: str) -> str:
    """The longest ```python block of a reply (untagged blocks that parse as Python if none is tagged),
    else the whole reply if it parses as Python. Never from a reply cut at an output cap (refuse_cut)."""
    refuse_cut(text)
    found = blocks(text)
    tagged = [b for lang, b in found if lang in ("python", "py", "python3")]
    if not tagged:
        tagged = []
        for lang, body in found:
            if lang == "":
                try:
                    ast.parse(body)
                except SyntaxError:
                    continue
                tagged.append(body)
    if tagged:
        return max(tagged, key=len).strip() + "\n"
    try:
        ast.parse(text)
    except SyntaxError as error:
        raise ValueError("no Python code block in the reply") from error
    return text.strip() + "\n"
