"""Model access through the local OpenAI-compatible proxy. Standard library only (also used by the
OpenEvolve workers on Python 3.12). Owner: lead.

Endpoint: FORA_LLM_BASE (default http://127.0.0.1:8317/v1); key: FORA_LLM_KEY (never written to files).
Every call is appended to the run's calls.jsonl and to the shared usage ledger (state/usage.jsonl).
Tests replace the network with set_responder().

Every answered call records the model the endpoint says answered ("answered", from the reply's `model`), so a
review binding can see an alias or a server-side fallback (fora.tracks.binding_models).

Fallback: each model of a role's list is retried with backoff, then the next is tried. A 429 starts a
per-process cool-down from its Retry-After (a cooling model goes last in later calls; a wait over
RATE_LIMIT_WAIT_S moves to the next model at once). claude-* requests carry an explicit output cap.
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
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
LEDGER = Path(os.environ.get("FORA_STATE_DIR", ROOT / "state")) / "usage.jsonl"
MAX_REPLY_BYTES = 400_000
_responder: Callable[[str, list[dict], str], str] | None = None
_lock = threading.Lock()


class LLMError(RuntimeError):
    """Every model of the role failed."""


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
RATE_LIMIT_WAIT_S = 90.0  # the longest pause before retrying a model that answered 429
_cooldown: dict[str, float] = {}  # model -> time until which it asked us to wait (429 Retry-After), this process


def _retry_after(error: Exception) -> float | None:
    """Seconds from a 429's Retry-After header (None when absent or not a number of seconds)."""
    try:
        value = float(error.headers.get("Retry-After"))  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return None
    return max(0.0, value)


def _order(models: list[str]) -> list[str]:
    """The role's models in order, those still rate-limited (429 with a Retry-After in the future) last."""
    now = time.time()
    return sorted(models, key=lambda m: _cooldown.get(m, 0.0) > now)


def chat(role: str, messages: list[dict], *, models: list[str], record: Path | None = None,
         reasoning: str | None = None, timeout: float = 900, retries: int = 2, deadline: float | None = None,
         **kw) -> tuple[str, str]:
    """Ask the first model that answers. Returns (reply, model). Raises LLMError if all fail.
    `deadline` (epoch seconds): no attempt starts after it and each request's timeout ends at it (at least
    MIN_CALL_S), so a slow or hung endpoint cannot hold the caller past its budget."""
    errors = []
    order = _order(list(models))
    for position, model in enumerate(order):
        for attempt in range(retries + 1):
            start = time.time()
            if deadline is not None and start >= deadline:
                raise LLMError(f"{role}: deadline reached before a model answered" +
                               (": " + " | ".join(errors[-4:]) if errors else ""))
            limit = timeout if deadline is None else min(timeout, max(MIN_CALL_S, deadline - start))
            row = {"time": start, "role": role, "model": model, "messages": messages}
            try:
                if _responder is not None:  # a test responder may return (text, usage) to fake the answered id
                    text, usage = _responder(role, messages, model), {}
                    if isinstance(text, tuple):
                        text, usage = text[0], dict(text[1] or {})
                else:
                    text, usage = _post(model, messages, reasoning, limit, **kw)
                if not isinstance(text, str) or not text.strip():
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
                row |= {"error": detail, "seconds": round(time.time() - start, 2)}
                if record:
                    _append(record, row)
                transient = not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504)
                if not transient:
                    break
                pause = min(60, 5 * 2**attempt)
                if isinstance(error, urllib.error.HTTPError) and error.code == 429:  # rate-limited
                    wait = _retry_after(error)
                    _cooldown[model] = time.time() + (wait if wait is not None else pause)
                    later = [m for m in order[position + 1:] if _cooldown.get(m, 0.0) <= time.time()]
                    if later and wait is not None and wait > RATE_LIMIT_WAIT_S:
                        break  # a long limit: fall back to the next model of the role now
                    pause = min(RATE_LIMIT_WAIT_S, max(pause, wait or 0.0))
                if deadline is not None:
                    pause = min(pause, max(0.0, deadline - time.time()))
                time.sleep(pause)
                continue
            _cooldown.pop(model, None)
            row |= {"reply": text, "usage": usage, "seconds": round(time.time() - start, 2),
                    "answered": str(usage.get("answered_model") or model)}
            if record:
                _append(record, row)
            if _responder is None:  # fake (test) calls stay out of the usage ledger
                _append(LEDGER, {"time": start, "role": role, "model": model, "answered": row["answered"], "usage": usage,
                                 "seconds": row["seconds"], "record": str(record) if record else None})
            return text, model
    raise LLMError(f"{role}: no model answered: " + " | ".join(errors[-4:]))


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
    else the whole reply if it parses as Python."""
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
