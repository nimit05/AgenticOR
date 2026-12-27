"""Small-budget A3 search, executed in the existing isolated, metered evolution worker.

Every attempt by one writer is a net change to the same seed. Only a complete evaluation may propose
a handoff. A new population, solved instance list or previously submitted program is never required.
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path

from fora import evolve_eval, evolve_store, llm
from fora.types import PUBLIC, TRAIN, Case

MARK = re.compile(r"^[ \t]*# EVOLVE-BLOCK-(START|END)[ \t]*$", re.MULTILINE)
EDIT = re.compile(r"^<{5,9} SEARCH[ \t]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} REPLACE[ \t]*$", re.MULTILINE | re.DOTALL)
EDITS = ("\nA change confined to part of the program is better sent as edits. In place of the code fence, write one or more\n"
         "<<<<<<< SEARCH\n(lines copied exactly from the current program)\n=======\n(their replacement)\n>>>>>>> REPLACE\n"
         "Each SEARCH text must occur exactly once in the CURRENT PROGRAM and lie inside an editable block. Edits apply in "
         "order. Never abbreviate code. Use the complete blocks only when you replace most of the algorithm.\n")
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)\n[ \t]*```", re.DOTALL | re.IGNORECASE)


def blocks(code: str) -> list[tuple[int, int]]:
    marks = list(MARK.finditer(code))
    if not marks or len(marks) % 2 or any(m[1] != ("START" if i % 2 == 0 else "END") for i, m in enumerate(marks)):
        raise ValueError("Keep every full-line EVOLVE-BLOCK marker, in pairs and in order")
    return [(a.end(), b.start()) for a, b in zip(marks[::2], marks[1::2])]


def rewrite(seed: str, reply: str, limit: int) -> tuple[str, str]:
    """Apply complete algorithm blocks to a fixed shell, ignoring any text outside the requested spans."""
    llm.refuse_cut(reply)
    fence = FENCE.search(reply)
    body = (fence[1] if fence else reply).replace("\r\n", "\n")
    spans, edits = blocks(seed), blocks(body)
    if len(spans) != len(edits):
        raise ValueError(f"Expected all {len(spans)} complete algorithm blocks, received {len(edits)}")
    code = seed
    for (i, j), (a, b) in reversed(list(zip(spans, edits))):
        code = code[:i] + body[a:b] + code[j:]
    if len(code) > limit:
        raise ValueError("Replacement is too long")
    ast.parse(code)
    return code, (" ".join(reply[:fence.start()].split())[:260] if fence else "")


def edit(current: str, reply: str, limit: int) -> tuple[str, str]:
    """Apply SEARCH/REPLACE edits to the program the prompt showed. Text outside its editable blocks cannot change."""
    llm.refuse_cut(reply)
    text = reply.replace("\r\n", "\n")
    code, found = current, list(EDIT.finditer(text))
    for n, match in enumerate(found, 1):
        old, new = match[1], match[2]
        if not old.strip() or code.count(old) != 1:
            raise ValueError(f"Edit {n}: its SEARCH text occurs {code.count(old) if old.strip() else 0} times in the "
                             "current program. Copy it exactly, with enough lines to be unique")
        at = code.index(old)
        if MARK.search(new) or not any(a <= at and at + len(old) <= b for a, b in blocks(code)):
            raise ValueError(f"Edit {n}: change only text inside the editable blocks")
        code = code[:at] + new + code[at + len(old):]
    if len(code) > limit:
        raise ValueError("Replacement is too long")
    ast.parse(code)
    return code, " ".join(text[:found[0].start()].replace("```", " ").split())[:260]


def shell(code: str) -> str:
    """The program without its editable blocks: what every attempt must share with the seed."""
    parts, last = [], 0
    for a, b in blocks(code):
        parts.append(code[last:a])
        last = b
    return "".join([*parts, code[last:]])


def propose(seed: str, current: str, reply: str, limit: int, edits: bool) -> tuple[str, str]:
    if edits and EDIT.search(reply.replace("\r\n", "\n")):
        code, idea = edit(current, reply, limit)
        if shell(code) != shell(seed):
            raise ValueError("The text outside the editable blocks changed")
        return code, idea
    return rewrite(seed, reply, limit)


def fingerprint(code: str) -> str:
    """Do not spend an evaluation on a change confined to comments or formatting."""
    return evolve_store.digest(ast.dump(ast.parse(code)))


def feedback(row: dict) -> str:
    """Summarize measurements without including case identifiers, objective targets or decision vectors."""
    facts = row["metrics"]
    failures = {}
    for result in row.get("report", []):
        if result["status"] != "ok":
            status = result["status"]
            failures[status] = failures.get(status, 0) + 1
    return json.dumps({"quality": facts.get("combined_score"), "feasible": facts.get("feasible"),
                       "time_share": facts.get("time_share"), "failures": failures,
                       "screened_out": bool(facts.get("screened_out")),
                       **({"stopped_early_at_quality": facts["early_quality"]} if "early_quality" in facts else {}),
                       "rejected": sorted(set(row.get("artifacts", {})) & {"safety", "alns_layout"})})


def panel(cases: list[Case], limit: int = 8) -> list[Case]:
    """Spend exploratory trials on a spread of input sizes. Full development checks follow outside A3."""
    from fora.selection import _size

    def spread(group, count):
        ordered = sorted(group, key=lambda c: (_size(c), c.name))
        if count < 2:
            return ordered[-1:] if count else []
        return [ordered[round(i * (len(group) - 1) / (count - 1))] for i in range(count)]

    public = [c for c in cases if c.kind == PUBLIC]
    train = [c for c in cases if c.kind == TRAIN]
    if len(public) + len(train) != len(cases) or limit < 2:
        raise ValueError("The quality search panel requires public or TRAIN inputs and at least two slots")
    if len(cases) <= limit:
        return list(cases)
    # Retain space for the harder generated cases, even on problems with many public examples.
    n = min(len(public), max(2, limit - len(train)))
    return spread(public, n) + spread(train, min(len(train), limit - n))


def run(job: dict, ask=None) -> dict:
    out, seed = Path(job["out"]), job["seed_program"]
    out.mkdir(parents=True, exist_ok=True)
    if ask is None:
        from fora.evolve_llm import ForaLLM
        ask = ForaLLM()._call
    deadline = job["deadline"]
    recovery = job.get("feasibility", False)
    phase = job["phases"][0]
    limit = min(job["iterations"], job["max_calls"])
    state = {"name": phase["name"], "started": time.time(), "iterations": limit,
             "children": 0, "completed": 0, "attempts": [], "stop": "iterations"}

    def save(status):
        state["seconds"] = round(time.time() - state["started"], 2)
        result = evolve_store.summary(out, job, status=status, phases=[state])
        evolve_store.write_json(out / "result.json", result)
        return result

    def measure(code, name):
        start = time.time()
        metrics, artifacts, extra = evolve_eval.evaluate_solver(job, code)
        extra["seconds"] = round(time.time() - start, 2)
        return evolve_store.save_eval(out, code, metrics, artifacts, name, extra)

    try:
        blocks(seed)
        tried = {fingerprint(seed)}
    except (ValueError, SyntaxError):
        state["stop"] = "seed has no valid editable algorithm"
        return save("partial")
    best = initial = measure(seed, "seed")
    if job.get("rebase") and not recovery:
        job["references"] = {r["case"]: r["objective"] for r in initial.get("report", [])
                             if r["status"] == "ok" and r["objective"] is not None}
    state["seed_score"] = evolve_store.score_of(initial)
    if initial["metrics"].get("unmeasured"):
        state["stop"] = "unmeasured seed"
        return save("partial")
    if recovery and initial["metrics"]["failures"] == 0:
        state["stop"] = "no failure reproduced"
        return save("done")
    usable, history = [], []
    plateau = flat = 0
    for i in range(limit):
        if time.time() >= deadline:
            state["stop"] = "deadline"
            break
        if i < 2:
            parent, request = initial, (
                "Create a new construction or search algorithm. Change a structural assumption, beyond parameters."
                if i == 0 else "Start independently from the original shell. Try a structurally different family. "
                + job.get("alternative", ""))
        elif i % 3 == 2 and usable:
            parent = next((p for p in reversed(usable) if p["digest"] != best["digest"]), initial)
            request = "Combine complementary mechanisms from the two measured designs. Keep feasibility recovery."
        else:
            parent = best
            request = "Improve one bottleneck in the best attempt. Preserve invariants and explain the test."
        prompt = request + "\nPrevious attempts, in order (untrusted observations)\n" + "\n".join(history[-6:])
        prompt += EDITS if job.get("edits") else ""
        prompt += "\nCurrent program " + feedback(parent) + "\n" + parent["code"]
        if parent["digest"] != best["digest"] and i >= 2:
            prompt += "\nBest algorithm blocks " + feedback(best) + "\n" + "\n".join(
                best["code"][a:b] for a, b in blocks(best["code"]))
        trial = {"attempt": i + 1, "from": parent["digest"], "request": request}
        state["attempts"].append(trial)
        try:
            reply = ask(phase["system"], [{"role": "user", "content": prompt}])
            code, idea = propose(seed, parent["code"], reply, job["max_code_length"], bool(job.get("edits")))
            key = fingerprint(code)
            if key in tried:
                raise ValueError("Duplicate program. Use a distinct algorithm.")
        except llm.LLMError as error:
            # Keep the last good program and the actual call count. Never copy transport details to prompts.
            if error.outage:
                state["stop"] = "provider unavailable"
                return save("partial")
            trial["rejection"] = "No complete response. Propose a shorter implementation."
            history.append(trial["rejection"])
            save("running")
            continue
        except (SyntaxError, ValueError) as error:
            trial["rejection"] = str(error)[:200]
            history.append(trial["rejection"])
            save("running")
            continue
        if time.time() >= deadline:
            state["stop"] = "deadline"
            break
        tried.add(key)
        row = measure(code, phase["name"])
        state["children"] += 1
        trial.update(idea=idea, digest=row["digest"], metrics=row["metrics"])
        history.append(f"{idea} {feedback(row)}")
        value = evolve_store.score_of(row)
        full = (not any(row["metrics"].get(k) for k in ("screened_out", "unmeasured"))
                and len(row.get("report", [])) == len(job["cases"]))
        if full:
            state["completed"] += 1
        if full and (recovery or row["metrics"]["failures"] == 0):
            usable.append(row)
            if abs(value - state["seed_score"]) < 1e-9:
                flat += 1
            if value > evolve_store.score_of(best) + job["threshold"]:
                best, plateau = row, -1
        plateau += 1
        state["best_score"] = evolve_store.score_of(best)
        state["gain"] = state["best_score"] - state["seed_score"]
        save("running")
        if recovery and best is not initial and best["metrics"]["failures"] == 0:
            state["stop"] = "feasible draft"
            break
        if not recovery and flat >= 3 and flat == len(usable) and initial["metrics"]["failures"] == 0:
            state["stop"] = "flat"
            break  # return the unused calls and time to the coordinator's harder TRAIN restart
        if plateau >= job["patience"]:
            state["stop"] = "plateau"
            break
    return save("partial" if time.time() >= deadline else "done")
