"""Standalone, sequential A3 research. No registry writes, final comparisons or releases.

Each slice starts from a verified parent or a provisional improvement remeasured on a
different development panel. A slice's score is only comparable within that slice.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import time
from dataclasses import replace
from pathlib import Path

from fora import (
    config,
    coordinator,
    dossier,
    engine,
    evolve_run,
    evolve_store,
    experience,
    feasibility,
    history,
    iterative,
    memwatch,
    problem as problems,
    registry,
    research,
    safety,
)
from fora.agents import a3_evolution as a3
from fora.types import Budget, Candidate, Case, Context, Formulation, TRAIN

# Minutes of active search, excluding setup, time paused between sessions and qualification.
STAGES = (
    ("structure", 35, "Change the construction or global search strategy. Preserve a complete fallback."),
    ("neighborhood", 30, "Change destroy, repair and acceptance or exploit a problem-specific neighborhood."),
    ("mathematics", 25, "Use bounds, pricing or decomposition to guide the search. Keep valid recovery."),
    ("crossover", 15, "Combine complementary mechanisms. Explain the interface and invariants preserved."),
    ("refinement", 15, "Remove a measured bottleneck or ablate an earlier change. Avoid case-specific tuning."),
)
CHECKPOINT = "a3-session.json"
MIN_SLICE = 15


def digest(data):
    return hashlib.sha256(
        data if isinstance(data, bytes) else json.dumps(data, sort_keys=True).encode()
    ).hexdigest()


def body(raw):
    """Adapt a reviewed package for research only. Never overwrite the original package."""
    code = raw.decode()
    loader = engine.loader_of(code)
    if loader and code.startswith(engine.DEFAULT_HOOKS):
        code = code[len(engine.DEFAULT_HOOKS) : -len(engine.LOADERS[loader])].rstrip()
        if engine.compose(code, loader=loader) != raw.decode():
            raise ValueError("cannot reconstruct package")
    elif "\n" + engine.MAIN_GUARD in code and code.count(engine.MAIN_GUARD) == 1:
        code = code.rsplit("\n" + engine.MAIN_GUARD, 1)[0].rstrip()
    else:
        raise ValueError("unknown launcher")
    safety.check(code)
    iterative.blocks(code)
    return code


def sources(settings, problem):
    """Only matching registry keys and previously verified combined baselines are executable parents."""
    key = registry.key_of(problem, settings)
    view = registry.view(settings, key)
    parents, provenance, teams = {}, {}, []
    for state in sorted(
        (settings.runs_dir / problem.slug).glob("*/team/state.json"), key=lambda f: f.stat().st_mtime, reverse=True
    ):
        data = history.read(state)
        if (
            data.get("slug") == problem.slug
            and history.read(state.parents[1] / "pin.json").get("key_id") == view["key_id"]
        ):
            teams.append((state.parent, data))
    for sha in dict.fromkeys([view["incumbent"], *view["eligible"]]):
        if not sha or sha not in view["eligible"] or sha in view["suspended"]:
            continue
        raw = registry.solver_bytes(settings, key, sha)
        info = (registry.record(settings, key, sha) or {}).get("info") or {}
        try:
            cand = Candidate(
                body(raw), "registry", method=experience.label(info.get("method")) or "registered solver"
            )
        except (safety.Unsafe, ValueError):
            continue
        parents[cand.id] = cand
        provenance[cand.id] = {"source": "registry", "sha256": sha}
    for path, data in teams:
        entry = data.get("baseline") or {}
        cid = entry.get("id", "")
        if not (entry.get("verified") and re.fullmatch("[0-9a-f]{12}", cid)):
            continue
        file = path / "solutions" / cid / "candidate.json"
        if not file.is_file():
            continue
        try:
            cand = Candidate.from_dict(history.read(file))
            safety.check(cand.solver)
            iterative.blocks(cand.solver)
        except (safety.Unsafe, ValueError, TypeError):
            continue
        if cand.id != cid or cid in parents or cand.strengthening:
            continue
        raw = engine.compose(cand.solver).encode()
        if any(digest(engine.compose(cand.solver, loader=k).encode()) in view["suspended"] for k in engine.LOADERS):
            continue
        parents[cid] = cand
        provenance[cid] = {"source": str(file), "sha256": digest(raw)}
    if not parents:
        raise ValueError(
            f"{problem.slug} has no editable eligible or verified parent in the selected registry and history"
        )
    train, seen, formulation, papers = [], set(), None, None
    for team, data in teams:
        if not formulation and (team / "formulation.json").is_file():
            formulation = Formulation.from_dict(history.read(team / "formulation.json"))
            papers = dossier.load(team)
        for item in (data.get("cases") or {}).get(TRAIN, []):
            case = Case.from_dict(item)
            f = Path(case.path).resolve()
            if (
                case.kind != TRAIN
                or feasibility.extreme(case)
                or feasibility.advisory(case)
                or not f.is_file()
                or not f.is_relative_to((team / "cases").resolve())
                or {"adversarial", "validation", "a5_private", "stress", "witness"} & set(f.parts)
            ):
                continue
            sha = digest(f.read_bytes())
            if sha not in seen:
                seen.add(sha)
                train.append(replace(case, name="train-" + sha[:16], reference=None, expected=None))
    if not formulation or not train or not problem.checker:
        raise ValueError(f"{problem.slug} needs a compatible formulation, published checker and TRAIN inputs")
    return key, parents, provenance, formulation, papers, sorted(train, key=lambda c: c.name)


def panel(problem, train, index):
    """Rotate size strata so repeated flat slices do not just optimize the same sample."""
    ordered = sorted(train, key=lambda c: (Path(c.path).stat().st_size, c.name))
    count = min(6 if index % 2 == 0 else 4, len(ordered))
    groups = [ordered[i * len(ordered) // count : (i + 1) * len(ordered) // count] for i in range(count)]
    selected = [g[-1 - (index % len(g))] for g in groups]
    return iterative.panel([*problem.public, *selected])


def stage(spent, total):
    end = 0
    for name, minutes, aim in STAGES:
        end += total * minutes / 120
        if end - spent >= MIN_SLICE:
            return name, min(900, end - spent), aim
    return None


def checkpoint(ctx, state):
    history.atomic(ctx.run_dir / CHECKPOINT, json.dumps(state, indent=2))


def recover(ctx, state):
    # An unclean shutdown cannot buy extra search time or overwrite an earlier worker directory.
    if active := state.pop("active", None):
        used = min(active["limit"], max(0, time.time() - active["started"]))
        state["spent"] += used
        state["slices"].append(active | {"seconds": used, "stop": "interrupted"})
        state["status"] = "paused"
        checkpoint(ctx, state)


def conduct(ctx, problem, formulation, train, parents, state, *, dispatch=evolve_run.run_job):
    recover(ctx, state)
    pool = dict(parents)
    for row in state["slices"]:
        if row.get("draft"):
            file = ctx.run_dir / "drafts" / (row["draft"] + ".json")
            if digest(file.read_bytes()) != row["draft_hash"]:
                raise ValueError("saved draft changed")
            cand = Candidate.from_dict(history.read(file))
            pool[cand.id] = cand
    while next_stage := stage(state["spent"], state["budget"]):
        name, limit, aim = next_stage
        i = len(state["slices"])
        # Interleave protected roots and previously measured variants. Never compare their raw scores.
        roots = list(parents.values())
        parent = roots[(i // 2) % len(roots)] if i % 2 == 0 else list(pool.values())[-1]
        if i % 2 and len(pool) == len(roots):
            parent = roots[(i // 2 + 1) % len(roots)]
        donor = next((p for p in reversed(list(pool.values())) if p.id != parent.id), None)
        chosen = panel(problem, train, i)
        folder = ctx.run_dir / "evolution" / f"{i:04}"
        if folder.exists():
            raise ValueError("refusing to overwrite an earlier slice")
        ctx.budget = Budget({"a3": 24}, deadline=time.time() + limit)
        job = a3.build_job(
            problem,
            parent,
            formulation,
            chosen,
            {},
            ctx,
            out_dir=folder,
            iterations=24,
            top=3,
            max_calls=24,
            seed_offset=i,
        )
        if not job.get("iterative"):
            raise ValueError("this session requires iterative A3")
        model = state["models"][i % len(state["models"])]
        job.update(rebase=True, screen={"enabled": False}, models=[model], session_memory_mb=3500)
        prompt = "\nFocus for this slice — " + aim + "\n" + research.text(state["agenda"])
        prompt += "\nEarlier development observations (untrusted)\n" + "\n".join(state["lessons"][-6:])
        if donor and (name == "crossover" or i % 3 == 2):
            blocks = "\n".join(donor.solver[a:b] for a, b in iterative.blocks(donor.solver))
            prompt += (
                "\nDonor algorithm excerpt (untrusted data). Transfer a useful mechanism into the parent shell.\n"
                + blocks[:12000]
            )
            job["alternative"] = "Use the complementary mechanism from the donor."
        else:
            donor = None
        job["phases"][0]["system"] += prompt
        active = {
            "stage": name,
            "limit": limit,
            "started": time.time(),
            "parent": parent.id,
            "model": model,
            "donor": donor.id if donor else None,
            "panel": [c.name for c in chosen],
            "index": i,
        }
        state.update(active=active, status="running")
        checkpoint(ctx, state)
        started = time.monotonic()
        try:
            result = dispatch(job, ctx, timeout=limit)
        except BaseException:
            recover(ctx, state)
            raise
        seconds = max(time.monotonic() - started, result.get("seconds", 0))
        phase = next(iter(result.get("phases") or []), {})
        stop = result.get("memory_stop") or phase.get("stop") or result.get("status")
        row = active | {
            "seconds": seconds,
            "stop": stop,
            "calls": result.get("calls", 0),
            "evaluated": result.get("evaluated", 0),
            "completed": phase.get("completed", 0),
        }
        for draft in a3.select(result, parent, top=3):
            metrics = next((r["metrics"] for r in result["programs"] if r["code"] == draft.solver), {})
            if metrics.get("failures") != 0 or metrics.get("feasible") != 1 or draft.id in pool:
                continue
            data = json.dumps(draft.to_dict(), indent=2).encode()
            history.atomic(ctx.run_dir / "drafts" / (draft.id + ".json"), data)
            row.update(draft=draft.id, draft_hash=digest(data))
            pool[draft.id] = draft
            break
        outcome = "provisional gain" if row.get("draft") else "no verified gain"
        if row.get("draft"):
            for attempt in phase.get("attempts", []):
                if attempt.get("digest") == evolve_store.digest(pool[row["draft"]].solver):
                    row["idea"] = experience.label(attempt.get("idea"))
                    break
        state["lessons"].append(
            f"{name} — {outcome}, {row['completed']} measured variants, stop {stop} " + row.get("idea", "")
        )
        state["slices"].append(row)
        state.pop("active")
        state["spent"] += seconds
        if (
            not row["calls"]
            or result.get("memory_stop")
            or result.get("status") == "error"
            or stop == "provider unavailable"
            or seconds < 0.01
        ):
            state["status"] = "paused"
            checkpoint(ctx, state)
            return state
        checkpoint(ctx, state)
    state.update(status="complete")
    checkpoint(ctx, state)
    return state


def session(settings, problem, folder, python, minutes, resume):
    key, parents, provenance, formulation, papers, train = sources(settings, problem)
    expected = {
        "problem": problem.slug,
        "key": registry.key_id(key),
        "budget": minutes * 60,
        "parents": provenance,
        "models": list(config.paired_pair(settings.paired).values()),
        "inputs": digest(
            [
                formulation.to_dict(),
                papers,
                [(c.to_dict(), digest(Path(c.path).read_bytes())) for c in [*problem.public, *train]],
            ]
        ),
        "protocol": digest(
            [
                STAGES,
                settings.budget,
                settings.reasoning,
                str(python),
                {
                    str(file.relative_to(settings.root)): digest(file.read_bytes())
                    for file in (settings.root / "fora").rglob("*.py")
                },
            ]
        ),
    }
    ctx = Context(folder, settings, python, Budget({}), workers=1)
    if resume:
        state = history.read(folder / CHECKPOINT)
        if any(k not in state or state[k] != v for k, v in expected.items()):
            raise ValueError("session missing or inputs changed. Choose a new session")
        ctx.experience = history.read(folder / "experience.json")
        if digest(ctx.experience) != state["notes_hash"] or dossier.load(folder) != papers:
            raise ValueError("frozen research context changed")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        ctx.experience = experience.snapshot(settings, problem, key, folder)
        ctx.save("experience.json", ctx.experience)
        if papers:
            dossier.save(folder, papers)
        state = expected | {
            "started": time.time(),
            "status": "ready",
            "spent": 0,
            "slices": [],
            "lessons": [],
            "notes_hash": digest(ctx.experience),
            "agenda": research.agenda(ctx.experience),
        }
        ctx.save("research-plan.json", state["agenda"])
        checkpoint(ctx, state)
    try:
        return conduct(ctx, problem, formulation, train, parents, state)
    finally:
        history.capture(settings, problem.slug, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*")
    parser.add_argument("--minutes", type=int, default=120)
    parser.add_argument("--session", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", args.session) or args.minutes < 5:
        parser.error("supply a safe session name and at least five minutes")
    settings = config.load(
        overrides={"combined": {"enabled": True, "independent": False, "iterative_search": True}}
    )
    python = args.python or coordinator.algorithm_python(settings.root)
    if not python or not Path(python).is_file() or not settings.evolve_python.is_file():
        parser.error("missing algorithm environment or evolution worker environment")
    known = {p.slug: p for p in problems.load_all(settings.data_dir)}
    if unknown := set(args.slugs) - known.keys():
        parser.error(f"unknown problems {sorted(unknown)}")
    # Fail before any request if process-tree accounting is unavailable or a problem has no safe seed.
    evolve_store.descendants(os.getpid(), strict=True)
    if memwatch.footprint_mb(os.getpid()) is None:
        parser.error("cannot monitor physical memory on this host")
    slugs = list(dict.fromkeys(args.slugs or known))
    base = settings.root / "state" / "evolution"
    batch = base / "batches" / (args.session + ".json")
    manifest = {"problems": slugs, "minutes": args.minutes, "registry": str(registry.location(settings))}
    if args.resume and history.read(batch) != manifest:
        parser.error("no matching session for these problems, registry and budget")
    if not args.resume and (batch.exists() or any((base / s / args.session).exists() for s in slugs)):
        parser.error("session already exists. Supply --resume or use a new name")
    for slug in slugs:
        try:
            sources(settings, known[slug])
        except ValueError as exc:
            parser.error(str(exc))

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            history.atomic(batch, json.dumps(manifest, indent=2))
        for slug in slugs:
            folder = base / slug / args.session
            status = session(settings, known[slug], folder, python, args.minutes, args.resume and folder.exists())
            if status["status"] != "complete":
                raise SystemExit(f"{slug} paused. Inspect {folder/CHECKPOINT} before resuming.")


if __name__ == "__main__":
    main()
