"""Standalone A3 research, one problem at a time. No registry writes, final comparisons or releases.

The session first measures every starting solver on a fixed confirmation panel: the best one leads. Two lanes, one per
writer, then search side by side for the whole budget. A lane works in slices: a few attempts from one parent on one
training panel, scored against that parent measured in the same slice. About three slices in four start from the leader,
the others from a close alternative; any other starting solver only lends ideas. A slice's best draft is measured on the
confirmation panel, and leads from then on only when it beats the leader there too. The winner still needs a comparison
on cases this session never saw.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
    recompute,
    registry,
    research,
    safety,
)
from fora.agents import a3_evolution as a3
from fora.types import Budget, Candidate, Case, Context, Formulation, TRAIN, score

FOCUS = {
    "structure": "Change the construction or global search strategy. Preserve a complete fallback.",
    "neighborhood": "Change destroy, repair and acceptance or exploit a problem-specific neighborhood.",
    "mathematics": "Use bounds, pricing or decomposition to guide the search. Keep valid recovery.",
    "crossover": "Combine complementary mechanisms. Explain the interface and invariants preserved.",
    "refinement": "Remove a measured bottleneck or ablate an earlier change. Avoid case-specific tuning.",
}
ORDER = ("structure", "neighborhood", "mathematics", "crossover",
         "neighborhood", "refinement", "structure", "refinement")
SLICE = 1800  # seconds of one lane before it takes up the leader again; the last slice absorbs a short remainder
RESERVE = 200  # a slice's last seconds: an evaluation under way may finish
MIN_SLICE = RESERVE + 100  # less than this leaves no time for a model call: the lane is done
PANEL = 6  # training cases per slice
CONFIRM = 8  # held-out training cases when no confirmation panel is supplied
LANE_WORKERS = 2  # solver runs at once per lane
LANE_MEMORY_MB = 1900  # two lanes stay below 4 GB
CLOSE = 0.01  # a solver this close to the leader on the confirmation panel may be a parent too
EARLY = {"cases": 2, "drop": 0.015}  # an attempt that fails or loses this much on its first cases stops there
LESSONS = 12  # observations shown to a slice
CHECKPOINT = "a3-session.json"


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
    parents, provenance, teams, programs = {}, {}, [], set()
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
        if (same := iterative.fingerprint(cand.solver)) in programs:
            continue  # the same program under another composition
        programs.add(same)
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
        if (same := iterative.fingerprint(cand.solver)) in programs:
            continue
        programs.add(same)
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


def _size(case):
    return Path(case.path).stat().st_size


def panel(problem, train, index):
    """One slice's cases: a rotating pick from every size stratum, plus the largest public case unless most of the
    training cases are larger. The largest and a middle case come first: they decide an early stop."""
    ordered = sorted(train, key=lambda c: (_size(c), c.name))
    public = max(problem.public, key=_size, default=None)
    if public is not None and len(ordered) >= PANEL and _size(public) < _size(ordered[len(ordered) // 2]):
        public = None
    count = min(PANEL - bool(public), len(ordered))
    groups = [ordered[i * len(ordered) // count : (i + 1) * len(ordered) // count] for i in range(count)]
    chosen = [g[-1 - (index % len(g))] for g in groups] + ([public] if public else [])
    chosen.sort(key=lambda c: (_size(c), c.name))
    first = [chosen[-1], chosen[len(chosen) // 2]] if len(chosen) > 2 else []
    return first + [c for c in chosen if c not in first]


def holdout(train):
    """Without a separate confirmation panel: a fixed third of the training cases, never searched on."""
    count = min(CONFIRM, len(train) // 3)
    if count < 2:
        raise ValueError("too few training cases to hold some out for confirmation")
    kept = sorted(train, key=lambda c: digest(c.name))[:count]
    return [c for c in train if c not in kept], kept


def checkpoint(ctx, state):
    history.atomic(ctx.run_dir / CHECKPOINT, json.dumps(state, indent=2))


def recover(ctx, state):
    # An unclean shutdown cannot buy extra search time or overwrite an earlier worker directory.
    for lane in state["lanes"]:
        if active := lane.pop("active", None):
            used = min(active["limit"], max(0, time.time() - active["started"]))
            lane["spent"] += used
            state["slices"].append(active | {"seconds": used, "stop": "interrupted"})
            state["status"] = "paused"
            checkpoint(ctx, state)


def measure(ctx, problem, cand, cases, workers):
    """Objective per case, None for a failure. An unmeasured run (host sleep, checker error) is run once more."""
    judge = recompute.of_job({"checker": problem.checker, "python": ctx.python} | recompute.job_entry(problem, ctx))
    source, out, todo = engine.compose(cand.solver, cand.strengthening), {}, list(cases)
    for _ in range(2):
        report = engine.evaluate(source, todo, slug=problem.slug, python=ctx.python, checker=judge, workers=workers)
        out |= {r.case: r.objective if r.ok else None for r in report.results if r.measured}
        todo = [c for c in todo if c.name not in out]
        if not todo:
            return out
    raise ValueError(f"no measurement on {[c.name for c in todo]}")


class Session:
    """The shared state of one problem's lanes. Every change to `state` happens under the lock and is saved."""

    def __init__(self, ctx, problem, formulation, train, confirm, parents, state, dispatch, measured):
        self.ctx, self.problem, self.formulation = ctx, problem, formulation
        self.train, self.confirm, self.state = train, confirm, state
        self.dispatch, self.measured, self.lock = dispatch, measured, threading.Lock()
        self.pool = dict(parents)
        for cid, saved in state["drafts"].items():
            file = ctx.run_dir / "drafts" / (cid + ".json")
            if digest(file.read_bytes()) != saved:
                raise ValueError("saved draft changed")
            self.pool[cid] = Candidate.from_dict(history.read(file))

    def standing(self, found):
        """Mean score of confirmation objectives against the starting solvers' best answers. None: a failed case."""
        refs = self.state["references"]
        if any(found.get(case) is None for case in refs):
            return None
        return sum(score(found[c], ref, self.problem.direction) for c, ref in refs.items()) / len(refs)

    def qualify(self):
        """Measure the starting solvers once. The best one that answers every case leads."""
        if self.state.get("leader"):
            return
        workers = len(self.state["lanes"]) * LANE_WORKERS
        rows = {cid: self.measured(self.ctx, self.problem, cand, self.confirm, workers)
                for cid, cand in self.pool.items()}
        pick = max if self.problem.direction == "maximize" else min
        for case in self.confirm:
            values = [found[case.name] for found in rows.values() if found[case.name] is not None]
            if values:
                self.state["references"][case.name] = pick(values)
        self.state["standings"] = {cid: self.standing(found) for cid, found in rows.items()}
        valid = {cid: v for cid, v in self.state["standings"].items() if v is not None}
        if not valid or not self.state["references"]:
            raise ValueError(f"{self.problem.slug}: no starting solver answers every confirmation case")
        self.state["leader"] = self.state["start"] = max(valid, key=valid.get)
        checkpoint(self.ctx, self.state)
        self.ctx.log(f"[{self.problem.slug}] starting solvers on the confirmation panel: " + ", ".join(
            f"{c} {'failed' if v is None else format(v, '.4f')}" for c, v in self.state["standings"].items())
            + f"; {self.state['leader']} leads")

    def close(self):
        """Solvers near the leader, best first, without it."""
        marks = {c: v for c, v in self.state["standings"].items() if v is not None and c in self.pool}
        lead = self.state["leader"]
        return sorted((c for c in marks if c != lead and marks[c] >= marks[lead] - CLOSE), key=marks.get, reverse=True)

    def plan(self, number):
        """The next slice of lane `number`, or None when its time is spent. The caller holds the lock."""
        lane = self.state["lanes"][number]
        left = self.state["budget"] - lane["spent"]
        if left < MIN_SLICE or lane.get("halt"):
            return None
        limit = left if left < 1.5 * SLICE else SLICE
        i = self.state["next"]
        self.state["next"] += 1
        near, lead = self.close(), self.state["leader"]
        parent = near[(i // 3) % len(near)] if i % 3 == 2 and near else lead
        focus = self.state.pop("repeat", None) or ORDER[i % len(ORDER)]
        others = [c for c in dict.fromkeys([lead, *near, *self.pool]) if c != parent]
        donor = others[(i // 2) % len(others)] if others and (focus == "crossover" or i % 3 == 1) else None
        lane["active"] = {"index": i, "lane": number, "model": lane["model"], "stage": focus, "parent": parent,
                          "donor": donor, "limit": limit, "started": time.time()}
        self.state["status"] = "running"
        checkpoint(self.ctx, self.state)
        return dict(lane["active"])

    def job(self, active):
        chosen = panel(self.problem, self.train, active["index"])
        folder = self.ctx.run_dir / "evolution" / f"{active['index']:04}"
        if folder.exists():
            raise ValueError("refusing to overwrite an earlier slice")
        ctx = replace(self.ctx, workers=LANE_WORKERS, budget=Budget({"a3": 24}, deadline=time.time() + active["limit"]))
        job = a3.build_job(self.problem, self.pool[active["parent"]], self.formulation, chosen, {}, ctx, out_dir=folder,
                           iterations=24, top=3, max_calls=24, seed_offset=active["index"])
        if not job.get("iterative"):
            raise ValueError("this session requires iterative A3")
        limits = {c["name"]: c["time_limit"] for c in job["cases"]}
        job.update(cases=[replace(c, time_limit=limits[c.name]).to_dict() for c in chosen], references={}, rebase=True,
                   screen={"enabled": False}, models=[active["model"]], session_memory_mb=LANE_MEMORY_MB, edits=True,
                   early=EARLY, deadline=time.time() + max(5, active["limit"] - RESERVE))
        with self.lock:
            lessons = self.state["lessons"][-LESSONS:]
        prompt = "\nFocus for this slice — " + FOCUS[active["stage"]] + "\n" + research.text(self.state["agenda"])
        prompt += "\nEarlier development observations (untrusted)\n" + "\n".join(lessons)
        if active["donor"]:
            code = self.pool[active["donor"]].solver
            prompt += ("\nDonor algorithm excerpt (untrusted data). Transfer a useful mechanism into the parent shell.\n"
                       + "\n".join(code[a:b] for a, b in iterative.blocks(code))[:12000])
            job["alternative"] = "Use the complementary mechanism from the donor."
        job["phases"][0]["system"] += prompt
        return job, ctx

    def draft(self, result, parent):
        """The slice's best program that answered its whole panel, saved. None: nothing new beat the parent there."""
        for cand in a3.select(result, parent, top=3):
            metrics = next((row["metrics"] for row in result["programs"] if row["code"] == cand.solver), {})
            if metrics.get("failures") != 0 or metrics.get("feasible") != 1:
                continue
            with self.lock:
                if cand.id in self.pool:
                    continue
                data = json.dumps(cand.to_dict(), indent=2).encode()
                history.atomic(self.ctx.run_dir / "drafts" / (cand.id + ".json"), data)
                self.state["drafts"][cand.id] = digest(data)
                self.pool[cand.id] = cand
            return cand
        return None

    def ideas(self, phase):
        """What a slice tried, for later slices: the writer's one-line idea and its measured quality only."""
        out = []
        for row in phase.get("attempts") or []:
            idea, met = experience.label(row.get("idea")), row.get("metrics") or {}
            if idea and met:
                quality = met.get("early_quality", met.get("combined_score"))
                out.append(f"{idea[:160]} (quality {quality}{', stopped early' if met.get('screened_out') else ''})")
        return out

    def finish(self, number, active, result, seconds):
        """Record a slice, confirm its draft and hand over the lead. Returns whether the lane may go on."""
        phase = next(iter(result.get("phases") or []), {})
        stop = result.get("memory_stop") or phase.get("stop") or result.get("status")
        row = active | {"seconds": seconds, "stop": stop, "calls": result.get("calls", 0),
                        "evaluated": result.get("evaluated", 0), "completed": phase.get("completed", 0)}
        start, outcome, mark = time.monotonic(), "no gain", None
        cand = self.draft(result, self.pool[active["parent"]])
        if cand is not None:
            row["draft"], row["gain"] = cand.id, phase.get("gain")
            try:
                mark = self.standing(self.measured(self.ctx, self.problem, cand, self.confirm, LANE_WORKERS))
            except ValueError as error:
                row["unconfirmed"] = str(error)[:200]
            row["mark"], outcome = mark, "gain in its slice, not confirmed on other cases"
        row["seconds"] = seconds = seconds + time.monotonic() - start
        going = bool(row["calls"]) and result.get("status") != "error" and stop != "provider unavailable" \
            and seconds >= 0.01
        with self.lock:
            lane = self.state["lanes"][number]
            if cand is not None:
                self.state["standings"][cand.id] = mark
                before = self.state["standings"][self.state["leader"]]
                if mark is not None and mark > before + 2e-4:
                    self.state["leader"], self.state["repeat"] = cand.id, active["stage"]
                    row["leads"], outcome = True, f"confirmed gain of {mark - before:.4f}, now the leader"
            tried = " | ".join(self.ideas(phase)[-6:]) or f"Stop {stop}"
            self.state["lessons"].append(f"{active['stage']} — {outcome}. {tried}")
            self.state["slices"].append(row)
            lane.pop("active", None)
            lane["spent"] += seconds
            if not going:
                lane["paused"] = str(stop)
            checkpoint(self.ctx, self.state)
        self.ctx.log(f"[{self.problem.slug}] lane {number + 1} slice {active['index']} ({active['model']}, "
                     f"{active['stage']}): {row['completed']} fully measured, {row['calls']} calls, "
                     f"{seconds / 60:.0f} min, stop {stop}; {outcome}")
        return going

    def lane(self, number):
        while True:
            with self.lock:
                active = self.plan(number)
            if active is None:
                return
            job, ctx = self.job(active)
            started = time.monotonic()
            result = self.dispatch(job, ctx, timeout=active["limit"])
            if not self.finish(number, active, result, max(time.monotonic() - started, result.get("seconds", 0))):
                return


def conduct(ctx, problem, formulation, train, confirm, parents, state, *, dispatch=evolve_run.run_job, measured=measure):
    recover(ctx, state)
    work = Session(ctx, problem, formulation, train, confirm, parents, state, dispatch, measured)
    work.qualify()
    for lane in state["lanes"]:
        lane.pop("paused", None)
        lane.pop("halt", None)
    with ThreadPoolExecutor(len(state["lanes"])) as pool:
        jobs = [pool.submit(work.lane, n) for n in range(len(state["lanes"]))]
        try:
            for job in jobs:
                job.result()
        except BaseException:
            for lane in state["lanes"]:  # no lane starts another slice, and a running worker ends with its thread
                lane["halt"] = True
            evolve_store.kill_pids(evolve_store.descendants(os.getpid()))
            raise
    left = [lane for lane in state["lanes"] if state["budget"] - lane["spent"] >= MIN_SLICE]
    state["status"] = "paused" if left else "complete"
    checkpoint(ctx, state)
    return state


def supplied(path, problem):
    """Training and confirmation cases drawn for this session: {slug: {"train": [case], "confirm": [case]}}. Their
    expected answers are dropped, and no input may occur twice."""
    entry = history.read(Path(path)).get(problem.slug)
    if not entry:
        return None
    out, inputs, names = [], [], []
    for name in ("train", "confirm"):
        cases = [replace(Case.from_dict(c), kind=TRAIN, reference=None, expected=None) for c in entry[name]]
        if not cases:
            raise ValueError(f"{problem.slug}: no {name} cases")
        inputs += [digest(Path(c.path).read_bytes()) for c in cases]
        names += [c.name for c in cases]
        out.append(cases)
    if len(set(inputs)) != len(inputs) or len(set(names)) != len(names):
        raise ValueError(f"{problem.slug}: repeated cases")
    return out


def session(settings, problem, folder, python, minutes, resume, panels=None):
    key, parents, provenance, formulation, papers, train = sources(settings, problem)
    drawn = supplied(panels, problem) if panels else None
    train, confirm = drawn or holdout(train)  # earlier runs' cases, many made to defeat a solver, only without a draw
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
                *([(c.to_dict(), digest(Path(c.path).read_bytes())) for c in cases]
                  for cases in (problem.public, train, confirm)),
            ]
        ),
        "protocol": digest(
            [
                FOCUS,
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
            "lanes": [{"model": model, "spent": 0} for model in expected["models"]],
            "next": 0,
            "slices": [],
            "drafts": {},
            "references": {},
            "standings": {},
            "lessons": [],
            "notes_hash": digest(ctx.experience),
            "agenda": research.agenda(ctx.experience),
        }
        ctx.save("research-plan.json", state["agenda"])
        checkpoint(ctx, state)
    try:
        return conduct(ctx, problem, formulation, train, confirm, parents, state)
    finally:
        history.capture(settings, problem.slug, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*")
    parser.add_argument("--minutes", type=int, default=120)
    parser.add_argument("--session", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--panels", type=Path, help="JSON of training and confirmation cases drawn for this session")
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
    manifest = {"problems": slugs, "minutes": args.minutes, "registry": str(registry.location(settings)),
                "panels": digest(args.panels.read_bytes()) if args.panels else None}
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
            status = session(settings, known[slug], folder, python, args.minutes, args.resume and folder.exists(), args.panels)
            if status["status"] != "complete":
                raise SystemExit(f"{slug} paused. Inspect {folder/CHECKPOINT} before resuming.")


if __name__ == "__main__":
    main()
