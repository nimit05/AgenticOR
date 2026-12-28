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
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    panel_worker,
    registry,
    research,
    safety,
    suites,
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
LANE_MEMORY_MB = 1750  # includes the controller in each lane, including during confirmation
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


def sources(settings, problem, panels=None):
    """Eligible controls, compatible verified baselines and the checksum-pinned working copy for research."""
    key = registry.key_of(problem, settings)
    view = registry.view(settings, key)
    parents, provenance, teams, programs = {}, {}, [], set()
    local = (settings.runs_dir / problem.slug).glob("*/team/state.json")
    archived = history.combined_states(settings, problem.slug, view["key_id"])
    states = {f.resolve() for f in (*local, *archived)}
    for state in sorted(states, key=lambda f: (f.stat().st_mtime, str(f)), reverse=True):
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
    # A reviewed working copy may compete in research. Its score and authority never come from the original.
    protected = settings.root / "benchmarks/protected"
    entry = history.read(protected / "manifest.json").get(problem.slug, {})
    working = entry.get("working")
    if (working and entry["key"] == key and entry["incumbent"] == view["incumbent"]
            and entry["incumbent"] in view["eligible"] and entry["incumbent"] not in view["suspended"]
            and working not in view["suspended"]):
        file = protected / problem.slug / "working.py"
        raw = file.read_bytes()
        if digest(raw) != working:
            raise ValueError(f"{problem.slug}: working copy hash mismatch")
        cand = Candidate(body(raw), "research", method="deadline correction")
        if engine.compose(cand.solver).encode() != raw:
            raise ValueError("working copy does not reproduce")
        if iterative.fingerprint(cand.solver) not in programs:
            programs.add(iterative.fingerprint(cand.solver))
            parents[cand.id] = cand
            provenance[cand.id] = {"source": str(file), "sha256": working}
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
    if panels and not formulation:
        entry = history.read(Path(panels)).get(problem.slug, {})
        if entry.get("key") == view["key_id"] and entry.get("formulation"):
            formulation = Formulation.from_dict(entry["formulation"])
    if not formulation or (not panels and not train) or not problem.checker:
        raise ValueError(f"{problem.slug} needs a compatible formulation, published checker and TRAIN inputs")
    return key, parents, provenance, formulation, papers, sorted(train, key=lambda c: c.name)


def case_hash(case):
    # Only the canonical exact hash is needed. The loose hash sorts huge distance matrices.
    return digest(suites.canonical(json.loads(Path(case.path).read_bytes())).encode())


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
    source = engine.compose(cand.solver, cand.strengthening)
    return panel_worker.objectives(source, cases, slug=problem.slug, python=ctx.python, checker=problem.checker,
                                   workers=workers, limit=LANE_MEMORY_MB)


class Session:
    """The shared state of one problem's lanes. Every change to `state` happens under the lock and is saved."""

    def __init__(self, ctx, problem, formulation, train, confirm, parents, state, dispatch, measured):
        self.ctx, self.problem, self.formulation = ctx, problem, formulation
        self.train, self.confirm, self.state = train, confirm, state
        self.dispatch, self.measured, self.lock = dispatch, measured, threading.Lock()
        if not 1 <= len(state["lanes"]) <= 2:
            raise ValueError("A3 supports at most two lanes under the shared memory budget")
        self.pool = dict(parents)
        for cid, saved in state["drafts"].items():
            file = ctx.run_dir / "drafts" / (cid + ".json")
            if digest(file.read_bytes()) != saved:
                raise ValueError("saved draft changed")
            self.pool[cid] = Candidate.from_dict(history.read(file))

    def standing(self, found):
        """Mean score of confirmation objectives against the starting solvers' best answers. None: a failed case."""
        refs = self.state["references"]
        if not refs or set(refs) != {c.name for c in self.confirm}:
            raise ValueError("incomplete confirmation references")
        if any(found.get(case) is None for case in refs):
            return None
        return sum(score(found[c], ref, self.problem.direction) for c, ref in refs.items()) / len(refs)

    def qualify(self):
        """Measure the starting solvers once. The best one that answers every case leads."""
        if self.state.get("leader"):
            self.standing(self.state["references"])  # reject truncated checkpoints too
            return
        workers = LANE_WORKERS
        rows = {cid: self.measured(self.ctx, self.problem, cand, self.confirm, workers)
                for cid, cand in self.pool.items()}
        pick = max if self.problem.direction == "maximize" else min
        references = {}
        for case in self.confirm:
            values = [found[case.name] for found in rows.values() if found[case.name] is not None]
            if not values:
                raise ValueError(f"{self.problem.slug}: every starting solver failed confirmation case {case.name}")
            references[case.name] = pick(values)
        self.state["references"] = references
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
            if result.get("memory_stop"):
                raise MemoryError(result["memory_stop"])
            if not self.finish(number, active, result, max(time.monotonic() - started, result.get("seconds", 0))):
                return


def conduct(ctx, problem, formulation, train, confirm, parents, state, *, dispatch=evolve_run.run_job, measured=measure):
    recover(ctx, state)
    state.pop("memory_stop", None)
    work = Session(ctx, problem, formulation, train, confirm, parents, state, dispatch, measured)
    work.qualify()
    for lane in state["lanes"]:
        lane.pop("paused", None)
        lane.pop("halt", None)
    with ThreadPoolExecutor(len(state["lanes"])) as pool:
        jobs = [pool.submit(work.lane, n) for n in range(len(state["lanes"]))]
        try:
            for job in as_completed(jobs):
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
        raise ValueError(f"{problem.slug}: missing supplied panel")
    out, hashes, names = [], [], []
    for name in ("train", "confirm"):
        cases = []
        for raw in entry[name]:
            c = Case.from_dict(raw)
            file = (Path(path).resolve().parent / c.path).resolve()
            if "hashes" in entry and digest(file.read_bytes()) != entry["hashes"].get(c.name):
                raise ValueError(f"{problem.slug}: supplied panel hash mismatch")
            cases.append(replace(c, path=str(file), kind=TRAIN, reference=None, expected=None))
        if not cases:
            raise ValueError(f"{problem.slug}: no {name} cases")
        hashes += [case_hash(c) for c in cases]
        names += [c.name for c in cases]
        out.append(cases)
    if len(set(hashes)) != len(hashes) or len(set(names)) != len(names):
        raise ValueError(f"{problem.slug}: repeated cases")
    return out


def inputs(settings, problem, panels=None):
    key, parents, provenance, formulation, papers, train = sources(settings, problem, panels)
    if panels:
        entry = history.read(Path(panels)).get(problem.slug, {})
        if entry.get("key", registry.key_id(key)) != registry.key_id(key):
            raise ValueError(f"{problem.slug}: incompatible panel")
        train, confirm = supplied(panels, problem)
    else:
        train, confirm = holdout(train)
    exposed = {case_hash(c) for c in problem.public}
    if not panels:
        exposed.update(case_hash(c) for c in train)
    if any(case_hash(c) in exposed for c in confirm):
        raise ValueError("confirmation repeats a public or training case")
    return key, parents, provenance, formulation, papers, train, confirm


def export_inputs(folder, prepared):
    """Portable, local development bundle. No hidden evidence or prior programs."""
    folder.mkdir(parents=True, exist_ok=False)
    entries = {}
    for slug, (key, _, _, formulation, _, train, confirm) in prepared.items():
        entry = entries[slug] = {"key": registry.key_id(key), "formulation": formulation.to_dict(), "hashes": {}}
        for name, cases in (("train", train), ("confirm", confirm)):
            entry[name] = []
            for c in cases:
                raw = Path(c.path).read_bytes()
                sha = entry["hashes"][c.name] = digest(raw)
                path = Path(slug) / (sha + ".json")
                history.atomic(folder / path, raw)
                entry[name].append(replace(c, path=str(path), reference=None, expected=None).to_dict())
    history.atomic(folder / "panels.json", json.dumps(entries, indent=2))


def session(settings, problem, folder, python, minutes, resume, panels=None):
    key, parents, provenance, formulation, papers, train, confirm = inputs(settings, problem, panels)
    expected = {
        "problem": problem.slug,
        "key": registry.key_id(key),
        "budget": minutes * 60,
        "parents": provenance,
        "development": sorted({case_hash(c) for c in (*problem.public, *train, *confirm)}),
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
        result = conduct(ctx, problem, formulation, train, confirm, parents, state)
        if result["status"] == "complete":
            leader = result["leader"]
            cand = parents.get(leader)
            if cand is None:
                draft = folder / "drafts" / (leader + ".json")
                if digest(draft.read_bytes()) != result["drafts"][leader]:
                    raise ValueError("leader draft changed")
                cand = Candidate.from_dict(history.read(draft))
            if cand.id != leader:
                raise ValueError("leader identity mismatch")
            raw = engine.compose(cand.solver, cand.strengthening).encode()
            history.atomic(folder / "leader.py", raw)
            result["leader_sha256"] = digest(raw)
            checkpoint(ctx, result)
        return result
    except MemoryError as exc:
        recover(ctx, state)
        state.update(status="paused", memory_stop=str(exc))
        checkpoint(ctx, state)
        raise
    finally:
        history.capture(settings, problem.slug, folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*")
    parser.add_argument("--minutes", type=int, default=120)
    parser.add_argument("--session")
    parser.add_argument("--check", action="store_true", help="validate inputs only, without launching a search")
    parser.add_argument("--export-inputs", type=Path, help="write a portable development bundle and exit")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--panels", type=Path, help="JSON of training and confirmation cases drawn for this session")
    parser.add_argument("--python")
    args = parser.parse_args(argv)
    offline = args.check or args.export_inputs
    if not offline and (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", args.session or "") or args.minutes < 5):
        parser.error("supply a safe session name and at least five minutes")
    settings = config.load(
        overrides={"combined": {"enabled": True, "independent": False, "iterative_search": True}}
    )
    known = {p.slug: p for p in problems.load_all(settings.data_dir)}
    if unknown := set(args.slugs) - known.keys():
        parser.error(f"unknown problems {sorted(unknown)}")
    slugs = list(dict.fromkeys(args.slugs or known))
    if offline:
        prepared = {slug: inputs(settings, known[slug], args.panels) for slug in slugs}
        for slug, (_, parents, _, _, _, train, confirm) in prepared.items():
            print(f"{slug}: {len(parents)} parents, {len(train)} training, {len(confirm)} confirmation")
        if args.export_inputs:
            export_inputs(args.export_inputs, prepared)
        return
    python = args.python or coordinator.algorithm_python(settings.root)
    if not python or not Path(python).is_file() or not settings.evolve_python.is_file():
        parser.error("missing algorithm environment or evolution worker environment")
    # Fail before any request if process-tree accounting is unavailable or a problem has no safe seed.
    evolve_store.descendants(os.getpid(), strict=True)
    if memwatch.footprint_mb(os.getpid()) is None:
        parser.error("cannot monitor physical memory on this host")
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
            inputs(settings, known[slug], args.panels)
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
