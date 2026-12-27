"""The matched pilot: the paired runner (control) against the combined mode, on identical fresh evidence.

    python -m fora.pilot prepare SLUG ... --out DIR [--minutes N] [--history ROOT] [--set SECTION.KEY=VALUE]
    python -m fora.pilot launch-command DIR        # what a person runs, arm by arm; nothing here starts a run
    python -m fora.pilot evaluate DIR [--approve]  # after both arms finished
    python -m fora.pilot decide DIR [--earlier DIR ...] [--prices FILE]
    python -m fora.pilot report DIR [--earlier DIR ...] [--prices FILE] [--json]

Rules and limits: docs/PILOT.md. Generic: the problems are arguments.

prepare       Copies ONE snapshot (registry, state/, failure histories) into three places, DIR/<arm>/ and
              DIR/evaluator/, each with its own copy of the code in AgenticOR/ beside its own registry/. Every path the
              code writes derives from that root (fora.config.ROOT, fora.registry.location), so an arm's finalize
              publishes into its own registry and algorithms/ only. The arms' resolved protocols must be equal but for
              the mode itself. Then the evaluator freezes one suite per problem and closes its folder to reading.
evaluate      Freezes both shortlists, measures their union once (fora.selection.measure) and lets the unchanged rule
              (fora.selection.head_to_head) decide for each arm from its own contenders by replaying those
              measurements. Each arm's selected challenger goes through that arm's own C5 and C5A (fora.paired) in a
              disposable copy of its registry, against a token no registry has.
decide        A pure function of the evaluations (docs/PILOT.md, "Decision").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fora import (changes, combined, config, coordinator, engine, experience, feasibility, lessons, lineage, paired,
                  preflight, recompute, registry, selection, suites, tasks, team_evidence, tracks)
from fora import problem as problem_loader
from fora import required as required_list
from fora.agents import a5_checker as a5
from fora.types import ADV_VALIDATION, CHECKER_ERROR, PASS, VALIDATION, Budget, Candidate, Case, Context, Kit

VERSION = 1
MANIFEST, EVALUATION = "pilot.json", "evaluation.json"
SOURCE = "AgenticOR"  # the code copy of a place; its registry is the sibling folder "registry" (the default location)
LINKS = ("starter", ".envs", ".venv-evolve")  # read-only environments shared by every place
SEALED = ("runs", "state")  # the evaluator's folders no process can read between prepare and evaluate
DRAW, DRAWS = 900, 3  # the evaluation's draw numbers, apart from every draw a run makes (0, 100, 200); tries per suite
DEADLINE_SLACK_S = 300.0  # a case run or review in flight at a deadline may still finish
RECORD_KEYS = ("shortlist", "held", "control", "contenders", "outcome", "decision", "budget")
PINNED_MODELS = "run.paired=evaluator"  # with a track, [run] paired selects the pinned pair (fora.config.load)
DRY_TOKEN = "dry-run"  # no registry ever has this token, so a passing C5 can never publish
# The standing of an arm on one problem
ELIGIBLE, FALLBACK, NONE, UNRESOLVED = "eligible", "fallback", "none", "unresolved"
# Verdicts
ADVANCE, REPEAT, STOP, INCONCLUSIVE = "advance", "repeat", "stop", "inconclusive"


class Refused(RuntimeError):
    """The pilot cannot go on; nothing was measured."""


@dataclass(frozen=True)
class Arm:
    name: str
    flag: str  # of fora.run
    sets: tuple[str, ...]  # the settings the flag stands for
    jobs: int  # what one problem takes of fora.run's --concurrency


ARMS = (Arm("control", "--paired", (), 2), Arm("combined", "--combined", ("combined.enabled=true",), 1))
CONTROL, EXPERIMENT = (arm.name for arm in ARMS)


@dataclass(frozen=True)
class Place:
    """One isolated worktree: code, runs, state and algorithms under root, its registry beside it."""

    folder: Path

    @property
    def root(self) -> Path:
        return self.folder / SOURCE

    @property
    def registry(self) -> Path:
        return self.folder / "registry"

    @contextmanager
    def active(self):
        """Every registry call inside goes to this place's registry, whatever the caller's environment says."""
        before = os.environ.get(registry.ENV_VAR)
        os.environ[registry.ENV_VAR] = str(self.registry)
        try:
            yield self
        finally:
            if before is None:
                os.environ.pop(registry.ENV_VAR, None)
            else:
                os.environ[registry.ENV_VAR] = before

    def settings(self, sets=(), track: str | None = None):
        return tracks._load(coordinator.parse_sets(list(sets)), track, self.root)


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _write(path: Path, data: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str))
    temporary.replace(path)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def tree_digest(folder: Path) -> str:
    """SHA-256 over a folder's files (paths and bytes), without locks and the package ledger, whose manifest paths are
    redirected per copy."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        if path.name != registry.PACKAGES and not path.name.endswith(".lock"):
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def load_manifest(out: Path) -> dict:
    found = _read(Path(out) / MANIFEST)
    if not isinstance(found, dict) or found.get("version") != VERSION:
        raise Refused(f"{out} holds no readable {MANIFEST} of version {VERSION}")
    return found


def place_of(out: Path, name: str) -> Place:
    return Place(Path(out).resolve() / name)


# ------------------------------------------------------------------------------------------- prepare


def snapshot(place: Place, *, source: Path, history: Path, data: Path, live: Path, slugs: list[str]) -> None:
    """Copy what a run starts from into `place`: the code of `source`; the registry `live`; from `history` its state/
    (the usage ledger starts empty), algorithms/ and the failure histories of `slugs`, the only files a run reads from
    its earlier siblings (fora.lessons.import_earlier). Data and environments are links: no run writes them."""
    root = place.root
    root.mkdir(parents=True)
    shutil.copytree(source / "fora", root / "fora", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(source / "fora.toml", root / "fora.toml")
    link(place, source, data)
    for name in ("state", "algorithms"):
        if (history / name).is_dir():
            # Offline scoring panels contain portal labels, previous draws, and a separate registry.
            # They are not solver history. Only the explicitly selected registry is copied below.
            ignored = ["usage.jsonl", "*.lock"]
            if name == "state":
                ignored += ["scoring-*", "portal.json", "evolution", "experiment-*", "fast-*"]
            shutil.copytree(history / name, root / name, ignore=shutil.ignore_patterns(*ignored))
    for slug in slugs:
        for path in (history / "runs" / slug).rglob(lessons.FILE):
            target = root / path.relative_to(history)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)  # keeps its time: the newest runs are read first
    preflight.isolated_registry(live, place.folder)


def link(place: Place, source: Path, data: Path) -> None:
    for name, target in {"data": data, **{n: source / n for n in LINKS}}.items():
        if target.exists():
            (place.root / name).symlink_to(target.resolve(), target_is_directory=True)


def migrate(place: Place, history: Path, slugs: list[str], sets: list[str]) -> None:
    """The two registry migrations a launch needs (fora.preflight), done once on the snapshot, so that neither arm holds
    on evidence the live registry has not sealed yet."""
    with place.active():
        settings = tracks._load(coordinator.parse_sets(sets), None, history)  # lineage is traced in the original runs
        refused = [row for row in registry.seal_regressions(settings, slugs) if row["action"] == "refused"]
        if refused:
            raise Refused(f"the snapshot's regression evidence is damaged: {refused}")
        lineage.backfill(settings, slugs, apply=True)


def differences(control: dict, other: dict) -> list[str]:
    """The protocol paths where `other` differs from the control's protocol by more than the combined mode itself: its
    switch, its experiment id, and the two author tracks it does not have."""
    def of_the_mode(d: dict) -> bool:
        return d["path"] == "review.experiment" or (d["path"], d["now"]) == ("configuration.combined.enabled", True) \
            or (d["path"].startswith("review.tracks.") and d["now"] is None)

    return [d["path"] for d in config.protocol_differences(control, other) if not of_the_mode(d)]


def total_calls(settings) -> dict[str, int]:
    """The model calls per role a problem may make before its final step, as fora.paired.declare_budget grants them."""
    if combined.enabled(settings):
        return tasks.ceilings(settings)
    share = float(settings.paired.get("calls_per_track", 1.0))
    return {role: len(paired.track_names(settings)) * int(round(share * int(n)))
            for role, n in settings.budget["calls"].items()}


def conditions(matched: dict, start: dict, concurrency: int) -> str:
    """What two pilots must share for one to repeat the other: each arm's whole protocol per problem, what the problem
    starts from (`start`: its registry, failure histories and prior experiments, digested as copied), and the load and kind of the
    host, on which every time depends."""
    digests = {arm: {slug: config.protocol_digest(p) for slug, p in found.items()}
               for arm, found in matched["protocols"].items()}
    return _sha(json.dumps([digests, start, int(concurrency), matched["host"]], sort_keys=True))


def match_arms(arms: dict[str, Place], problems: dict, sets: list[str]) -> dict:
    """Resolve each arm's whole protocol per problem (models, budgets, limits, seed blocks, code, registry key: what a
    run freezes at launch, fora.paired.resolved_protocol) and refuse any difference but the mode's, other total calls
    or another starting snapshot. Returns it."""
    record: dict = {"protocols": {}, "snapshot": {}, "calls_total": {}}
    for arm in ARMS:
        place = arms[arm.name]
        with place.active():
            settings = place.settings([*sets, *arm.sets])
            code = config.code_revision(place.root / "fora")
            record["protocols"][arm.name] = {
                slug: paired.resolved_protocol(settings, p, code=code) for slug, p in problems.items()}
        record["calls_total"][arm.name] = total_calls(settings)
        record["snapshot"][arm.name] = {"registry": tree_digest(place.registry),
                                        "state": tree_digest(place.root / "state"),
                                        "runs": tree_digest(place.root / "runs")}
        found = {slug: differences(record["protocols"][CONTROL][slug], protocol)
                 for slug, protocol in record["protocols"][arm.name].items()}
        if any(found.values()):
            raise Refused(f"the arms differ in more than the mode: {found}")
        for what in ("calls_total", "snapshot"):
            if record[what][arm.name] != record[what][CONTROL]:
                raise Refused(f"the arms do not start with the same {what}: {record[what]}")
    one = next(iter(record["protocols"][CONTROL].values()))
    return record | {"pair": one["review"]["pair"], "code": one["code"]["digest"],
                     "host": {"machine": os.uname().machine, "cpus": os.cpu_count()}}


def generators(history: Path, slug: str, names: list[str]) -> dict[tuple[str, str], Path]:
    """(track, kind) -> the newest generator A5 wrote for that suite kind in an earlier paired run of the problem. Both
    model families are A5 of one track each, so using both tracks' generators favours neither, and the code predates
    both arms."""
    found = {}
    for name in names:
        for kind, spec in a5.SUITES.items():
            paths = (history / "runs" / slug).glob(f"*/{name}/a5_private/suites/{spec['folder']}/generator.py")
            newest = max(paths, key=lambda p: p.stat().st_mtime, default=None)
            if newest is not None:
                found[name, kind] = newest
    return found


def witness_kits(history: Path, slug: str, names: list[str]) -> tuple[Path, ...]:
    """The tracks of the newest earlier paired run in which both left an A5 verifier: two that must agree on a witness
    when no checker is published (fora.recompute). Empty: there is none."""
    runs = sorted((history / "runs" / slug).glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True)
    found = (tuple(run / n for n in names) for run in runs)
    return next((kits for kits in found if len(recompute.Judge("", kits).verifiers()) == recompute.PAIR), ())


def freeze_suite(place: Place, problem, sets: list[str], pilot: str, *, history: Path, python: str,
                 write: bool = False, log=print, generator_pack: Path | None = None) -> list[dict]:
    """The neutral suite of one problem: ordinary and adversarial cases from each family's A5 generator on fresh seeds,
    frozen in the evaluator's own store (verified witnesses only, no input known to the snapshot in any role). A
    problem without earlier generators (or, without a published checker, earlier verifiers) needs `write`: both families
    then write theirs here, in the evaluator's folder (model calls), before any arm starts. Refused when a suite stays
    below its minimum: never a partial evaluation."""
    base = place.settings(sets)
    names = paired.track_names(base)
    earlier = {} if generator_pack else generators(history, problem.slug, names)
    minimum = {VALIDATION: "validation_min", ADV_VALIDATION: "adversarial_min"}
    rows = []
    store = suites.Store.of(base, problem.slug, problem)
    contexts = {}
    for name in names:
        settings = place.settings([*sets, PINNED_MODELS], track=name)
        contexts[name] = Context(place.root / "runs" / problem.slug / pilot / name, settings, python,
                                 Budget(dict(settings.budget["calls"]) if write else {"a5": 0}), log=log)
    kits = () if problem.checker else witness_kits(history, problem.slug, names)
    if not problem.checker and not kits:
        if write:
            kits = tuple(ctx.run_dir for ctx in contexts.values())
            for ctx in contexts.values():
                a5.prepare(problem, ctx)
        if len(recompute.Judge(python, kits).verifiers()) < recompute.PAIR:
            raise Refused(f"{problem.slug}: no published checker and no two A5 verifiers of an earlier paired run to "
                          "check witnesses; --write-generators lets both families write theirs (model calls)")
    for name, ctx in contexts.items():
        folder, ctx.kit_runs = ctx.run_dir, kits
        for kind in suites.SCORED_KINDS:
            source = earlier.get((name, kind))
            levels = None
            if generator_pack:
                folder_in = generator_pack / problem.slug / name / kind
                source = folder_in / "generator.py"
                levels = _read(folder_in / "knobs.json")
                if not (source.is_file() and isinstance(levels, list) and levels
                        and all(isinstance(k, dict) for k in levels)):
                    raise Refused(f"incomplete generator pack at {folder_in}")
            if source is None and not write:
                raise Refused(f"{problem.slug}: no earlier {kind} generator of {name}'s A5 under {history}/runs; "
                              "--write-generators lets both families write theirs before the arms start (model calls)")
            if source is not None:
                target = folder / "a5_private" / "suites" / a5.SUITES[kind]["folder"] / "generator.py"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            least = int(((base.data or {}).get("suites") or {}).get(minimum[kind], suites.MINIMUM[kind]))
            if levels:
                least = max(least, len(levels))
            for draw in range(DRAW, DRAW + DRAWS):
                cases, info = a5.draw_suite(problem, None, ctx, kind, draw=draw, write=write and source is None,
                                            neutral_pilot=True, knobs=levels)
                if not cases and info.get("error"):
                    why = info["error"]
                    continue
                try:
                    frozen = store.freeze(kind, cases, run=f"{problem.slug}/{pilot}", track=name, minimum=least,
                                          generator={k: v for k, v in info.items() if k != "cases"},
                                          info=info.get("cases") or {}, purpose="the pilot's neutral evaluation")
                except suites.EmptySuite as error:
                    why = str(error)
                    continue
                if frozen["suite"]["sufficient"]:
                    rows.append({"id": frozen["suite"]["id"], "track": name, "kind": kind,
                                 "cases": [row["exact"] for row in frozen["suite"]["cases"]],
                                 "generator": str(source) if source else "written by the evaluator",
                                 "version": hashlib.sha256(target.read_bytes()).hexdigest() if levels else info.get("version"),
                                 "knobs": levels or info.get("knobs")})
                    break
                why = f"{len(frozen['cases'])} usable case(s), {least} needed"
                store.retire(frozen["suite"]["id"], by=pilot, why="insufficient")
            else:
                raise Refused(f"{problem.slug}: no sufficient {kind} suite from {name}'s A5 generator: {why[:600]}")
    return rows


def suite_cases(place: Place, sets: list[str], problem, rows: list[dict]) -> list[Case]:
    """The frozen cases of `rows`, each name once (as fora.paired.finalize keeps them)."""
    store = suites.Store.of(place.settings(sets), problem.slug, problem)
    found: dict[str, Case] = {}
    for row in rows:
        record = store.suite(row["id"])
        if record is None:
            raise Refused(f"the frozen suite {row['id']} is gone from the evaluator's store")
        for case in map(store.case_of, record["cases"]):
            found.setdefault(case.name, case)
    return list(found.values())


def exposure(place: Place, sets: list[str], problem, cases: list[Case]) -> dict:
    """What an arm has seen of `cases`, in any role: {"unknown": why or None, "seen": {name: why}}."""
    with place.active():
        store = suites.Store.of(place.settings(sets), problem.slug, problem)
        unknown = store.snapshot().get("_unknown")
        return {"unknown": unknown, "seen": {} if unknown else store.overlaps(cases)}


def _seal(place: Place, *, closed: bool) -> None:
    for name in SEALED:
        folder = place.root / name
        if folder.exists() or not closed:
            folder.chmod(0 if closed else stat.S_IRWXU)


def prepare(slugs: list[str], out: Path, *, sets=(), source: Path = config.ROOT, history: Path | None = None,
            data: Path | None = None, python: str | None = None, concurrency: int = 1, write_generators: bool = False,
            log=print, generator_pack: Path | None = None) -> dict:
    """Build both arms and the evaluator's frozen suites under `out` (a new folder). Returns the manifest."""
    out, source, sets = Path(out).resolve(), Path(source).resolve(), list(sets)
    history = Path(history or source).resolve()
    data = Path(data or source / "data").resolve()
    if not slugs or len(set(slugs)) != len(slugs):
        raise Refused("name each problem once")
    if out.exists():
        raise Refused(f"{out} exists: every pilot has a folder of its own")
    reserved = {"registry.path", "run.track", "run.paired", *(s.split("=")[0] for arm in ARMS for s in arm.sets)}
    taken = sorted(reserved & {item.split("=")[0].strip() for item in sets})
    if taken:
        raise Refused(f"--set {taken}: the pilot sets these itself")
    live = registry.location(tracks._load(coordinator.parse_sets(sets), None, history))
    if any(out.is_relative_to(folder) for folder in (live, history / "runs", history / "state")):
        raise Refused(f"{out} lies inside live data")
    problems = {slug: problem_loader.load(coordinator.problem_dir(data, slug)) for slug in slugs}
    python = python or coordinator.algorithm_python(source)
    if not python:
        raise Refused("no algorithm environment")
    pilot = time.strftime("pilot-%Y%m%d-%H%M%S")
    evaluator, arms = place_of(out, "evaluator"), {arm.name: place_of(out, arm.name) for arm in ARMS}
    try:
        snapshot(evaluator, source=source, history=history, data=data, live=live, slugs=slugs)
        (evaluator.root / "state").mkdir(exist_ok=True)
        (evaluator.root / "runs").mkdir(exist_ok=True)
        target = evaluator.settings(sets)
        if combined.policy(target).continuity:
            source_settings = tracks._load(coordinator.parse_sets(sets), None, history)
            from fora import history as archive
            for problem in problems.values():
                experience.copy_history(source_settings, target, problem, log=log)
                key = registry.key_of(problem, target)
                notes = archive.projection(source_settings, problem.slug, registry.key_id(key), "",
                                           registry.view(source_settings, key).get("incumbent"))
                archive.atomic(experience._directory(target, key) / "archive" / "summary.json", json.dumps(notes))
        roots = (evaluator.registry, evaluator.root / "runs", target.state_dir / "experience")
        start = {slug: [tree_digest(folder / slug) for folder in roots]
                 for slug in slugs}  # before the migrations, which record when they ran
        migrate(evaluator, history, slugs, sets)
        for place in arms.values():  # copies of the one snapshot, taken before the evaluator draws anything
            shutil.copytree(evaluator.root, place.root, symlinks=True)
            preflight.isolated_registry(evaluator.registry, place.folder)
        matched = match_arms(arms, problems, sets)
        matched["conditions"] = conditions(matched, start, concurrency)
        frozen = {}
        for slug, problem in problems.items():
            with evaluator.active():
                frozen[slug] = freeze_suite(evaluator, problem, sets, pilot, history=history, python=python,
                                            write=write_generators, log=log, generator_pack=generator_pack)
                cases = suite_cases(evaluator, sets, problem, frozen[slug])
            for arm in ARMS:
                found = exposure(arms[arm.name], sets, problem, cases)
                if found["unknown"] or found["seen"]:
                    raise Refused(f"{slug}: the evaluation suite is not fresh for the {arm.name} arm: {found}")
        if generator_pack:
            used = {slug: [[r["track"], r["kind"], r["version"], r["knobs"]] for r in rows]
                    for slug, rows in frozen.items()}
            matched["generator_pack"] = _sha(json.dumps(used, sort_keys=True))
            matched["conditions"] = _sha(matched["conditions"] + matched["generator_pack"])
        manifest = {"version": VERSION, "pilot": pilot, "created": round(time.time(), 3), "slugs": list(slugs),
                    "sets": sets, "concurrency": int(concurrency), "arms": [asdict(arm) for arm in ARMS],
                    "matched": matched, "suites": frozen, "history": str(history), "registry": str(live)}
        _write(out / MANIFEST, manifest)
        _seal(evaluator, closed=True)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return manifest


def launch_commands(out: Path) -> list[tuple[str, str]]:
    """(what, shell command) in the order a person runs them: one arm after the other on the same host, so neither
    competes with the other for it, with the same number of problems at once; then the evaluation, from the evaluator's
    own copy of the same code."""
    manifest = load_manifest(out)
    options = [part for item in manifest["sets"] for part in ("--set", item)]
    rows = []

    def command(place: Place, *args: str) -> str:
        env = [f"{registry.ENV_VAR}={place.registry}", f"FORA_STATE_DIR={place.root / 'state'}"]
        return f"cd {shlex.quote(str(place.root))} && " + shlex.join(
            ["env", *env, str(place.root / "starter/.venv/bin/python"), "-m", *args])

    for arm in manifest["arms"]:
        # Keep the pilot's frozen policy independent of local auto-mode history.
        arm_config = manifest["matched"]["protocols"][arm["name"]][manifest["slugs"][0]]["configuration"]
        policy = (["--set", "combined.independent=" + str(arm_config["combined"]["independent"]).lower()]
                  if arm["flag"] == "--combined" and not any(
                      x.startswith("combined.independent=") for x in manifest["sets"]) else [])
        rows.append((arm["name"], command(place_of(out, arm["name"]), "fora.run", arm["flag"], *manifest["slugs"],
                                          "--run-id", manifest["pilot"], "--concurrency",
                                          str(manifest["concurrency"] * arm["jobs"]), *options, *policy)))
    rows.append(("evaluate", command(place_of(out, "evaluator"), "fora.pilot", "evaluate", str(Path(out).resolve()),
                                     "--approve")))
    return rows


# ------------------------------------------------------------------------------------------- reading an arm


@dataclass
class Shortlist:
    """One arm's closed run of one problem, as the evaluation needs it."""

    run_dir: Path
    pin: dict = field(default_factory=dict)
    budget: dict = field(default_factory=dict)  # budget.json
    record: dict = field(default_factory=dict)  # final/paired.json
    protocol: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)  # the frozen configuration
    entries: list[dict] = field(default_factory=list)  # {"name", "kind", "sha256", "text", "review", ...}
    control: str | None = None  # the pinned incumbent's sha256 while it is eligible
    kits: dict[str, Kit | None] = field(default_factory=dict)  # as finalize holds them: None for a defective verifier
    required: Kit | None = None  # the team's required list
    fallback: bool = False
    calls: dict = field(default_factory=dict)  # role -> calls charged for the whole problem before its final step
    chain_calls: int = 0  # A2 calls [fallback] grants on top, once per guaranteed chain that ran in a track
    c5_grant_s: float = 0.0  # what C5 gets from its start, even past the deadline (coordinator.release_deadline)
    chain_grant_s: float = 0.0  # what the final step's constructing chain gets from its start (coordinator.rescue)
    chain_started: float | None = None
    evidence: list[str] = field(default_factory=list)  # what is missing or unreadable: no decision without it
    reviews: list[str] = field(default_factory=list)  # required reviews that do not hold


def read_run(place: Place, run_dir: Path, problem) -> Shortlist:
    """A finished paired or combined run: the launch metadata authenticated, final/paired.json, the control, the
    compared historical versions with their exact registry bytes, and every shortlisted nominee, checked again by the
    functions fora.paired.finalize uses. A combined nominee that may not displace the control ("apart") is read too."""
    out = Shortlist(run_dir)
    out.record, out.pin, out.budget = (_read(run_dir / f, {}) for f in (
        Path(paired.FINAL) / paired.RECORD, paired.PIN, paired.BUDGET))
    if not (out.record and out.pin and out.budget):
        out.evidence.append(f"no finished {paired.FINAL}/{paired.RECORD} with its pin and budget")
        return out
    out.evidence += [f"{paired.FINAL}/{paired.RECORD} lacks {key!r}" for key in RECORD_KEYS if key not in out.record]
    if out.budget.get("hold") or (out.record.get("protocol") or {}).get("held"):
        out.evidence.append(f"the run held: {(out.record.get('decision') or {}).get('why')}")
    saved, integrity = paired.load_protocol(run_dir, out.budget)
    out.protocol = saved or {}
    out.overrides, report = paired.apply_protocol(saved, {}, problem, place.root, integrity=integrity)
    if not saved or report["held"]:
        out.evidence.append(f"its frozen protocol cannot be reproduced: {integrity or report.get('unrestorable')}")
    if not out.evidence:
        settings = tracks._load(out.overrides, None, place.root)
        key = registry.key_of(problem, settings)
        view = registry.view(settings, key)
        out.fallback = bool(view["fallback"])
        out.c5_grant_s = 60.0 * float(settings.budget.get("final_testing_minutes", 0))
        started = [e["time"] for e in (_read(run_dir / paired.FINAL / coordinator.STATE) or {}).get("history") or []
                   if (e.get("stage"), e.get("event")) == ("fallback", "start")]
        if started:
            out.chain_started = started[-1]
            out.chain_grant_s = 60.0 * float(selection.section(settings, "fallback").get("reserve_minutes", 10))
        _read_registry(out, settings, key, view["suspended"])
        _read_kits(out, settings)
        _read_nominees(out, settings, key, view["suspended"], problem, place.root)
    return out


def _read_registry(out: Shortlist, settings, key: dict, suspended) -> None:
    """The control and the historical contenders. One suspended since is no contender: its witness is
    a required case."""
    def review(sha: str) -> str | None:
        return coordinator.release_review_status(settings, key, sha)

    if out.record["control"]:
        text = Path(out.pin["path"]).read_text()
        sha = out.pin["sha256"]
        if _sha(text) != sha:
            out.evidence.append("the pinned incumbent's bytes changed")
        elif sha not in suspended:
            out.control = sha
            out.entries.append({"name": paired.CONTROL, "kind": "control", "sha256": sha, "text": text,
                                "review": review(sha)})
    for row in out.record.get("historical") or []:
        if row.get("name") in set(out.record["contenders"]) and row["sha256"] not in suspended:
            sha = row["sha256"]
            out.entries.append({"name": row["name"], "kind": "archived" if row.get("awaiting") else "historical",
                                "sha256": sha, "authors": coordinator.recorded_authors(settings, key, sha)["models"],
                                "origin": row.get("origin"), "review": review(sha),
                                "text": registry.solver_bytes(settings, key, sha).decode()})


def _read_kits(out: Shortlist, settings) -> None:
    defects = team_evidence.defects(out.run_dir) if combined.enabled(settings) else {}
    defective = {combined.VERIFIERS[side] for side, why in defects.items() if why}
    for name, folder in paired.kit_sources(out.run_dir, settings).items():
        kit = None if combined.enabled(settings) else _read(folder / coordinator.KIT)
        out.kits[name] = None if name in defective else Kit.from_dict(kit) if kit else a5.load_kit(folder)
    if combined.enabled(settings):
        try:
            out.required = team_evidence.Required(out.run_dir / combined.TEAM).kit()
        except team_evidence.Damaged as error:
            out.evidence.append(f"the team's required list: {error}")


def _read_nominees(out: Shortlist, settings, key: dict, suspended, problem, root: Path) -> None:
    team = combined.enabled(settings)
    pinned = {**out.overrides, "run": {**out.overrides.get("run", {}), "paired": str(out.run_dir / paired.PIN)}}
    found: dict[str, dict] = {}
    for name in paired.track_names(settings):
        folder = out.run_dir / name
        state = _read(folder / coordinator.STATE, {})
        track = state.get("paired") or {}
        if state.get("status") != "closed" or not track.get("closed") or not isinstance(track.get("calls_used"), dict):
            out.evidence.append(f"{name} did not close its shortlist with its calls")
            continue
        for role, n in track["calls_used"].items():
            out.calls[role] = out.calls.get(role, 0) + int(n)
        chains = sum((e.get("stage"), e.get("event")) == ("fallback", "start") for e in state.get("history") or [])
        out.chain_calls += chains * int(selection.section(settings, "fallback").get("calls", 6) or 0)
        if team:
            out.evidence.extend(team_evidence.shortlist_holds(out.run_dir, problem, track))
            track = track | {"audit": paired.portfolio_audit(out.run_dir, problem)}
        nominees = {(n.get("id"), n.get("line")): n for n in track.get("nominees") or []}
        for row in [*out.record["shortlist"], *(out.record.get("apart") or [])]:
            if row["track"] != name or row["sha256"] in suspended:
                continue
            try:
                cand = Candidate.from_dict(json.loads(
                    (folder / "solutions" / row["candidate"] / "candidate.json").read_text()))
            except (OSError, ValueError, TypeError) as error:
                out.evidence.append(f"nominee {row['name']} unreadable: {type(error).__name__}: {error}")
                continue
            text = engine.compose(cand.solver, cand.strengthening)
            if _sha(text) != row["sha256"]:
                out.evidence.append(f"nominee {row['name']}: its bytes changed since the shortlist froze")
                continue
            nominee = nominees.get((row["candidate"], row["line"]))
            reasons = ["not among the track's nominees"] if nominee is None else paired.check_nominee(
                folder, nominee, pin=out.pin, settings=tracks._load(pinned, name, root), track_rec=track)
            if team:
                cover = changes.team_coverage(folder, row["sha256"], out.pin)
                authors, status = list(cover.models), changes.attainable(settings, cover)
            else:
                authors, status = paired.nominee_authors(folder, row), registry.INDEPENDENT
                if len({config.family(m) for m in authors}) != 1:
                    reasons.append(f"its authors {authors} are not one family")
            out.reviews += [f"{row['name']}: {why}" for why in reasons]
            found[row["name"]] = {k: v for k, v in row.items() if k not in ("apart", "measured")} | {
                "kind": "nominee", "text": text, "_cand": cand, "authors": authors,
                "review": None if reasons else status, "review_status": status}
    apart = paired.set_apart(settings, key, found, out.control) if team else {}
    out.entries += [apart.get(name, entry) for name, entry in found.items()]


# ------------------------------------------------------------------------------------------- cost, budget, isolation


def usage(run_dir: Path, forbidden: list[str], calls: dict[str, int]) -> dict:
    """An arm's model use on one problem from its call records (calls*.jsonl anywhere below the run): attempted
    requests, replies, time spent waiting for them, and tokens per model. A reply without a token count makes "tokens"
    None, and so do fewer records than `calls` (role -> calls charged before the final step): an unknown cost is never a
    low one. A search worker is stopped with requests in flight, which are charged and leave no record, so of A3 and A4
    only a record of some call is asked. "leaks": how many records mention a path of `forbidden`."""
    out: dict = {"attempted": 0, "replies": 0, "wait_s": 0.0, "tokens": {}, "leaks": 0, "unreadable": 0}
    complete, recorded = True, dict.fromkeys(calls, 0)
    for path in sorted(Path(run_dir).rglob("calls*.jsonl")):
        with path.open(errors="replace") as handle:
            for line in filter(str.strip, handle):
                out["leaks"] += any(text in line for text in forbidden)
                try:
                    row = json.loads(line)
                    model = str(row["model"])
                except (ValueError, KeyError, TypeError):
                    out["unreadable"] += 1
                    continue
                out["attempted"] += 1
                role = str(row.get("role")).split(":")[0]
                if role in recorded and path.relative_to(run_dir).parts[0] != paired.FINAL:
                    recorded[role] += 1
                out["replies"] += "error" not in row
                out["wait_s"] += float(row.get("seconds") or 0.0)
                spent = row.get("usage") or {}
                counts = [spent.get(k) for k in ("prompt_tokens", "completion_tokens")]
                if all(isinstance(n, int) for n in counts):
                    held = out["tokens"].setdefault(model, [0, 0])
                    out["tokens"][model] = [held[0] + counts[0], held[1] + counts[1]]
                elif "error" not in row or "rejected" in row:
                    complete = False
    out["wait_s"] = round(out["wait_s"], 1)
    complete &= all(recorded[role] >= (min(n, 1) if role in ("a3", "a4") else n) for role, n in calls.items())
    if not complete or out["unreadable"] or not out["attempted"]:
        out["tokens"] = None
    return out


def budget_check(found: Shortlist, control: Shortlist) -> dict:
    """Whether an arm kept the matched budget of the problem: the same wall clock and the same total calls per role as
    declared by the control (both tracks together), no role above its total, development and the final step ended by
    their deadlines. What the coordinator grants is no overspending, in either arm: A3 may use the calls A4 left
    (searches: A4 does not apply), and a guaranteed chain has A2 calls of its own (rescue). So is the time C5, and
    the final step's guaranteed chain, get from their start, when that was before the deadline. A combined team's calls
    include its verifier sessions'.
    {"respected": True, False or None (unknown), "why"}."""
    mine, theirs = found.budget, control.budget
    totals = theirs.get("calls_total")
    if not totals or not found.calls or not isinstance(mine.get("calls_total"), dict):
        return {"respected": None, "why": ["declared or charged calls are not recorded"]}
    why = [f"{key} is {mine.get(key)}, the control's {theirs.get(key)}" for key in ("compute_minutes", "calls_total")
           if mine.get(key) != theirs.get(key)]
    granted = {"a2": found.chain_calls, "a3": max(0, int(totals.get("a4", 0)) - found.calls.get("a4", 0))}
    why += [f"{n} {role} calls charged, {totals.get(role, 0)} declared" for role, n in sorted(found.calls.items())
            if n > int(totals.get(role, 0)) + granted.get(role, 0)]
    account, c5_s = found.record.get("budget") or {}, (found.record.get(paired.TIMING) or {}).get("c5_s")
    late = {"tracks_unused_s": 0.0, "unused_s": 0.0}  # how long after its deadline each may end
    if isinstance(c5_s, (int, float)) and isinstance(account.get("unused_s"), (int, float)):
        late["unused_s"] = max(0.0, found.c5_grant_s - max(0.0, account["unused_s"] + c5_s))
    deadline = (account.get("clock") or account.get("declared") or {}).get("deadline")
    if found.chain_started is not None and isinstance(deadline, (int, float)):
        left = deadline + late["unused_s"] - found.chain_started
        late["unused_s"] += max(0.0, found.chain_grant_s - max(0.0, left))
    unknown = []
    for what, key in (("development", "tracks_unused_s"), ("the final step", "unused_s")):
        unused = account.get(key)
        if not isinstance(unused, (int, float)):
            unknown.append(f"when {what} ended is not recorded")
        elif unused < -DEADLINE_SLACK_S - late[key]:
            why.append(f"{what} ended {-unused:.0f} s after its deadline")
    return {"respected": False if why else None if unknown else True, "why": why or unknown}


def elapsed(found: Shortlist) -> float | None:
    """Wall-clock seconds from the declared budget (the problem's start) to the end of the arm's own final step, without
    the time a combined run's problem waited between the waves (fora.round: its clock stood still)."""
    values = [found.record.get("time"), found.record.get("seconds"), found.budget.get("declared")]
    if not all(isinstance(v, (int, float)) for v in values):
        return None
    paused = ((found.record.get("budget") or {}).get("clock") or {}).get("paused_s", 0.0)
    return round(values[0] + values[1] - values[2] - paused, 1)


def isolation(place: Place, run_dir: Path, used: dict) -> list[str]:
    """Development that crossed into the arm: a call record naming a path outside it, or lessons read from elsewhere."""
    found = [f"{used['leaks']} call record(s) name the evaluator's or the other arm's folder"] if used["leaks"] else []
    for path in run_dir.rglob(lessons.FILE):
        outside = [p for p in (_read(path) or {}).get("earlier_from") or [] if not Path(p).is_relative_to(place.root)]
        if outside:
            found.append(f"{path.relative_to(run_dir)} imported lessons from outside the arm: {outside[:3]}")
    return found


# ------------------------------------------------------------------------------------------- evaluate


def union_required(problem, evaluator: Place, sets: list[str], arms: dict, *, reserved: set[str]) -> tuple:
    """The union of both arms' required cases: every kit, the team's required list and each arm's registry suite,
    deduplicated by content with the stricter limit (fora.required.build)."""
    kits, missing = [], []
    for name, (place, found) in arms.items():
        kits += [(f"{name}/{label}", kit) for label, kit in found.kits.items() if kit is not None]
        kits += [(f"{name}/{combined.TEAM}", found.required)] if found.required else []
        with place.active():
            settings = place.settings(sets)
            suite = registry.regression_suite(settings, registry.key_of(problem, settings))
        missing += [f"{name} registry regression {row.get('name')}: {row.get('why')}" for row in suite["missing"]]
        kit = Kit(invariants=[], verifier="", tiny=[], stress=[], regression=suite["cases"])
        kits.append((f"{name}/registry", kit))
    with evaluator.active():
        cases, record = required_list.build(problem, evaluator.settings(sets), kits, reserved=reserved)
    record["problems"] = [*missing, *record["problems"]]
    return cases, record


def neutral_judge(problem, arms: dict, *, python: str):
    """Who judges every answer of the shared evaluation: the published checker, else ONE judge made of both arms'
    verifiers. All of them must accept an answer with one objective, or all must reject it; anything else is no verdict
    (fora.recompute.Judge). So no arm is judged by its own verifiers alone, and neither arm's opinion outweighs the
    other's."""
    folders = []
    for _, found in arms.values():
        ctx = Context(found.run_dir, None, python, Budget({}), kit_runs=paired.kit_runs(found.run_dir, found.kits))
        judge = recompute.checker_for(problem, ctx)
        if problem.checker:
            return judge
        folders += judge.runs
    return recompute.Judge(python, folders, required=len(folders))


def replay(measurement: dict[tuple[str, str], object]):
    """A runner that answers from the union's reports: the rows of the asked cases under the same label, so the
    selection rule sees exactly what was measured once. What was not measured raises (a missing measurement)."""
    def run(name: str, batch: list[Case], label: str, seed: int | None):
        report = measurement[name, label]
        wanted = {case.name for case in batch}
        return type(report)([row for row in report.results if row.case in wanted])

    return run


def select(found: Shortlist, names: dict[str, str], runs: dict, cases: list[Case], *, texts: dict, direction: str,
           policy, sealed: set[str]) -> tuple[dict, dict[str, list[str]]]:
    """One arm's decision from its own contenders under the unchanged rule. The final step's standing rules enter as
    blockers: an archive of unknown authorship never qualifies, a nominee needs its review, and one whose review status
    may not displace the incumbent (fora.paired.set_apart) is only measured. Returns (decision, blockers)."""
    control = next((e for e in found.entries if e["kind"] == "control"), None)
    blocked: dict[str, list[str]] = {}
    for entry in found.entries:
        why = []
        if entry["kind"] == "archived" and not entry["authors"]:
            why.append(coordinator.UNKNOWN_AUTHORS)
        if entry["kind"] == "nominee" and entry["review"] is None:
            why.append("no valid review of the complete solver")
        if entry.get("apart"):
            why.append(entry["apart"])
        if why:
            blocked[names[entry["sha256"]]] = why
    contenders = list(dict.fromkeys(names[e["sha256"]] for e in found.entries))
    if not contenders:
        return {"outcome": selection.UNRESOLVED, "winner": None, "why": "no contender", "suspend": None}, blocked
    return selection.head_to_head(
        contenders, cases, replay(runs), incumbent=names[control["sha256"]] if control else None, direction=direction,
        policy=policy, sealed=sealed, seeded={n: selection.takes_seed(texts[n]) for n in contenders},
        extra_blockers=blocked, label="pilot"), blocked


def dry_release(problem, arm: str, place: Place, evaluator: Place, found: Shortlist, entry: dict, decision: dict,
                required: tuple, *, python: str, approve: bool, log=print) -> dict:
    """The arm's own release step for its selected challenger: fora.paired's C5 of a nominee or of a historical version
    (public and required cases, a fresh final suite bound to the bytes, Docker as configured), then its approval path,
    the opposite model for one author family and both models for a solver both wrote (fora.changes.approve_mixed).
    It runs in a disposable copy of the arm's registry and state, against a token no registry has, so publication is
    always refused. Without `approve` the reviewers get no call and C5A is "not run", never passed."""
    dry = Place(evaluator.folder / "dry" / arm / problem.slug)
    run_dir = dry.root / "runs" / problem.slug / found.run_dir.name
    run_dir.mkdir(parents=True)
    link(dry, evaluator.root, evaluator.root / "data")
    for path in found.run_dir.iterdir():  # the run as the release step reads it, with a final folder of its own
        if path.name != paired.FINAL:
            (run_dir / path.name).symlink_to(path)
    shutil.copytree(place.root / "state", dry.root / "state",
                    ignore=shutil.ignore_patterns("usage.jsonl", "*.lock", "literature"))
    preflight.isolated_registry(place.registry, dry.folder)
    overrides = {**found.overrides, "run": {**found.overrides.get("run", {}), "paired": str(run_dir / paired.PIN)}}
    if not approve:
        overrides["tracks"] = {**overrides.get("tracks", {}), "cross_calls": 0}
    with dry.active():
        base = tracks._load(overrides, None, dry.root)
        key = registry.key_of(problem, base)
        own = registry.view(base, key)["incumbent"]
        if own not in (None, found.control, entry["sha256"]):  # not what this decision was made against
            registry.suspend(base, key, own, why="published by the arm's own final step (disposable copy)")
        shared = dict(overrides=overrides, root=dry.root, python=python, log=log, token=DRY_TOKEN, required=required,
                      control={"sha256": found.control} if found.control else None,
                      deadline=time.time() + float(found.budget["reserve_s"]))
        final = run_dir / paired.FINAL
        final.mkdir()
        if entry["kind"] == "nominee":
            result = paired._c5(problem, run_dir, final, entry, decision, found.pin, found.kits, **shared)
        else:
            out = paired._republish(problem, base, key, entry, decision, found.pin, found.kits, folder=final,
                                    workers=int(base.run.get("workers", 2)), **shared)
            result = (out.get("c5") or {}) | {"why": out["why"], "published": out["released"] is not None}
    if result.get("published"):
        raise RuntimeError("a dry C5 published")
    approval = result.get("approval") or {}
    reached = approval.get("requested") is True  # only after every deterministic check passed
    return {"c5": "pass" if reached else "fail" if result.get("gate") else "hold",
            "c5a": "not reached" if not reached else "not run" if not approve else
                   "pass" if result.get("passed") and approval.get("decision") == PASS else "hold",
            "review_status": approval.get("review_status") if approve else None,
            "why": "C5A was not requested" if reached and not approve else result.get("why"),
            "docker": (result.get("docker") or {}).get("status")}


def standing(found: Shortlist, decision: dict, release: dict | None) -> dict:
    """Where an arm stands: {"status", "sha" (the solver to submit as eligible), "kept"}. The control stands unless
    the evaluation suspended it. A challenger stands only after C5 and C5A passed; one they stopped leaves the control.
    A held decision, or an approval that is missing or on hold, is unresolved: counted, never guessed."""
    control = found.control if decision.get("suspend") is None else None
    winner = decision.get("winner") if decision["outcome"] in (selection.PROMOTE, selection.FIRST) else None
    if winner and release["c5"] == release["c5a"] == "pass":
        return {"status": ELIGIBLE, "sha": None, "winner": winner, "kept": False}
    if decision["outcome"] == selection.HOLD or (winner and release["c5"] != "fail"):
        return {"status": UNRESOLVED, "sha": None, "winner": None, "kept": False}
    if control:
        return {"status": ELIGIBLE, "sha": control, "winner": None, "kept": True}
    return {"status": FALLBACK if found.fallback else NONE, "sha": None, "winner": None, "kept": False}


def evaluate_problem(out: Path, manifest: dict, problem, *, python: str, approve: bool, started, log=print) -> dict:
    """One problem's evidence row. `started()` is called once, immediately before the suite is opened; anything missing
    before that leaves the suite sealed and the problem can be evaluated again."""
    slug, sets = problem.slug, manifest["sets"]
    evaluator = place_of(out, "evaluator")
    row: dict = {"slug": slug, "opened": False, "evidence": [], "arms": {}}
    arms: dict[str, tuple[Place, Shortlist]] = {}
    for arm in manifest["arms"]:
        place = place_of(out, arm["name"])
        run_dir = place.root / "runs" / slug / manifest["pilot"]
        with place.active():
            found = read_run(place, run_dir, problem)
        arms[arm["name"]] = place, found
        row["evidence"] += [f"{arm['name']}: {why}" for why in found.evidence]
    if row["evidence"]:
        return row
    control = arms[CONTROL][1]
    for arm in ARMS:
        place, found = arms[arm.name]
        others = [str(place_of(out, name).folder) for name in ("evaluator", *arms) if name != arm.name]
        used = usage(found.run_dir, others, found.calls)
        crossed = isolation(place, found.run_dir, used)
        prepared = manifest["matched"]["protocols"][arm.name][slug]
        changed = [d["path"] for d in config.protocol_differences(prepared, found.protocol)]
        if changed:  # the two prepared protocols differ in the mode only (match_arms)
            row["evidence"].append(f"{arm.name}: it did not run under the prepared conditions: {changed[:6]}")
        row["arms"][arm.name] = {"budget": budget_check(found, control), "usage": used, "seconds": elapsed(found),
                                 "reviews": found.reviews, "isolation": crossed, "own_decision": {
                                     k: (found.record.get("decision") or {}).get(k) for k in ("outcome", "released")}}
    if len({found.pin["sha256"] for _, found in arms.values()}) != 1:
        row["evidence"].append("the arms pinned different incumbents")
    with evaluator.active():
        scored = suite_cases(evaluator, sets, problem, manifest["suites"][slug])
    dropped: dict[str, str] = {}
    for name, (place, _) in arms.items():
        seen = exposure(place, sets, problem, scored)
        if seen["unknown"]:
            row["evidence"].append(f"{name}: what it was exposed to is unknown: {seen['unknown'][:300]}")
        dropped |= seen["seen"]
    row["overlap"] = len(dropped)
    with evaluator.active():  # the store's own label check: frozen, unretired, unchanged inputs
        store = suites.Store.of(evaluator.settings(sets), slug, problem)
        scored, refused = suites.honest([c for c in scored if c.name not in dropped], store)
    if refused:
        row["evidence"].append(f"{len(refused)} frozen case(s) no longer verify: {sorted(set(refused.values()))[:3]}")
    reserved = {c.name for c in [*problem.public, *scored]}
    required = union_required(problem, evaluator, sets, arms, reserved=reserved)
    row["evidence"] += required[1]["problems"]
    if row["evidence"]:
        return row

    started()
    row["opened"] = True
    ids = [r["id"] for r in manifest["suites"][slug]]
    try:
        measure_and_select(row, arms, evaluator, problem, scored, required, sets, python=python, approve=approve,
                           log=log)
        row["evidence"] += [f"after the measurement: {why}" for why in required_list.verify(*required)]
    finally:
        with evaluator.active():
            for sid in ids:
                store.retire(sid, by=manifest["pilot"], why="the pilot's one evaluation")
    row["cases"] = sorted(suites.hashes(case.path)[0] for case in scored)  # what was scored, not what was drawn
    return row


def measure_and_select(row: dict, arms: dict, evaluator: Place, problem, scored: list[Case], required: tuple,
                       sets: list[str], *, python: str, approve: bool, log=print) -> None:
    """Measure the union of both shortlists once, then decide, release (dry) and account per arm, into `row`."""
    checker = neutral_judge(problem, arms, python=python)
    controls = {found.control for _, found in arms.values()}
    entries = {e["sha256"]: e for _, found in arms.values() for e in found.entries}  # exact bytes run once
    names = {sha: paired.CONTROL if sha in controls else sha[:12] for sha in entries}
    texts = {names[sha]: entry["text"] for sha, entry in entries.items()}
    base = evaluator.settings(sets)
    policy = paired.promotion_policy(base, matched_pilot=True)
    if policy.advisory:
        # The neutral evaluator has no author mode. Mark the same cases for both arms, including
        # disclosed adversarial regressions passed on to their dry release checks.
        required = (tuple(feasibility.advise(required[0])), required[1])
        scored = feasibility.advise(scored)
    cases = [*problem.public, *(c for c in required[0] if (c.expected or {}).get("feasible") is not False), *scored]
    sealed = {c.name for c in scored}
    plan = selection.plan(cases, policy)
    reports: dict[tuple[str, str], object] = {}
    keep = evaluator.root / "runs" / problem.slug / "evaluation"

    def run(name: str, batch: list[Case], label: str, seed: int | None):
        reports[name, label] = engine.evaluate(
            engine.seeded(texts[name], seed) if seed is not None else texts[name], batch, slug=problem.slug,
            python=python, checker=checker, workers=int(base.run.get("workers", 2)), keep=keep / name / label)
        return reports[name, label]

    profiles = {}
    if texts and not plan["hold"]:
        log(f"pilot: {problem.slug}: measuring {len(texts)} solver(s) on {len(cases)} case(s)")
        measured = selection.measure(list(texts), cases, plan["repeat"], run, retries=policy.retries, label="pilot",
                                     rounds=policy.repeats if plan["repeat"] else 0,
                                     seeded={n: selection.takes_seed(t) for n, t in texts.items()})
        unsettled = {r.case for reps in measured["runs"].values() for rep in reps for r in rep.results
                     if r.status == CHECKER_ERROR}
        if unsettled and not problem.checker:  # the judge itself is in doubt: no arm gains from whose answer showed it
            row["evidence"].append(f"the arms' verifiers do not settle the answers to {len(unsettled)} case(s): no "
                                   "decision for either arm")
            return
        profiles = {n: selection.profile(measured["runs"][n], cases, plan, problem.direction, policy,
                                         observed=measured["observed"][n]) for n in texts}
    shas = {name: sha for sha, name in names.items()}
    for arm, (place, found) in arms.items():
        decision, blocked = select(found, names, reports, cases, texts=texts, direction=problem.direction,
                                   policy=policy, sealed=sealed)
        release = None
        if decision["outcome"] in (selection.PROMOTE, selection.FIRST):
            entry = next(e for e in found.entries if names[e["sha256"]] == decision["winner"])
            release = dry_release(problem, arm, place, evaluator, found, entry, decision, required, python=python,
                                  approve=approve, log=log)
        stands = standing(found, decision, release)
        stands["sha"] = stands["sha"] or shas.get(stands.pop("winner"))
        row["arms"][arm] |= {
            "standing": stands, "release": release,
            "selection": {k: decision.get(k) for k in ("outcome", "winner", "why", "suspend")},
            "candidates": [{"name": e["name"], "sha256": e["sha256"], "kind": e["kind"], "review": e["review"],
                            "blocked": blocked.get(names[e["sha256"]], []),
                            **{k: (profiles.get(names[e["sha256"]]) or {}).get(k) for k in ("Q", "V", "A", "failures")}}
                           for e in found.entries]}
    row["quality"] = quality(row, {shas[n]: p for n, p in profiles.items()}, policy, sealed)


def quality(row: dict, profiles: dict, policy, sealed: set[str]) -> dict | None:
    """The experiment's standing solver against the control's on the shared scored cases: gain and measured noise of the
    ordinary and combined scores (fora.selection.against_reference). None unless both arms stand with a solver."""
    mine, theirs = (row["arms"][name]["standing"]["sha"] for name in (EXPERIMENT, CONTROL))
    if not mine or not theirs:
        return None
    found = selection.against_reference(profiles[mine], profiles[theirs], policy, sealed)
    if found["evidence"] != "complete" or None in found["gain"].values():
        return {"evidence": selection.INSUFFICIENT, "why": found.get("why"), "loss": None}
    return {"evidence": "complete", "gain": found["gain"], "noise": found["required"], "same_bytes": mine == theirs,
            "loss": any(-found["gain"][k] > found["required"][k] for k in ("V", "Q"))}


def evaluate(out: Path, slugs: list[str] | None = None, *, python: str | None = None, approve: bool = False,
             log=print) -> dict:
    """Evaluate the finished problems (all by default) and save evaluation.json. A problem whose suite was opened is
    never measured again: interrupted then, it stays without a result."""
    out = Path(out).resolve()
    manifest = load_manifest(out)
    unknown = sorted(set(slugs or []) - set(manifest["slugs"]))
    if unknown:
        raise Refused(f"not in this pilot: {unknown}")
    if config.code_revision()["digest"] != manifest["matched"]["code"]:
        raise Refused("this is not the code the arms ran: use the command `launch-command` prints")
    evaluator = place_of(out, "evaluator")
    python = python or coordinator.algorithm_python(evaluator.root)
    if not python:
        raise Refused("no algorithm environment")
    path = out / EVALUATION
    result = _read(path) if path.is_file() else {
        "version": VERSION, "pilot": manifest["pilot"], "slugs": manifest["slugs"], "code": manifest["matched"]["code"],
        "conditions": manifest["matched"].get("conditions"), "problems": {}}
    if not isinstance(result, dict):
        raise Refused(f"{path} is unreadable: its suites may have been used")
    _seal(evaluator, closed=False)
    for slug in slugs or manifest["slugs"]:
        if (result["problems"].get(slug) or {}).get("opened"):
            log(f"pilot: {slug}: its suite was already used")
            continue
        problem = problem_loader.load(coordinator.problem_dir(evaluator.root / "data", slug))

        def started() -> None:
            result["problems"][slug] = {"slug": slug, "opened": True, "arms": {},
                                        "evidence": ["the evaluation was interrupted after its suite was opened"]}
            _write(path, result)

        result["problems"][slug] = evaluate_problem(out, manifest, problem, python=python, approve=approve,
                                                    started=started, log=log)
        _write(path, result)
    return result


# ------------------------------------------------------------------------------------------- decide


def _cheaper(rows: list[dict], prices: dict | None) -> bool | None:
    """Whether the experiment cost less in tokens over all problems; None: unknown. Tokens of different models have
    different prices, so without `prices` ({model: [input, output]}) it must use no more of every model's input and
    output tokens and less of at least one, which is cheaper at any price. The number of calls never counts."""
    totals: dict[str, dict] = {EXPERIMENT: {}, CONTROL: {}}
    for row in rows:
        for arm, total in totals.items():
            tokens = (row["arms"][arm].get("usage") or {}).get("tokens")
            if not tokens:
                return None
            for model, counts in tokens.items():
                for kind, n in enumerate(counts):
                    total[model, kind] = total.get((model, kind), 0) + n
    used = set(totals[EXPERIMENT]) | set(totals[CONTROL])
    if prices is not None:
        if any(model not in prices for model, _ in used):
            return None
        spent = {arm: sum(n * float(prices[m][k]) for (m, k), n in total.items()) for arm, total in totals.items()}
        return spent[EXPERIMENT] < spent[CONTROL]
    delta = [totals[EXPERIMENT].get(k, 0) - totals[CONTROL].get(k, 0) for k in used]
    if all(d >= 0 for d in delta):
        return False
    return True if all(d <= 0 for d in delta) else None


def _faster(rows: list[dict]) -> bool | None:
    times = {arm: [row["arms"][arm].get("seconds") for row in rows] for arm in (EXPERIMENT, CONTROL)}
    if any(not isinstance(t, (int, float)) for found in times.values() for t in found):
        return None
    return sum(times[EXPERIMENT]) < sum(times[CONTROL])


def _saving(rows: list[dict], both: list[dict], less) -> bool | None:
    """Whether the experiment used less over all problems and also over those eligible in both arms: a problem that one
    arm did not solve shows no saving at equal quality."""
    found = [less(part) for part in (rows, both) if part]
    return False if False in found else True if found and None not in found else None


def judge(evaluation: dict, prices: dict | None = None) -> dict:
    """One pilot against the advance rule: {"verdict": repeat | stop | inconclusive, "benefits", "why", "counts"}."""
    unknown, failed = [], []
    slugs = list(evaluation.get("slugs") or [])
    found = evaluation.get("problems") or {}
    rows = []
    for slug in slugs:
        row = found.get(slug) or {}
        arms = row.get("arms") or {}
        if row.get("evidence") or not row.get("opened"):
            unknown += [f"{slug}: {why}" for why in row.get("evidence") or ["not evaluated"]]
        elif any("standing" not in (arms.get(name) or {}) for name in (CONTROL, EXPERIMENT)):
            unknown.append(f"{slug}: an arm's result is missing")
        else:
            rows.append(row)
    if not slugs:
        unknown.append("no problem")
    status = {row["slug"]: {name: row["arms"][name]["standing"]["status"] for name in (CONTROL, EXPERIMENT)}
              for row in rows}
    for row in rows:
        slug = row["slug"]
        for name in (CONTROL, EXPERIMENT):  # a control that broke the rules is no control
            arm, target = row["arms"][name], failed if name == EXPERIMENT else unknown
            for check in ("reviews", "isolation"):
                problems = arm.get(check)
                if problems is None:
                    unknown.append(f"{slug}: the {name} arm's {check} check is missing")
                elif problems:
                    target.append(f"{slug}: {name} {check}: " + "; ".join(map(str, problems))[:300])
            budget = arm.get("budget") or {}
            if budget.get("respected") is None:
                unknown.append(f"{slug}: whether the {name} arm kept its budget is unknown")
            elif not budget["respected"]:
                target.append(f"{slug}: {name} budget: " + "; ".join(budget.get("why") or [])[:300])
        mine, theirs = status[slug][EXPERIMENT], status[slug][CONTROL]
        if theirs == ELIGIBLE and mine in (FALLBACK, NONE):
            failed.append(f"{slug}: eligible in the control, {mine} in the experiment")
        elif mine != ELIGIBLE and theirs in (ELIGIBLE, UNRESOLVED):
            unknown.append(f"{slug}: {theirs} in the control, {mine} in the experiment: coverage may be lost")
    gained = [s for s, v in status.items() if v[EXPERIMENT] == ELIGIBLE and v[CONTROL] in (FALLBACK, NONE)]
    both = [row for row in rows if set(status[row["slug"]].values()) == {ELIGIBLE}]
    losses = {row["slug"]: (row.get("quality") or {}).get("loss") for row in both}
    counts = {name: {s: sum(v[name] == s for v in status.values()) for s in (ELIGIBLE, FALLBACK, NONE, UNRESOLVED)}
              | {"unknown": len(slugs) - len(rows)} for name in (CONTROL, EXPERIMENT)}
    out = {"counts": counts, "gained": gained, "quality_loss": [s for s, loss in losses.items() if loss],
           "cheaper": _saving(rows, both, lambda r: _cheaper(r, prices)), "faster": _saving(rows, both, _faster)}
    benefits = ["coverage"] if gained else []
    saving = {"cost": out["cheaper"], "time": out["faster"]}
    if both and not any(loss is not False for loss in losses.values()):
        benefits += [name for name, value in saving.items() if value]
    out["benefits"] = benefits
    if failed:
        return out | {"verdict": STOP, "why": failed}
    if unknown:
        return out | {"verdict": INCONCLUSIVE, "why": unknown}
    if benefits:
        return out | {"verdict": REPEAT, "why": [f"benefit: {', '.join(benefits)}"]}
    if any(losses.values()):
        return out | {"verdict": STOP, "why": [f"no coverage gain, and quality lost on {out['quality_loss']}"]}
    pending = [s for s, v in status.items() if UNRESOLVED in v.values()]
    if pending:  # a benefit may hide there: it is neither claimed nor ruled out
        return out | {"verdict": INCONCLUSIVE, "why": [f"no measured benefit, with unresolved problems: {pending}"]}
    unmeasured = [name for name, value in saving.items() if value is None]
    unmeasured += [f"quality on {s}" for s, loss in losses.items() if loss is None]
    if both and unmeasured:
        return out | {"verdict": INCONCLUSIVE, "why": [f"no measured benefit; unknown: {', '.join(unmeasured)}"]}
    return out | {"verdict": STOP, "why": ["no coverage gain and no measured saving at comparable quality"]}


def decide(evaluations: list[dict], prices: dict | None = None) -> dict:
    """The advance rule over the pilots so far, oldest first. Pure. One pilot can at most ask for a repeat; "advance"
    needs every pilot to pass, the same benefit each time, unchanged code and conditions (prepare: the problems, their
    protocols and starting records), and evaluation cases never used before."""
    judged = [judge(e, prices) for e in evaluations]
    out = {"pilots": [{"pilot": e.get("pilot")} | j for e, j in zip(evaluations, judged)]}
    for verdict in (STOP, INCONCLUSIVE):
        why = [f"{e.get('pilot')}: {w}" for e, j in zip(evaluations, judged) if j["verdict"] == verdict
               for w in j["why"]]
        if why:
            return out | {"verdict": verdict, "why": why}
    if not judged:
        return out | {"verdict": INCONCLUSIVE, "why": ["no pilot was evaluated"]}
    if len(judged) == 1:
        return out | {"verdict": REPEAT, "why": judged[0]["why"] + ["repeat with fresh evaluation cases"]}
    used: set[str] = set()
    for evaluation in evaluations:
        cases = [set(row.get("cases") or []) for row in evaluation["problems"].values()]
        fresh = set().union(*cases)
        if not all(cases) or fresh & used:
            return out | {"verdict": REPEAT, "why": ["the pilots do not show separate fresh evaluation cases"]}
        used |= fresh
    if len({e.get("code") for e in evaluations}) != 1 or not evaluations[0].get("code"):
        return out | {"verdict": REPEAT, "why": ["the code changed between the pilots: this is not a repeat"]}
    if len({e.get("conditions") for e in evaluations}) != 1 or not evaluations[0].get("conditions"):
        return out | {"verdict": REPEAT, "why": ["the pilots do not share their problems, settings and starting "
                                                 "records: this is not a repeat"]}
    shared = set.intersection(*(set(j["benefits"]) for j in judged))
    if not shared:
        return out | {"verdict": REPEAT, "why": ["the pilots show different benefits: none repeated"]}
    return out | {"verdict": ADVANCE, "why": [f"repeated benefit: {', '.join(sorted(shared))}"]}


# ------------------------------------------------------------------------------------------- report


def report(evaluations: list[dict], decision: dict) -> str:
    """The readable summary; decide's JSON and evaluation.json hold everything."""
    lines = [f"Verdict: {decision['verdict'].upper()}", *(f"  - {why}" for why in decision["why"])]
    for evaluation, judged in zip(evaluations, decision["pilots"]):
        lines += ["", f"Pilot {evaluation.get('pilot')}",
                  f"  the control is this revision (code {str(evaluation.get('code'))[:12]}) with the combined mode "
                  "off, not an earlier one"]
        for name in (CONTROL, EXPERIMENT):
            counts = judged["counts"][name]
            lines.append(f"  {name}: " + ", ".join(f"{n} {status}" for status, n in counts.items()))
        lines.append("  the combined arm against the control: " + ", ".join(
            f"{name} {'unknown' if judged[name] is None else 'yes' if judged[name] else 'no'}"
            for name in ("cheaper", "faster")))
        for slug in evaluation.get("slugs") or []:
            row = (evaluation.get("problems") or {}).get(slug) or {"evidence": ["not evaluated"]}
            lines.append(f"  {slug}")
            lines += [f"    missing evidence: {why}" for why in row.get("evidence") or []]
            for name, arm in (row.get("arms") or {}).items():
                if "standing" not in arm:
                    continue
                stands, used, release = arm["standing"], arm["usage"], arm.get("release")
                reviews = [f"{c['name']} {c['review'] or 'none on record'}" + (" (blocked)" if c["blocked"] else "")
                           for c in arm["candidates"] if c["kind"] in ("control", "nominee")]
                lines.append(f"    {name}: {stands['status']}" + (" (control kept)" if stands["kept"] else "")
                             + f"; selection {arm['selection']['outcome']}"
                             + (f"; dry C5 {release['c5']}, C5A {release['c5a']}"
                                f" ({release['review_status'] or 'no review status'})" if release else "")
                             + f"; review status: {', '.join(reviews) or 'no candidate'}")
                tokens = "unknown" if used["tokens"] is None else ", ".join(
                    f"{model} {read} in {written} out" for model, (read, written) in sorted(used["tokens"].items()))
                lines.append(f"      {arm['seconds'] if arm['seconds'] is not None else 'unknown'} s; "
                             f"{used['attempted']} requests, {used['replies']} replies, {used['wait_s']} s waiting; "
                             f"tokens {tokens}")
            found = row.get("quality")
            if found:
                lines.append("    quality against the control: " + (
                    f"ordinary {found['gain']['V']:+.6f} (noise {found['noise']['V']:.6f}), combined "
                    f"{found['gain']['Q']:+.6f} (noise {found['noise']['Q']:.6f})" if found["evidence"] == "complete"
                    else str(found["evidence"])))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.pilot", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("prepare", help="copy the snapshot into both arms and freeze the evaluation suites")
    one.add_argument("slugs", nargs="+")
    one.add_argument("--out", type=Path, required=True, help="a new folder outside runs/, state/ and the registry")
    one.add_argument("--history", type=Path, help="the worktree whose state/ and runs/ are the history (default: this)")
    one.add_argument("--data", type=Path, help="data folder holding problems/<slug>/ (default: data/)")
    one.add_argument("--python", help="the algorithm environment's interpreter")
    one.add_argument("--generator-pack", type=Path, help="trusted slug/track/kind/{generator.py,knobs.json} tree")
    one.add_argument("--concurrency", type=int, default=1, help="problems at once in each arm")
    one.add_argument("--minutes", type=int, default=540,
                     help="each problem's budget, with the launch profile of fora.preflight (default 540)")
    one.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="for both arms alike")
    one.add_argument("--write-generators", action="store_true",
                     help="let both families write the evaluator's missing generators and verifiers (model calls)")
    sub.add_parser("launch-command", help="print the commands of both arms and the evaluation").add_argument(
        "out", type=Path)
    two = sub.add_parser("evaluate", help="measure both frozen shortlists once (after both arms finished)")
    two.add_argument("out", type=Path)
    two.add_argument("slugs", nargs="*")
    two.add_argument("--python")
    two.add_argument("--approve", action="store_true", help="request C5A for each selected challenger (model calls)")
    for name in ("decide", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("out", type=Path)
        cmd.add_argument("--earlier", type=Path, action="append", default=[], help="an earlier pilot, oldest first")
        cmd.add_argument("--prices", type=Path, help='JSON {model: [input price, output price]} per token')
    cmd.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            manifest = prepare(args.slugs, args.out, sets=[*preflight.profile(args.minutes), *args.set],
                               history=args.history, data=args.data, python=args.python, concurrency=args.concurrency,
                               write_generators=args.write_generators, generator_pack=args.generator_pack)
            print(f"{manifest['pilot']} is ready in {args.out}; nothing was launched")
        elif args.command == "launch-command":
            print("\n".join(f"# {what}\n{command}" for what, command in launch_commands(args.out)))
        elif args.command == "evaluate":
            evaluate(args.out, args.slugs, python=args.python, approve=args.approve)
        else:
            evaluations = [_read(folder / EVALUATION, {}) for folder in [*args.earlier, args.out]]
            prices = json.loads(args.prices.read_text()) if args.prices else None
            decision = decide(evaluations, prices)
            if args.command == "report" and not args.json:
                print(report(evaluations, decision))
            else:
                print(json.dumps(decision if args.command == "decide" else
                                 {"decision": decision, "evaluations": evaluations}, indent=2))
    except (Refused, ValueError, OSError) as error:
        raise SystemExit(f"Pilot held. {error}") from error


if __name__ == "__main__":
    main(sys.argv[1:])
