"""The matched pilot: the paired runner (control) against one experimental mode, on identical fresh evidence.

    python -m fora.pilot prepare SLUG ... --out DIR [--history ROOT] [--set SECTION.KEY=VALUE]
    python -m fora.pilot launch-command DIR        # what a person runs, arm by arm; nothing here starts a run
    python -m fora.pilot evaluate DIR [--approve]  # after both arms finished
    python -m fora.pilot decide DIR [--earlier DIR ...] [--prices FILE]
    python -m fora.pilot report DIR [--earlier DIR ...] [--prices FILE] [--json]

Rules and limits: docs/PILOT.md. Generic: the problems are arguments and the arms are data (ARMS).

prepare       Copies ONE snapshot (registry, state/, failure histories) into three places, DIR/<arm>/ and
              DIR/evaluator/, each with its own copy of the code in AgenticOR/ beside its own registry/. Every path the
              code writes derives from that root (fora.config.ROOT, fora.registry.location), so an arm's finalize
              publishes into its own registry and algorithms/ only. The arms' resolved protocols must be equal but for
              the mode itself. Then the evaluator freezes one suite per problem and closes its folder to reading.
evaluate      Freezes both shortlists, measures their union once (fora.selection.measure) and lets the unchanged rule
              (fora.selection.head_to_head) decide for each arm from its own contenders by replaying those
              measurements. Each arm's selected challenger gets a dry C5 in a disposable copy of its registry.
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

from fora import config, coordinator, engine, lessons, lineage, paired, preflight, registry, selection, suites, tracks
from fora import problem as problem_loader
from fora import required as required_list
from fora.agents import a5_checker as a5
from fora.types import ADV_VALIDATION, VALIDATION, Budget, Candidate, Case, Context, Kit

VERSION = 1
MANIFEST, EVALUATION = "pilot.json", "evaluation.json"
SOURCE = "AgenticOR"  # the code copy of a place; its registry is the sibling folder "registry" (the default location)
LINKS = ("starter", ".envs", ".venv-evolve")  # read-only environments shared by every place
SEALED = ("runs", "state")  # the evaluator's folders no process can read between prepare and evaluate
DRAW, DRAWS = 900, 3  # the evaluation's draw numbers, apart from every draw a run makes (0, 100, 200); tries per suite
DEADLINE_SLACK_S = 300.0  # a case run or review in flight at the development deadline may still finish
RECORD_KEYS = ("shortlist", "held", "control", "contenders", "outcome", "decision", "budget")
INDEPENDENT, CROSS_REVIEWED = coordinator.INDEPENDENT, "cross-reviewed"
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
    layout: str  # LAYOUTS: how its run folder is read
    differs: tuple[str, ...] = ()  # protocol paths (and everything below) where it may differ from the control


ARMS = (Arm("control", "--paired", (), "paired"),
        Arm("combined", "--combined", ("combined.enabled=true",), "combined",
            ("configuration.combined", "combined", "review.experiment")))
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
            shutil.copytree(history / name, root / name, ignore=shutil.ignore_patterns("usage.jsonl", "*.lock"))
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


def differences(arm: Arm, control: dict, other: dict) -> list[str]:
    """The protocol paths where `other` differs from the control's protocol beyond what its mode may change."""
    return [d["path"] for d in config.protocol_differences(control, other)
            if not any(d["path"] == p or d["path"].startswith(p + ".") for p in arm.differs)]


def match_arms(out: Path, arms: dict[str, Place], problems: dict, sets: list[str]) -> dict:
    """Resolve each arm's whole protocol per problem (models, budgets, limits, seed blocks, code, registry key: what a
    run freezes at launch, fora.paired.resolved_protocol) and refuse any difference but the mode's. Returns it."""
    record: dict = {"protocols": {}, "snapshot": {}}
    for arm in ARMS:
        place = arms[arm.name]
        with place.active():
            settings = place.settings([*sets, *arm.sets])
            code = config.code_revision(place.root / "fora")
            record["protocols"][arm.name] = {
                slug: paired.resolved_protocol(settings, p, code=code) for slug, p in problems.items()}
        record["snapshot"][arm.name] = {"registry": tree_digest(place.registry),
                                        "state": tree_digest(place.root / "state"),
                                        "runs": tree_digest(place.root / "runs")}
        found = {slug: differences(arm, record["protocols"][CONTROL][slug], protocol)
                 for slug, protocol in record["protocols"][arm.name].items()}
        if any(found.values()):
            raise Refused(f"the arms differ in more than the mode: {found}")
        if record["snapshot"][arm.name] != record["snapshot"][CONTROL]:
            raise Refused("the arms do not start from the same snapshot")
    one = next(iter(record["protocols"][CONTROL].values()))
    settings = arms[CONTROL].settings(sets)
    names = paired.track_names(settings)
    calls, share = settings.budget["calls"], float(settings.paired.get("calls_per_track", 1.0))
    return record | {"pair": one["review"]["pair"], "code": one["code"]["digest"], "seeds": one["seeds"],
                     "limits": one["limits"], "compute_minutes": settings.paired.get("compute_minutes"),
                     "calls_total": {role: len(names) * int(share * int(n)) for role, n in sorted(calls.items())},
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


def freeze_suite(place: Place, problem, sets: list[str], pilot: str, *, history: Path, python: str,
                 write: bool = False, log=print) -> list[dict]:
    """The neutral suite of one problem: ordinary and adversarial cases from each family's A5 generator on fresh seeds,
    frozen in the evaluator's own store (verified witnesses only, no input known to the snapshot in any role). A
    problem without earlier generators needs `write`: both families then write one here, in the evaluator's folder
    (model calls), before any arm starts. Refused when a suite stays below its minimum: never a partial evaluation."""
    base = place.settings(sets)
    names = paired.track_names(base)
    earlier = generators(history, problem.slug, names)
    minimum = {VALIDATION: "validation_min", ADV_VALIDATION: "adversarial_min"}
    rows = []
    store = suites.Store.of(base, problem.slug, problem)
    for name in names:
        settings = place.settings([*sets, PINNED_MODELS], track=name)
        folder = place.root / "runs" / problem.slug / pilot / name
        ctx = Context(folder, settings, python, Budget(dict(settings.budget["calls"]) if write else {"a5": 0}), log=log)
        kit = Kit(invariants=[], verifier="", tiny=[], stress=[])
        for kind in suites.SCORED_KINDS:
            source = earlier.get((name, kind))
            if source is None and not write:
                raise Refused(f"{problem.slug}: no earlier {kind} generator of {name}'s A5 under {history}/runs; "
                              "--write-generators lets both families write theirs before the arms start (model calls)")
            if source is not None:
                target = folder / "a5_private" / "suites" / a5.SUITES[kind]["folder"] / "generator.py"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                if not problem.checker:  # its witnesses need that run's verified A5 verifier
                    data = _read(source.parents[3] / coordinator.KIT)
                    kit = Kit.from_dict(data) if data else kit
            if not problem.checker and not kit.verifier:
                raise Refused(f"{problem.slug}: no published checker and no earlier A5 verifier to check witnesses")
            least = int(((base.data or {}).get("suites") or {}).get(minimum[kind], suites.MINIMUM[kind]))
            for draw in range(DRAW, DRAW + DRAWS):
                cases, info = a5.draw_suite(problem, kit, ctx, kind, draw=draw, write=write and source is None)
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
                                 "generator": str(source) if source else "written by the evaluator"})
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
            log=print) -> dict:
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
        migrate(evaluator, history, slugs, sets)
        for place in arms.values():  # copies of the one snapshot, taken before the evaluator draws anything
            shutil.copytree(evaluator.root, place.root, symlinks=True)
            preflight.isolated_registry(evaluator.registry, place.folder)
        matched = match_arms(out, arms, problems, sets)
        frozen = {}
        for slug, problem in problems.items():
            with evaluator.active():
                frozen[slug] = freeze_suite(evaluator, problem, sets, pilot, history=history, python=python,
                                            write=write_generators, log=log)
                cases = suite_cases(evaluator, sets, problem, frozen[slug])
            for arm in ARMS:
                found = exposure(arms[arm.name], sets, problem, cases)
                if found["unknown"] or found["seen"]:
                    raise Refused(f"{slug}: the evaluation suite is not fresh for the {arm.name} arm: {found}")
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
    competes with the other for it; then the evaluation, from the evaluator's own copy of the same code."""
    manifest = load_manifest(out)
    options = [part for item in manifest["sets"] for part in ("--set", item)]
    rows = []

    def command(place: Place, *args: str) -> str:
        env = [f"{registry.ENV_VAR}={place.registry}", f"FORA_STATE_DIR={place.root / 'state'}"]
        return f"cd {shlex.quote(str(place.root))} && " + shlex.join(
            ["env", *env, str(place.root / "starter/.venv/bin/python"), "-m", *args])

    for arm in manifest["arms"]:
        rows.append((arm["name"], command(place_of(out, arm["name"]), "fora.run", arm["flag"], *manifest["slugs"],
                                          "--run-id", manifest["pilot"], "--concurrency",
                                          str(manifest["concurrency"]), *options)))
    rows.append(("evaluate", command(place_of(out, "evaluator"), "fora.pilot", "evaluate", str(Path(out).resolve()),
                                     "--approve")))
    return rows


# ------------------------------------------------------------------------------------------- reading an arm


@dataclass
class Shortlist:
    """One arm's closed run of one problem, as the evaluation needs it, whatever its folder looks like."""

    entries: list[dict] = field(default_factory=list)  # {"name", "sha256", "text", "kind", "authors", "review", ...}
    control: str | None = None  # the pinned incumbent's sha256 while it is eligible
    kits: list[tuple[str, Kit]] = field(default_factory=list)
    pinned: str | None = None
    protocol: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)  # the frozen configuration, for the dry C5
    folders: dict[str, Path] = field(default_factory=dict)  # kit label -> the folder holding that kit
    suspended: set[str] = field(default_factory=set)
    fallback: bool = False
    evidence: list[str] = field(default_factory=list)  # what is missing or unreadable: no decision without it
    reviews: list[str] = field(default_factory=list)  # required reviews that do not hold
    calls: dict | None = None  # role -> calls charged for the whole problem
    budget: dict = field(default_factory=dict)  # budget.json
    record: dict = field(default_factory=dict)  # the arm's own final record


def _candidate(folder: Path, name: str) -> tuple[Candidate, str]:
    found = Candidate.from_dict(json.loads((folder / "solutions" / name / "candidate.json").read_text()))
    return found, engine.compose(found.solver, found.strengthening)


def _families(models) -> set[str]:
    return {config.family(m) for m in models or []}


def _common(place: Place, run_dir: Path, problem, file: str) -> Shortlist:
    """What both layouts share: the finished record, the launch metadata authenticated, the control, the historical
    contenders with their exact registry bytes, and the fallback designation."""
    out = Shortlist()
    record, pin = _read(run_dir / paired.FINAL / file), _read(run_dir / paired.PIN)
    out.budget = _read(run_dir / paired.BUDGET) or {}
    if not isinstance(record, dict) or not pin or not out.budget:
        out.evidence.append(f"no finished final/{file} with its pin and budget")
        return out
    out.record = record
    out.evidence += [f"final/{file} lacks {key!r}" for key in RECORD_KEYS if key not in record]
    if out.budget.get("hold") or (record.get("protocol") or {}).get("held"):
        out.evidence.append(f"the run held: {(record.get('decision') or {}).get('why')}")
    saved, integrity = paired.load_protocol(run_dir, out.budget)
    out.protocol = saved or {}
    out.overrides, report = paired.apply_protocol(saved, {}, problem, place.root, integrity=integrity)
    if not saved or report["held"]:
        out.evidence.append(f"its frozen protocol cannot be reproduced: {integrity or report.get('unrestorable')}")
    if out.evidence:
        return out
    settings = tracks._load(out.overrides, None, place.root)
    key = registry.key_of(problem, settings)
    view = registry.view(settings, key)
    out.pinned, out.fallback, out.suspended = pin.get("sha256"), bool(view["fallback"]), set(view["suspended"])
    if record.get("control"):
        text = Path(pin["path"]).read_text()
        if _sha(text) != out.pinned:
            out.evidence.append("the pinned incumbent's bytes changed")
        elif out.pinned not in out.suspended:  # suspended during the run: its witness is a required case now
            out.control = out.pinned
            out.entries.append({"name": paired.CONTROL, "kind": "control", "sha256": out.pinned, "text": text,
                                "review": coordinator.release_review_status(settings, key, out.pinned)})
    compared = set(record.get("contenders") or [])
    for row in record.get("historical") or []:
        if row.get("name") in compared and row["sha256"] not in out.suspended:
            authors = coordinator.recorded_authors(settings, key, row["sha256"])["models"]
            out.entries.append({"name": row["name"], "kind": "archived" if row.get("awaiting") else "historical",
                                "sha256": row["sha256"], "authors": authors, "origin": row.get("origin"),
                                "text": registry.solver_bytes(settings, key, row["sha256"]).decode(),
                                "review": coordinator.release_review_status(settings, key, row["sha256"])})
    return out


def _nominee(out: Shortlist, folder: Path, row: dict, **fields) -> dict | None:
    """The entry of one shortlisted new candidate with its exact bytes, or None (suspended since, or unreadable)."""
    try:
        candidate, text = _candidate(folder, row["candidate"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        out.evidence.append(f"nominee {row.get('name')} unreadable: {type(error).__name__}: {error}")
        return None
    if _sha(text) != row.get("sha256"):
        out.evidence.append(f"nominee {row.get('name')}: its bytes changed since the shortlist froze")
        return None
    if row["sha256"] in out.suspended:
        return None
    return {"name": row["name"], "kind": "nominee", "sha256": row["sha256"], "text": text, "origin": candidate.origin,
            "candidate": folder / "solutions" / row["candidate"] / "candidate.json",
            "formulation": folder / coordinator.FORMULATION} | fields


def read_paired(place: Place, run_dir: Path, problem) -> Shortlist:
    """A paired run: final/paired.json and one folder per author track. Every nominee is checked again as finalize does
    (fora.paired.check_nominee: bytes, bound PASS review, independence, experiment, audit)."""
    out = _common(place, run_dir, problem, paired.RECORD)
    if out.evidence:
        return out
    pin = _read(run_dir / paired.PIN)
    overrides = {**out.overrides, "run": {**out.overrides.get("run", {}), "paired": str(run_dir / paired.PIN)}}
    calls: dict[str, int] = {}
    for name in paired.track_names(tracks._load(out.overrides, None, place.root)):
        folder = run_dir / name
        state = _read(folder / coordinator.STATE) or {}
        track = state.get("paired") or {}
        kit = _read(folder / coordinator.KIT)
        if state.get("status") != "closed" or not track.get("closed") or not kit:
            out.evidence.append(f"{name}: the track did not close its shortlist with a verification kit")
            continue
        out.kits.append((name, Kit.from_dict(kit)))
        out.folders[name] = folder
        if isinstance(track.get("calls_used"), dict) and calls is not None:
            calls = {r: calls.get(r, 0) + int(track["calls_used"].get(r, 0)) for r in {*calls, *track["calls_used"]}}
        else:
            calls = None
        settings = tracks._load(overrides, name, place.root)
        nominees = {(n.get("id"), n.get("line")): n for n in track.get("nominees") or []}
        for row in out.record["shortlist"]:
            if row.get("track") != name:
                continue
            nominee = nominees.get((row.get("candidate"), row.get("line")))
            reasons = ["not among the track's nominees"] if nominee is None else paired.check_nominee(
                folder, nominee, pin=pin, settings=settings, track_rec=track)
            authors = paired.nominee_authors(folder, row)
            if len(_families(authors)) != 1:
                reasons.append(f"its authors {authors} are not one family")
            out.reviews += [f"{row.get('name')}: {why}" for why in reasons]
            entry = _nominee(out, folder, row, authors=authors, review=None if reasons else INDEPENDENT)
            if entry:
                out.entries.append(entry)
    out.calls = calls or None
    return out


def read_combined(place: Place, run_dir: Path, problem) -> Shortlist:
    """A run of one coordinator over one portfolio: final/combined.json in the paired record's shape, solutions/ and
    calls.jsonl in the run folder. A shortlist row also states "authors" and "review_status"; a solver by both families
    can only be cross-reviewed (neither author approves the whole), whatever its row claims."""
    out = _common(place, run_dir, problem, "combined.json")
    if out.evidence:
        return out
    for path in sorted([*run_dir.glob(coordinator.KIT), *run_dir.glob(f"*/{coordinator.KIT}")]):
        folder = path.parents[1]
        if folder.name != paired.FINAL:
            out.kits.append((folder.name, Kit.from_dict(json.loads(path.read_text()))))
            out.folders[folder.name] = folder
    if not out.kits:
        out.evidence.append("no verification kit")
    charged = (out.record["budget"] or {}).get("calls_used")
    out.calls = dict(charged) if isinstance(charged, dict) else None
    for row in out.record["shortlist"]:
        authors, status = row.get("authors") or [], row.get("review_status")
        mixed = len(_families(authors)) != 1
        if status not in (INDEPENDENT, CROSS_REVIEWED) or not authors or (mixed and status == INDEPENDENT):
            out.reviews.append(f"{row.get('name')}: review status {status!r} with authors {authors}")
            status = None
        entry = _nominee(out, run_dir, row, authors=authors, review=status)
        if entry:
            out.entries.append(entry)
    return out


LAYOUTS = {"paired": read_paired, "combined": read_combined}


# ------------------------------------------------------------------------------------------- cost, budget, isolation


def usage(run_dir: Path, forbidden: list[str]) -> dict:
    """An arm's model use on one problem from its call records (calls*.jsonl anywhere below the run): attempted
    requests, replies, time spent waiting for them, and tokens per model. A reply without a token count makes "tokens"
    None: an unknown cost is never a low one. "leaks": how many records mention a path of `forbidden`."""
    out: dict = {"attempted": 0, "replies": 0, "wait_s": 0.0, "tokens": {}, "leaks": 0, "unreadable": 0}
    complete = True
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
    if not complete or out["unreadable"] or not out["attempted"]:
        out["tokens"] = None
    return out


def budget_check(found: Shortlist, control: Shortlist) -> dict:
    """Whether an arm kept the matched budget of the problem: the same wall clock and the same total calls per role as
    declared by the control (both tracks together), no role above its total, development ended by its deadline.
    {"respected": True, False or None (unknown), "why"}."""
    mine, theirs = found.budget, control.budget
    totals = theirs.get("calls_total")
    if not totals or found.calls is None or not isinstance(mine.get("calls_total"), dict):
        return {"respected": None, "why": ["declared or charged calls are not recorded"]}
    why = [f"{key} is {mine.get(key)}, the control's {theirs.get(key)}" for key in ("compute_minutes", "calls_total")
           if mine.get(key) != theirs.get(key)]
    why += [f"{found.calls[role]} {role} calls charged, {totals.get(role, 0)} declared"
            for role in sorted(found.calls) if found.calls[role] > int(totals.get(role, 0))]
    unused = (found.record.get("budget") or {}).get("tracks_unused_s")
    if not isinstance(unused, (int, float)):
        return {"respected": None if not why else False, "why": why or ["when development ended is not recorded"]}
    if unused < -DEADLINE_SLACK_S:
        why.append(f"development ended {-unused:.0f} s after its deadline")
    return {"respected": not why, "why": why}


def elapsed(found: Shortlist) -> float | None:
    """Wall-clock seconds from the declared budget (the problem's start) to the end of the arm's own final step."""
    values = [found.record.get("time"), found.record.get("seconds"), found.budget.get("declared")]
    if not all(isinstance(v, (int, float)) for v in values):
        return None
    return round(values[0] + values[1] - values[2], 1)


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
    """The union of both arms' required cases: every kit and each arm's registry suite, deduplicated by content with the
    stricter limit (fora.required.build)."""
    kits, missing = [], []
    for name, (place, found) in arms.items():
        kits += [(f"{name}/{label}", kit) for label, kit in found.kits]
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
    """One arm's decision from its own contenders under the unchanged rule. Two standing rules enter as blockers: an
    archive of unknown authorship never qualifies, and a solver without an independent review never displaces an
    independently approved incumbent. Returns (decision, blockers)."""
    control = next((e for e in found.entries if e["kind"] == "control"), None)
    blocked: dict[str, list[str]] = {}
    for entry in found.entries:
        why = []
        if entry["kind"] == "archived" and not entry["authors"]:
            why.append(coordinator.UNKNOWN_AUTHORS)
        if entry["kind"] == "nominee" and entry["review"] is None:
            why.append("no valid review of the complete solver")
        if entry["kind"] == "nominee" and entry["review"] == CROSS_REVIEWED and control \
                and control["review"] == INDEPENDENT:
            why.append("cross-reviewed: it cannot displace an independently approved incumbent")
        if why:
            blocked[names[entry["sha256"]]] = why
    contenders = list(dict.fromkeys(names[e["sha256"]] for e in found.entries))
    if not contenders:
        return {"outcome": selection.UNRESOLVED, "winner": None, "why": "no contender", "suspend": None}, blocked
    return selection.head_to_head(
        contenders, cases, replay(runs), incumbent=names[control["sha256"]] if control else None, direction=direction,
        policy=policy, sealed=sealed, seeded={n: selection.takes_seed(texts[n]) for n in contenders},
        extra_blockers=blocked, label="pilot"), blocked


def dry_release(problem, arm: str, place: Place, evaluator: Place, found: Shortlist, entry: dict, required: tuple, *,
                python: str, approve: bool, log=print) -> dict:
    """C5 of one selected challenger's exact bytes (fora.coordinator.historical_release: public and required cases, a
    fresh final suite bound to these bytes, Docker as configured), in a disposable copy of the arm's registry and state
    and against a token no registry has, so nothing can be published. C5A, one model call to the family opposite the
    authors, runs only with `approve`. A solver by both families has no opposite: its approval (lineage coverage and a
    critique by each family) is the combined mode's own step and is reported as not run, never as passed."""
    dry = Place(evaluator.folder / "dry" / arm / problem.slug)
    dry.root.mkdir(parents=True)
    link(dry, evaluator.root, evaluator.root / "data")
    shutil.copytree(place.root / "state", dry.root / "state",
                    ignore=shutil.ignore_patterns("usage.jsonl", "*.lock", "literature"))
    preflight.isolated_registry(place.registry, dry.folder)
    families = _families(entry["authors"])
    with dry.active():
        overrides = {**found.overrides, "run": {**found.overrides.get("run", {}), "paired": "evaluator"}}
        maps = {n: tracks._load(overrides, n, dry.root)
                for n in paired.track_names(tracks._load(found.overrides, None, dry.root))}
        opposite = [n for n, s in maps.items() if not _families(s.models("a5")) & families]
        ask = approve and bool(opposite)
        name = opposite[0] if opposite else next(iter(maps))
        settings = maps[name]
        settings.run = dict(settings.run, paired=None)  # C5 here belongs to no paired run
        settings.extra = dict(settings.extra, track=None, sections={
            **settings.extra["sections"], "release": {"independent_review": "require" if opposite else "label"}})
        key = registry.key_of(problem, settings)
        if entry.get("candidate"):  # the editable source: C5A binds the candidate's real parent
            registry.save_record(settings, key, entry["text"].encode(), parent={"candidate.json": entry["candidate"]},
                                 info={"origin": entry["origin"], "candidate": entry["candidate"].parent.name})
        kits = dict(found.kits)
        chosen = name if name in kits else next(iter(kits))
        folder = dry.root / "runs" / problem.slug / "dry" / "C5"
        written = found.folders[chosen] / "a5_private" / "suites"
        if written.is_dir():  # A5's ordinary generator draws the final suite's typical case; its old draws stay out
            shutil.copytree(written, folder / "a5_private" / "suites",
                            ignore=shutil.ignore_patterns("draw-*", "final-*", "seed.json"))
        result = coordinator.historical_release(
            problem, settings, folder, entry, kit=kits[chosen],
            formulation=entry.get("formulation"), python=python, log=log,
            workers=int(settings.run.get("workers", 2)), deadline=None, token=DRY_TOKEN, anchor=None,
            why="the pilot's dry C5", a5_calls=int(settings.tracks.get("cross_calls", 6)) if ask else 0,
            regression_kits=[(n, k) for n, k in kits.items() if n != chosen], authors=entry["authors"],
            required_base=required)
    if result.get("published"):
        raise RuntimeError("a dry C5 published")
    approval = result.get("approval") or {}
    reached = approval.get("requested") is True  # only after every deterministic check passed
    row = {"c5": "pass" if reached else "fail" if result.get("gate") else "hold", "c5a": "not reached",
           "why": result.get("why"), "docker": (result.get("docker") or {}).get("status")}
    if reached:
        passed = result.get("passed") and approval.get("independent") is True
        row["c5a"] = "not run" if not ask else "pass" if passed else "hold"
        if not ask:
            row["why"] = "C5A was not requested" if opposite else "the combined mode's own approval was not run"
    return row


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
            found = LAYOUTS[arm["layout"]](place, run_dir, problem)
        arms[arm["name"]] = place, found
        row["evidence"] += [f"{arm['name']}: {why}" for why in found.evidence]
    if row["evidence"]:
        return row
    control = arms[CONTROL][1]
    for arm in ARMS:
        place, found = arms[arm.name]
        others = [str(place_of(out, name).folder) for name in ("evaluator", *arms) if name != arm.name]
        run_dir = place.root / "runs" / slug / manifest["pilot"]
        used = usage(run_dir, others)
        crossed = isolation(place, run_dir, used)
        prepared = manifest["matched"]["protocols"][arm.name][slug]
        changed = [d["path"] for d in config.protocol_differences(prepared, found.protocol)]
        if changed:  # the two prepared protocols differ in the mode only (match_arms)
            row["evidence"].append(f"{arm.name}: it did not run under the prepared conditions: {changed[:6]}")
        row["arms"][arm.name] = {"budget": budget_check(found, control), "usage": used, "seconds": elapsed(found),
                                 "reviews": found.reviews, "isolation": crossed, "own_decision": {
                                     k: (found.record.get("decision") or {}).get(k) for k in ("outcome", "released")}}
    if len({found.pinned for _, found in arms.values()}) != 1:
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
    row["cases"] = sorted({digest for r in manifest["suites"][slug] for digest in r["cases"]})
    return row


def measure_and_select(row: dict, arms: dict, evaluator: Place, problem, scored: list[Case], required: tuple,
                       sets: list[str], *, python: str, approve: bool, log=print) -> None:
    """Measure the union of both shortlists once, then decide, release (dry) and account per arm, into `row`."""
    controls = {found.control for _, found in arms.values()}
    entries = {e["sha256"]: e for _, found in arms.values() for e in found.entries}  # exact bytes run once
    names = {sha: paired.CONTROL if sha in controls else sha[:12] for sha in entries}
    texts = {names[sha]: entry["text"] for sha, entry in entries.items()}
    base = evaluator.settings(sets)
    policy = selection.Policy.from_settings(base)
    cases = [*problem.public, *(c for c in required[0] if (c.expected or {}).get("feasible") is not False), *scored]
    sealed = {c.name for c in scored}
    plan = selection.plan(cases, policy)
    reports: dict[tuple[str, str], object] = {}
    keep = evaluator.root / "runs" / problem.slug / "evaluation"

    def run(name: str, batch: list[Case], label: str, seed: int | None):
        reports[name, label] = engine.evaluate(
            engine.seeded(texts[name], seed) if seed is not None else texts[name], batch, slug=problem.slug,
            python=python, checker=problem.checker, workers=int(base.run.get("workers", 2)), keep=keep / name / label)
        return reports[name, label]

    profiles = {}
    if texts and not plan["hold"]:
        log(f"pilot: {problem.slug}: measuring {len(texts)} solver(s) on {len(cases)} case(s)")
        measured = selection.measure(list(texts), cases, plan["repeat"], run, retries=policy.retries, label="pilot",
                                     rounds=policy.repeats if plan["repeat"] else 0,
                                     seeded={n: selection.takes_seed(t) for n, t in texts.items()})
        profiles = {n: selection.profile(measured["runs"][n], cases, plan, problem.direction, policy,
                                         observed=measured["observed"][n]) for n in texts}
    shas = {name: sha for sha, name in names.items()}
    for arm, (place, found) in arms.items():
        decision, blocked = select(found, names, reports, cases, texts=texts, direction=problem.direction,
                                   policy=policy, sealed=sealed)
        release = None
        if decision["outcome"] in (selection.PROMOTE, selection.FIRST):
            entry = next(e for e in found.entries if names[e["sha256"]] == decision["winner"])
            release = dry_release(problem, arm, place, evaluator, found, entry, required, python=python,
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
        "problems": {}}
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
        elif theirs == ELIGIBLE and mine == UNRESOLVED:
            unknown.append(f"{slug}: eligible in the control, unresolved in the experiment")
    gained = [s for s, v in status.items() if v[EXPERIMENT] == ELIGIBLE and v[CONTROL] in (FALLBACK, NONE)]
    both = [row for row in rows if set(status[row["slug"]].values()) == {ELIGIBLE}]
    losses = {row["slug"]: (row.get("quality") or {}).get("loss") for row in both}
    counts = {name: {s: sum(v[name] == s for v in status.values()) for s in (ELIGIBLE, FALLBACK, NONE, UNRESOLVED)}
              | {"unknown": len(slugs) - len(rows)} for name in (CONTROL, EXPERIMENT)}
    out = {"counts": counts, "gained": gained, "quality_loss": [s for s, loss in losses.items() if loss],
           "cheaper": _cheaper(rows, prices) if rows else None, "faster": _faster(rows) if rows else None}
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
    needs every pilot to pass, the same benefit each time, unchanged code, and evaluation cases never used before."""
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
    shared = set.intersection(*(set(j["benefits"]) for j in judged))
    if not shared:
        return out | {"verdict": REPEAT, "why": ["the pilots show different benefits: none repeated"]}
    return out | {"verdict": ADVANCE, "why": [f"repeated benefit: {', '.join(sorted(shared))}"]}


# ------------------------------------------------------------------------------------------- report


def report(evaluations: list[dict], decision: dict) -> str:
    """The readable summary; decide's JSON and evaluation.json hold everything."""
    lines = [f"Verdict: {decision['verdict'].upper()}", *(f"  - {why}" for why in decision["why"])]
    for evaluation, judged in zip(evaluations, decision["pilots"]):
        lines += ["", f"Pilot {evaluation.get('pilot')}"]
        for name in (CONTROL, EXPERIMENT):
            counts = judged["counts"][name]
            lines.append(f"  {name}: " + ", ".join(f"{n} {status}" for status, n in counts.items()))
        for slug in evaluation.get("slugs") or []:
            row = (evaluation.get("problems") or {}).get(slug) or {"evidence": ["not evaluated"]}
            lines.append(f"  {slug}")
            lines += [f"    missing evidence: {why}" for why in row.get("evidence") or []]
            for name, arm in (row.get("arms") or {}).items():
                if "standing" not in arm:
                    continue
                stands, used, release = arm["standing"], arm["usage"], arm.get("release")
                reviews = [f"{c['name']} {c['review'] or 'no valid review'}" for c in arm["candidates"]
                           if c["kind"] == "nominee"]
                lines.append(f"    {name}: {stands['status']}" + (" (control kept)" if stands["kept"] else "")
                             + f"; selection {arm['selection']['outcome']}"
                             + (f"; dry C5 {release['c5']}, C5A {release['c5a']}" if release else "")
                             + f"; nominees: {', '.join(reviews) or 'none'}")
                tokens = "unknown" if used["tokens"] is None else sum(sum(v) for v in used["tokens"].values())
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
    one.add_argument("--concurrency", type=int, default=1)
    one.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE", help="for both arms alike")
    one.add_argument("--write-generators", action="store_true",
                     help="let both model families write the evaluator's missing generators (model calls)")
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
            manifest = prepare(args.slugs, args.out, sets=args.set, history=args.history, data=args.data,
                               python=args.python, concurrency=args.concurrency, write_generators=args.write_generators)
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
