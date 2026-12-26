"""Offline rehearsal for the eight-problem paired run, or with --combined the same problems as a combined run
(docs/COMBINED.md), with --cold ten problems the registry has never seen. Never launches models or uploads a package."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from fora import (
    combined,
    config,
    coordinator,
    lineage,
    llm,
    paired,
    problem,
    registry,
    submission,
    tracks,
)
from fora import round as rounds
from fora.types import Budget, Context

SLUGS = ("hoffman1993", "wang2019_lmts", "stocksim2026", "cordeau2006",
         "nagy2015", "barnhart2000", "bodur2017", "fischetti1998")


COLD = 10  # problems of the cold-start rehearsal
COLD_LIMITS = (10, 60, 300)  # their time limits in turn, seconds
CONCURRENCY = {"paired": 4, "combined": 2}  # jobs at once: two problems either way (a paired one takes two jobs)


def profile(minutes: int, team: bool = False) -> list[str]:
    # Price the full work without relying on timing records in another worktree.
    return [f"paired.compute_minutes={minutes}", "paired.calibration_runs=0",
            "strategy.alns=true", "strategy.relaxation=true", "strategy.hybrid=true",
            "data.scale_revise=2", "fallback.reserve_minutes=30", "fallback.contenders=8",
            *(["combined.enabled=true"] if team else [])]


def cold_problems(source: Path, target: Path) -> list:
    """COLD problems without history or a published checker: the practice problems under other slugs in `target`."""
    known = sorted(p for p in (source / "problems").iterdir() if (p / "problem.json").is_file())
    for i in range(COLD):
        folder = target / "problems" / f"cold-{i + 1:02d}"
        shutil.copytree(known[i % len(known)], folder)
        meta, index = folder / "problem.json", folder / "instances" / "index.json"
        meta.write_text(json.dumps(json.loads(meta.read_text()) | {"slug": folder.name, "checker": None}))
        index.write_text(json.dumps([row | {"time_limit_s": COLD_LIMITS[i % len(COLD_LIMITS)]}
                                     for row in json.loads(index.read_text())]))
    return problem.load_all(target)


def schedule(slugs: list[str], minutes: int, concurrency: int) -> dict:
    """The order in which fora.round dispatches a round, observed on its own scheduler with phases that end at once, and
    the wall clock when every problem uses its whole budget (the longest over how a budget may split into phases)."""
    order = []
    rounds.waves(slugs, lambda slug: order.append(rounds.BASELINE) or True, lambda slug: order.append(rounds.IMPROVE),
                 concurrency=concurrency)
    if order != [rounds.BASELINE] * len(slugs) + [rounds.IMPROVE] * len(slugs):
        raise ValueError(f"An improve phase was dispatched before the last baseline phase: {order}")
    longest = max((rounds.estimate(len(slugs), concurrency=concurrency, baseline_min=minutes * share,
                                   improve_min=minutes * (1 - share)) for share in (0, 0.25, 0.5, 0.75, 1)),
                  key=lambda found: found["round"])
    return {"baselines_first": True, "concurrency": concurrency, "round_minutes": longest["round"]}


def team_roles(settings, folder: Path, sets: list[str], worker) -> dict:
    """{verifier folder: (its A5 model, its auditor)}, once no role of the team proves to have a model outside a job."""
    for role in (*config.AUTHOR_ROLES, "a5", "audit"):
        try:
            found = worker.models(role)
        except config.Unassigned:
            continue
        raise ValueError(f"The team's role {role} defaults to {found} outside a job")
    pinned = coordinator.parse_sets([*sets, f"run.paired={folder / paired.PIN}"])
    return {n: tuple(tracks._load(pinned, n).models("a5") + tracks._load(pinned, n).models("audit"))
            for n in combined.VERIFIERS.values()}


def isolated_registry(source: Path, scratch: Path) -> Path:
    if not source.is_dir():
        raise ValueError(f"Registry missing at {source}")
    target = scratch / "registry"
    shutil.copytree(source, target)
    # Absolute manifest paths would otherwise allow invalidation of a live package.
    ledger = target / "packages.json"
    if ledger.is_file():
        rows = json.loads(ledger.read_text())
        for i, row in enumerate(rows):
            row["manifest"] = str(scratch / "foreign" / f"{i}.manifest.json")
        ledger.write_text(json.dumps(rows))
    return target


def rehearse(settings, p, folder, sets, python, *, full=True):
    """One problem from launch to its workers' protocol check. `full`: hold unless the whole work level is reserved; a
    cold start reports the level its time limit leaves (long limits get a reduced one) and holds only on a hold."""
    folder.mkdir(parents=True)
    def quiet(*args):
        pass

    paired.freeze_protocol(settings, p, folder, sets=sets, log=quiet)
    pin = paired.pin_incumbent(settings, p, folder, python=python, qualify=False, log=quiet)
    budget = paired.declare_budget(settings, p, pin, folder)
    if budget["hold"] or (full and budget["work"]["level"] != "full"):
        raise ValueError(f"{p.slug} lacks a full work reservation. {budget['hold'] or budget['work']['levels']}")
    key = registry.key_of(p, settings)
    designated = None if pin.get("sha256") else registry.fallback(settings, key)
    allowed = []
    roles = {}
    for track in paired.track_names(settings):
        opts = sets + paired.track_sets(track, folder, budget)
        worker = paired.worker_settings(config.load(overrides=coordinator.parse_sets(opts)), opts)
        check = paired.worker_check(folder, worker, p)
        if check["held"]:
            raise ValueError(f"{p.slug} {track} failed the protocol check. {check['why']}")
        roles |= team_roles(settings, folder, sets, worker) if track == combined.TEAM else {
            track: (*worker.models("a2"), *worker.models("a5"))}
        ctx = Context(folder / track, worker, python, Budget(dict(worker.budget["calls"]), budget["tracks_deadline"]))
        run = coordinator.runner_of(p, ctx)
        if designated and run.seed_allowed(designated["sha256"]) and run.registry_parent(designated["sha256"])["cand"]:
            allowed.append(track)
    pair = config.paired_pair(settings.paired)
    if len(roles) != 2 or set(roles.values()) != {(pair["opus"], pair["gpt"]), (pair["gpt"], pair["opus"])}:
        raise ValueError(f"Unexpected author/reviewer assignments {roles}")
    if designated:
        # A mixed-author record cannot seed either single-family paired track. Independent teams take no seeds.
        authors = registry.authorship(settings, key, designated["sha256"])
        mixed = authors.get("status") == "known" and len(set(authors.get("families") or [])) > 1
        expected = 0 if combined.discovery(settings) or (mixed and not combined.enabled(settings)) else 1
        if len(allowed) != expected:
            raise ValueError(f"{p.slug} designated parent usable by {allowed}, expected {expected} track(s)")
    notes = pin.get("experience") or {}
    return {"slug": p.slug, "tracks_minutes": round(budget["tracks_window_s"] / 60, 1),
            "work": budget["work"]["level"], "author_review": roles, "repair_tracks": allowed,
            "regressions": len(registry.regression_rows(settings, key)),
            "control": pin.get("sha256"), "designation": (designated or {}).get("sha256"),
            "independent": combined.discovery(settings), "informed": bool(notes.get("informed")),
            "prior_runs": notes.get("runs", []), "unexplored": notes.get("unexplored", [])}


def check(minutes: int = 540, *, team: bool = False, cold: bool = False, concurrency: int | None = None) -> dict:
    sets = profile(minutes, team)
    concurrency = concurrency or CONCURRENCY["combined" if team else "paired"]
    settings = config.load(overrides=coordinator.parse_sets(sets))
    python = coordinator.algorithm_python(settings.root)
    if not python or not settings.evolve_python.is_file():
        raise ValueError("Missing algorithm or evolution environment")
    with tempfile.TemporaryDirectory(prefix="fora-preflight-") as temp:
        scratch = Path(temp).resolve()
        if cold:
            disposable = scratch / "registry"
            disposable.mkdir()
            problems = {p.slug: p for p in cold_problems(settings.data_dir, scratch / "data")}
        else:
            disposable = isolated_registry(registry.location(settings), scratch)
            problems = {p.slug: p for p in problem.load_all(settings.data_dir, SLUGS)}
        with patch.dict(os.environ, {registry.ENV_VAR: str(disposable)}), \
                patch.object(llm, "chat", side_effect=AssertionError("model call in preflight")):
            if registry.location(settings) != disposable:
                raise ValueError("The rehearsal must use its disposable registry")
            if cold:
                rows = [rehearse(settings, p, scratch / "runs" / s / "trial", sets, python, full=False)
                        for s, p in problems.items()]
                return {"minutes": minutes, "problems": rows, **_round(settings, problems, minutes, concurrency)}
            seals = registry.seal_regressions(settings, SLUGS)
            if any(row["action"] == "refused" for row in seals):
                raise ValueError(f"Repair regression evidence before launch. {seals}")
            lineage.backfill(settings, list(SLUGS), apply=True)
            rows = [rehearse(settings, problems[s], scratch / "runs" / s / "trial", sets, python) for s in SLUGS]
            snap = submission.take_snapshot(settings, list(SLUGS), settings.data_dir)
            out = scratch / "package"
            manifest = submission.build(settings, list(SLUGS), out, snapshot=snap, data_dir=settings.data_dir,
                                        log=lambda *args: None)
            verdict = submission.verify(settings, out, data_dir=settings.data_dir)
            if not verdict["ok"]:
                raise ValueError(verdict["problems"])
    return {"minutes": minutes, "problems": rows, "package": manifest["counts"], "verified": True,
            **_round(settings, problems, minutes, concurrency)}


def _round(settings, problems: dict, minutes: int, concurrency: int) -> dict:
    """What a combined round adds to the rehearsal; nothing for a paired run."""
    if not rounds.by_waves(settings):
        return {}
    return {"schedule": schedule(list(problems), minutes, concurrency), "host_load": rounds.host_load(settings)}


def check_models():
    """List configured routes only. Avoid redirects and never print credentials."""
    endpoint = urlsplit(os.getenv("FORA_LLM_BASE", "http://127.0.0.1:8317/v1"))
    if endpoint.scheme == "https":
        connect = http.client.HTTPSConnection
    elif endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1"):
        connect = http.client.HTTPConnection
    else:
        raise ValueError("Use HTTPS or a loopback model endpoint")
    key = os.getenv("FORA_LLM_KEY")
    client = connect(endpoint.hostname, port=endpoint.port, timeout=8)
    try:
        client.request("GET", endpoint.path.rstrip("/") + "/models",
                       headers={"Authorization": f"Bearer {key}"} if key else {})
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"Model list returned HTTP {response.status}. Check FORA_LLM_BASE and FORA_LLM_KEY.")
        routes = {m["id"] for m in json.load(response)["data"]}
    finally:
        client.close()
    missing = set(config.paired_pair(config.load().paired).values()) - routes
    if missing:
        raise ValueError(f"Model list lacks the required routes {sorted(missing)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=540)
    parser.add_argument("--docker", action="store_true", help="also require installed solver and checker images")
    parser.add_argument("--models", action="store_true", help="also verify routes via GET /models, without generation")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--combined", action="store_true", help="rehearse a combined run (docs/COMBINED.md)")
    parser.add_argument("--cold", action="store_true",
                        help=f"rehearse {COLD} problems without history or checker (time limits {COLD_LIMITS} s)")
    parser.add_argument("--concurrency", type=int, help=f"jobs at once (default: {CONCURRENCY})")
    args = parser.parse_args(argv)
    mode = "combined" if args.combined else "paired"
    concurrency = args.concurrency or CONCURRENCY[mode]
    if args.docker:
        image = json.loads((config.load().data_dir / "image" / "image.json").read_text())
        subprocess.run(["docker", "image", "inspect", image["pull"], image["checker_pull"]],
                       check=True, stdout=subprocess.DEVNULL, timeout=30)
    try:
        if args.models:
            check_models()
        result = check(args.minutes, team=args.combined, cold=args.cold, concurrency=concurrency)
    except (ValueError, OSError, http.client.HTTPException, submission.Refused) as error:
        raise SystemExit(f"Preflight held. {error}") from error
    result.update(images_checked=args.docker, routes_checked=args.models)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for row in result["problems"]:
        parent = ", ".join(row["repair_tracks"]) or ("incumbent" if row["control"] else "fresh")
        if row["independent"]:
            parent = "fresh, incumbent for comparison" if row["control"] else "fresh"
        if row["informed"]:
            count = len(row["prior_runs"])
            parent += f", history from {count} run(s)" if count else ", registry method labels only"
        print(f"{row['slug']:16} {row['tracks_minutes']:6.1f} min per {'team' if args.combined else 'track'}   "
              f"{row['work']}   {parent}")
    if "schedule" in result:
        found, load = result["schedule"], result["host_load"]
        print(f"Every baseline is dispatched before any improve phase. At concurrency {concurrency} the round takes up "
              f"to about {found['round_minutes']:.0f} min when every problem uses its whole budget.")
        print(f"Solver runs at once: {load['team']['peak']} per team, {concurrency * load['team']['peak']} in all "
              f"(a paired round at concurrency {CONCURRENCY['paired']}: "
              f"{CONCURRENCY['paired'] // 2 * load['two_tracks']['peak']})")
    if args.cold:
        print("No package: a cold start has no solver yet.")
    else:
        print("Verified dry package", result["package"])
    print("No model generation, solver qualification, submission or live registry changes.")
    if not args.models or not args.docker:
        print("Use --docker --models to check both the installed images and the proxy routes before launch.")
    print("Commands for a future authorized launch from the same checkout")
    prefix = [sys.executable, "-m"]
    if args.cold:  # the real slugs are known only when the round opens: every problem of the data folder
        print(shlex.join([*prefix, "fora.run", f"--{mode}", "--concurrency", str(concurrency),
                          *_options(args.minutes)]))
        return
    print(shlex.join([*prefix, "fora.registry", "seal-regressions", *SLUGS]))
    print(shlex.join([*prefix, "fora.lineage", "backfill", *SLUGS, "--apply"]))
    print(shlex.join([*prefix, "fora.run", f"--{mode}", *SLUGS, "--concurrency", str(concurrency),
                      *_options(args.minutes)]))


def _options(minutes: int) -> list[str]:
    return [arg for item in profile(minutes) for arg in ("--set", item)]  # --combined itself enables the mode


if __name__ == "__main__":
    main()
