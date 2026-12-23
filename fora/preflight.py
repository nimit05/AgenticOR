"""Offline rehearsal for the eight-problem paired run. Never launches models or uploads a package."""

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
    config,
    coordinator,
    lineage,
    llm,
    paired,
    problem,
    registry,
    submission,
)
from fora.types import Budget, Context

SLUGS = ("hoffman1993", "wang2019_lmts", "stocksim2026", "cordeau2006",
         "nagy2015", "barnhart2000", "bodur2017", "fischetti1998")


def profile(minutes: int) -> list[str]:
    # Price the full work without relying on timing records in another worktree.
    return [f"paired.compute_minutes={minutes}", "paired.calibration_runs=0",
            "strategy.alns=true", "strategy.relaxation=true", "strategy.hybrid=true",
            "data.scale_revise=2", "fallback.reserve_minutes=30", "fallback.contenders=8"]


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


def rehearse(settings, p, folder, sets, python):
    folder.mkdir(parents=True)
    def quiet(*args):
        pass

    paired.freeze_protocol(settings, p, folder, sets=sets, log=quiet)
    pin = paired.pin_incumbent(settings, p, folder, python=python, qualify=False, log=quiet)
    budget = paired.declare_budget(settings, p, pin, folder)
    if budget["hold"] or budget["work"]["level"] != "full":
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
        roles[track] = (worker.models("a2"), worker.models("a5"))
        ctx = Context(folder / track, worker, python, Budget(dict(worker.budget["calls"]), budget["tracks_deadline"]))
        run = coordinator._Run(p, ctx)
        if designated and run.seed_allowed(designated["sha256"]) and run.registry_parent(designated["sha256"])["cand"]:
            allowed.append(track)
    pair = config.paired_pair(settings.paired)
    if len(roles) != 2 or {tuple(a + b) for a, b in roles.values()} != {
            (pair["opus"], pair["gpt"]), (pair["gpt"], pair["opus"])}:
        raise ValueError(f"Unexpected author/reviewer assignments {roles}")
    if designated and len(allowed) != 1:
        raise ValueError(f"{p.slug} designated parent usable by {allowed}")
    return {"slug": p.slug, "tracks_minutes": round(budget["tracks_window_s"] / 60, 1),
            "work": budget["work"]["level"], "author_review": roles, "repair_tracks": allowed,
            "regressions": len(registry.regression_rows(settings, key)),
            "control": pin.get("sha256"), "designation": (designated or {}).get("sha256")}


def check(minutes: int = 540) -> dict:
    sets = profile(minutes)
    settings = config.load(overrides=coordinator.parse_sets(sets))
    python = coordinator.algorithm_python(settings.root)
    if not python or not settings.evolve_python.is_file():
        raise ValueError("Missing algorithm or evolution environment")
    problems = {p.slug: p for p in problem.load_all(settings.data_dir, SLUGS)}
    with tempfile.TemporaryDirectory(prefix="fora-preflight-") as temp:
        scratch = Path(temp).resolve()
        disposable = isolated_registry(registry.location(settings), scratch)
        with patch.dict(os.environ, {registry.ENV_VAR: str(disposable)}), \
                patch.object(llm, "chat", side_effect=AssertionError("model call in preflight")):
            if registry.location(settings) != disposable:
                raise ValueError("The rehearsal must use its disposable registry")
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
    return {"minutes": minutes, "problems": rows, "package": manifest["counts"], "verified": True}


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
    args = parser.parse_args(argv)
    if args.docker:
        image = json.loads((config.load().data_dir / "image" / "image.json").read_text())
        subprocess.run(["docker", "image", "inspect", image["pull"], image["checker_pull"]],
                       check=True, stdout=subprocess.DEVNULL, timeout=30)
    try:
        if args.models:
            check_models()
        result = check(args.minutes)
    except (ValueError, OSError, http.client.HTTPException, submission.Refused) as error:
        raise SystemExit(f"Preflight held. {error}") from error
    result.update(images_checked=args.docker, routes_checked=args.models)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    for row in result["problems"]:
        parent = ", ".join(row["repair_tracks"]) or ("incumbent" if row["control"] else "fresh")
        print(f"{row['slug']:16} {row['tracks_minutes']:6.1f} min per track   {row['work']}   {parent}")
    print("Verified dry package", result["package"])
    print("No model generation, solver qualification, submission or live registry changes.")
    if not args.models or not args.docker:
        print("Use --docker --models to check both the installed images and the proxy routes before launch.")
    print("Commands for a future authorized launch from the same checkout")
    prefix = [sys.executable, "-m"]
    print(shlex.join([*prefix, "fora.registry", "seal-regressions", *SLUGS]))
    print(shlex.join([*prefix, "fora.lineage", "backfill", *SLUGS, "--apply"]))
    options = [arg for item in profile(args.minutes) for arg in ("--set", item)]
    print(shlex.join([*prefix, "fora.run", "--paired", *SLUGS, "--concurrency", "4", *options]))


if __name__ == "__main__":
    main()
