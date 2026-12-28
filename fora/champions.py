"""The best solver known for each problem, protected before a run (docs/PROTECTION.md).

    starter/.venv/bin/python -m fora.champions COPY [--from REGISTRY] [--solvers benchmarks/champions]
    starter/.venv/bin/python -m fora.champions --init-default [--from REGISTRY]

--init-default installs the protected eight-problem snapshot once. When given a source, carry forward
its complete history. Clean installs can reconstruct protected controls from the tracked bytes and keys.

Copies a registry to the new folder COPY and makes each <solvers>/<slug>/solve.py that problem's champion there
(fora.registry.protect): the incumbent every run started with FORA_REGISTRY=COPY must beat. The source registry is only
read. An existing COPY is refused. Which solver is the best one is the operator's decision, made outside every run: no
score of the challenge portal is written to the registry or reaches a prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from fora import config, registry
from fora import problem as problems

SOLVERS = "benchmarks/champions"
WHY = "the best solver of the earlier runs, chosen by the operator"


def archive_control(settings, key, data, source):
    """Keep an editable parent only if it reproduces the submitted bytes exactly."""
    from fora import engine
    from fora.types import Candidate

    info = {"source": str(source), "label": "champion"}
    parent = {}
    text = data.decode()
    if text.startswith(engine.DEFAULT_HOOKS) and text.endswith(engine.LOADER):
        body = text[len(engine.DEFAULT_HOOKS):-len(engine.LOADER)].rstrip()
        if engine.compose(body) == text:
            cand = Candidate(body, "registry", method="protected solver")
            parent["candidate.json"] = cand.to_dict()
            info.update(candidate=cand.id, method=cand.method)
    registry.import_candidate(settings, key, data, provenance=info, parent=parent, actor="champions")


def init_default(settings, source: Path | None = None) -> Path:
    """Build off to the side. Never re-pin a newer incumbent or undo a public suspension on setup."""
    from fora.preflight import SLUGS

    target = (settings.root / registry.SHARED_DEFAULT).resolve()
    if registry.location(settings).resolve() != target or os.environ.get(registry.ENV_VAR):
        raise ValueError("initialization requires the default registry without a path or environment override")
    with registry._flock(target.with_name("." + target.name + ".init.lock")):
        if target.exists():
            if not target.is_dir():
                raise ValueError(f"{target} is not a directory")
            return target
        manifest = json.loads((settings.root / "benchmarks/protected/manifest.json").read_text())
        if set(manifest) != set(SLUGS):
            raise ValueError("incomplete protected registry manifest")
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".protected-") as temp:
            stage = Path(temp) / "registry"
            if source is not None:
                shutil.copytree(source, stage, ignore=shutil.ignore_patterns(".DS_Store", "*.lock"))
                # Regression indexes store absolute paths. Bind the copies to their own files before
                # checking the original seals, even when the previous registry is still readable.
                for index in stage.glob("*/*/regression/cases.json"):
                    rows = json.loads(index.read_text())
                    for row in rows:
                        for section, field in ((row, "path"), (row.get("expected") or {}, "witness")):
                            if section.get(field):
                                file = index.parent / Path(section[field]).name
                                if not file.is_file():
                                    raise ValueError(f"{file.name}: missing regression file in source")
                                section[field] = str(target / file.relative_to(stage))
                    registry._write_json(index, rows)
            sections = settings.extra["sections"] | {"registry": {"path": str(stage)}}
            scratch = replace(settings, extra=settings.extra | {"sections": sections})
            for slug, entry in manifest.items():
                key = entry["key"]
                if key["problem"] != slug:
                    raise ValueError(f"{slug}: wrong problem in registry key")
                if source is not None and registry.view(scratch, key)["incumbent"] != entry["incumbent"]:
                    raise ValueError(f"{slug}: source incumbent differs from the protected snapshot")
                if registry.regression_suite(scratch, key)["missing"]:
                    raise ValueError(f"{slug}: incomplete regression evidence")
                versions = [entry["champion"], entry.get("previous"), entry["incumbent"]]
                for sha in dict.fromkeys(filter(None, versions)):
                    if source is None:
                        folder = SOLVERS if sha == entry["champion"] else "benchmarks/protected"
                        filename = "previous.py" if sha == entry.get("previous") else "solve.py"
                        data = (settings.root / folder / slug / filename).read_bytes()
                        if registry.sha256(data) != sha:
                            raise ValueError(f"{slug}: saved solver hash mismatch")
                        archive_control(scratch, key, data, folder)
                    else:
                        registry.solver_bytes(scratch, key, sha)
                        current = registry.view(scratch, key)
                        if sha not in current["eligible"] or sha in current["suspended"]:
                            raise ValueError(f"{slug}: ineligible solver in source registry")
                        if sha in registry.protected(registry.home(scratch, key)):
                            continue
                    registry.protect(scratch, key, sha, why="protected portfolio through submission 9", actor="champions")
                if registry.view(scratch, key)["incumbent"] != entry["incumbent"]:
                    raise ValueError(f"{slug}: wrong incumbent after initialization")
            stage.rename(target)
    return target


def update_default(settings):
    """Explicit migration only. Refuse later operator choices or suspensions, precheck all keys before writing."""
    from fora.preflight import SLUGS

    target = (settings.root / registry.SHARED_DEFAULT).resolve()
    if registry.location(settings).resolve() != target or os.environ.get(registry.ENV_VAR) or not target.is_dir():
        raise ValueError("expected the initialized shared default registry")
    folder = settings.root / "benchmarks/protected"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if set(manifest) != set(SLUGS):
        raise ValueError("incomplete protected registry manifest")
    pending = []
    with registry._flock(target.with_name("." + target.name + ".init.lock")):
        for slug, entry in manifest.items():
            problem = problems.load(settings.data_dir / "problems" / slug)
            key = registry.key_of(problem, settings)
            if key != entry["key"]:
                raise ValueError(f"{slug}: different specification, checker or environment")
            current = registry.view(settings, key)
            sha = entry["incumbent"]
            if sha in current["suspended"] or current["incumbent"] not in {
                entry["champion"], entry.get("previous", entry["champion"]), sha
            }:
                raise ValueError(f"{slug}: conflicting choice or suspension")
            if current["incumbent"] == sha:
                registry.solver_bytes(settings, key, sha)
                continue
            path = folder / slug / "solve.py"
            data = path.read_bytes()
            if registry.sha256(data) != sha:
                raise ValueError(f"{slug}: saved solver hash mismatch")
            pending.append((key, sha, path, data, current["token"]))
        for key, sha, path, data, token in pending:
            archive_control(settings, key, data, path)
            if registry.view(settings, key)["token"] != token:
                raise ValueError("registry changed during update")
            registry.protect(settings, key, sha, why="protected portfolio through submission 9", actor="champions",
                             expected_token=token)
    return {key["problem"]: sha for key, sha, *_ in pending}


def install(settings, solvers: Path, *, data_dir: Path) -> dict[str, str]:
    """Protect every <solvers>/<slug>/solve.py in the registry `settings` point to. Returns {slug: sha256}."""
    out = {}
    for path in sorted(Path(solvers).glob("*/solve.py")):
        slug, data = path.parent.name, path.read_bytes()
        key = registry.key_of(problems.load(Path(data_dir) / "problems" / slug), settings)
        sha = registry.sha256(data)
        if registry.record(settings, key, sha) is None:
            registry.import_candidate(settings, key, data, provenance={"source": "champions", "label": "champion"},
                                      actor="champions")
        registry.protect(settings, key, sha, why=WHY, actor="champions")
        out[slug] = sha
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.champions", description=__doc__.split("\n")[0])
    parser.add_argument("copy", type=Path, nargs="?")
    parser.add_argument("--update-default", action="store_true", help="apply the reviewed portfolio once")
    parser.add_argument("--init-default", action="store_true", help="initialize the shared protected registry once")
    parser.add_argument("--from", dest="source", type=Path, help="default: the registry in force")
    parser.add_argument("--solvers", type=Path, default=Path(SOLVERS))
    parser.add_argument("--data", type=Path, help="data folder holding problems/<slug>/ (default: data/)")
    args = parser.parse_args(argv)
    settings = config.load()
    if args.update_default:
        if args.copy or args.source or args.init_default or args.solvers != Path(SOLVERS) or args.data:
            parser.error("--update-default takes no other options")
        print(json.dumps(update_default(settings), indent=2))
        return
    if args.init_default:
        if args.copy or args.solvers != Path(SOLVERS) or args.data:
            parser.error("--init-default takes only an optional --from source")
        if not args.source and (os.environ.get(registry.ENV_VAR)
                                or settings.extra["sections"].get("registry", {}).get("path")):
            print("Custom registry configured. Leaving it untouched.")
            return
        print(init_default(settings, args.source))
        return
    if not args.copy:
        parser.error("supply a copy destination or --init-default")
    source, copy = (args.source or registry.location(settings)).resolve(), args.copy.resolve()
    if copy.exists():
        parser.error(f"{copy} exists already")
    shutil.copytree(source, copy)
    os.environ[registry.ENV_VAR] = str(copy)
    for slug, sha in install(settings, args.solvers, data_dir=args.data or Path(settings.root) / "data").items():
        print(f"{slug:<18} {sha[:12]} protected")
    print(f"start runs with {registry.ENV_VAR}={copy}")


if __name__ == "__main__":
    main()
