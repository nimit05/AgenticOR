"""The best solver known for each problem, protected before a run (docs/PROTECTION.md).

    starter/.venv/bin/python -m fora.champions COPY [--from REGISTRY] [--solvers benchmarks/champions]

Copies a registry to the new folder COPY and makes each <solvers>/<slug>/solve.py that problem's champion there
(fora.registry.protect): the incumbent every run started with FORA_REGISTRY=COPY must beat. The source registry is only
read. An existing COPY is refused. Which solver is the best one is the operator's decision, made outside every run: no
score of the challenge portal is written to the registry or reaches a prompt.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from fora import config, registry
from fora import problem as problems

SOLVERS = "benchmarks/champions"
WHY = "the best solver of the earlier runs, chosen by the operator"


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
    parser.add_argument("copy", type=Path)
    parser.add_argument("--from", dest="source", type=Path, help="default: the registry in force")
    parser.add_argument("--solvers", type=Path, default=Path(SOLVERS))
    parser.add_argument("--data", type=Path, help="data folder holding problems/<slug>/ (default: data/)")
    args = parser.parse_args(argv)
    settings = config.load()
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
