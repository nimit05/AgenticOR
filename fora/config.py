"""Settings from fora.toml. Owner: lead (track resolution: TRACKS agent).

A track (fora.toml [tracks.<name>], selected with `[run] track` or load(track=...)) replaces the model lists
of the author roles (AUTHOR_ROLES) with its `authors` list and A5's with its `checker` list; `models` may
override single roles. Everything that asks for a model (Context.ask, the A3/A4 OpenEvolve jobs, the review
bindings) reads Settings.models(role), so a track changes nothing else.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("a1", "a2", "a3", "a4", "a5", "a6", "generator")
AUTHOR_ROLES = ("a1", "a2", "a3", "a4", "a6", "generator", "literature")  # every role but the checker (a5)


@dataclass
class Settings:
    models_by_role: dict[str, list[str]]
    reasoning: str | None
    budget: dict
    data: dict
    run: dict
    root: Path = ROOT
    extra: dict = field(default_factory=dict)

    def models(self, role: str) -> list[str]:
        return self.models_by_role[role.split(":")[0]]

    @property
    def track(self) -> str | None:
        """The track whose model maps were applied (None: the single-track default)."""
        return self.extra.get("track") or None

    @property
    def tracks(self) -> dict:
        """[tracks]: the settings of the two-track mode and every track definition (fora/tracks.py)."""
        return dict(self.extra.get("tracks") or {})

    # Paths
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def state_dir(self) -> Path:  # cross-problem research memory and the usage ledger
        return self.root / "state"

    @property
    def algorithms_dir(self) -> Path:
        """Where a passing C5 writes <slug>/solve.py. Inside a track, the track's own C5 only freezes its
        finalist (runs/_tracks/<track>/algorithms/): the cross-track step releases one per problem."""
        if self.track:
            return self.runs_dir / "_tracks" / self.track / "algorithms"
        return self.root / "algorithms"

    @property
    def literature(self) -> dict:
        """[literature]: A1's literature stage (models, calls, seconds, reuse, cache_days)."""
        return dict(LITERATURE) | dict(self.extra.get("literature") or {})

    @property
    def evolve_python(self) -> Path:
        return self.root / ".venv-evolve" / "bin" / "python"


# Defaults of [literature] (A1's literature stage, role "literature"; added to every Settings by load()).
LITERATURE = {"calls": 4, "seconds": 240, "reuse": True, "cache_days": 30}


def track_names(tracks: dict) -> list[str]:
    """The track definitions of a [tracks] table (sub-tables with an `authors` list)."""
    return [name for name, spec in tracks.items() if isinstance(spec, dict) and "authors" in spec]


def track_models(tracks: dict, name: str) -> dict[str, list[str]]:
    """Role -> model list of one track: `authors` for every author role, `checker` for a5, then the
    track's `models` table for single roles. The author and checker lists must not share a model."""
    spec = tracks.get(name)
    if name not in track_names(tracks):
        raise ValueError(f"unknown track {name!r}; fora.toml [tracks] defines {track_names(tracks)}")
    authors, checker = [str(m) for m in spec.get("authors") or []], [str(m) for m in spec.get("checker") or []]
    if not authors or not checker:
        raise ValueError(f"track {name!r} needs non-empty `authors` and `checker` model lists")
    models = {role: list(authors) for role in AUTHOR_ROLES} | {"a5": list(checker)}
    for role, value in (spec.get("models") or {}).items():
        models[str(role)] = [str(m) for m in value]
    shared = set(checker) & {m for role, value in models.items() if role != "a5" for m in value}
    if shared:
        raise ValueError(f"track {name!r}: the checker (a5) shares {sorted(shared)} with an author role; a review "
                         "by the authoring model is not a cross-model review")
    return models


def load(path: Path | None = None, overrides: dict | None = None, *, track: str | None = None) -> Settings:
    raw = tomllib.loads((path or ROOT / "fora.toml").read_text())
    for section, values in (overrides or {}).items():
        raw.setdefault(section, {}).update(values)
    models = dict(raw["models"])
    reasoning = models.pop("reasoning", None)
    # The literature stage has its own section; without one it uses A1's models and the default call budget.
    literature = dict(raw.get("literature") or {})
    models.setdefault("literature", list(literature.get("models") or models.get("a1") or []))
    tracks = dict(raw.get("tracks") or {})
    track = track or (raw.get("run") or {}).get("track") or None
    if track:
        models |= track_models(tracks, track)
    budget = dict(raw.get("budget", {}))
    budget["calls"] = dict(budget.get("calls") or {})
    budget["calls"].setdefault("literature", int(literature.get("calls", LITERATURE["calls"])))
    missing = [r for r in ROLES if r not in models]
    if missing:
        raise ValueError(f"fora.toml [models] lacks {missing}")
    settings = Settings(models, reasoning, budget, raw.get("data", {}), raw.get("run", {}),
                        extra={"literature": literature, "tracks": tracks, "track": track})
    settings.extra["sections"] = raw  # every section with its overrides (fora.selection.section, [release])
    return settings
