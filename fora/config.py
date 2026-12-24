"""Settings from fora.toml. Owner: lead (track resolution: TRACKS agent).

A track (fora.toml [tracks.<name>], selected with `[run] track` or load(track=...)) replaces the model lists
of the author roles (AUTHOR_ROLES) with its `authors` list and A5's with its `checker` list; `models` may
override single roles. Everything that asks for a model (Context.ask, the A3/A4 OpenEvolve jobs, the review
bindings) reads Settings.models(role), so a track changes nothing else.

A PAIRED run (amendment section 2, fora/paired.py; `[run] paired` set) takes the model maps from fora.toml
[paired] instead: one pinned model per side and no fallback list. The track's author model answers every author
role and the audit of A5's tests (role "audit", a separate context), the other model is A5. Another model or
pairing is another experiment (paired_experiment()), never a silent fallback.
"""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("a1", "a2", "a3", "a4", "a5", "a6", "generator")
AUTHOR_ROLES = ("a1", "a2", "a3", "a4", "a6", "generator", "literature")  # every role but the checker (a5)


class Unassigned(KeyError):
    """A role without a model was asked for one: a combined run's team outside a job (fora.combined.models)."""

    def __str__(self) -> str:
        return str(self.args[0])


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
        found = self.models_by_role[role.split(":")[0]]
        if not found and self.track:
            raise Unassigned(f"role {role!r} has no model in {self.track!r} outside a job of its task queue")
        return found

    @property
    def track(self) -> str | None:
        """The track whose model maps were applied (None: the single-track default)."""
        return self.extra.get("track") or None

    @property
    def paired(self) -> dict:
        """[paired]: the paired run's pinned pair, sides and budget (fora/paired.py)."""
        return dict(self.extra.get("paired") or {})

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
# Defaults of [paired] (fora/paired.py): the pinned pair and which side authors each track.
PAIRED = {"opus": "claude-opus-5-5", "gpt": "gpt-6.3-astra", "tracks": {"opus-author": "opus", "gpt-author": "gpt"}}
SIDES = ("opus", "gpt")


def family(model: str) -> str:
    """The provider family of a model id: claude-opus-5-5 -> claude, gpt-6.3-astra -> gpt."""
    import re

    return re.split(r"[-_/.:]", str(model).strip().lower(), maxsplit=1)[0]


def paired_pair(paired: dict) -> dict[str, str]:
    """The pinned pair of a paired run: {"opus": model, "gpt": model}; the two must be of different families."""
    pair = {side: str((paired or {}).get(side) or PAIRED[side]) for side in SIDES}
    if family(pair["opus"]) == family(pair["gpt"]):
        raise ValueError(f"[paired] pins {pair}: both of the {family(pair['opus'])} family; a paired run needs two "
                         "model families (the reviewer is always the other one)")
    return pair


def paired_sides(paired: dict) -> dict[str, str]:
    """Track name -> the side ("opus" or "gpt") whose pinned model authors it."""
    sides = {str(k): str(v) for k, v in dict((paired or {}).get("tracks") or PAIRED["tracks"]).items()}
    if sorted(sides.values()) != sorted(SIDES):
        raise ValueError(f"[paired] tracks must give one track to each side {SIDES}, got {sides}")
    return sides


def paired_experiment(paired: dict) -> dict:
    """The experiment a paired run belongs to: the pinned pair and the sides. Another model or pairing is another
    experiment (its id differs), never a fallback inside this one."""
    import hashlib
    import json

    pair, sides = paired_pair(paired), paired_sides(paired)
    body = json.dumps({"pair": pair, "tracks": sides}, sort_keys=True)
    return {"pair": pair, "tracks": sides, "id": "pair-" + hashlib.sha256(body.encode()).hexdigest()[:12]}


def paired_models(paired: dict, name: str) -> dict[str, list[str]]:
    """Role -> model list of track `name` in a paired run: its side's pinned model for every author role and for
    the audit of A5's tests (role "audit", a separate context), the other side's for A5. One model per list: an
    unavailable model is never replaced by a fallback (the call fails; the review is missing; the candidate holds)."""
    pair, sides = paired_pair(paired), paired_sides(paired)
    if name not in sides:
        raise ValueError(f"track {name!r} has no side in [paired] tracks {sides}")
    author = pair[sides[name]]
    checker = pair["gpt" if sides[name] == "opus" else "opus"]
    return {role: [author] for role in AUTHOR_ROLES} | {"a5": [checker], "audit": [author]}


# ------------------------------------------------------------------------------------- evaluation protocol
# A paired run freezes its evaluation protocol at launch (fora.paired.freeze_protocol, protocol.json): the resolved
# selection weights, thresholds, minimum case counts, repeat schedule, reviewer and audit settings, resource limits,
# the problem's specification and the code revision, and (version 3, plan task 8) the WHOLE effective configuration,
# the seed blocks and the reference rule. Its digest is a canonical digest over the whole content (every key, nested
# or new, without naming it), so a section or key added later (e.g. a [strategy] section) is bound without a code
# change here. Finalization uses the saved protocol, or holds with a difference report when what cannot be restored
# (the code, the problem) changed (issue 14).

PROTOCOL_VOLATILE = ("time", "digest", "code.commit", "code.dirty", "sets")  # recorded, never compared
# Keys of the configuration that belong to one process of a paired run, never to the experiment: which track a
# worker is (run.track), its pin and deadline (run.paired, run.deadline_at), the launch digest it authenticates against
# (run.protocol_digest), the final step's marker (run.paired_final) and the paired run's forced reviewer mode. They are
# left out of the frozen configuration and never compared.
PROCESS_KEYS = ("run.track", "run.paired", "run.paired_final", "run.deadline_at", "run.protocol_digest",
                "tracks.cross_reviewer")


def configuration(sections: dict | None, *, leave_out=PROCESS_KEYS) -> dict:
    """The effective configuration (every fora.toml section with its overrides: Settings.extra["sections"]) in
    canonical JSON form, without the process keys (PROCESS_KEYS)."""
    data = _canonical(dict(sections or {}))
    for dotted in leave_out:
        *path, last = dotted.split(".")
        table = data
        for part in path:
            table = table.get(part) if isinstance(table, dict) else None
        if isinstance(table, dict):
            table.pop(last, None)
    return data


def code_revision(package: Path | None = None) -> dict:
    """The code that judges a run: "digest", the sha256 over every fora/**/*.py (relative path and bytes; an
    uncommitted edit changes it, a commit touching only documents does not), and the git "commit" and "dirty" flag
    when git answers (informational, never compared)."""
    import hashlib
    import subprocess

    package = Path(package or Path(__file__).resolve().parent)
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(package)).encode() + b"\0" + path.read_bytes() + b"\0")
    out = {"digest": digest.hexdigest(), "commit": None, "dirty": None}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package.parent, capture_output=True, text=True,
                              timeout=10)
        if head.returncode == 0:
            out["commit"] = head.stdout.strip() or None
            status = subprocess.run(["git", "status", "--porcelain", "--", package.name], cwd=package.parent,
                                    capture_output=True, text=True, timeout=10)
            out["dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _flat(value, prefix: str = "") -> dict:
    """{dotted path: leaf} of nested dicts (lists are leaves)."""
    if isinstance(value, dict):
        out = {}
        for key in sorted(value, key=str):
            out |= _flat(value[key], f"{prefix}.{key}" if prefix else str(key))
        return out
    return {prefix: value}


def _canonical(value):
    import json

    return json.loads(json.dumps(value, sort_keys=True, default=str))


def protocol_digest(protocol: dict) -> str:
    """sha256 of a protocol's canonical JSON without its volatile fields (PROTOCOL_VOLATILE)."""
    import hashlib
    import json

    flat = {k: v for k, v in _flat(_canonical(protocol)).items() if k not in PROTOCOL_VOLATILE}
    return hashlib.sha256(json.dumps(flat, sort_keys=True).encode()).hexdigest()


def protocol_differences(saved: dict, now: dict) -> list[dict]:
    """Every field that differs between two protocols: [{"path", "launch", "now"}] (volatile fields left out)."""
    a, b = _flat(_canonical(saved)), _flat(_canonical(now))
    return [{"path": k, "launch": a.get(k), "now": b.get(k)} for k in sorted(set(a) | set(b))
            if k not in PROTOCOL_VOLATILE and a.get(k) != b.get(k)]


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


FROZEN = "__frozen_configuration__"  # an overrides entry: the configuration a paired run froze at launch (its
#                                     protocol.json "configuration", fora.paired) replaces fora.toml as the base


def load(path: Path | None = None, overrides: dict | None = None, *, track: str | None = None) -> Settings:
    """Settings from fora.toml with `overrides` ({section: {key: value}}, e.g. from --set) laid over it. An overrides
    entry FROZEN (a whole configuration, every section) replaces fora.toml itself: a paired run's workers, its
    finalize and its budget-hold rescue judge by the configuration frozen at launch, never by fora.toml as edited
    since (plan task 8)."""
    import copy

    overrides = dict(overrides or {})
    frozen = overrides.pop(FROZEN, None)
    raw = copy.deepcopy(frozen) if isinstance(frozen, dict) else tomllib.loads((path or ROOT / "fora.toml").read_text())
    for section, values in overrides.items():
        raw.setdefault(section, {}).update(values)
    models = dict(raw["models"])
    reasoning = models.pop("reasoning", None)
    # The literature stage has its own section; without one it uses A1's models and the default call budget.
    literature = dict(raw.get("literature") or {})
    models.setdefault("literature", list(literature.get("models") or models.get("a1") or []))
    tracks = dict(raw.get("tracks") or {})
    paired = dict(raw.get("paired") or {})
    track = track or (raw.get("run") or {}).get("track") or None
    if track and (raw.get("run") or {}).get("paired"):
        if (raw.get("combined") or {}).get("enabled"):
            from fora import combined

            models |= combined.models(paired, track)  # a combined run's team or verifier folder
        else:
            models |= paired_models(paired, track)  # a paired run: the pinned pair, no fallback
    elif track:
        models |= track_models(tracks, track)
    models.setdefault("audit", list(models.get("a1") or []))  # the audit of A5's tests (paired runs)
    budget = dict(raw.get("budget", {}))
    budget["calls"] = dict(budget.get("calls") or {})
    budget["calls"].setdefault("literature", int(literature.get("calls", LITERATURE["calls"])))
    budget["calls"].setdefault("audit", int(paired.get("audit_calls", 2)))
    missing = [r for r in ROLES if r not in models]
    if missing:
        raise ValueError(f"fora.toml [models] lacks {missing}")
    settings = Settings(models, reasoning, budget, raw.get("data", {}), raw.get("run", {}),
                        extra={"literature": literature, "tracks": tracks, "track": track, "paired": paired})
    settings.extra["sections"] = raw  # every section with its overrides (fora.selection.section, [release])
    return settings
