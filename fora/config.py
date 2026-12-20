"""Settings from fora.toml. Owner: lead."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLES = ("a1", "a2", "a3", "a4", "a5", "a6", "generator")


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


def load(path: Path | None = None, overrides: dict | None = None) -> Settings:
    raw = tomllib.loads((path or ROOT / "fora.toml").read_text())
    for section, values in (overrides or {}).items():
        raw.setdefault(section, {}).update(values)
    models = dict(raw["models"])
    reasoning = models.pop("reasoning", None)
    # The literature stage has its own section; without one it uses A1's models and the default call budget.
    literature = dict(raw.get("literature") or {})
    models.setdefault("literature", list(literature.get("models") or models.get("a1") or []))
    budget = dict(raw.get("budget", {}))
    budget["calls"] = dict(budget.get("calls") or {})
    budget["calls"].setdefault("literature", int(literature.get("calls", LITERATURE["calls"])))
    missing = [r for r in ROLES if r not in models]
    if missing:
        raise ValueError(f"fora.toml [models] lacks {missing}")
    settings = Settings(models, reasoning, budget, raw.get("data", {}), raw.get("run", {}),
                        extra={"literature": literature})
    settings.extra["sections"] = raw  # every section with its overrides (fora.selection.section, [release])
    return settings
