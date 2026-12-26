"""Shared offline test helpers. Owner: lead.

    from tests.support import algo_python, toy_problem, make_ctx, Script
"""

import json
import shutil
import tempfile
from pathlib import Path

from fora import config, llm, problem
from fora.types import Budget, Context

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def algo_python() -> str:
    """The algorithm environment's interpreter (built by the starter from the image lock)."""
    found = sorted((ROOT / ".envs").glob("python-3.14-*/venv/bin/python"))
    if not found:
        raise RuntimeError("Build the algorithm environment first (see README)")
    return str(found[0])


def toy_problem():
    """A 0/1 knapsack fixture (maximize), with a checker that follows the published checkers' CLI."""
    return problem.load(FIXTURES / "problems" / "toyknap")


# Evidence and review reuse (fora.evidence, [repair] reuse_*) are off in tests unless a test turns them on: the
# coordinator harness's fake engine decides outcomes by case NAME, while reuse keys on content and bytes.
REUSE_OFF = {"reuse_evidence": False, "reuse_reviews": False}


def make_ctx(responder=None, *, calls=None, tmp: Path | None = None, overrides: dict | None = None) -> Context:
    """A Context on a temporary run folder with a fake model (llm.set_responder) and no literature search."""
    run_dir = Path(tmp or tempfile.mkdtemp(prefix="fora-test-"))
    repair = REUSE_OFF | dict((overrides or {}).get("repair") or {})
    settings = config.load(overrides={"run": {"literature": False, "docker": False}} | (overrides or {})
                           | {"repair": repair})
    llm.set_responder(responder)
    budget = Budget(calls if calls is not None else {r: 100 for r in config.ROLES})
    return Context(run_dir=run_dir, settings=settings, python=algo_python(), budget=budget, log=lambda m: None)


# 23 December 2026, 22:55 (local): just before the live registry was migrated (lineage and authorship backfill,
# StockSim's recompositions) and the first run after it moved Hoffman's designation. Several tests state what held
# until then.
BEFORE_MIGRATION = 1798046700.0


def registry_as_of(copy: Path, moment: float = BEFORE_MIGRATION) -> None:
    """Take a writable COPY of the live registry's keys back to `moment` (epoch seconds): records are immutable and
    everything added is dated, so what came later is removed: records, attachments, index entries, suspensions, history
    rows and package invalidations; and the designation in force then is restored from its record's own attachment."""
    from fora import registry

    def load(path: Path):
        return json.loads(path.read_text()) if path.is_file() else None

    for folder in sorted(p.parent for p in Path(copy).glob("*/*/key.json")):
        late = set()
        for record in (folder / "records").iterdir():
            if load(record / "record.json")["time"] > moment:
                late.add(record.name)
                shutil.rmtree(record)
                continue
            for path in (record / "attachments").glob("*.json"):  # <milliseconds>-<process>-<kind>.json
                if int(path.name.split("-")[0]) > moment * 1000:
                    path.unlink()
        rows = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["time"] <= moment]
        for name in ("candidates.json", "provenance.json", "deferred.json", "eligibility.json"):
            data = load(folder / name)
            if data is None:
                continue
            # Later suspensions update candidates in place and remove eligible alternates.
            if name == "candidates.json":
                for entry in data.values():
                    if (entry.get("suspended") or {}).get("time", 0) > moment:
                        entry.pop("suspended")
                        entry["status"] = registry.QUALIFIED if entry.get("qualification") else registry.AWAITING
            if name == "eligibility.json":
                for sha, info in data.get("suspended", {}).items():
                    if info["time"] > moment:
                        prior = next((r for r in reversed(rows) if r.get("sha") == sha and
                                      r["action"] in ("eligible", "suspend", "publish")), None)
                        if prior and prior["action"] == "eligible":
                            data["eligible"][sha] = {"since": prior["time"], "why": prior["why"]}
            for part in (data, data.get("eligible"), data.get("suspended")):
                for sha in [s for s, row in (part or {}).items() if s in late or (
                        isinstance(row, dict) and (row.get("time") or row.get("since") or 0) > moment)]:
                    del part[sha]
            if "deferred" in data:
                data["deferred"] = [e for e in data["deferred"] if e["sha256"] not in late and e["time"] <= moment]
                data["compared"] = {s: e for s, e in data["compared"].items() if s not in late and e["time"] <= moment}
            (folder / name).write_text(json.dumps(data))
        # A later failure can also be appended to a case already present at the cutoff.
        index = folder / "regression" / "cases.json"
        cases = load(index)
        if cases is not None:
            kept = [c for c in cases if c.get("added", 0) <= moment]
            for case in kept:
                case["failed_by"] = [f for f in case.get("failed_by", []) if f.get("time", 0) <= moment]
            index.write_text(json.dumps(kept))
            seal_path = folder / registry.REGRESSION_SEAL
            seal = load(seal_path)
            if seal and len(kept) != len(cases):
                names = {c["name"] for c in kept}
                entries = [e for e in seal["entries"] if e["name"] in names]
                seal.update(entries=entries, count=len(entries), digest=registry._seal_digest(entries, seal["version"]))
                seal_path.write_text(json.dumps(seal))
        (folder / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        now, then = load(folder / "fallback.json"), next((r for r in rows[::-1] if r["action"] == "fallback"), None)
        if now and then and now["time"] > moment:
            stored = max((folder / "records" / then["sha"] / "attachments").glob("*-fallback.json"))
            (folder / "fallback.json").write_text(json.dumps(load(stored) | {
                "sha256": then["sha"], "time": then["time"], "replaces": then["replaces"], "active": True}
                | {k: then[k] for k in ("serial",) if k in then}))
    packages = load(Path(copy) / "packages.json")
    for row in packages or []:
        if (row.get("invalidated") or {}).get("time", 0) > moment:
            row |= {"valid": True, "invalidated": None}
    if packages is not None:
        (Path(copy) / "packages.json").write_text(json.dumps(packages))


class Script:
    """A fake model: a list of replies per role prefix, consumed in order. Records every request.

        fake = Script({"a1": [json_reply], "a2": [code_reply, fixed_reply]})
        ctx = make_ctx(fake)
    """

    def __init__(self, replies: dict[str, list[str]]):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.requests: list[tuple[str, list[dict], str]] = []

    def __call__(self, role: str, messages: list[dict], model: str) -> str:
        self.requests.append((role, messages, model))
        for key in sorted(self.replies, key=len, reverse=True):  # most specific prefix first
            if role.startswith(key) and self.replies[key]:
                return self.replies[key].pop(0)
        raise AssertionError(f"Script has no reply left for role {role!r}")


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def as_json(obj) -> str:
    return "```json\n" + json.dumps(obj) + "\n```"
