"""Shared, operator-owned history. Read historical output as data; never execute it or update eligibility.

python -m fora.history                 # backfill sibling worktrees and write eight reports
python -m fora.history --workspace ROOT --source EXTRA
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

from fora import config, experience, receipts

DB = "index.sqlite"
TRACKS = ("team", "opus-author", "gpt-author")
COMPONENTS = {
    "CP-SAT": r"\bcp_model\b",
    "HiGHS": r"\bhighspy\b",
    "MILP": r"\bmilp\b",
    "ALNS": r"\balns\b|destroy.{0,25}repair",
    "flow": r"min.?cost.?flow|max.?flow",
    "repair": "repair",
    "local search": r"local.?search|neighbou?rhood",
    "greedy": "greedy",
    "decomposition": "lagrang|benders|decompos",
    "pricing": "pricing|column.?generation",
    "dynamic programming": r"dynamic.?program|\bdp\b",
}


def home(settings):
    return Path(os.getenv("FORA_HISTORY") or settings.root.parent / "research-memory").resolve()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(f.name, path)


def read(path):
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_bytes())
        return obj if isinstance(obj, dict) else {}
    except (ValueError, OSError, RecursionError):
        return {}


def components(code):
    return [k for k, pat in COMPONENTS.items() if re.search(pat, code, re.I)]


@contextmanager
def database(root):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / DB, timeout=60)
    try:
        db.executescript(
            """
        CREATE TABLE IF NOT EXISTS history(
          slug TEXT, source TEXT, architecture TEXT, run TEXT, stamp REAL, status TEXT, detail TEXT,
          PRIMARY KEY(slug,source));
        CREATE TABLE IF NOT EXISTS programs(
          slug TEXT, sha TEXT, components TEXT, PRIMARY KEY(slug,sha));
        CREATE TABLE IF NOT EXISTS evidence(
          slug TEXT, source TEXT, sha TEXT, origin TEXT, method TEXT, parent TEXT,
          PRIMARY KEY(slug,source,sha,origin));
        CREATE TABLE IF NOT EXISTS portal(
          slug TEXT, sha TEXT, cohort TEXT, score REAL, PRIMARY KEY(slug,sha,cohort));
        """
        )
        with db:
            yield db
    finally:
        db.close()


class Archive:
    def __init__(self, root, db):
        self.root, self.db = root, db

    def save(self, slug, source, kind, run, status, detail, stamp=None):
        source = source.resolve()
        self.db.execute(
            "INSERT OR REPLACE INTO history VALUES(?,?,?,?,?,?,?)",
            (
                slug,
                str(source),
                kind,
                run,
                stamp or source.stat().st_mtime,
                status,
                json.dumps(detail, ensure_ascii=False),
            ),
        )

    def program(self, slug, source, code, origin, method="", parent=""):
        if not code or not isinstance(code, (str, bytes)):
            return None
        raw = code.encode() if isinstance(code, str) else code
        sha = hashlib.sha256(raw).hexdigest()
        target = self.root / slug / "solvers" / (sha + ".py")
        if not target.is_file() or target.read_bytes() != raw:
            atomic(target, raw)
        if not self.db.execute("SELECT 1 FROM programs WHERE slug=? AND sha=?", (slug, sha)).fetchone():
            self.db.execute(
                "INSERT INTO programs VALUES(?,?,?)",
                (slug, sha, json.dumps(components(raw.decode(errors="replace")))),
            )
        self.db.execute(
            "INSERT OR REPLACE INTO evidence VALUES(?,?,?,?,?,?)",
            (slug, str(source.resolve()), sha, origin, experience.label(method), str(parent or "")[:80]),
        )
        return sha

    def run(self, slug, folder, kind=None):
        pin, final = read(folder / "pin.json"), read(folder / "final/paired.json")
        tracks = [folder / t for t in TRACKS if (folder / t).is_dir()]
        design = read(folder / "design.json")
        session = read(folder / "a3-session.json")
        kind = kind or (
            "evolution"
            if session
            else (
                "combined"
                if (folder / "team").is_dir() or (pin.get("experiment") or {}).get("mode") == "combined"
                else "paired" if tracks or pin else "single"
            )
        )
        decision = final.get("decision") or {}
        status = decision.get("outcome") or ("released" if decision.get("released") else None)
        # Keep all evidence local. Only sanitized mechanism labels enter the separate A0 projection.
        methods, built, verified, failures, papers = set(), set(), set(), collections.Counter(), {}
        detail = {
            "key": pin.get("key_id"),
            "decision": decision.get("why"),
            "parent": pin.get("sha256"),
            "winner": decision.get("sha256") or (design.get("winner") or {}).get("sha256"),
            "search": [],
            "findings": [],
            "states": [],
            "trials": [],
            "components": [],
            "hypotheses": [],
            "documents": [],
            "revisited": [],
            "lessons": [],
            "families": [],
        }
        if session:
            status = session["status"]
            leader = folder / "leader.py"
            if leader.is_file() and hashlib.sha256(leader.read_bytes()).hexdigest() == session.get("leader_sha256"):
                detail["leader_sha256"] = self.program(slug, leader, leader.read_bytes(), "A3 leader")
                comparison = read(folder / "final-comparison.json")
                if (comparison.get("complete") and
                        comparison.get("plan", {}).get("leader") == detail["leader_sha256"]):
                    detail["final_comparison"] = {k: comparison[k] for k in ("verdict", "gain", "range90")}
            detail.update(
                key=session["key"],
                lessons=session.get("lessons", []),
                slices=session.get("slices", []),
                seconds=sum(l["spent"] for l in session["lanes"]) if "lanes" in session else session.get("spent"),
                start=session.get("start"), leader=session.get("leader"),
                standings=session.get("standings"),
                parents=session.get("parents"),
            )
        if kind == "design":
            status = "historical" if design.get("winner") else "interrupted"
            for seed in folder.glob("seed-*.json"):
                entry = read(seed)
                name = experience.label(entry.get("method"))
                built.add(name)
                self.program(slug, seed, entry.get("code"), "seed", name)
            for f in folder.glob("solution_code*.py"):
                self.program(slug, f, f.read_bytes(), "design")
        for t in [folder, *tracks]:
            state = read(t / "state.json")
            if state.get("status"):
                detail["states"].append(str(state["status"]))
            drafts = {
                x["id"]: experience.label(x.get("method"))
                for x in state.get("candidates") or []
                if isinstance(x, dict) and x.get("id")
            }
            built.update(drafts.values())
            for event in state.get("history") or []:
                if (
                    isinstance(event, dict)
                    and event.get("stage") in ("C1", "C2")
                    and event.get("decision") == "REVISE"
                    and event.get("subject") in drafts
                ):
                    detail["revisited"].append(drafts[event["subject"]])
            for f in (
                "formulation.json",
                "literature/dossier.json",
                "literature/implementations.json",
                "failure-history.json",
                "research-plan.json",
                "final/paired.json",
                "design.json",
                "literature.json",
                "literature/ejor.json",
                "comparison.json",
                "release/release.json",
                "a3-session.json",
                "final-comparison.json",
            ):
                if (t / f).is_file():
                    detail["documents"].append(str((t / f).relative_to(folder)))
            plans = read(t / "formulation.json") or read(t / "brief.json")
            for m in plans.get("methods") or []:
                methods.add(experience.label(m.get("name") if isinstance(m, dict) else m))
            base = state.get("baseline") or {}
            if isinstance(base, dict) and base.get("verified"):
                verified.add(experience.label(base.get("method")))
            for path in t.glob("solutions/*/candidate.json"):
                cand = read(path)
                name = experience.label(cand.get("method"))
                built.add(name)
                sha = self.program(slug, path, cand.get("solver"), "body", name, cand.get("parent"))
                if cand.get("strengthening"):
                    self.program(slug, path, cand["strengthening"], "A4", name, sha)
                detail["trials"].append(
                    {
                        "method": name,
                        "program": sha,
                        "origin": cand.get("origin"),
                        "parent": cand.get("parent"),
                        "id": cand.get("id"),
                    }
                )
            for m in plans.get("methods") or []:
                if isinstance(m, dict) and experience.label(m.get("name")) in built:
                    family = experience.family(m.get("family"), (m.get("strategy") or {}).get("selected"))
                    if family != "other":
                        detail["families"].append(family)
            for item in read(t / "failure-history.json").get("entries", []):
                for reason in item.get("failures", []):
                    if (
                        reason.get("class") in experience.feasibility.FEASIBILITY
                        and reason.get("kind") in (None, "public", "tiny", "train", "regression")
                        and item.get("stage") in (None, "C1", "C2", "line")
                    ):
                        failures[reason["class"]] += 1
            literature = read(t / "literature/dossier.json")
            for doc in (literature.get("entries") or []) + (read(t / "literature.json").get("results") or []):
                if isinstance(doc, dict) and doc.get("title"):
                    papers[doc.get("doi") or doc["title"]] = {
                        k: doc.get(k) for k in ("title", "year", "venue", "doi", "status", "url")
                    }
            impl = read(t / "literature/implementations.json")
            detail["findings"].extend(impl.get("findings") or [])
            for ref, repo in (impl.get("sources") or {}).items():
                detail.setdefault("repositories", []).append(
                    {
                        "id": ref,
                        **{k: repo.get(k) for k in ("repository", "url", "path", "line", "revision", "license")},
                    }
                )
            detail["hypotheses"].extend(literature.get("experiments") or [])
            for stage in ("evolution", "research"):
                for search in [t / stage, *(t / stage).glob("*/")]:
                    record = read(search / "result.json")
                    if not record and not (search / "evals").is_dir():
                        continue
                    results = {}

                    def trial(path, row, role):
                        sha = self.program(slug, path, row.get("code"), role)
                        if sha:
                            metrics = row.get("metrics") or {}
                            results[sha] = {
                                k: metrics[k]
                                for k in (
                                    "combined_score",
                                    "feasible",
                                    "failures",
                                    "time_share",
                                    "screened_out",
                                    "unmeasured",
                                )
                                if k in metrics
                            }

                    for field, role in (
                        ("solvers", "A3"),
                        ("cuts", "A4"),
                        ("programs", "A3" if stage == "evolution" else "A4"),
                    ):
                        for item in record.get(field) or []:
                            if isinstance(item, dict):
                                trial(search / "result.json", item, role)
                    for path in (search / "evals").glob("*.json"):
                        trial(path, read(path), "A3" if stage == "evolution" else "A4")
                    for phase in record.get("phases", []):
                        if not isinstance(phase, dict):
                            continue
                        base = phase.get("seed_score")
                        for a in phase.get("attempts", []):
                            met = a.get("metrics") or {}
                            label = experience.label(a.get("idea"))
                            value = met.get("combined_score")
                            if (
                                not label
                                or not isinstance(base, (int, float))
                                or not isinstance(value, (int, float))
                                or met.get("unmeasured")
                                or met.get("screened_out")
                                or met.get("host_slept")
                            ):
                                continue
                            result = (
                                "failed feasibility"
                                if met.get("failures")
                                else "development gain" if value > base else "no development gain"
                            )
                            detail["lessons"].append(f"{result} — {label}")
                    detail["search"].append(
                        {
                            "folder": str(search.relative_to(folder)),
                            "results": results,
                            "evaluated": record.get("evaluated", len(results)),
                            "seconds": record.get("seconds"),
                            "stops": [a.get("stop") for a in record.get("phases", []) if isinstance(a, dict)],
                            "attempts": [
                                dict((k, a.get(k)) for k in ("idea", "rejection", "digest", "from"))
                                for phase in record.get("phases", [])
                                if isinstance(phase, dict)
                                for a in phase.get("attempts", [])
                            ],
                        }
                    )
        status = status or (detail["states"][-1] if detail["states"] else "incomplete")
        if status in ("running", "new") and not final:
            status = "unfinished"
        detail.update(
            methods=sorted(methods - {""}),
            built=sorted(built - {""}),
            verified=sorted(verified - {""}),
            failures=dict(failures),
            papers=list(papers.values()),
        )
        self.save(
            slug,
            folder,
            kind,
            folder.name,
            status,
            detail,
            final.get("time") or pin.get("time") or session.get("started"),
        )

    def registry(self, slug, root):
        for f in (root / slug).glob("*/records/*/solve.py"):
            rec = read(f.with_name("record.json"))
            info = rec.get("info") or {}
            sha = self.program(slug, f, f.read_bytes(), "registry", info.get("method"))
            if sha != f.parent.name:
                raise ValueError(f"Registry hash mismatch at {f}")
            self.save(
                slug,
                f,
                "registry",
                info.get("label") or info.get("run") or sha[:12],
                "historical",
                {
                    "winner": sha,
                    "key": rec.get("key_id"),
                    "origin": info.get("origin"),
                    "methods": [experience.label(info.get("method"))],
                },
                rec.get("time"),
            )
            parent = f.parent / "parent/candidate.json"
            if parent.exists():
                self.program(slug, parent, read(parent).get("solver"), "body", info.get("method"), sha)

    def tree(self, source, slug):
        for checkpoint in (source / "state" / "evolution" / slug).glob("*/a3-session.json"):
            self.run(slug, checkpoint.parent)
        for base in [source / "runs", *(source / "runs").glob("_integration*")]:
            where = base / slug
            for r in where.glob("*/"):
                if r.name == "design":
                    for d in r.glob("*/"):
                        self.run(slug, d, "design")
                elif r.name.startswith("candidate-") or r.name == "test":
                    self.checks(slug, r)
                elif not r.name.startswith("_"):
                    self.run(slug, r)
        for folder in (source / "runs/_literature").glob("*/" + slug):
            self.run(slug, folder, "literature")
        for pattern in ("runs/*/runs", "runs/*/*/runs", "runs/*/*/*/runs", "submissions/*/runs"):
            for folder in source.glob(pattern + "/" + slug + "/*/"):
                if folder.name == "test":
                    self.checks(slug, folder)
        # A pilot snapshot also contains copies of earlier failure histories. Count only new launches.
        for d in (source / "state").glob("experiment-*/**/AgenticOR/runs/" + slug):
            if "evaluator" in d.parts:
                continue
            for launch in d.glob("*/launch.json"):
                self.run(slug, launch.parent)
        for manifest in (source / "runs").glob("submission-*-manifest.txt"):
            for line in manifest.read_text().splitlines():
                fields = line.split()
                if len(fields) == 2 and fields[1] in (slug, slug + "/solve.py"):
                    log = manifest.with_name(manifest.name.replace("-manifest.txt", ".log"))
                    self.save(
                        slug,
                        manifest,
                        "manifest",
                        manifest.stem,
                        "historical",
                        {"prefix": fields[0], "log": str(log) if log.is_file() else None},
                    )
        for log in (source / "runs").glob("live-portal-*.log"):
            if f"[{slug}]" in log.read_text(errors="replace"):
                self.save(slug, log, "log", log.stem, "historical", {})
        for pattern in (
            "algorithms",
            "runs/*/algorithms",
            "runs/*/*/algorithms",
            "runs/*/*/*/algorithms",
            "submissions/*/algorithms",
            "benchmarks/champions",
        ):
            for file in source.glob(pattern + "/" + slug + "/solve.py"):
                self.artifact(slug, file)
        for f in (source / "runs").glob(slug + "-*solve.py*"):
            self.artifact(slug, f)
        for root in (source / "state").glob("*/registry"):
            self.registry(slug, root)
        for entry in (source / "state").glob("fast-*/cmp-*/result.json"):
            if not slug.startswith(entry.parent.name.removeprefix("cmp-")):
                continue
            results = read(entry)
            self.save(
                slug,
                entry,
                "comparison",
                entry.parent.name,
                "diagnostic",
                {
                    "counts": {
                        k: sum(x is not None for x in v.values()) for k, v in results.items() if isinstance(v, dict)
                    }
                },
            )
        for log in (source / "state").glob("fast-*/cmp-*.log"):
            if (
                slug.startswith(log.stem.removeprefix("cmp-"))
                and not (log.with_suffix("") / "result.json").exists()
            ):
                self.save(slug, log, "comparison", log.stem, "diagnostic", {})
        for log in (source / "runs").glob("live-" + slug + "*.log"):
            self.save(slug, log, "log", log.stem, "historical", {})

    def checks(self, slug, r):
        for f in r.glob("algorithm/solve.py"):
            self.program(slug, f, f.read_bytes(), "candidate")
        values = [read(p).get("feasible") for p in r.glob("*/result.json")]
        self.save(
            slug, r, "verification", r.name, "historical", {"checks": dict(collections.Counter(map(str, values)))}
        )

    def artifact(self, slug, f):
        kind = "submission" if any(part.startswith("submission") for part in f.parts) else "snapshot"
        sha = self.program(slug, f, f.read_bytes(), kind)
        self.save(slug, f, kind, f.parents[2].name, "historical", {"winner": sha})

    def scores(self, source, slug):
        for file in (source / "state").glob("scoring-*/portal.json"):
            for prefix, score in read(file).get(slug, {}).items():
                found = self.db.execute(
                    "SELECT sha FROM programs WHERE slug=? AND sha LIKE ?", (slug, prefix + "%")
                ).fetchall()
                if len(found) != 1:
                    raise ValueError(f"Ambiguous or missing solver for {slug}/{prefix}")
                self.db.execute(
                    "INSERT OR REPLACE INTO portal VALUES(?,?,?,?)", (slug, found[0][0], str(file), score)
                )
        for file in (source / "runs").glob("submission-*-result.json"):  # the portal's answer to an upload
            answer, uploaded = receipts.verified(file)
            if slug in uploaded:
                path, raw = uploaded[slug]
                sha = self.program(slug, path, raw, "submission")
                score = next(p["score"] for p in answer["problems"] if p["slug"] == slug)
                cohort = f"{path.parents[2].name} ({answer['id'][:8]})"
                self.db.execute("INSERT OR REPLACE INTO portal VALUES(?,?,?,?)", (slug, sha, cohort, score))
        for row in read(source / "benchmarks/portal.json").get(slug, {}).get("records", []):
            self.db.execute(
                "INSERT OR REPLACE INTO portal VALUES(?,?,?,?)", (slug, row["sha256"], row["label"], row["score"])
            )


def rows(db, slug):
    for path, kind, run, stamp, status, payload in db.execute(
        "SELECT source,architecture,run,stamp,status,detail FROM history WHERE slug=? ORDER BY stamp DESC,source",
        (slug,),
    ):
        yield dict(source=path, architecture=kind, run=run, stamp=stamp, status=status, detail=json.loads(payload))


def report(db, root, slug):
    """Human evidence includes links and portal results. Never pass it to a model."""
    items = list(rows(db, slug))
    sources = collections.Counter(item["architecture"] for item in items)
    scores = list(db.execute("SELECT sha, cohort, score FROM portal WHERE slug=? ORDER BY score DESC,sha", (slug,)))
    codes = dict(db.execute("SELECT sha,components FROM programs WHERE slug=?", (slug,)))
    folder = root / slug
    lines = [
        f"# {slug} research history",
        "",
        "Each row is a source record. A snapshot or a copied registry entry "
        "does not constitute another experiment. Historical findings require fresh verification.",
        "",
        "## Reported submissions",
        "",
        "| Solver | Score | Source |",
        "|---|---:|---|",
    ]
    grouped = collections.defaultdict(set)
    for sha, source, score in scores:
        grouped[sha, score].add(Path(source).name)
    for (sha, score), sources_for_result in grouped.items():
        lines.append(f"| [{sha[:12]}](solvers/{sha}.py) | {score} | {', '.join(sorted(sources_for_result))} |")
    lines += ["", "## Experiment timeline", ""]
    wins, failures, proposed, built, stops = set(), collections.Counter(), set(), set(), collections.Counter()
    import datetime

    for item in items:
        d = item["detail"]
        path = Path(item["source"])
        day = datetime.datetime.fromtimestamp(item["stamp"]).date()
        lines.append(f"### {day} · {item['architecture']} · [{item['run']}]({path.as_uri()}) · {item['status']}")
        lines.append("")
        lines.append(f"Source `{path}`")
        if d.get("leader_sha256"):
            sha = d["leader_sha256"]
            lines.append(f"\nResearch leader [`{sha[:12]}`](solvers/{sha}.py)")
            if comparison := d.get("final_comparison"):
                lines.append(f"\nFinal comparison — {comparison['verdict']}, mean gain {comparison['gain']:+.6f}")
        if item["architecture"] == "manifest":
            matches = [sha for sha in codes if sha.startswith(d["prefix"])]
            if len(matches) == 1:
                d["winner"] = matches[0]
            if d.get("log"):
                lines.append(f"\n[Submission log]({Path(d['log']).as_uri()})")
        if d.get("winner"):
            sha = d["winner"]
            version = f"[`{sha}`](solvers/{sha}.py)" if sha in codes else f"`{sha}`"
            lines.append(f"\nRecorded version {version}")
        for key in (
            "methods",
            "built",
            "verified",
            "revisited",
            "failures",
            "checks",
            "counts",
            "decision",
            "prefix",
            "lessons",
        ):
            if d.get(key):
                lines.append(f"\n{key.title()} — {str(d[key])[:1400]}")
        for x in d.get("search", []):
            lines.append(f"\n{x['folder']} · {x['evaluated']} evaluations · {x['seconds']} seconds · {x['stops']}")
            stops.update(filter(None, x["stops"]))
        for doc in d.get("documents", []):
            lines.append(f"\n[{doc}]({(path/doc).as_uri()})")
        lines.append("")
        wins.update(d.get("verified", []))
        failures.update(d.get("failures", {}))
        proposed.update(d.get("methods", []))
        built.update(d.get("built", []))

    def bullets(values):
        return ["- " + str(x) for x in sorted(filter(None, values))] or ["No recorded evidence."]

    plan = [
        "# Research backlog",
        "",
        "## Passed a previous baseline check",
        *bullets(wins),
        "",
        "## Reported failure occurrences",
        *bullets(f"{k} ({v})" for k, v in failures.items()),
        "",
        "## Search stops",
        *bullets(f"{k} ({v})" for k, v in stops.items()),
        "",
        "## Proposed without a recorded build under this name",
        *bullets(proposed - built),
    ]
    atomic(folder / "research-backlog.md", "\n".join(plan) + "\n")
    lines.insert(
        3,
        "\n[Research backlog](research-backlog.md) · [Detailed trials and references](experiments.json) "
        "· [Source and version index](programs.json)\n",
    )
    atomic(folder / "overview.md", "\n".join(lines) + "\n")
    atomic(folder / "experiments.json", json.dumps(items, indent=2, ensure_ascii=False))
    catalog = [
        {
            "sha256": sha,
            "source": src,
            "origin": role,
            "method": name,
            "parent": parent,
            "components": json.loads(codes[sha]),
        }
        for src, sha, role, name, parent in db.execute(
            "SELECT source,sha,origin,method,parent FROM evidence WHERE slug=? ORDER BY sha,source,origin",
            (slug,),
        )
    ]
    atomic(folder / "programs.json", json.dumps(catalog, indent=2, ensure_ascii=False))
    return {
        "sources": dict(sources),
        "records": len(items),
        "distinct_code_files": len(codes),
        "scored_solvers": len({s[0] for s in scores}),
        "manifest_matches": sum(
            bool(row["detail"].get("winner")) for row in items if row["architecture"] == "manifest"
        ),
    }


def backfill(workspace, sources, slugs, root):
    trees = sorted({p.resolve() for p in sources if p.is_dir() and not p.is_symlink()})
    summary = {}
    with database(root) as db:
        archive = Archive(root, db)
        for slug in slugs:
            for source in trees:
                archive.tree(source, slug)
            for reg in [workspace / "registry", workspace / "registry-protected",
                        *(workspace / "fora-ops").glob("registry-backup-*")]:
                archive.registry(slug, reg)
            for source in trees:
                archive.scores(source, slug)
            summary[slug] = report(db, root, slug)
        index(root, summary)
    return summary


def index(root, summary):
    atomic(root / "inventory.json", json.dumps(summary, indent=2))
    atomic(
        root / "README.md",
        "# Research memory\n\n"
        "Source records include experiments, submissions, diagnostics and registry snapshots. "
        "Duplicate program contents share one saved copy per problem.\n\n"
        + "\n".join(
            f"- [{k}]({k}/overview.md) · [Backlog]({k}/research-backlog.md) · {v['records']} records · "
            f"{v['scored_solvers']} scored solvers · {v.get('manifest_matches', 0)} submission entries matched"
            for k, v in summary.items()
        )
        + "\n",
    )


def combined_states(settings, slug, key_id):
    """Use the archive as a locator only. The caller checks the actual run pin, slug and case paths again."""
    path = home(settings) / DB
    if not path.is_file():
        return
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for row in rows(db, slug):
            if row["architecture"] == "combined" and row["detail"].get("key") == key_id:
                file = Path(row["source"]) / "team/state.json"
                if file.is_file():
                    yield file


def projection(settings, slug, key_id, current, incumbent=None):
    """Bounded author-safe facts only. The portal table, candidate bytes and review evidence stay private."""
    path = home(settings) / DB
    if not path.is_file():
        return {}
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        methods, past, published, failures, counts, unresolved, literature = (
            [],
            [],
            [],
            collections.Counter(),
            collections.Counter(),
            [],
            [],
        )
        tried, revised, previous_components = set(), [], collections.Counter()
        for item in rows(db, slug):
            d = item["detail"]
            if (
                item["run"] == current
                or d.get("key") not in (None, key_id)
                or item["architecture"] not in ("design", "single", "combined", "paired", "literature", "evolution")
            ):
                continue
            counts[item["architecture"]] += 1
            for trial in d.get("trials", []):
                if trial.get("method") in d.get("verified", []):
                    tags = db.execute(
                        "SELECT components FROM programs WHERE slug=? AND sha=?", (slug, trial.get("program"))
                    ).fetchone()
                    if tags:
                        previous_components.update(json.loads(tags[0]))
            tried.update(d.get("families", []))
            revised.extend(filter(None, map(experience.label, d.get("revisited", []))))
            for target, key in ((past, "verified"), (methods, "built"), (unresolved, "methods")):
                target.extend(filter(None, (experience.label(x) for x in d.get(key, []))))
            failures.update(
                {k: n for k, n in d.get("failures", {}).items() if k in experience.feasibility.FEASIBILITY}
            )
            for paper in d.get("papers", []):
                title = experience.label(paper.get("title"))
                if title and paper.get("status") == "verified":
                    literature.append(title)
            for idea in reversed(d.get("lessons", [])):
                if label := experience.label(idea):
                    published.append(label)
        if not counts:
            return {}
        found = db.execute("SELECT components FROM programs WHERE slug=? AND sha=?", (slug, incumbent)).fetchone()
        return dict(
            architectures=dict(counts),
            previous_baselines=list(dict.fromkeys(past))[:5],
            built=list(dict.fromkeys(methods))[:8],
            proposed=list(dict.fromkeys(x for x in unresolved if x not in methods))[:4],
            failures=dict(failures),
            components=(
                [s for s in json.loads(found[0]) if s in COMPONENTS]
                if found
                else [s for s, _ in previous_components.most_common(5) if s in COMPONENTS]
            ),
            tried=sorted(tried),
            revised=list(dict.fromkeys(revised))[:4],
            prior_titles=list(dict.fromkeys(literature))[:5],
            lessons=list(dict.fromkeys(published))[:6],
        )


def capture(settings, slug, folder, log=print):
    """A failed index write cannot change a solver decision. Backfill can always rebuild it."""
    root = home(settings)
    if (
        not (root / DB).exists()
        or not folder.is_dir()
        or not slug
        or Path(slug).name != slug
        or slug in (".", "..")
    ):
        return
    try:
        with database(root) as db:
            Archive(root, db).run(slug, folder)
            index(root, read(root / "inventory.json") | {slug: report(db, root, slug)})
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, AttributeError) as exc:
        log(f"history: unable to index {slug}/{folder.name} ({type(exc).__name__})")


def main():
    from fora.preflight import SLUGS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=config.ROOT.parent)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.workspace.resolve()
    sources = [*base.glob("AgenticOR*"), *args.source]
    print(json.dumps(backfill(base, sources, SLUGS, args.out or base / "research-memory"), indent=2))


if __name__ == "__main__":
    main()
