"""Test our own solvers before uploading them.

1. Package: pack the exact archive, unpack it by the portal's rules and scan each solver.
2. Sandbox: changed solvers must pass every published case in the official images, plus the largest fresh case.
3. Quality: each changed solver against the best submission so far, on the same fresh cases, run natively because the
   local ranking was measured against portal scores that way (generators/track-record.json).

Nothing is uploaded. The verdict is advice for the person who submits.
"""

import ast
import json
import math
import os
import platform
import queue
import random
import secrets
import shutil
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from frontieror.config import Project
from frontieror.constants import MAX_ARCHIVE_BYTES
from frontieror.data import Instance, load_image, load_problems
from frontieror.environment import AlgorithmEnv
from frontieror.layout import pack
from frontieror.testing import Runner

from . import HOME, ROOT, fresh, judge
from .rounds import sha, write

RECEIPTS = ROOT.parent / "AgenticOR/runs"
COMMERCIAL = {"gurobipy", "cplex", "docplex", "xpress", "mosek", "knitro", "coptpy"}
NETWORK = {"socket", "urllib", "requests", "http", "httpx", "aiohttp", "ftplib"}
TIE = 0.0002  # the smallest mean difference the scoring check counted as one


def best_submission(slugs, receipts=RECEIPTS):
    """The highest-scoring completed submission of exactly these problems whose files are still here."""
    found = []
    for path in receipts.glob("submission-*-result.json"):
        data = json.loads(path.read_text())
        folder = path.with_name(path.name.removesuffix("-result.json"))
        if data["status"] == "completed" and {p["slug"] for p in data["problems"]} == slugs and folder.is_dir():
            manifest = path.with_name(folder.name + "-manifest.txt")
            if not manifest.is_file():
                continue
            rows = [line.split() for line in manifest.read_text().splitlines()]
            if len(rows) != len(slugs) or any(len(row) != 2 for row in rows):
                continue
            expected = {rel: digest for digest, rel in rows}
            if set(expected) != {f"{s}/solve.py" for s in slugs}:
                continue
            if any(_digest(folder / "algorithms" / s) != expected[f"{s}/solve.py"] for s in slugs):
                continue
            found.append((data["score"], folder, data))
    return max(found, key=lambda row: row[0])[1:] if found else (None, None)


def scan(folder):
    """(errors, warnings) of one unpacked solver, from its source alone."""
    errors, warnings = [], []
    for path in sorted(folder.rglob("*.py")):
        text = path.read_text(errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            errors.append(f"{path.name} line {exc.lineno}: {exc.msg}")
            continue
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
        if names & COMMERCIAL:
            errors.append(f"{path.name} imports a commercial solver: {sorted(names & COMMERCIAL)}")
        if names & NETWORK:
            warnings.append(f"{path.name} imports network modules: {sorted(names & NETWORK)}")
        if "/Users/" in text:
            warnings.append(f"{path.name} mentions a path on this computer")
    return errors, warnings


def load(source: Path, target: Path, slugs):
    """Unpack the exact archive that would be uploaded into target/algorithms. Folders are packed first."""
    target.mkdir(parents=True)
    archive = target / "submission.zip"
    requirements = []
    if source.is_dir():
        root = source / "algorithms" if (source / "algorithms").is_dir() else source
        archive.write_bytes(pack(root, sorted(s for s in slugs if (root / s).is_dir())))
        config = source / "frontieror.toml"
        if config.is_file():
            requirements = tomllib.loads(config.read_text()).get("environment", {}).get("requirements", [])
    else:
        with source.open("rb") as f:
            archive.write_bytes(f.read(MAX_ARCHIVE_BYTES + 1))
    present = judge._unpack(archive, target / "algorithms", slugs)
    return {
        "source": str(source),
        "archive": sha(archive),
        "bytes": archive.stat().st_size,
        "requirements": requirements,
        "solvers": {s: _digest(target / "algorithms" / s) for s in sorted(present)},
    }


def _digest(folder):
    """The hash of solve.py, or of all files when a solver has more than one."""
    files = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    if list(files) == ["solve.py"]:
        return files["solve.py"]
    with tempfile.NamedTemporaryFile("w") as f:
        f.write(json.dumps(files))
        f.flush()
        return sha(Path(f.name))


def interval(values, seed=7):
    """A 90% range of the mean, by resampling the values."""
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(4000))
    return means[200], means[3799]


def compare(cases, new, old, direction):
    """Paired scores on the same cases. The best known answer is the reference, a failure scores 0."""
    best = max if direction == "maximize" else min
    points = {"new": [], "old": []}
    for case in cases:
        rows = {"new": new[case["name"]], "old": old[case["name"]]}
        valid = [r["objective"] for r in rows.values() if r["status"] == "ok"]
        reference = best([*valid, case["witness"]])
        for who, row in rows.items():
            ok = row["status"] == "ok"
            points[who].append(judge.score(row["objective"], reference, direction) if ok else 0.0)
    gaps = [a - b for a, b in zip(points["new"], points["old"], strict=True)]
    low, high = interval(gaps)
    lost = [
        c["name"]
        for c in cases
        if c["kind"] == "ordinary" and new[c["name"]]["status"] != "ok" and old[c["name"]]["status"] == "ok"
    ]
    change = fmean(gaps)
    if lost or (high < 0 and change < -TIE):
        verdict = "worse"
    elif low > 0 and change > TIE:
        verdict = "better"
    else:
        verdict = "unclear"
    return {
        "verdict": verdict,
        "new": fmean(points["new"]),
        "old": fmean(points["old"]),
        "change": change,
        "range90": [low, high],
        "cases_better": sum(g > 1e-6 for g in gaps),
        "cases_worse": sum(g < -1e-6 for g in gaps),
        "new_failures_only": lost,
    }


def decide(problems, errors):
    """The overall advice, with every reason that led to it."""
    blocks = list(errors)
    for slug, row in problems.items():
        blocks += [f"{slug}: {e}" for e in row["errors"]]
    worse = [s for s, r in problems.items() if (r.get("quality") or {}).get("verdict") == "worse"]
    better = [s for s, r in problems.items() if (r.get("quality") or {}).get("verdict") == "better"]
    unclear = [s for s, r in problems.items() if (r.get("quality") or {}).get("verdict") == "unclear"]
    untested = [s for s, r in problems.items() if r["changed"] and not r.get("quality") and not r["errors"]]
    reasons = blocks + [f"{s}: worse than the reference submission on fresh cases" for s in worse]
    if reasons:
        return "DO NOT SUBMIT", reasons
    if untested:
        return "NOT FULLY TESTED", [f"{s}: missing a matching comparison" for s in untested]
    if better:
        return "SUBMIT", [f"{s}: better on fresh cases" for s in better] + [f"{s}: no clear change" for s in unclear]
    if unclear:
        return "NO CLEAR GAIN", [f"{s}: no clear change" for s in unclear]
    return "NOTHING CHANGED", ["every solver is the same as in the reference submission"]


class Bench:
    """Run solvers natively or in the official images, and keep each finished run so that a stopped check resumes."""

    def __init__(self, folder, image, record, *, jobs=1):
        self.folder, self.record, self.jobs, self.image = folder, record, jobs, image
        self.rows = {}
        if record.is_file():
            for line in record.read_text().splitlines():
                row = json.loads(line)
                self.rows[self.key(row)] = row
        self.pools = {}

    @staticmethod
    def key(row):
        return row["slug"], row["solver"], row["case"], row["docker"]

    def runner(self, who, requirements, docker):
        """One runner per parallel run. A runner serializes its own runs to protect their timing."""
        if (who, docker) not in self.pools:
            pool = queue.SimpleQueue()
            for _ in range(1 if docker else self.jobs):
                project = Project(self.folder / who, list(requirements), {})
                env = None
                if not docker and not requirements:
                    from fora.coordinator import algorithm_python

                    python = Path(algorithm_python(ROOT))
                    env = AlgorithmEnv(python.parents[1], python, python.parents[2] / "requirements.lock")
                runner = Runner(project, self.image, docker=docker, env=env, log=lambda _: None)
                runner.setup()
                if docker:
                    runner.setup_checker()
                pool.put(runner)
            self.pools[who, docker] = pool
        return self.pools[who, docker]

    def run(self, who, package, problem, case, docker):
        """One measured case. A timeout is run once more: both outcomes stay in the row."""
        sha256 = package["solvers"][problem.slug]
        key = (problem.slug, sha256, case["name"], docker)
        if key in self.rows:
            return self.rows[key]
        pool = self.runner(who, package["requirements"], docker)
        runner = pool.get()
        try:
            algorithm = self.folder / who / "algorithms" / problem.slug
            instance = Instance(case["name"], Path(case["path"]), case["time_limit_s"])
            keep = self.folder / "logs" / problem.slug / who / (case["name"] + ("-docker" if docker else ""))
            first = result = judge.attempt(runner, algorithm, problem, instance, keep)
            if result is not None and result.status == "timeout":
                result = judge.attempt(runner, algorithm, problem, instance, keep)
        finally:
            pool.put(runner)
        if result is None:
            raise RuntimeError(f"{problem.slug}: the sandbox or checker failed three times. Repeat with --resume.")
        row = {
            "slug": problem.slug,
            "solver": sha256,
            "who": who,
            "case": case["name"],
            "docker": docker,
            "status": result.status,
            "objective": result.objective,
            "seconds": round(result.wall_s, 2),
            "limit": case["time_limit_s"],
            "message": "" if result.ok else result.message[:300],
            "first_status": first.status,
        }
        self.rows[key] = row
        with self.record.open("a") as out:
            out.write(json.dumps(row) + "\n")
        print(f"  {problem.slug} {who} {case['name']}: {row['status']} in {row['seconds']:.0f} s", flush=True)
        return row


def _emulated(image):
    """Whether Docker has to emulate the official image's processor on this computer."""
    done = subprocess.run(
        ["docker", "image", "inspect", image.pull, "--format", "{{.Architecture}}"], capture_output=True, text=True
    )
    ours = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    return done.returncode == 0 and done.stdout.strip() != ours


def safety(bench, package, problem, extra):
    """Errors and warnings from the official images. Every published case is a gate; the fresh case is a warning."""
    errors, warnings, rows = [], [], []
    public = sorted(problem.instances, key=lambda i: i.name)
    cases = [{"name": i.name, "path": str(i.path), "time_limit_s": i.time_limit_s} for i in public]
    for case in [*cases, *([extra] if extra else [])]:
        row = bench.run("new", package, problem, case, True)
        rows.append(row)
        gate = case is not extra
        if row["status"] != "ok":
            text = f"{'published' if gate else 'fresh'} case {case['name']}: {row['status']}. {row['message']}"
            (errors if gate else warnings).append(text.strip())
            if gate:
                break
        elif row["first_status"] != "ok":
            warnings.append(f"{case['name']}: {row['first_status']} at first, passed when repeated")
        elif row["seconds"] > row["limit"]:
            warnings.append(f"{case['name']}: {row['seconds']:.0f} s including startup, limit {row['limit']} s")
    return errors, warnings, rows


def context(problem, image):
    """Invalidate evidence if the task, public data, runtime, checker or scoring policy changes."""
    base = ROOT / "data/problems" / problem.slug
    data = {str(f.relative_to(base)): sha(f) for f in base.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    generators = fresh.PACK / problem.slug
    sources = {str(f.relative_to(generators)): sha(f) for f in generators.rglob("*")
               if f.suffix in {".py", ".json"}}
    return {"task": data, "generators": sources, "image": str(image.pull),
            "objective": problem.objective, "protocol": 1,
            "public": {i.name: [sha(Path(i.path)), i.time_limit_s] for i in problem.instances}}


def replay(folder, plan, slug, direction):
    """Recompute paired quality from the saved attempts, bound to both solver hashes and the drawn cases."""
    cases = json.loads((folder / "cases" / (slug + ".json")).read_bytes())["cases"]
    rows = {"new": {}, "old": {}}
    for line in (folder / "runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["slug"] == slug and row["docker"] == plan["options"]["docker_quality"]:
            who = row["who"]
            if row["solver"] != plan[who]["solvers"][slug]:
                raise ValueError("different solver in the attempt log")
            rows[who][row["case"]] = row
    if not cases or len({c["name"] for c in cases}) != len(cases):
        raise ValueError("empty or repeated cases")
    for c in cases:
        if c.get("sha256") and sha(Path(c["path"])) != c["sha256"]:
            raise ValueError("changed case")
    return compare(cases, rows["new"], rows["old"], direction) | {"cases": len(cases)}


def reused(home, folder, plan, slug, fingerprint, *, historical=False):
    """Normal checks require a context hash. Historical reconciliation is explicitly opt-in and read-only."""
    if not plan.get("old"):
        return None
    for path in sorted(home.glob("*/report.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        if path.parent == folder:
            continue
        try:
            stored = json.loads(path.read_bytes())
            prior = stored["plan"]
            row = stored["problems"][slug]
            if not row["tested"] or row["errors"] or row.get("reused"):
                continue
            if row.get("context") != fingerprint and not (historical and "context" not in row):
                continue
            if historical and (not prior["old"] or prior["old"]["archive"] != plan["old"]["archive"]):
                continue
            if not prior["old"] or any(
                prior[k]["solvers"].get(slug) != plan[k]["solvers"].get(slug)
                or prior[k]["requirements"] != plan[k]["requirements"] for k in ("new", "old")
            ):
                continue
            if prior["options"]["docker_quality"] != plan["options"]["docker_quality"]:
                continue
            quality = row["quality"]
            if quality["cases"] < plan["options"]["cases"] or quality["verdict"] not in ("better", "worse", "unclear"):
                continue
            public = {r["case"] for r in row["sandbox"] if r["docker"] and r["status"] == "ok"
                      and r["solver"] == plan["new"]["solvers"][slug]}
            if not fingerprint["public"] or not set(fingerprint["public"]) <= public:
                continue
            if replay(path.parent, prior, slug, fingerprint["objective"]) != quality:
                continue
            return row | {"tested": False, "reused": {"report": str(path), "sha256": sha(path)}}
        except (KeyError, OSError, ValueError, TypeError, AttributeError):
            continue  # an incomplete check conveys no approval


def check(
    source,
    *,
    name=None,
    against=None,
    cases=12,
    everything=False,
    only=(),
    jobs=1,
    seed=None,
    docker_quality=False,
    resume=False,
    home=HOME / "submissions",
):
    """Run all three steps and write submissions/<name>/ with the tested archive, the raw runs and the report."""
    source = Path(source).resolve(strict=True)
    folder = home / (name or source.name.split(".")[0])
    if folder.parent != home or folder.name.startswith("."):
        raise ValueError("Use a plain name for the check")
    if cases < 1 or jobs not in (1, 2, 3, 4):
        raise ValueError("Use at least one case and one to four jobs")
    released = Project(ROOT, [], {})
    problems = {p.slug: p for p in load_problems(released)}
    if unknown := set(only) - problems.keys():
        raise ValueError(f"Not a released problem: {sorted(unknown)}")
    if against == "none":
        reference, receipt = None, None
    elif against:
        reference, receipt = Path(against).resolve(strict=True), None
    else:
        reference, receipt = best_submission(set(problems))
    options = {"cases": cases, "all": everything, "only": sorted(only), "docker_quality": docker_quality}

    if resume:
        plan = json.loads((folder / "plan.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            again = load(source, Path(tmp) / "new", set(problems))
        if (again["solvers"] != plan["new"]["solvers"] or options != plan["options"]
                or again["requirements"] != plan["new"]["requirements"]):
            raise ValueError("The package or the options changed since this check started. Use a new --name.")
        (folder / "report.json").unlink(missing_ok=True)
    else:
        if folder.exists():
            raise ValueError(f"{folder} exists. Use --resume to continue it or --name for a new check.")
        folder.mkdir(parents=True)
        plan = {
            "options": options,
            "seed": secrets.randbelow(900_000) if seed is None else seed,
            "new": load(source, folder / "new", set(problems)),
            "old": load(reference, folder / "old", set(problems)) if reference else None,
            "old_score": receipt["score"] if receipt else None,
        }
        write(folder / "plan.json", plan)
    new, old = plan["new"], plan["old"]

    errors = [f"{s}: no solve.py, so its cases score 0" for s in sorted(problems.keys() - new["solvers"].keys())]
    image = load_image(released)
    bench = Bench(folder, image, folder / "runs.jsonl", jobs=jobs)
    track = json.loads((fresh.PACK / "track-record.json").read_text())["problems"]
    print(f"Checking {source.name} against {Path(old['source']).name if old else 'nothing'}, seed {plan['seed']}")
    print(f"Computer load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores", flush=True)

    report = {}
    for slug in sorted(new["solvers"]):
        problem = problems[slug]
        same = bool(old) and old["solvers"].get(slug) == new["solvers"][slug]
        bad, warnings = scan(folder / "new/algorithms" / slug)
        row = report[slug] = {"changed": not same, "errors": bad, "warnings": warnings, "tested": False}
        if bad or (same and not everything):
            continue
        row["context"] = context(problem, image)
        if only and slug not in only:
            if not same and (prior := reused(home, folder, plan, slug, row["context"])):
                report[slug] = prior
            continue
        row["tested"] = True
        drawn_file = folder / "cases" / f"{slug}.json"
        if drawn_file.is_file():
            drawn = json.loads(drawn_file.read_text())
        else:
            rows, used = fresh.draw(slug, folder / "cases", cases, plan["seed"])
            drawn = {"cases": rows, "generators": used}
            drawn_file.parent.mkdir(exist_ok=True)
            write(drawn_file, drawn)
        fresh_cases = drawn["cases"]
        largest = max(fresh_cases, key=lambda c: Path(c["path"]).stat().st_size, default=None)
        more_errors, more_warnings, row["sandbox"] = safety(bench, new, problem, largest)
        row["errors"] += more_errors
        row["warnings"] += more_warnings
        if row["errors"]:
            continue
        if not fresh_cases:
            row["warnings"].append("no case generator for this problem, so quality was not compared")
            continue
        fighters = [("new", new)] + ([("old", old)] if old and slug in old["solvers"] and not same else [])
        # Neighbours in the queue, in alternating order, so both solvers meet the same load.
        queue_ = [(w, p, c) for i, c in enumerate(fresh_cases) for w, p in (fighters if i % 2 else fighters[::-1])]
        for who, package in fighters:
            bench.runner(who, package["requirements"], docker_quality)
        with ThreadPoolExecutor(1 if docker_quality else jobs) as pool:
            futures = [pool.submit(bench.run, w, p, problem, c, docker_quality) for w, p, c in queue_]
            measured = [f.result() for f in futures]
        results = {who: {} for who, _ in fighters}
        for (who, _, case), result in zip(queue_, measured, strict=True):
            results[who][case["name"]] = result
        failed = [f"{n} ({r['status']})" for n, r in results["new"].items() if r["status"] != "ok"]
        if failed:
            row["warnings"].append(f"failed {len(failed)} of {len(fresh_cases)} fresh cases: {', '.join(failed)}")
        if len(fighters) == 2:
            row["quality"] = compare(fresh_cases, results["new"], results["old"], problem.objective)
            row["quality"]["cases"] = len(fresh_cases)
            row["track_record"] = track.get(slug)
        else:
            row["feasible"] = [len(fresh_cases) - len(failed), len(fresh_cases)]

    verdict, reasons = decide(report, errors)
    gains = [r["quality"]["change"] for r in report.values() if r.get("quality")]
    result = {
        "verdict": verdict,
        "reasons": reasons,
        "local_change": (math.fsum(gains) / len(problems) if gains and not errors and
                         all(not r["changed"] or r.get("quality") for r in report.values()) else None),
        "reference_score": plan["old_score"],
        "emulated_sandbox": _emulated(image),
        "partial": sorted(only),
        "plan": plan,
        "problems": report,
    }
    write(folder / "report.json", result)
    text = render(result)
    (folder / "REPORT.md").write_text(text)
    return result, text, folder


def render(result):
    """The report a person reads. Local numbers rank solvers; they are not portal scores."""
    plan = result["plan"]
    old = plan["old"]
    lines = [f"# {result['verdict']}", ""]
    lines += [f"- {r}" for r in result["reasons"]]
    if result["partial"]:
        lines.append(f"- Direct checks were limited to {', '.join(result['partial'])}.")
    lines += ["", f"Tested package: `{plan['new']['source']}` ({plan['new']['bytes'] / 1024:.0f} KB)"]
    if old:
        score = f", portal score {plan['old_score']:.4f}" if plan["old_score"] else ""
        lines.append(f"Compared with: `{old['source']}`{score}")
    lines += [
        "",
        "| Problem | Solver | Sandbox | New | Reference | Change (90% range) | Result | Past local calls |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for slug, row in result["problems"].items():
        q = row.get("quality")
        sandbox = "failed" if row["errors"] else "passed" if row.get("sandbox") else "not run"
        state = "not compared" if row["tested"] or row["errors"] else "changed, not tested"
        cells = ["", "", "", state if row["changed"] else "same solver", ""]
        if q:
            low, high = q["range90"]
            cells = [
                f"{q['new']:.4f}",
                f"{q['old']:.4f}",
                f"{q['change']:+.4f} ({low:+.4f} to {high:+.4f})",
                f"{q['verdict']}, {q['cases_better']} up and {q['cases_worse']} down of {q['cases']}",
                "",
            ]
            if t := row.get("track_record"):
                cells[4] = f"{t['right']} right, {t['tied']} tied, {t['wrong']} wrong"
            if evidence := row.get("reused"):
                cells[3] += f" (reused from {Path(evidence['report']).parent.name})"
        elif "feasible" in row:
            cells[3] = f"{row['feasible'][0]} of {row['feasible'][1]} fresh cases valid"
        solver = plan["new"]["solvers"][slug][:12]
        lines.append(f"| {slug} | `{solver}` | {sandbox} | {' | '.join(cells)} |")
    notes = [f"- {s}: {w}" for s, r in result["problems"].items() for w in r["warnings"]]
    if notes:
        lines += ["", "Warnings:", "", *notes]
    if result["local_change"] is not None:
        lines += ["", f"Mean change over the whole submission: {result['local_change']:+.4f} on the local scale."]
    lines += [
        "",
        "New and Reference are means against the best answer known for each fresh case, so 1.0 is the better of the "
        "two solvers and the generator's own answer. They are not portal scores. The last column counts how often "
        "this kind of local comparison agreed with the portal on earlier submissions.",
    ]
    if result["emulated_sandbox"]:
        lines += ["", "Docker emulates the official image here, so sandbox runs are slower than natively."]
    return "\n".join(lines) + "\n"


def remove_answers(folder):
    """Drop the solution files of a finished check. The logs, cases and results stay."""
    for path in (folder / "logs").rglob("solution.json"):
        path.unlink()
    shutil.rmtree(folder / "new/runs", ignore_errors=True)
    shutil.rmtree(folder / "old/runs", ignore_errors=True)
