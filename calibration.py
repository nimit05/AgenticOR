"""Replay an interrupted benchmark's preparation without reusing solver evidence."""

import json
from dataclasses import dataclass
from pathlib import Path

from codex_budget import ASTRA, SOL
from policy import VerificationUnavailable, digest, executable, model_source
from probes import EXAM, SPLITS


def read(path):
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise VerificationUnavailable(
            f"Missing or corrupt calibration record {path}"
        ) from exc
    if not isinstance(data, dict):
        raise VerificationUnavailable(f"Invalid calibration record {path}")
    return data


def require(condition, detail="incomplete or inconsistent history"):
    if not condition:
        raise VerificationUnavailable(f"Cannot replay calibration: {detail}")


def timeout(reason):
    return reason in (
        "Model request failed with HTTP 408",
        "ReadTimeout",
        "ConnectTimeout",
    )


@dataclass(frozen=True)
class Calibration:
    job: Path
    seed: int
    source_model: str
    sealed: bool = False

    @classmethod
    def interrupted(cls, generation, settings, model, effort):
        """Accept one calibrated run with only timeouts, then planning timeouts."""
        jobs = list(generation.glob("[0-9]*"))
        require(jobs and all(p.name.isdecimal() for p in jobs))
        jobs.sort(key=lambda p: int(p.name))
        source_model = read(jobs[0] / "job.json").get("model")
        # Only the solver stage switches models. All preparation evidence
        # remains attributed to its original generator.
        require(source_model == model or (source_model == ASTRA and model == SOL))
        remaining = settings.get("max_calls", 10)
        sealed = settings.get("selection") == "sealed"
        preparation = 4 if sealed else 3
        first_role = "examiner" if sealed else "plan"
        for job in jobs:
            meta = read(job / "job.json")
            usage = read(job / "usage.json")
            calls = usage.get("calls")
            require(
                meta.get("model") == source_model
                and meta.get("reasoning_effort") == effort
                and meta.get("settings")
                == {"shortlist": 3, "patience": 3, **settings, "max_calls": remaining}
                and usage.get("cap") == remaining
                and type(calls) is int
                and 0 < calls <= remaining
            )
            remaining -= calls
            files = {p.name for p in job.iterdir()} - {"job.json", "usage.json"}
            if job != jobs[0]:
                require(files == {f"{first_role}-{i}" for i in range(calls)})
                for i in range(calls):
                    path = job / f"{first_role}-{i}"
                    require(
                        {p.name for p in path.iterdir()}
                        == {"prompt.json", "request-error.json"}
                    )
                    require(timeout(read(path / "request-error.json").get("reason")))
                continue

            seed = meta.get("case_seed")
            require(type(seed) is int and 0 <= seed < 2**64)
            require(
                calls > preparation
                and files
                == {
                    "plan-0",
                    "plan.json",
                    "generator-0",
                    "validator-0",
                    "inputs.json",
                    "schedule.json",
                    "model-stop.json",
                    *(["examiner-0", "validation.json"] if sealed else []),
                    *(f"attempt-{i}.json" for i in range(calls - preparation)),
                }
            )
            for i in range(calls - preparation):
                attempt = read(job / f"attempt-{i}.json")
                reason = attempt.get("request_error")
                require(
                    timeout(reason)
                    and attempt
                    == {
                        "model": source_model,
                        "phase": "explore",
                        "repair": i,
                        "parent": None,
                        "family": 0,
                        "request_error": reason,
                    }
                )
            require(read(job / "model-stop.json") == {"reason": reason})
        return cls(jobs[0], seed, source_model, sealed)

    def reply(self, role, goal):
        path = self.job / f"{role}-0"
        require(
            read(path / "prompt.json") == {"prompt": goal}, f"{role} prompt changed"
        )
        reply = read(path / "response.json").get("reply")
        require(isinstance(reply, str) and not (path / "rejection.json").exists())
        if role != "plan":
            code = executable(model_source(reply))
            # Compare with the programs actually staged for calibration.
            names = read(self.job / "validator-0/calibration.json").keys()
            if role in ("generator", "examiner"):
                # Structural probes have no generated program.
                splits = (
                    EXAM
                    if role == "examiner"
                    else ({"train": SPLITS["train"]} if self.sealed else SPLITS)
                )
                names = [
                    f"synthetic-{split}-{kind}"
                    for split, kinds in splits.items()
                    for kind in kinds
                ]
            for name in names:
                require(name.startswith("synthetic-") and Path(name).name == name)
                for part in ["valid", "invalid"] if role == "validator" else [""]:
                    program = path / name / part / "algorithm/solve.py"
                    require(
                        program.is_file() and program.read_bytes() == code,
                        f"{role} program missing or changed",
                    )
        return reply

    def verify(self, folder):
        evidence = {}
        for name in ("plan.json", "inputs.json", "validator-0/calibration.json"):
            require(read(folder / name) == read(self.job / name), f"{name} changed")
        for case in read(folder / "validator-0/calibration.json"):
            role = (
                "examiner"
                if self.sealed and not case.startswith("synthetic-train-")
                else "generator"
            )
            for item in ("request", "instance", "witness", "invalid"):
                name = f"{role}-0/{case}/{item}.json"
                require(read(folder / name) == read(self.job / name), f"{name} changed")
        roles = ["plan", "generator", "validator"]
        if self.sealed:
            require(
                read(folder / "validation.json") == read(self.job / "validation.json"),
                "Validation changed",
            )
            roles.append("examiner")
        for role in roles:
            for record in ("prompt", "response"):
                name = f"{role}-0/{record}.json"
                require(read(folder / name) == read(self.job / name))
                evidence[name] = digest((self.job / name).read_bytes())
        return {"run": self.job.name, "model": self.source_model, "sha256": evidence}
