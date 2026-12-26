"""OpenEvolve worker, run as `.venv-evolve/bin/python -m fora.evolve_worker <job.json>` (Python 3.12).
Owner: SEARCH agent. May import only standard-library fora modules (types, engine, llm, safety), its own
evolve_* modules and openevolve; never `frontieror`.

The job JSON (written by fora.evolve_run for a3_evolution / a4_research):
    mode            "solver" (A3: the program is a solver body) | "strengthening" (A4: a separate() module)
    role            "a3" | "a4" (model role; calls recorded under it)
    slug, direction, python, checker      problem identity, algorithm interpreter, published checker
    cases, references                     training cases (Case dicts, smallest first) and fixed references
    workers, parallel                     concurrent case runs per evaluation; concurrent OpenEvolve iterations
    seed_program                          the program the search starts from (has EVOLVE-BLOCKs)
    fixed_strengthening                   A3 only: an A4 module composed after every child (usually null)
    fixed_solver, families, validate,     A4 only: the baseline solver body, allowed cut families, validation
    validate_certify, validator,            instances [{case, instance, known: [paths]}] (validate_certify: no
    validator_seconds                       known solutions, certify exactly instead) and the validator script
    phases          [{name, system, share, when: "always" | "plateau"}] run in order (design section 6)
    iterations, patience, threshold       total iterations; early stop of a phase after `patience` children
                                          without a combined_score gain of at least `threshold`
    models, reasoning, calls_file, max_calls, llm_timeout    model access (fora.llm.chat), budget
    deadline        epoch seconds: stop starting work and write the result (the parent kills later)
    seed, islands, population, eval_timeout, max_code_length, out, top
Output: <out>/result.json (fora.evolve_store.summary) with the ranked programs and per-phase records,
plus OpenEvolve checkpoints under <out>/phase<k>-<name>/checkpoints.

Phases: each phase is its own OpenEvolve run seeded with the best program so far and with its own system
message. A phase gets round(share * iterations) iterations plus any unused ones; a "plateau" phase runs only
if the previous phase plateaued (early stop, or no gain >= threshold over its seed); otherwise its
iterations continue the previous phase.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
import traceback
from pathlib import Path

from fora import evolve_store

log = logging.getLogger("fora.evolve_worker")


def _config(job: dict, phase: dict, index: int, iterations: int, phase_dir: Path, shim: Path):
    from openevolve.config import Config, LLMModelConfig

    from fora.evolve_llm import make_client

    cfg = Config()
    cfg.max_iterations = iterations
    cfg.checkpoint_interval = 1  # the controller below decides when to write a real checkpoint
    cfg.random_seed = int(job.get("seed", 42)) + 1000 * index
    cfg.language = "python"
    cfg.log_level = "INFO"
    cfg.diff_based_evolution = True
    cfg.full_rewrite_probability = 0.0
    cfg.enforce_evolve_blocks = True  # edits outside the EVOLVE-BLOCKs are reverted
    cfg.max_code_length = int(job.get("max_code_length", 100_000))
    cfg.early_stopping_patience = None  # phase plateau is handled by _Controller
    model = LLMModelConfig(name=f"fora-{job['role']}", init_client=make_client, weight=1.0)
    cfg.llm.models = [model]
    cfg.llm.evaluator_models = [model]
    cfg.prompt.system_message = phase["system"]
    cfg.prompt.num_top_programs = 2
    cfg.prompt.num_diverse_programs = 1
    cfg.prompt.suggest_simplification_after_chars = None
    cfg.prompt.max_artifact_bytes = 6 * 1024
    cfg.database.population_size = int(job.get("population", 40))
    cfg.database.archive_size = max(5, cfg.database.population_size // 3)
    cfg.database.num_islands = max(1, int(job.get("islands", 2)))
    cfg.database.migration_interval = 8
    cfg.database.random_seed = cfg.random_seed
    cfg.evaluator.timeout = int(job.get("eval_timeout", 900))
    cfg.evaluator.max_retries = 0
    cfg.evaluator.cascade_evaluation = False
    cfg.evaluator.parallel_evaluations = max(1, int(job.get("parallel", 1)))
    cfg.evaluator.evaluator_args = {"job_path": job["_path"], "phase": phase["name"]}
    cfg.evolution_trace.enabled = True
    cfg.evolution_trace.include_failures = True
    cfg.evolution_trace.include_prompts = False
    cfg.evolution_trace.output_path = str(phase_dir / "trace.jsonl")
    return cfg


def _controller_class():
    from openevolve.controller import OpenEvolve

    class Controller(OpenEvolve):
        """OpenEvolve with the phase rules: plateau after `patience` children without a gain of at least
        `threshold` over the best so far (seed included), a wall-clock deadline, and a progress callback."""

        fora_patience = 6
        fora_threshold = 0.0
        fora_deadline = float("inf")
        fora_progress = None

        def _fora_init(self):
            if not hasattr(self, "fora_best"):
                self.fora_best = None
                self.fora_seed_score = None
                self.fora_stale = 0
                self.fora_children = 0
                self.fora_completed = None
                self.fora_stop = None

        async def _add_initial_program(self, code, iteration, target_island=None):
            self._fora_init()
            program = await super()._add_initial_program(code, iteration, target_island)
            value = float((program.metrics or {}).get("combined_score", 0.0) or 0.0)
            if self.fora_best is None or value > self.fora_best:
                self.fora_best = value
            if self.fora_seed_score is None:
                self.fora_seed_score = value
            return program

        def _stop(self, reason: str) -> None:
            if self.fora_stop is None:
                self.fora_stop = reason
            if self.parallel_controller is not None:
                self.parallel_controller.request_shutdown()

        def _checkpoint(self, iteration: int) -> None:
            try:
                self._save_checkpoint(iteration)
            except Exception:  # a checkpoint failure must not end the search
                log.warning("checkpoint failed:\n%s", traceback.format_exc())

        def _fora_child(self, iteration: int) -> None:
            """OpenEvolve's per-child callback (checkpoint_interval 1): plateau and deadline rules."""
            self._fora_init()
            self.fora_children += 1
            best = self.database.get(self.database.best_program_id) if self.database.best_program_id else None
            best = best or self.database.get_best_program()
            value = float((best.metrics or {}).get("combined_score", 0.0) or 0.0) if best else 0.0
            current = self.fora_best if self.fora_best is not None else 0.0
            improved = value > current and value - current >= self.fora_threshold
            if improved:
                self.fora_best, self.fora_stale = value, 0
            else:
                self.fora_stale += 1
            if improved or iteration % 5 == 0:
                self._checkpoint(iteration)
            if self.fora_progress:
                self.fora_progress()
            if self.fora_stale >= self.fora_patience:
                self._stop("plateau")
            elif time.time() > self.fora_deadline:
                self._stop("deadline")

        async def _run_evolution_with_checkpoints(self, start_iteration, max_iterations, target_score):
            self._fora_init()

            async def watch():
                while True:
                    await asyncio.sleep(0.5)
                    if time.time() > self.fora_deadline:
                        self._stop("deadline")
                        return

            watcher = asyncio.ensure_future(watch())
            try:
                await self.parallel_controller.run_evolution(start_iteration, max_iterations, target_score,
                                                             checkpoint_callback=self._fora_child)
            finally:
                watcher.cancel()
                self.fora_completed = self.parallel_controller.completed_iterations
                # solver runs of in-flight evaluations (grandchildren, in their own sessions) would outlive
                # the pool processes OpenEvolve terminates next: remember them
                self.fora_strays = evolve_store.descendants(os.getpid(), min_depth=2)
            self._checkpoint(start_iteration + max(0, (self.fora_completed or 0) - 1))  # final checkpoint

    return Controller


def _reset_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def _plan(job: dict) -> list[tuple[dict, int]]:
    """Static caps per phase (the run decides which gated phases actually happen)."""
    total = max(0, int(job["iterations"]))
    phases = job["phases"]
    caps = [max(1, round(float(p.get("share", 1.0 / len(phases))) * total)) for p in phases]
    return list(zip(phases, caps))


def run(job: dict) -> dict:
    if job.get("iterative"):
        from fora import iterative
        return iterative.run(job)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    shim = out / "evaluator.py"
    shim.write_text("from fora.evolve_eval import evaluate  # noqa: F401\n")
    deadline = float(job.get("deadline") or float("inf"))
    threshold = float(job.get("threshold", 0.0))
    records: list[dict] = []

    def progress(status="running", error=None):
        evolve_store.write_json(out / "result.json",
                                evolve_store.summary(out, job, status=status, phases=records, error=error))

    Controller = _controller_class()
    from openevolve.controller import EvolutionFailedError

    remaining = max(0, int(job["iterations"]))
    carry = 0
    previous: dict | None = None
    plateaued = True
    index = 0
    queue = _plan(job)
    while queue and remaining > 0:
        phase, cap = queue.pop(0)
        if time.time() > deadline:
            records.append({"name": phase["name"], "skipped": "deadline"})
            break
        if evolve_store.calls_made(out) >= int(job["max_calls"]):
            records.append({"name": phase["name"], "skipped": "model-call budget spent"})
            break
        if phase.get("when") == "plateau" and not plateaued and previous is not None:
            records.append({"name": phase["name"], "skipped": "previous phase still improving"})
            phase = dict(previous, name=previous["name"].split("+")[0] + "+")  # continue the previous phase
        iterations = min(remaining, cap + carry) if queue else remaining
        index += 1
        rows = evolve_store.ranked(out)
        best = rows[0]["code"] if rows else job["seed_program"]
        before = evolve_store.score_of(rows[0]) if rows else None
        phase_dir = out / f"phase{index}-{phase['name'].replace('+', '-cont')}"
        phase_dir.mkdir(parents=True, exist_ok=True)
        seed_file = phase_dir / "seed.py"
        seed_file.write_text(best)
        record = {"name": phase["name"], "iterations": iterations, "started": time.time(), "seed_score": before}
        records.append(record)
        progress()
        controller = None
        try:
            config = _config(job, phase, index, iterations, phase_dir, shim)
            if job.get("compact"):
                # Each phase has its own database. Size it to the evaluations still affordable.
                size = max(2, min(config.database.population_size, iterations + 1,
                                  1 + job["max_calls"] - evolve_store.calls_made(out)))
                config.database.population_size = size
                config.database.archive_size = max(1, size // 3)
                config.database.num_islands = min(config.database.num_islands, max(1, size // 4))
                record.update(population=size, islands=config.database.num_islands)
            controller = Controller(str(seed_file), str(shim), config, output_dir=str(phase_dir))
            controller.fora_patience = max(1, int(job.get("patience", 6)))
            controller.fora_threshold = threshold
            controller.fora_deadline = deadline
            controller.fora_progress = progress
            asyncio.run(controller.run(iterations=iterations))
            stop = getattr(controller, "fora_stop", None) or "iterations"
        except EvolutionFailedError as error:
            stop = "failed"
            record["error"] = str(error)[:500]
        except Exception as error:  # keep the programs found so far
            stop = "error"
            record["error"] = f"{type(error).__name__}: {error}"[:500]
            log.error("phase %s failed:\n%s", phase["name"], traceback.format_exc())
        finally:
            if controller is not None:
                evolve_store.kill_pids(getattr(controller, "fora_strays", []))
            _reset_logging()
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
        rows = evolve_store.ranked(out)
        after = evolve_store.score_of(rows[0]) if rows else None
        seed_score = getattr(controller, "fora_seed_score", None) if controller else None
        base = seed_score if seed_score is not None else before
        gain = (after - base) if (after is not None and base is not None) else 0.0
        children = getattr(controller, "fora_children", 0) if controller else 0
        completed = getattr(controller, "fora_completed", None) if controller else None
        record.update(stop=stop, children=children, completed=completed, best_score=after, gain=gain,
                      seconds=round(time.time() - record["started"], 1))
        used = iterations if stop == "iterations" or completed is None else min(iterations, max(completed, 1))
        remaining -= used
        carry = max(0, iterations - used)
        plateaued = stop == "plateau" or gain < max(threshold, 1e-12)
        previous = phase
        progress()
        if stop in ("deadline",):
            break
    status = "done"
    if time.time() > deadline:
        status = "partial"
    result = evolve_store.summary(out, job, status=status, phases=records)
    evolve_store.write_json(out / "result.json", result)
    return result


def main(job_path: str) -> None:
    path = Path(job_path).resolve()
    job = evolve_store.load_job(path)
    job["_path"] = str(path)
    os.environ[evolve_store.JOB_ENV] = str(path)
    evolve_store.install_fake_responder()
    out = Path(job["out"])
    try:
        run(job)
    except Exception as error:
        traceback.print_exc()
        evolve_store.write_json(out / "result.json", evolve_store.summary(
            out, job, status="error", phases=[], error=f"{type(error).__name__}: {error}"[:1000]))
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
