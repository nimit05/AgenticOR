"""OpenEvolve worker, run as `.venv-evolve/bin/python -m fora.evolve_worker <job.json>` (Python 3.12).
Owner: SEARCH agent. May import only standard-library fora modules (types, engine, llm, safety) and
openevolve; never `frontieror`.

The job JSON (written by a3_evolution / a4_research) names the mode ("solver" | "strengthening"), the
fixed parts, the cases, references, known solutions, models, budget, seeds and output folder. The worker
writes <out>/result.json with the ranked programs and their metrics, and OpenEvolve checkpoints.
"""


def main(job_path: str) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
