"""Run the workflow over problems. Owner: COORD agent.

    starter/.venv/bin/python -m fora.run [SLUG ...] [--phase baseline|improve|all] [--concurrency N]
        [--data DIR] [--no-docker] [--set section.key=value ...]

Pass 1 runs the baseline phase for every problem (concurrently, one coordinator process each), pass 2
the improve phase. Prints a summary table: per problem the released candidate, its public objectives,
held-out results, Docker verdict, model calls and tokens (from the run records), minutes.
"""


def main(argv=None) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
