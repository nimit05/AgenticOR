"""Python 3.12 OpenEvolve adapter. Programs remain strings in this process."""

import json
import sys

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase


def choose(population, island_count, iteration):
    db = ProgramDatabase(
        DatabaseConfig(num_islands=island_count, random_seed=iteration)
    )
    for i, item in enumerate(population):
        db.add(
            Program(
                id=item["id"],
                code=item["code"],
                parent_id=item["parent"],
                metrics={"combined_score": item["score"]},
            ),
            iteration=i,
            target_island=item["island"],
        )
    parent, _ = db.sample_from_island(iteration % island_count, num_inspirations=0)
    return parent.id


if __name__ == "__main__":
    print(choose(**json.load(sys.stdin)))
