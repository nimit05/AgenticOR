import argparse
import asyncio
import json
import os
import random
import statistics
import time
import zipfile
from pathlib import Path

from openevolve.config import Config, LLMConfig, LLMModelConfig
from openevolve.controller import OpenEvolve
from evaluator import parameters, ratios

ROOT = Path(__file__).resolve().parent


class Offline:
    """Local proposal provider for exercising OpenEvolve without API calls."""
    def __init__(self, cfg):
        self.name = cfg.name

    async def generate_with_context(self, system_message, messages, **kwargs):
        rng = random.Random(kwargs.get("seed", messages[-1]["content"]))
        power = round(rng.uniform(0, 2), 3)
        bias = round(10**rng.uniform(-1, 2), 3)
        return f"""```python
# EVOLVE-BLOCK-START
POWER = {power}
BIAS = {bias}
# EVOLVE-BLOCK-END
```"""


async def run(args):
    out = ROOT / "runs" / str(time.time_ns())
    model = LLMModelConfig(name=args.model or "offline", random_seed=42,
                           init_client=None if args.model else Offline,
                           api_key=os.environ["OPENAI_API_KEY"] if args.model else None)
    cfg = Config(llm=LLMConfig(models=[model]), diff_based_evolution=False,
                 random_seed=42, log_level="WARNING")
    cfg.evaluator.parallel_evaluations = 1
    cfg.evaluator.cascade_evaluation = False
    cfg.database.num_islands = 1
    cfg.prompt.system_message = (
        "Return a Python code block containing the two assignments only, inside the "
        "existing evolution markers. Use positive decimal literals. Maximize mean prize "
        "relative to the optimum for orienteering. Greedy triangle initialization and "
        "subsequent insertions rank prize / (BIAS + extra_distance)**POWER. "
        "POWER in [0,3], BIAS in [0.1,100].")
    engine = OpenEvolve(str(ROOT/'seed.py'), str(ROOT/'evaluator.py'), cfg, str(out))
    best = await engine.run(iterations=args.iterations)
    if len(engine.database.programs) < 2:
        raise RuntimeError("No new candidates recorded. Check run logs.")
    seed = parameters((ROOT/'seed.py').read_text())
    winner = parameters(best.code)
    report = dict(provider=model.name, iterations=args.iterations,
                  archived=len(engine.database.programs))
    for label, params in [('seed', seed), ('winner', winner)]:
        report[label] = dict(params=params, train=statistics.mean(ratios(params, 0)),
                             holdout=statistics.mean(ratios(params, 1000)))
    source = (ROOT/'solve.py').read_text()
    for name, value in zip(('POWER', 'BIAS'), winner):
        source = source.replace(f'{name} = 1.0', f'{name} = {value}')
    if parameters(source) != winner:
        raise RuntimeError('Parameter export failed')
    with zipfile.ZipFile(out/'practice.zip', 'w') as archive:
        archive.writestr('fischetti1998/solve.py', source)
    (out/'report.json').write_text(json.dumps(report, indent=2))
    if args.export:
        args.export.write_text(source)
    print(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', type=Path, help='Write the selected standalone solver here')
    parser.add_argument('--iterations', type=int, default=16)
    parser.add_argument('--model', help='Use an OpenAI API model in place of offline sampling')
    asyncio.run(run(parser.parse_args()))
