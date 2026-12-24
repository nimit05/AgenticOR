"""The model client OpenEvolve uses inside the evolve worker (Python 3.12). Owner: SEARCH agent.

Plugged in through OpenEvolve's LLMModelConfig(init_client=make_client): OpenEvolve's ensemble calls
make_client(cfg) in the controller and in every pool process. Each request goes through fora.llm.chat
(role "a3" or "a4", the job's model list in order, recorded to the run's calls.jsonl) after reserving a
call from the job's file-locked counter, so the worker never exceeds the role's remaining budget.
The job is found through FORA_EVOLVE_JOB (set by the worker before OpenEvolve starts its pool). Every reply is a code
edit, so the call needs the whole reply (llm.chat whole=True): a reply cut at the output cap is never applied.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from openevolve.llm.base import LLMInterface

from fora import evolve_store, llm


class BudgetSpent(RuntimeError):
    """The job's model-call allowance is used up."""


class ForaLLM(LLMInterface):
    def __init__(self, cfg=None):
        self.job = evolve_store.load_job()
        self.out = Path(self.job["out"])
        self.system_message = getattr(cfg, "system_message", None) or ""
        self.last_usage = None
        evolve_store.install_fake_responder()

    async def generate(self, prompt: str, **kwargs) -> str:
        return await self.generate_with_context(self.system_message, [{"role": "user", "content": prompt}])

    async def generate_with_context(self, system_message: str, messages, **kwargs) -> str:
        return await asyncio.to_thread(self._call, system_message, list(messages))

    def _call(self, system_message: str, messages: list[dict]) -> str:
        job = self.job
        if not evolve_store.take_call(self.out, int(job["max_calls"])):
            raise BudgetSpent(f"{job['role']}: model-call allowance of {job['max_calls']} is used up")
        full = ([{"role": "system", "content": system_message}] if system_message else []) + [
            {"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages
        ]
        # whole: a reply is a code edit, so one cut at the output cap is asked again or rejected, never applied
        reply, _model = llm.chat(job["role"], full, models=list(job["models"]), record=Path(job["calls_file"]),
                                 reasoning=job.get("reasoning"), timeout=float(job.get("llm_timeout", 900)),
                                 whole=True, tags=job.get("tags"))
        return reply


def make_client(cfg) -> ForaLLM:
    return ForaLLM(cfg)
