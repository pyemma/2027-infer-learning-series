"""MiniSGLangEngine scaffolding that connects Part 1 (RadixCache) & Part 2 (Scheduler)."""

from __future__ import annotations

import torch

from infra2027.model import ToyMiniLM
from infra2027.types import Request, RequestStatus, SamplingParams, StepOutput


class MiniSGLangEngine:
    """Minimal serving engine wiring student-implemented RadixCache and Scheduler.

    Students do NOT need to modify this file; once Part 1 and Part 2 are implemented,
    `engine.generate_batch(...)` will run end-to-end continuous batching with
    chunked prefill and prefix caching on `ToyMiniLM`.
    """

    def __init__(
        self,
        model: ToyMiniLM,
        scheduler,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.scheduler = scheduler
        self.device = device
        # Per-request KV tensors maintained by the scaffolding for functional verification
        self._req_kvs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def add_request(
        self,
        req_id: str,
        prompt_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Request:
        req = Request(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            sampling_params=sampling_params or SamplingParams(),
        )
        self.scheduler.add_request(req)
        return req

    @torch.no_grad()
    def step(self) -> list[StepOutput]:
        batch = self.scheduler.schedule()
        if batch.is_empty:
            return []

        next_tokens: dict[str, int] = {}
        outputs: list[StepOutput] = []

        # Execute prefill chunks
        for req, chunk_len in zip(batch.prefill_reqs, batch.prefill_chunk_lens):
            start = req.computed_tokens
            chunk = req.prompt_ids[start : start + chunk_len]
            # If RadixCache skipped a prefix without pre-populating ToyMiniLM tensors,
            # materialize the cached prefix KV transparently for functional verification.
            past_kvs = self._req_kvs.get(req.req_id)
            if start > 0 and past_kvs is None:
                _, past_kvs = self.model.forward_sequence(
                    req.prompt_ids[:start], start_pos=0, past_kvs=None, device=self.device
                )
            logits, new_kvs = self.model.forward_sequence(
                chunk, start_pos=start, past_kvs=past_kvs, device=self.device
            )
            self._req_kvs[req.req_id] = new_kvs
            if start + chunk_len >= req.prompt_len:
                tok = self._sample(logits, req.sampling_params)
                next_tokens[req.req_id] = tok

        # Execute decode tokens
        for req in batch.decode_reqs:
            last_tok = req.output_ids[-1]
            start = req.prompt_len + len(req.output_ids) - 1
            past_kvs = self._req_kvs.get(req.req_id)
            if past_kvs is None:
                _, past_kvs = self.model.forward_sequence(
                    req.all_token_ids[:-1], start_pos=0, past_kvs=None, device=self.device
                )
            logits, new_kvs = self.model.forward_sequence(
                [last_tok], start_pos=start, past_kvs=past_kvs, device=self.device
            )
            self._req_kvs[req.req_id] = new_kvs
            next_tokens[req.req_id] = self._sample(logits, req.sampling_params)

        self.scheduler.update_after_step(batch, next_tokens)

        for req in batch.prefill_reqs + batch.decode_reqs:
            if req.req_id in next_tokens:
                finished = req.status == RequestStatus.FINISHED or req.is_finished
                outputs.append(
                    StepOutput(
                        req_id=req.req_id,
                        next_token_id=next_tokens[req.req_id],
                        finished=finished,
                    )
                )
                if finished:
                    self._req_kvs.pop(req.req_id, None)
        return outputs

    def run_to_completion(self, max_steps: int = 10_000) -> dict[str, list[int]]:
        """Run until all queued and running requests finish."""
        finished_outputs: dict[str, list[int]] = {}
        for _ in range(max_steps):
            step_outs = self.step()
            if not step_outs and not self.scheduler.has_unfinished_requests():
                break
            for so in step_outs:
                finished_outputs.setdefault(so.req_id, []).append(so.next_token_id)
        return finished_outputs

    @staticmethod
    def _sample(logits: torch.Tensor, params: SamplingParams) -> int:
        if params.temperature <= 0.0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits.float() / params.temperature, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())
