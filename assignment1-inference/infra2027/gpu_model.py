"""Lightweight multi-layer GPU LM with a paged-KV decode forward path.

``TinyGPULM`` is provided scaffolding for Part 5 (CUDA Graph / stream-overlap
tests). It runs on CPU and CUDA without downloading external weights and keeps
``ToyMiniLM`` / ``MiniSGLangEngine`` untouched so Parts 1–2 never break.

The decode path writes new K/V through the learner's ``PagedKVCacheTensor.store_kv_cache``
and runs attention via an injectable ``attn_fn`` (tests may pass a reference
attention) or, by default, ``tests.adapters.run_paged_decode_attention``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from infra2027.types import ModelConfig

AttnFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float | None],
    torch.Tensor,
]


class TinyGPUAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_q_heads = cfg.num_q_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_groups = cfg.num_q_heads // cfg.num_kv_heads
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_q_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_q_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward_paged(
        self,
        x: torch.Tensor,
        *,
        layer_idx: int,
        kv_cache: Any,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        out_slot_indices: torch.Tensor,
        attn_fn: AttnFn | None,
    ) -> torch.Tensor:
        """Decode attention for a batch of single-token requests.

        Args:
            x: [B, hidden_size]
            kv_cache: learner ``PagedKVCacheTensor`` (must expose ``store_kv_cache`` /
                ``get_layer_kv``)
            block_table: [B, max_pages_per_seq] int32 physical page IDs
            context_lens: [B] int32 sequence lengths **including** the new token
            out_slot_indices: [B] int32 physical token slots for the new K/V write
            attn_fn: optional attention callable with the Part-3 signature
                ``(q, k_cache, v_cache, block_table, context_lens, scale) -> out``
        """
        B = x.shape[0]
        q = self.q_proj(x).view(B, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).view(B, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, self.num_kv_heads, self.head_dim)

        kv_cache.store_kv_cache(layer_idx, k, v, out_slot_indices)
        k_cache, v_cache = kv_cache.get_layer_kv(layer_idx)

        if attn_fn is None:
            from tests.adapters import run_paged_decode_attention

            attn_fn = run_paged_decode_attention

        ctx = attn_fn(q, k_cache, v_cache, block_table, context_lens, self.scale)
        return self.o_proj(ctx.reshape(B, -1))


class TinyGPUBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size)
        self.attn = TinyGPUAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
        )

    def forward_paged(
        self,
        x: torch.Tensor,
        *,
        layer_idx: int,
        kv_cache: Any,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        out_slot_indices: torch.Tensor,
        attn_fn: AttnFn | None,
    ) -> torch.Tensor:
        attn_out = self.attn.forward_paged(
            self.norm1(x),
            layer_idx=layer_idx,
            kv_cache=kv_cache,
            block_table=block_table,
            context_lens=context_lens,
            out_slot_indices=out_slot_indices,
            attn_fn=attn_fn,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TinyGPULM(nn.Module):
    """Small Llama/Qwen-style decoder used by Part 5 GraphRunner / AsyncOverlapEngine."""

    def __init__(self, cfg: ModelConfig | None = None, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.pos_embed = nn.Embedding(self.cfg.max_position_embeddings, self.cfg.hidden_size)
        self.layers = nn.ModuleList([TinyGPUBlock(self.cfg) for _ in range(self.cfg.num_layers)])
        self.final_norm = nn.LayerNorm(self.cfg.hidden_size)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)

    @torch.no_grad()
    def decode_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Any,
        block_table: torch.Tensor,
        context_lens: torch.Tensor,
        out_slot_indices: torch.Tensor,
        attn_fn: AttnFn | None = None,
    ) -> torch.Tensor:
        """One decode step for a batch of sequences (exactly one new token each).

        Args:
            input_ids: [B] int64/int32 token ids
            positions: [B] int64/int32 absolute positions
            kv_cache: learner ``PagedKVCacheTensor``
            block_table: [B, max_pages_per_seq] int32
            context_lens: [B] int32 lengths including the token being written
            out_slot_indices: [B] int32 physical slots for the new K/V
            attn_fn: optional injectable attention (see ``TinyGPUAttention``)

        Returns:
            logits: [B, vocab_size]
        """
        x = self.embed(input_ids.long()) + self.pos_embed(positions.long())
        for layer_idx, layer in enumerate(self.layers):
            x = layer.forward_paged(
                x,
                layer_idx=layer_idx,
                kv_cache=kv_cache,
                block_table=block_table,
                context_lens=context_lens,
                out_slot_indices=out_slot_indices,
                attn_fn=attn_fn,
            )
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def prefill_forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: Any,
        slot_indices: torch.Tensor,
        attn_fn: AttnFn | None = None,
    ) -> torch.Tensor:
        """Eager contiguous prefill that materializes K/V into the paged cache.

        Useful for ``AsyncOverlapEngine`` setup and CPU/GPU unit tests that need a
        populated cache before measuring decode Graph replay.

        Args:
            token_ids: [T] prompt tokens for one sequence
            positions: [T] absolute positions
            kv_cache: learner ``PagedKVCacheTensor``
            slot_indices: [T] physical slots for each prompt token
            attn_fn: unused for the dense prefill path (kept for API symmetry)

        Returns:
            last_logits: [vocab_size]
        """
        del attn_fn  # dense causal attention below; paged path used only at decode
        T = token_ids.shape[0]
        x = self.embed(token_ids.long()) + self.pos_embed(positions.long())
        for layer_idx, layer in enumerate(self.layers):
            h = layer.norm1(x)
            attn = layer.attn
            q = attn.q_proj(h).view(T, attn.num_q_heads, attn.head_dim)
            k = attn.k_proj(h).view(T, attn.num_kv_heads, attn.head_dim)
            v = attn.v_proj(h).view(T, attn.num_kv_heads, attn.head_dim)
            kv_cache.store_kv_cache(layer_idx, k, v, slot_indices)

            k_exp = k.repeat_interleave(attn.num_groups, dim=1)
            v_exp = v.repeat_interleave(attn.num_groups, dim=1)
            scores = torch.einsum("thd,lhd->htl", q, k_exp) * attn.scale
            causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
            probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
            ctx = torch.einsum("htl,lhd->thd", probs, v_exp).reshape(T, -1)
            x = x + attn.o_proj(ctx)
            x = x + layer.mlp(layer.norm2(x))
        return self.lm_head(self.final_norm(x[-1]))
