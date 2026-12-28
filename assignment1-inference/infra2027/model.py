"""Lightweight deterministic ToyMiniLM for end-to-end engine & scheduler tests.

Runs cleanly on CPU (Mac) or CUDA (A100/H100) without downloading external weights.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from infra2027.types import ModelConfig


class ToyAttentionLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_q_heads = cfg.num_q_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_groups = cfg.num_q_heads // cfg.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_q_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_q_heads * cfg.head_dim, cfg.hidden_size, bias=False)

    def forward_with_kv(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-sequence causal attention with explicit KV cache.

        Args:
            x: [T, hidden_size]
            past_k, past_v: optional [L_past, H_kv, D]
        Returns:
            out: [T, hidden_size], new_k: [L_total, H_kv, D], new_v: [L_total, H_kv, D]
        """
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).view(T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(T, self.num_kv_heads, self.head_dim)

        if past_k is not None and past_v is not None:
            k_all = torch.cat([past_k, k], dim=0)
            v_all = torch.cat([past_v, v], dim=0)
            past_len = past_k.shape[0]
        else:
            k_all, v_all = k, v
            past_len = 0

        L = k_all.shape[0]
        # Repeat KV heads for GQA
        k_exp = k_all.repeat_interleave(self.num_groups, dim=1)  # [L, H_q, D]
        v_exp = v_all.repeat_interleave(self.num_groups, dim=1)

        # [H_q, T, D] @ [H_q, D, L] -> [H_q, T, L]
        scores = torch.einsum("thd,lhd->htl", q, k_exp) / math.sqrt(self.head_dim)
        # Causal mask for positions [past_len .. past_len + T - 1]
        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
        k_pos = torch.arange(L, device=x.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))

        probs = F.softmax(scores.float(), dim=-1).to(x.dtype)
        ctx = torch.einsum("htl,lhd->thd", probs, v_exp).reshape(T, -1)
        return self.o_proj(ctx), k_all, v_all


class ToyTransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size)
        self.attn = ToyAttentionLayer(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False),
        )

    def forward_with_kv(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor | None = None,
        past_v: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, k_all, v_all = self.attn.forward_with_kv(self.norm1(x), past_k, past_v)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, k_all, v_all


class ToyMiniLM(nn.Module):
    """Small deterministic LM used to verify Scheduler & Engine equivalence."""

    def __init__(self, cfg: ModelConfig | None = None, seed: int = 42) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(self.cfg.vocab_size, self.cfg.hidden_size)
        self.pos_embed = nn.Embedding(self.cfg.max_position_embeddings, self.cfg.hidden_size)
        self.layers = nn.ModuleList([ToyTransformerBlock(self.cfg) for _ in range(self.cfg.num_layers)])
        self.final_norm = nn.LayerNorm(self.cfg.hidden_size)
        self.lm_head = nn.Linear(self.cfg.hidden_size, self.cfg.vocab_size, bias=False)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=gen) * 0.05)

    @torch.no_grad()
    def forward_sequence(
        self,
        token_ids: list[int],
        start_pos: int = 0,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward one sequence (full prompt, prefill chunk, or single decode token).

        Returns:
            last_logits: [vocab_size] logits for the last token in `token_ids`
            new_kvs: per-layer (k, v) tensors of shape [start_pos + len(token_ids), H_kv, D]
        """
        toks = torch.tensor(token_ids, dtype=torch.long, device=device)
        pos = torch.arange(start_pos, start_pos + len(token_ids), dtype=torch.long, device=device)
        x = self.embed(toks) + self.pos_embed(pos)
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            pk, pv = (past_kvs[idx] if past_kvs is not None else (None, None))
            x, k_all, v_all = layer.forward_with_kv(x, pk, pv)
            new_kvs.append((k_all, v_all))
        logits = self.lm_head(self.final_norm(x[-1]))
        return logits, new_kvs

    @torch.no_grad()
    def generate_sequential_greedy(
        self, prompt_ids: list[int], max_new_tokens: int, eos_token_id: int | None = 2, device: str = "cpu"
    ) -> list[int]:
        """Exact sequential reference used to verify continuous batching equivalence."""
        logits, kvs = self.forward_sequence(prompt_ids, start_pos=0, past_kvs=None, device=device)
        generated: list[int] = []
        pos = len(prompt_ids)
        for _ in range(max_new_tokens):
            next_tok = int(torch.argmax(logits).item())
            generated.append(next_tok)
            if eos_token_id is not None and next_tok == eos_token_id:
                break
            logits, kvs = self.forward_sequence([next_tok], start_pos=pos, past_kvs=kvs, device=device)
            pos += 1
        return generated
