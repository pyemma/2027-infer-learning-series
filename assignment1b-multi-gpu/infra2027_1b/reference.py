"""Single-process FP32/BF16 reference implementations for Assignment 1B tests.

These references intentionally ignore distributed collectives: they compute the
numerically equivalent full-model results that a correct TP / EP / 1P1D
implementation must match after gathering / combining shards.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Part 1 — Tensor Parallel references (single-process equivalents)
# ---------------------------------------------------------------------------
def ref_column_parallel_linear(
    x: torch.Tensor,
    weight_full: torch.Tensor,
    bias_full: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full (unsharded) column-parallel linear: ``y = x @ W^T + b``.

    Args:
        x: ``[B, in_features]``
        weight_full: ``[out_features, in_features]``
        bias_full: optional ``[out_features]``
    Returns:
        ``[B, out_features]`` in ``x.dtype`` (computed in FP32, cast back).
    """
    out = x.float() @ weight_full.float().T
    if bias_full is not None:
        out = out + bias_full.float()
    return out.to(x.dtype)


def ref_row_parallel_linear(
    x: torch.Tensor,
    weight_full: torch.Tensor,
    bias_full: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full (unsharded) row-parallel linear (same math as column; reduce is identity).

    Args:
        x: ``[B, in_features]``
        weight_full: ``[out_features, in_features]``
        bias_full: optional ``[out_features]`` (applied once after the implicit all-reduce)
    """
    out = x.float() @ weight_full.float().T
    if bias_full is not None:
        out = out + bias_full.float()
    return out.to(x.dtype)


def ref_vocab_parallel_embedding(
    input_ids: torch.Tensor,
    weight_full: torch.Tensor,
) -> torch.Tensor:
    """Full vocab embedding lookup.

    Args:
        input_ids: ``[...]`` int64 token ids
        weight_full: ``[vocab_size, embed_dim]``
    Returns:
        ``[..., embed_dim]``
    """
    return F.embedding(input_ids, weight_full)


def ref_tp_attention_block(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    head_dim: int,
    kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Single-process multi-head attention matching a TP=world_size sharded layout.

    For decode (``x`` is ``[B, H]`` hidden), this is one step with optional KV cache.
    When ``kv_cache`` is None, treats ``x`` as a single-token decode with empty history
    (cache length 0 before writing the new K/V).

    Args:
        x: ``[B, hidden]`` with ``hidden = num_heads * head_dim``
        w_qkv: ``[3 * hidden, hidden]`` fused QKV weight (full, unsharded)
        w_o: ``[hidden, hidden]`` output projection (full)
        num_heads: total query heads across all TP ranks
        head_dim: per-head dimension
        kv_cache: optional ``(k_cache, v_cache)`` each ``[B, num_heads, T_past, head_dim]``
    Returns:
        ``(out, (k_cache_new, v_cache_new))`` where ``out`` is ``[B, hidden]``.
    """
    B, hidden = x.shape
    assert hidden == num_heads * head_dim
    qkv = x.float() @ w_qkv.float().T  # [B, 3H]
    q, k, v = qkv.split(hidden, dim=-1)
    q = q.view(B, num_heads, head_dim)
    k = k.view(B, num_heads, head_dim)
    v = v.view(B, num_heads, head_dim)

    if kv_cache is None:
        k_all = k.unsqueeze(2)  # [B, H, 1, D]
        v_all = v.unsqueeze(2)
    else:
        k_past, v_past = kv_cache
        k_all = torch.cat([k_past.float(), k.unsqueeze(2)], dim=2)
        v_all = torch.cat([v_past.float(), v.unsqueeze(2)], dim=2)

    scale = 1.0 / math.sqrt(head_dim)
    attn = torch.einsum("bhd,bhtd->bht", q.float(), k_all) * scale
    probs = F.softmax(attn, dim=-1)
    ctx = torch.einsum("bht,bhtd->bhd", probs, v_all)  # [B, H, D]
    out = ctx.reshape(B, hidden) @ w_o.float().T
    return out.to(x.dtype), (k_all.to(x.dtype), v_all.to(x.dtype))


def ref_tp_mlp(
    x: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Single-process MLP: ``down(gelu(up(x)))`` matching Column+Row TP.

    Args:
        x: ``[B, hidden]``
        w_up: ``[intermediate, hidden]`` (full column-parallel weight)
        w_down: ``[hidden, intermediate]`` (full row-parallel weight)
    """
    h = F.gelu(x.float() @ w_up.float().T, approximate="tanh")
    out = h @ w_down.float().T
    return out.to(x.dtype)


def ref_tp_transformer_layer(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    num_heads: int,
    head_dim: int,
    kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Pre-LN Transformer layer: Attention + MLP with residual connections.

    Layout matches mini-sglang-style TP where Attention ends with an AllReduce
    (via RowParallel ``w_o``) and MLP ends with an AllReduce (via RowParallel
    ``w_down``) — two AllReduces per layer in the distributed implementation.
    """
    # Attention residual (LN omitted for numerical simplicity in unit tests)
    attn_out, kv_new = ref_tp_attention_block(x, w_qkv, w_o, num_heads, head_dim, kv_cache)
    h = x.float() + attn_out.float()
    mlp_out = ref_tp_mlp(h.to(x.dtype), w_up, w_down)
    out = h + mlp_out.float()
    return out.to(x.dtype), kv_new


def shard_column_weight(weight_full: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Shard a column-parallel weight along dim 0 (output features)."""
    out_features = weight_full.shape[0]
    assert out_features % world_size == 0
    per = out_features // world_size
    return weight_full[rank * per : (rank + 1) * per].contiguous()


def shard_row_weight(weight_full: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Shard a row-parallel weight along dim 1 (input features)."""
    in_features = weight_full.shape[1]
    assert in_features % world_size == 0
    per = in_features // world_size
    return weight_full[:, rank * per : (rank + 1) * per].contiguous()


def shard_vocab_weight(weight_full: torch.Tensor, rank: int, world_size: int) -> torch.Tensor:
    """Shard an embedding table along dim 0 (vocab)."""
    vocab = weight_full.shape[0]
    assert vocab % world_size == 0
    per = vocab // world_size
    return weight_full[rank * per : (rank + 1) * per].contiguous()


# ---------------------------------------------------------------------------
# Part 2 — DP-Attention + EP-MoE references
# ---------------------------------------------------------------------------
def ref_moe_grouped_mlp(
    tokens: torch.Tensor,
    expert_weights_up: torch.Tensor,
    expert_weights_down: torch.Tensor,
    expert_ids: torch.Tensor,
    top_k: int,
    routing_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-process MoE: each token's top-k experts contribute a weighted sum.

    Args:
        tokens: ``[T, hidden]``
        expert_weights_up: ``[E, intermediate, hidden]``
        expert_weights_down: ``[E, hidden, intermediate]``
        expert_ids: ``[T, top_k]`` int64 expert indices
        top_k: experts per token
        routing_weights: optional ``[T, top_k]``; defaults to uniform ``1/top_k``
    Returns:
        ``[T, hidden]``
    """
    T, hidden = tokens.shape
    E = expert_weights_up.shape[0]
    assert expert_ids.shape == (T, top_k)
    if routing_weights is None:
        routing_weights = torch.full(
            (T, top_k), 1.0 / top_k, device=tokens.device, dtype=torch.float32
        )
    out = torch.zeros((T, hidden), device=tokens.device, dtype=torch.float32)
    for t in range(T):
        acc = torch.zeros(hidden, device=tokens.device, dtype=torch.float32)
        for k in range(top_k):
            e = int(expert_ids[t, k].item())
            assert 0 <= e < E
            h = F.gelu(tokens[t].float() @ expert_weights_up[e].float().T, approximate="tanh")
            y = h @ expert_weights_down[e].float().T
            acc = acc + routing_weights[t, k].float() * y
        out[t] = acc
    return out.to(tokens.dtype)


def ref_dp_attention(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Per-rank DP attention (no KV duplication across DP ranks): single-token decode."""
    out, _ = ref_tp_attention_block(x, w_qkv, w_o, num_heads, head_dim, kv_cache=None)
    return out


def ref_dpa_ep_transformer_layer(
    x_local: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    expert_weights_up: torch.Tensor,
    expert_weights_down: torch.Tensor,
    expert_ids: torch.Tensor,
    num_heads: int,
    head_dim: int,
    top_k: int,
    routing_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference for one DP-Attention + EP-MoE layer on a single rank's local tokens.

    Attention is purely local (DP). MoE uses the global expert tables; a correct
    EP implementation must all-to-all tokens to the ranks owning those experts,
    run local grouped GEMM, and all-to-all the results back — matching this output.
    """
    attn = ref_dp_attention(x_local, w_qkv, w_o, num_heads, head_dim)
    h = x_local.float() + attn.float()
    moe = ref_moe_grouped_mlp(
        h.to(x_local.dtype),
        expert_weights_up,
        expert_weights_down,
        expert_ids,
        top_k,
        routing_weights,
    )
    return (h + moe.float()).to(x_local.dtype)


def make_uniform_expert_ids(num_tokens: int, num_experts: int, top_k: int, seed: int = 0) -> torch.Tensor:
    """Deterministic near-uniform expert assignment ``[T, top_k]``."""
    g = torch.Generator().manual_seed(seed)
    # Sample without replacement per token when top_k <= num_experts.
    ids = torch.zeros((num_tokens, top_k), dtype=torch.int64)
    for t in range(num_tokens):
        perm = torch.randperm(num_experts, generator=g)[:top_k]
        ids[t] = perm
    return ids


def make_zipf_expert_ids(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    alpha: float = 1.5,
    seed: int = 0,
) -> torch.Tensor:
    """Skewed Zipf-like expert assignment favoring low-numbered (hot) experts."""
    g = torch.Generator().manual_seed(seed)
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float32)
    weights = ranks.pow(-alpha)
    weights = weights / weights.sum()
    ids = torch.zeros((num_tokens, top_k), dtype=torch.int64)
    for t in range(num_tokens):
        chosen: list[int] = []
        # Draw with rejection to keep distinct experts per token.
        while len(chosen) < top_k:
            draw = torch.multinomial(weights, 1, generator=g).item()
            if draw not in chosen:
                chosen.append(int(draw))
        ids[t] = torch.tensor(chosen, dtype=torch.int64)
    return ids


def ref_redundant_placement(
    tokens_per_expert: Sequence[int],
    ep_size: int,
    num_redundant_slots: int,
) -> list[list[int]]:
    """Greedy MoonEP-style placement: each rank owns base experts + hot replicas.

    Returns ``placement[rank] -> list of expert ids`` hosted on that rank.
    Base partition: expert ``e`` lives on rank ``e % ep_size``. Additional
    ``num_redundant_slots`` hottest experts (by ``tokens_per_expert``) are
    replicated onto the currently least-loaded ranks (by hosted token estimate).
    """
    num_experts = len(tokens_per_expert)
    placement: list[list[int]] = [[] for _ in range(ep_size)]
    load = [0 for _ in range(ep_size)]

    for e in range(num_experts):
        r = e % ep_size
        placement[r].append(e)
        load[r] += int(tokens_per_expert[e])

    order = sorted(range(num_experts), key=lambda e: -int(tokens_per_expert[e]))
    added = 0
    for e in order:
        if added >= num_redundant_slots:
            break
        # Place a replica on the least-loaded rank that does not already host e.
        candidates = [r for r in range(ep_size) if e not in placement[r]]
        if not candidates:
            continue
        r = min(candidates, key=lambda rr: load[rr])
        placement[r].append(e)
        load[r] += int(tokens_per_expert[e])
        added += 1
    return placement


def load_imbalance_ratio(tokens_per_rank: Sequence[int]) -> float:
    """``max(load) / max(mean(load), 1)`` — 1.0 is perfect balance."""
    if not tokens_per_rank:
        return 1.0
    m = max(tokens_per_rank)
    mean = sum(tokens_per_rank) / len(tokens_per_rank)
    return float(m) / max(mean, 1.0)


# ---------------------------------------------------------------------------
# Part 3 — Prefill / Decode KV transfer references
# ---------------------------------------------------------------------------
def ref_pack_kv_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack ``[T, H, D]`` K/V into page-major ``[num_pages, H, block_size, D]``.

    Returns ``(k_pages, v_pages, num_tokens)``. The final page is zero-padded.
    """
    T, H, D = k.shape
    num_pages = (T + block_size - 1) // block_size
    pad_t = num_pages * block_size - T
    if pad_t:
        k = F.pad(k, (0, 0, 0, 0, 0, pad_t))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_t))
    k_pages = k.view(num_pages, block_size, H, D).permute(0, 2, 1, 3).contiguous()
    v_pages = v.view(num_pages, block_size, H, D).permute(0, 2, 1, 3).contiguous()
    return k_pages, v_pages, T


def ref_unpack_kv_pages(
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of ``ref_pack_kv_pages``."""
    num_pages, H, block_size, D = k_pages.shape
    k = k_pages.permute(0, 2, 1, 3).reshape(num_pages * block_size, H, D)[:num_tokens]
    v = v_pages.permute(0, 2, 1, 3).reshape(num_pages * block_size, H, D)[:num_tokens]
    return k.contiguous(), v.contiguous()


def ref_prefill_kv_and_first_token(
    prompt_hidden: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    lm_head: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Colocated reference: full prefill attention over ``prompt_hidden`` + greedy first token.

    Args:
        prompt_hidden: ``[T, hidden]`` (already embedded)
        w_qkv / w_o: full attention weights
        lm_head: ``[vocab, hidden]``
    Returns:
        ``(k_cache, v_cache, first_token_id)`` with caches ``[T, H, D]``.
    """
    T, hidden = prompt_hidden.shape
    assert hidden == num_heads * head_dim
    qkv = prompt_hidden.float() @ w_qkv.float().T
    q, k, v = qkv.split(hidden, dim=-1)
    q = q.view(T, num_heads, head_dim)
    k = k.view(T, num_heads, head_dim)
    v = v.view(T, num_heads, head_dim)

    scale = 1.0 / math.sqrt(head_dim)
    # Causal attention for prefill
    scores = torch.einsum("thd,shd->hts", q.float(), k.float()) * scale  # [H, T, T]
    causal = torch.tril(torch.ones(T, T, device=prompt_hidden.device, dtype=torch.bool))
    scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    probs = F.softmax(scores, dim=-1)
    ctx = torch.einsum("hts,shd->thd", probs, v.float())
    out = ctx.reshape(T, hidden) @ w_o.float().T
    logits = out[-1].float() @ lm_head.float().T
    first_token = int(torch.argmax(logits).item())
    return k.to(prompt_hidden.dtype), v.to(prompt_hidden.dtype), first_token


def ref_decode_step_with_kv(
    hidden: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    lm_head: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """One greedy decode step given existing ``[T_past, H, D]`` K/V caches.

    ``hidden`` is ``[1, hidden]`` for the new token.
    Returns ``(next_token_id, k_cache_new, v_cache_new)``.
    """
    # Reuse attention block by reshaping caches to [B=1, H, T, D]
    kv = (
        k_cache.unsqueeze(0).permute(0, 2, 1, 3).contiguous(),  # [1, H, T, D]
        v_cache.unsqueeze(0).permute(0, 2, 1, 3).contiguous(),
    )
    # ref_tp_attention_block expects cache as [B, H, T, D] and x as [B, hidden]
    # But it appends new k/v from x — for decode of a *new* token embedding:
    out, (k_new, v_new) = ref_tp_attention_block(
        hidden, w_qkv, w_o, num_heads, head_dim, kv_cache=kv
    )
    logits = out[0].float() @ lm_head.float().T
    tok = int(torch.argmax(logits).item())
    # k_new: [1, H, T+1, D] -> [T+1, H, D]
    k_out = k_new[0].permute(1, 0, 2).contiguous()
    v_out = v_new[0].permute(1, 0, 2).contiguous()
    return tok, k_out.to(hidden.dtype), v_out.to(hidden.dtype)


def ref_colocated_generate(
    prompt_hidden: torch.Tensor,
    w_qkv: torch.Tensor,
    w_o: torch.Tensor,
    lm_head: torch.Tensor,
    embed: torch.Tensor,
    num_heads: int,
    head_dim: int,
    max_new_tokens: int,
) -> list[int]:
    """Colocated prefill+decode reference used to check 1P1D token parity."""
    k, v, first = ref_prefill_kv_and_first_token(
        prompt_hidden, w_qkv, w_o, lm_head, num_heads, head_dim
    )
    tokens = [first]
    for _ in range(max_new_tokens - 1):
        h = embed[tokens[-1]].unsqueeze(0)  # [1, hidden]
        tok, k, v = ref_decode_step_with_kv(h, k, v, w_qkv, w_o, lm_head, num_heads, head_dim)
        tokens.append(tok)
    return tokens
