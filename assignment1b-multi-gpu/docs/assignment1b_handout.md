# Infra2027 Assignment 1B: Multi-GPU Inference & Communication (2-GPU Edition)

**Version**: 1.0 (interface signatures in this handout are authoritative; `infra2027_1b/part{1,2,3}_*.py` list only the names to implement)  
**Target Hardware**: 2× NVIDIA H100 (SM90) or 2× A100-80GB (SM80) via RunPod / Modal  
**Local Development**: 2-process CPU (`gloo`) unit tests run on Mac / laptop without a GPU  
**Prerequisites**: Assignment 1 (or equivalent comfort with PyTorch, Transformer decode, and basic CUDA). Familiarity with `torch.distributed` collectives helps but is not assumed.

---

## 1. Goals and Overall Architecture

Single-GPU inference (Assignment 1) hits a wall once model weights, KV cache, or MoE experts no longer fit—or once decode becomes communication-bound across devices. Assignment **1B** focuses on the three multi-GPU patterns that dominate production serving (mini-sglang / SGLang / DeepEP / Mooncake-style PD disaggregation), restricted to a clean **2-GPU** laboratory:

1. **Part 1 — TP=2 & Multi-GPU Decode CUDA Graph**: Shard MLP/Attention/Embedding across 2 ranks (Column / Row / Vocab parallel), keep an SPMD scheduler in sync, and capture decode **including NCCL AllReduce** into a per-rank `torch.cuda.CUDAGraph`.
2. **Part 2 — DP=2 Attention + EP=2 MoE All-to-All & Two-Batch Overlap**: Run Attention independently per DP rank (no KV duplication), route MoE tokens with `all_to_all_single`, overlap micro-batch communication with compute (TBO), and place MoonEP-style redundant hot experts.
3. **Part 3 — 1P1D Prefill-Decode Disaggregation**: Rank 0 = Prefill, Rank 1 = Decode; asynchronously push KV pages + first token over NVLink (or `gloo` P2P locally) so Decode never stalls behind a long prefill on the same GPU.

### System Dataflow (2 GPUs)

```text
                    ┌─────────────────────────────────────────────┐
 Part 1 (TP=2)      │  Rank0 TP shard  ←── AllReduce ──→  Rank1   │
                    │  CUDA Graph decode (NCCL inside graph)      │
                    └─────────────────────────────────────────────┘

 Part 2 (DP+EP)     Rank0: Attn(local) ──AllToAll── MoE experts {0,2,...}
                    Rank1: Attn(local) ──AllToAll── MoE experts {1,3,...}
                           ▲ Two-Batch Overlap (stream A ↔ stream B)

 Part 3 (1P1D)      Rank0 Prefill  ──isend KV pages + tok0──►  Rank1 Decode
```

### Code Organization and Adapter Wiring (CS336 Style)

- `infra2027_1b/part{1,2,3}_*.py` **list only the names to implement**. They do not provide class/function skeletons or signatures. Write implementations from scratch against the exact signatures in this handout (and the PDF).
- All `pytest` and benchmark entry points import **only** through `tests/adapters.py`. Each starter adapter raises `NotImplementedError` until you wire your implementation.
- Provided helpers: `infra2027_1b/types.py` (dataclasses), `infra2027_1b/dist_utils.py` (`spawn_workers` for 2-process `gloo`/`nccl`), `infra2027_1b/reference.py` (single-process numerical references).

### Environment and Test Commands

Run all of the following from inside `assignment1b-multi-gpu/` (`cd assignment1b-multi-gpu` first).

#### Option A: Local 2-process CPU (`gloo`) — develop on a laptop / Mac

```bash
uv sync --extra dev
uv run pytest -v -m cpu
```

Until adapters are wired, CPU tests fail with `NotImplementedError` (not import errors).

#### Option B: Modal 2× H100 / 2× A100-80GB

```bash
modal run modal_run.py
modal run modal_run.py --gpu A100 --pytest-args "-m multi_gpu -v"
modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_tp_cuda_graph"
```

#### Option C: RunPod 2-GPU pod

```bash
bash scripts/setup_runpod.sh
uv run pytest -v
uv run pytest -v -m multi_gpu
```

> **Architecture notes**: Every Part has `@pytest.mark.cpu` tests that spawn 2 `gloo` processes. `@pytest.mark.multi_gpu` tests auto-skip when `torch.cuda.device_count() < 2`.

---

## 2. Part 1: TP=2 & Multi-GPU Decode CUDA Graph

### 2.1 Background and Core Intuition

1. **Column vs Row parallel.** A dense linear `y = x @ W^T` with `W ∈ R^{N×K}` can shard **outputs** (column-parallel: each rank holds `W_i ∈ R^{(N/P)×K}`, local matmul, concatenate) or **inputs** (row-parallel: each rank holds `W_i ∈ R^{N×(K/P)}`, local matmul on an input shard, then **AllReduce** to sum partial results). Mini-sglang / Megatron pair them as Column (no collect) → activation → Row (AllReduce).
2. **Vocab-parallel embedding.** Shard the embedding table along the vocabulary axis. Each rank looks up only tokens in its range and AllReduces (or reduces-scatters) the dense vectors so every rank sees the full hidden state.
3. **TP Attention.** Shard Q/K/V heads across ranks (`num_heads % world_size == 0`). Each rank keeps a **local** KV cache for its head shard. The output projection is Row-parallel → **AllReduce #1**. The MLP is Column `up` + Row `down` → **AllReduce #2**. Two AllReduces per layer.
4. **SPMD scheduler sync.** All TP ranks must execute the **same** batch shape. Rank 0 broadcasts `BatchMeta`; ranks pad to a CUDA Graph bucket.
5. **CUDA Graph + NCCL.** On modern PyTorch, NCCL AllReduce can run **inside** a captured CUDA Graph when the process group is initialized before capture and all participating ranks capture a compatible graph (same collective sequence). Use a shared `graph.pool()` across batch-size buckets and **dummy-pad** activations to the bucket size.

### 2.2 Specs and Exact Interfaces

Implement the following names in `infra2027_1b/part1_tensor_parallel.py`, and wire them through the Part 1 adapters in `tests/adapters.py`.

#### `ColumnParallelLinear`

```python
class ColumnParallelLinear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_info: TPInfo,
        bias: bool = False,
    ) -> None: ...
    def load_full_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(in_features, out_features, tp_info, bias=False)` | Require `out_features % tp_info.world_size == 0`. Store local `out_features_per_partition = out_features // world_size`. Allocate local parameter `weight` of shape `[out_features_per_partition, in_features]` (and optional bias `[out_features_per_partition]`). |
| `load_full_weight(weight, bias=None)` | `weight` is the **full** `[out_features, in_features]` tensor (same on every rank, or broadcast beforehand). Shard along dim 0 for this rank and copy into the local parameter. |
| `forward(x) -> y` | `x: [B, in_features]` → `y: [B, out_features_per_partition]`. **No** collective. |

**Invariant**: gathering `y` along the last dim across ranks equals `ref_column_parallel_linear(x, weight_full)`.

#### `RowParallelLinear`

```python
class RowParallelLinear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        tp_info: TPInfo,
        bias: bool = False,
        reduce_output: bool = True,
    ) -> None: ...
    def load_full_weight(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(...)` | Require `in_features % world_size == 0`. Local weight shape `[out_features, in_features // world_size]`. |
| `load_full_weight(weight, bias=None)` | Shard full `[out_features, in_features]` along dim 1. If `bias` is provided, keep the **full** bias on every rank and apply it **once after** AllReduce (only rank 0 applies, or all ranks apply identical bias after reduce — either is fine if numerically identical). |
| `forward(x) -> y` | `x: [B, in_features // world_size]` → local matmul → if `reduce_output`, `dist.all_reduce` over `tp_info.group` (default PG) → `y: [B, out_features]` identical on every rank. |

#### `VocabParallelEmbedding`

```python
class VocabParallelEmbedding:
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        tp_info: TPInfo,
    ) -> None: ...
    def load_full_weight(self, weight: torch.Tensor) -> None: ...
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__` | Require `num_embeddings % world_size == 0`. Local table `[num_embeddings // world_size, embedding_dim]`. Track `vocab_start_index = rank * per_partition`. |
| `load_full_weight(weight)` | Shard full `[V, D]` along dim 0. |
| `forward(input_ids)` | Mask tokens outside this rank's range to 0 / ignore; embed; **AllReduce** so every rank receives the full dense vectors. Output shape matches `input_ids.shape + (embedding_dim,)`. |

#### `TPTransformerLayer`

One pre-LN-free (for unit tests) Transformer block with head-sharded attention + TP MLP. Residuals around Attention and MLP. **Two AllReduces** per `forward` (output proj + MLP down).

```python
class TPTransformerLayer:
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        tp_info: TPInfo,
    ) -> None: ...
    def load_full_weights(
        self,
        w_qkv: torch.Tensor,
        w_o: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> None: ...
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__` | Require `num_heads % world_size == 0` and `hidden_size == num_heads * head_dim`. Local heads = `num_heads // world_size`. Build Column-style QKV (or fused), Row-style `w_o`, Column `w_up`, Row `w_down`. |
| `load_full_weights(...)` | `w_qkv: [3*hidden, hidden]`, `w_o: [hidden, hidden]`, `w_up: [intermediate, hidden]`, `w_down: [hidden, intermediate]`. For fused QKV, **split into Q/K/V first**, column-shard each along the head axis, then concatenate to `[q_local \| k_local \| v_local]` (Megatron / mini-sglang convention). Do **not** contiguous-shard the fused `[3H, H]` matrix along dim 0. |
| `forward(x, kv_cache=None)` | `x: [B, hidden]` (full hidden on every rank, SPMD). Returns `(y, (k_cache, v_cache))` where `y: [B, hidden]` matches `ref_tp_transformer_layer` on all ranks. Local KV cache stores **this rank's heads only**, shaped `[B, local_heads, T, head_dim]`. When `kv_cache is None`, start from empty history and append the new token. |

> You may factor a helper `TPAttentionBlock`; tests only require `TPTransformerLayer` through the adapter.

#### `SPMDSchedulerSync`

```python
class SPMDSchedulerSync:
    def __init__(self, tp_info: TPInfo) -> None: ...
    def broadcast_batch_meta(self, meta: BatchMeta | None) -> BatchMeta: ...
```

| Method | Behavioral contract |
|---|---|
| `broadcast_batch_meta(meta)` | Rank 0 provides a `BatchMeta`; other ranks pass `None`. After return, **all** ranks hold an equal `BatchMeta` (`batch_size`, `seq_lens`, `request_ids`, `is_prefill`). Use `dist.broadcast_object_list` or pack tensors — either is fine. |

#### `TPGraphRunner`

```python
class TPGraphRunner:
    def __init__(
        self,
        layer: TPTransformerLayer,
        tp_info: TPInfo,
        batch_buckets: list[int] | None = None,
    ) -> None: ...
    def capture(self) -> None: ...
    def replay(self, x: torch.Tensor) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(..., batch_buckets=None)` | Default buckets `[1, 2, 4, 8, 16, 32]`. Store static input buffers per bucket. Prefer one shared `torch.cuda.graph_pool_handle()` / `CUDAGraph.pool()` across buckets. |
| `capture()` | On each rank, for each bucket `B`, warm up, then `torch.cuda.CUDAGraph` capture of `layer.forward` **including** the NCCL AllReduces. Must be called collectively (all ranks enter capture for the same bucket sequence). |
| `replay(x)` | `x: [b, hidden]` with `b` ≤ some bucket. Copy into the padded static buffer, replay that bucket's graph, return the first `b` rows. Numerically matches eager `layer.forward(x)` within BF16 tolerance. |

### 2.3 Non-spoiling Hints

- Shard helpers in `reference.py` (`shard_column_weight`, `shard_row_weight`, `shard_vocab_weight`) show the exact slicing convention tests assume.
- For Vocab parallel, mask tokens outside `[vocab_start, vocab_end)`, clamp local ids into `[0, per_partition)`, embed, zero masked rows, then `all_reduce`.
- For fused QKV, shard Q/K/V **separately** then concat — a naive contiguous shard of `[3H, H]` mixes Q/K/V across ranks.
- CUDA Graph capture requires the same collective order on every rank; pad so shapes are static.
- CPU `gloo` tests never call `TPGraphRunner` — only `@pytest.mark.multi_gpu` does.

### 2.4 Deliverable Profiling Questions

Run `uv run python -m benchmarks.bench_tp_cuda_graph` on 2 GPUs and answer:

1. At which batch size $B$ does TP=2 beat single-GPU decode latency? Why?
2. What fraction of step time is AllReduce at $B=1$ vs $B=32$?
3. How much wall-clock does CUDA Graph save vs eager TP decode?

---

## 3. Part 2: DP=2 Attention + EP=2 MoE All-to-All & Two-Batch Overlap

### 3.1 Background and Core Intuition

1. **DP Attention.** Under data parallelism, each rank runs Attention on its own requests. KV is **not** replicated across DP ranks (unlike TP). This is the “Attention DP / MoE EP” split used by DeepSeek-V3 serving and DeepEP.
2. **Expert Parallelism.** Experts are partitioned across ranks (`expert e` owned by `e % ep_size`). Tokens must be **dispatched** to the owning rank (`all_to_all_single`), locally GEMMed, then **combined** back.
3. **Variable-length All-to-All.** Skewed routing (Zipf) makes per-peer counts unequal. You must exchange split sizes, then call `all_to_all_single` with `input_split_sizes` / `output_split_sizes`.
4. **Two-Batch Overlap (TBO).** Split the local batch into micro-batches A and B. Overlap A's All-to-All with B's local Attention (and vice versa) using two CUDA streams (on CPU/`gloo`, exact parity still required even if overlap is simulated sequentially).
5. **Redundant experts (MoonEP-style).** Replicate the hottest experts onto extra slots so Zipf traffic can fan out across ranks and reduce the `max/mean` load ratio.

### 3.2 Specs and Exact Interfaces

Implement in `infra2027_1b/part2_dp_attn_ep_moe.py`.

#### `EPDispatcher`

```python
class EPDispatcher:
    def __init__(
        self,
        num_experts: int,
        ep_size: int,
        top_k: int,
        hidden_size: int,
        rank: int,
    ) -> None: ...
    def dispatch(
        self,
        tokens: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, EPDispatchMeta]: ...
    def combine(
        self,
        expert_out: torch.Tensor,
        meta: EPDispatchMeta,
    ) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__` | Require `num_experts % ep_size == 0`. Store ownership map `expert → rank = expert % ep_size`. |
| `dispatch(tokens, expert_ids)` | `tokens: [T, H]`, `expert_ids: [T, top_k]` int64. Expand tokens by `top_k`, group by destination rank, `all_to_all_single` to peers. Return `(recv_tokens, meta)` where `recv_tokens: [T_recv, H]` and `meta.recv_expert_ids: [T_recv]` gives the expert id for each received row. Fill `meta.send_splits` / `meta.recv_splits`. |
| `combine(expert_out, meta)` | Inverse All-to-All + reduce over `top_k` (default uniform weight `1/top_k`, or restore stored routing weights). Return `[T, H]`. **Identity expert** (`expert_out == recv_tokens`) must satisfy `combine(dispatch(x)) ≈ x`. |

#### `DPAEPTransformerLayer`

```python
class DPAEPTransformerLayer:
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        num_experts: int,
        top_k: int,
        rank: int,
        world_size: int,
    ) -> None: ...
    def load_weights(
        self,
        w_qkv: torch.Tensor,
        w_o: torch.Tensor,
        expert_up: torch.Tensor,
        expert_down: torch.Tensor,
    ) -> None: ...
    def forward(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        routing_weights: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `load_weights` | `w_qkv/w_o` are **full** attention weights (DP Attention is local; each rank keeps a full copy). `expert_up: [E, I, H]`, `expert_down: [E, H, I]` — each rank may keep only its owned expert slices, or keep full tables and index locally; either is fine if outputs match. |
| `forward(x, expert_ids, ...)` | Local Attention residual, then EP MoE via `EPDispatcher` + local GELU-MLP per expert, then residual. Must match `ref_dpa_ep_transformer_layer` for the local batch. |

#### `TwoBatchOverlapRunner`

```python
class TwoBatchOverlapRunner:
    def __init__(self, layer: DPAEPTransformerLayer, rank: int) -> None: ...
    def run_tbo_step(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        routing_weights: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `run_tbo_step` | Split `x` / `expert_ids` into two contiguous micro-batches (first `T//2`, remainder). Overlap micro-batch A's MoE All-to-All with micro-batch B's Attention (and symmetrically) using separate streams when CUDA is available. Concatenate outputs → must **exactly** match `layer.forward(x, expert_ids)` within FP tolerance. |

#### `RedundantExpertRouter`

```python
class RedundantExpertRouter:
    def __init__(
        self,
        num_experts: int,
        ep_size: int,
        num_redundant_slots: int,
    ) -> None: ...
    def place_redundant_experts(
        self,
        tokens_per_expert: list[int],
    ) -> list[list[int]]: ...
    def route_with_replicas(
        self,
        expert_ids: torch.Tensor,
        placement: list[list[int]],
    ) -> torch.Tensor: ...
```

| Method | Behavioral contract |
|---|---|
| `place_redundant_experts` | Start from base ownership `e % ep_size`. Add up to `num_redundant_slots` replicas of the hottest experts onto currently least-loaded ranks (by hosted token estimate). Return `placement[rank] -> list[expert_id]` (may include duplicates across ranks only as replicas). Every expert must appear at least once. |
| `route_with_replicas(expert_ids, placement)` | `expert_ids: [T, top_k]` → return `[T, top_k]` **destination ranks** for each chosen expert, balancing across replicas (e.g. round-robin or least-loaded). |

### 3.3 Non-spoiling Hints

- Exchange split sizes with a small `all_to_all` / `all_gather` of int64 vectors before the big token All-to-All.
- Store a `restore_index` in `EPDispatchMeta` so `combine` can unpermute.
- For TBO on CPU tests, sequential A then B is acceptable **if** outputs match; use real streams on GPU.
- `ref_redundant_placement` shows one valid greedy policy; yours may differ as long as imbalance drops and coverage holds.

### 3.4 Deliverable Profiling Questions

Run `uv run python -m benchmarks.bench_ep_overlap` and answer:

1. How much All-to-All latency does TBO hide under uniform routing?
2. How does Zipf skew change the TBO speedup?
3. By what factor does `RedundantExpertRouter` reduce `max/mean` rank load under Zipf?

---

## 4. Part 3: 1P1D Prefill-Decode Disaggregation

### 4.1 Background and Core Intuition

Long prefills on a colocated GPU stall decode (TTFT and TPOT both suffer). **Prefill-Decode disaggregation** assigns Prefill to rank 0 and Decode to rank 1. After Prefill finishes a request, it pushes **paged KV** plus the **first token** to Decode over NVLink (`nccl`/`P2P`) or `gloo` locally. Decode polls inbound KV without blocking other active decode steps, then continues autoregressive generation.

### 4.2 Specs and Exact Interfaces

Implement in `infra2027_1b/part3_pd_disaggregation.py`.

#### `KVTransferChannel`

```python
class KVTransferChannel:
    def __init__(
        self,
        rank: int,
        peer_rank: int,
        dtype: torch.dtype = torch.float32,
    ) -> None: ...
    def send_kv_pages(
        self,
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        num_tokens: int,
    ) -> Any: ...
    def recv_kv_pages(
        self,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        num_tokens: int,
    ) -> Any: ...
```

| Method | Behavioral contract |
|---|---|
| `send_kv_pages` | `k_pages/v_pages: [num_pages, H, block_size, D]`. Use async P2P (`dist.isend` / batched isends). Return a handle (work object, list of works, or CUDA event) that supports `.wait()` **or** is an iterable of waitables. May also send a small header with `num_tokens` / shapes if you wish; tests pass `num_tokens` explicitly on both sides. |
| `recv_kv_pages` | Fill caller-provided `k_buf`/`v_buf` (same shape). Return a waitable handle. After wait, unpacking with `ref_unpack_kv_pages` must equal the sender's original K/V tokens. |

#### `PrefillWorker`

```python
class PrefillWorker:
    def __init__(
        self,
        rank: int,
        decode_rank: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_layers: int = 1,
        block_size: int = 16,
    ) -> None: ...
    def load_weights(
        self,
        w_qkv: torch.Tensor,
        w_o: torch.Tensor,
        lm_head: torch.Tensor,
        embed: torch.Tensor,
    ) -> None: ...
    def run_prefill_and_push_kv(
        self,
        request_id: str,
        prompt_hidden: torch.Tensor,
        prompt_ids: list[int] | None = None,
    ) -> int: ...
```

| Method | Behavioral contract |
|---|---|
| `run_prefill_and_push_kv` | Run causal prefill over `prompt_hidden: [T, H]`, compute greedy first token, pack KV into pages, asynchronously push to Decode via `KVTransferChannel` (also transfer `request_id` / first token / `num_tokens` by any agreed side channel — object gather, isend of ints, etc.). Return `first_token_id: int`. Must match `ref_prefill_kv_and_first_token`. |

#### `DecodeWorker`

```python
class DecodeWorker:
    def __init__(
        self,
        rank: int,
        prefill_rank: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_layers: int = 1,
        block_size: int = 16,
        num_pages: int = 64,
    ) -> None: ...
    def load_weights(
        self,
        w_qkv: torch.Tensor,
        w_o: torch.Tensor,
        lm_head: torch.Tensor,
        embed: torch.Tensor,
    ) -> None: ...
    def poll_incoming_kv(self) -> bool: ...
    def first_token_id(self, request_id: str) -> int: ...
    def run_decode_step(self, request_id: str) -> int: ...
```

| Method | Behavioral contract |
|---|---|
| `poll_incoming_kv()` | Non-blocking (or bounded) poll. Returns `True` once at least one request's KV + first token have been fully received into the local paged KV pool. May return `True` multiple times as more requests arrive; tests call until ready. |
| `first_token_id(request_id)` | Return the first token pushed by Prefill for this request (already known — Decode does not recompute it). |
| `run_decode_step(request_id)` | Embed last token, run one decode step against the local KV cache, append new K/V, return next greedy token id. End-to-end token sequence must equal `ref_colocated_generate(...)`. |

### 4.3 Non-spoiling Hints

- Pack/unpack helpers live in `reference.py`. Prefer page-major layout `[P, H, Bs, D]`.
- For metadata (request id, num_tokens, first token), `broadcast_object_list` / `isend` of a small CPU tensor both work under `gloo` and `nccl`.
- Decode should store per-request KV in a simple dict or paged pool keyed by `request_id`.
- Tests call Prefill on rank 0 and Decode on rank 1 inside the same `spawn_workers` job — coordinate with barriers carefully so sends/recvs pair.

### 4.4 Deliverable Profiling Questions

Run `uv run python -m benchmarks.bench_1p1d_disagg` on 2 GPUs and answer:

1. How does 1P1D change TTFT vs colocated under long prompts?
2. Does Decode TPOT P99 improve when Prefill no longer shares the GPU?
3. What fraction of TTFT is KV transfer over NVLink vs Prefill compute?

---

## 5. Provided Utilities (Quick Tour)

| Module | Role |
|---|---|
| `infra2027_1b/types.py` | `TPInfo`, `BatchMeta`, `SPMDStepMeta`, `EPDispatchMeta`, `KVPageSlice`, `KVTransferRequest`, `DisaggMetrics` |
| `infra2027_1b/dist_utils.py` | `find_free_port`, `spawn_workers(worker_fn, world_size=2, backend="gloo"\|"nccl")` |
| `infra2027_1b/reference.py` | Single-process FP32 references + Zipf/uniform routers + KV pack/unpack |

`spawn_workers` starts `torch.multiprocessing.spawn` with an ephemeral `MASTER_PORT`, initializes the process group inside each child, and returns per-rank results to the parent. Prefer this helper in your own experiments too.

---

## Appendix A: Adapter Quick Reference

| Adapter | Returns / calls |
|---|---|
| `get_column_parallel_linear(in_features, out_features, tp_info, bias=False)` | `ColumnParallelLinear` |
| `get_row_parallel_linear(in_features, out_features, tp_info, bias=False, reduce_output=True)` | `RowParallelLinear` |
| `get_vocab_parallel_embedding(num_embeddings, embedding_dim, tp_info)` | `VocabParallelEmbedding` |
| `get_tp_transformer_layer(hidden_size, intermediate_size, num_heads, head_dim, tp_info)` | `TPTransformerLayer` |
| `get_spmd_scheduler_sync(tp_info)` | `SPMDSchedulerSync` |
| `get_tp_graph_runner(layer, tp_info, batch_buckets=None)` | `TPGraphRunner` |
| `get_ep_dispatcher(num_experts, ep_size, top_k, hidden_size, rank)` | `EPDispatcher` |
| `get_dpa_ep_transformer_layer(hidden_size, intermediate_size, num_heads, head_dim, num_experts, top_k, rank, world_size)` | `DPAEPTransformerLayer` |
| `get_two_batch_overlap_runner(layer, rank)` | `TwoBatchOverlapRunner` |
| `get_redundant_expert_router(num_experts, ep_size, num_redundant_slots)` | `RedundantExpertRouter` |
| `get_kv_transfer_channel(rank, peer_rank, dtype=torch.float32)` | `KVTransferChannel` |
| `get_prefill_worker(rank, decode_rank, hidden_size, num_heads, head_dim, num_layers=1, block_size=16)` | `PrefillWorker` |
| `get_decode_worker(rank, prefill_rank, hidden_size, num_heads, head_dim, num_layers=1, block_size=16, num_pages=64)` | `DecodeWorker` |

## Appendix B: Suggested Implementation Order

1. `ColumnParallelLinear` / `RowParallelLinear` / `VocabParallelEmbedding` → CPU tests green.
2. `TPTransformerLayer` + `SPMDSchedulerSync` → CPU tests green.
3. `EPDispatcher` round-trip → MoE parity → `DPAEPTransformerLayer` → TBO → redundant router.
4. `KVTransferChannel` → Prefill/Decode e2e token parity on CPU.
5. Rent 2 GPUs: `TPGraphRunner`, NCCL EP, NVLink KV benchmarks.

---

*End of Assignment 1B handout. Good luck — and keep the AllReduce inside the graph.*
