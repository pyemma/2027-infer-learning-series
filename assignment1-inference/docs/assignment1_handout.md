# Infra2027 Assignment 1: Mini-SGLang Inference Engine & MoE/FP8 GPU Kernels

**Version**: 1.2 (interface signatures in this handout are authoritative; `infra2027/part{1,2,3,4}_*.py` list only the names to implement)  
**Target Hardware**: Single NVIDIA H100 (SM90, 80GB) or A100 (SM80, 80GB) via RunPod / Modal (local CPU sanity tests included)  
**Prerequisites**: Comfortable with PyTorch, Transformer forward inference, and basic CUDA/Triton programming (CS336-level background)

---

## 1. Goals and Overall Architecture

Modern LLM inference performance is no longer decided by a single operator. It depends on both **high-level request scheduling and KV memory management** and **low-level GPU kernels** (HBM bandwidth utilization, Tensor Core pipelines, CUDA Graph compatibility). Following the Stanford CS336 style, this assignment combines the inference system and the underlying operators:

1. **Part 1 — Paged KV Cache & RadixAttention Prefix Tree**: Implement a paged KV memory pool plus prefix-tree KV reuse with reference counting and LRU eviction.
2. **Part 2 — Continuous Batching, Chunked Prefill & Overlap Scheduling**: Implement a token-budgeted hybrid-batch scheduler with CPU/GPU overlap scheduling to remove long-prefill head-of-line blocking of decode.
3. **Part 3 — Paged Decode Attention Kernel (Triton)**: Hand-write a paged decode attention operator that supports GQA and Split-K (FlashDecoding), and push HBM bandwidth utilization toward the hardware limit.
4. **Part 4 — MoE Grouped GEMM & Block-Scaled FP8 Kernel (DeepGEMM path)**: Implement Contiguous and Masked M-Grouped GEMM layouts (CUDA Graph–compatible, zero host sync) and, on H100 (SM90), fine-grained `1×128 / 128×128` block-scaled FP8 GEMM.

### System Dataflow

```text
Incoming Requests
       │
       ▼
┌─────────────────────────────────────────┐
│  Scheduler (Part 2)                     │
│  - Token-budgeted Continuous Batching   │
│  - Chunked Prefill + Preemption         │
│  - Overlap Scheduling (CPU 1-step ahead)│
└──────────┬──────────────────┬───────────┘
           │ match / lock     │ step metadata
           ▼                  ▼
┌──────────────────────┐  ┌──────────────────────────────────────┐
│ RadixCache & Paged   │  │ GPU Execution Engine                 │
│ KV Pool (Part 1)     │  │  - Paged Decode Attention (Part 3)   │
│ - Prefix Tree + LRU  │  │  - MoE Contiguous/Masked Grouped     │
│ - Physical Page Pool │  │    & Block-Scaled FP8 GEMM (Part 4)  │
└──────────────────────┘  └──────────────────────────────────────┘
```

### Code Organization and Adapter Wiring (CS336 Style)

- `infra2027/part{1,2,3,4}_*.py` **list only the names to implement**. They do not provide class/function skeletons or signatures. Write implementations from scratch against the exact signatures in this handout (and the PDF).
- All `pytest` and benchmark entry points import **only** through `tests/adapters.py`. Each starter adapter raises `NotImplementedError` until you wire your implementation.
- Wiring: after implementing in the corresponding `part*.py`, `import` your classes/functions in `tests/adapters.py` and construct or call them from `get_*` / `run_*` (keep the adapter function signatures unchanged).

### Environment and Test Commands

Run all of the following from inside `assignment1-inference/` (`cd assignment1-inference` first).

#### Option A: Trigger a remote H100 / A100 from your laptop via Modal

`modal_run.py` is provided under `assignment1-inference/`. From a local Mac you can schedule a single remote GPU:

```bash
# Run the full test suite on a single H100 (default)
modal run modal_run.py

# Run a specific test on a single A100
modal run modal_run.py --gpu A100 --pytest-args "-k paged_attention -v"

# Run a benchmark script
modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_grouped_gemm"
```

#### Option B: Run directly on a RunPod single-GPU instance

```bash
bash scripts/setup_runpod.sh
uv run pytest -v           # run all GPU + CPU tests
uv run pytest -v -m cpu    # CPU-only logic tests (good for local development)
uv run python -m benchmarks.bench_grouped_gemm   # run benchmarks
```

> **Architecture notes**: Parts 1–3 and Part 4A (BF16/FP16 Grouped GEMM) run fully on both A100 (SM80) and H100 (SM90). Part 4B tests that need Hopper-native FP8 Tensor Cores (`e4m3fn`) are automatically guarded by `compute_capability >= (9, 0)`.

---

## 2. Part 1: Paged KV Cache and RadixAttention Prefix Tree

### 2.1 Background and Core Intuition

1. **Why a paged KV cache?**  
   Pre-allocating contiguous KV memory per request for `max_seq_len` wastes memory on short requests (internal fragmentation), and frequent frees under dynamic lengths leave discontinuous holes (external fragmentation). PagedAttention splits the KV cache into fixed-size physical pages (`block_size`, e.g. 16 tokens). Each sequence only needs a logical-to-physical page map `block_table: list[int]`.
2. **Why Agent workloads especially need RadixAttention?**  
   Multi-turn chat, tool calling, few-shot prompts, and Best-of-N / GRPO rollouts share very long prefixes (system prompt, tool schemas, prior trajectory). Classic per-request KV management frees KV when a request finishes. SGLang’s **RadixAttention** organizes computed KV pages into a compressed prefix tree (radix tree). Each edge stores a `token_ids` segment and the corresponding physical page IDs (or token-level KV slot indices). A new request walks the tree once for a prefix match and can skip prefill for the hit portion.
3. **Reference counting (`lock_ref`) and LRU eviction invariants**  
   Tree nodes (and all ancestors) depended on by running requests must be locked (`lock_ref > 0`) and **must never be evicted**. When the pool is short on pages, evict only `lock_ref == 0` leaf nodes in LRU order. If evicting a leaf makes its parent a childless leaf with `lock_ref == 0`, that parent also becomes eligible for eviction.

### 2.2 Specs and Exact Interfaces

Implement the following names in `infra2027/part1_kv_cache.py`, and wire them through `get_kv_cache_pool` / `get_radix_cache` in `tests/adapters.py`.

#### Suggested design: `RadixNode` (helper structure; field names may vary, but semantics must satisfy the `RadixCache` contract)

```python
@dataclass
class RadixNode:
    key: tuple[int, ...] = field(default_factory=tuple)
    value: list[int] = field(default_factory=list)  # KV slot / physical page indices
    parent: RadixNode | None = None
    # children keys are the full token tuple of the child's first page
    # (length block_size; a 1-element tuple when block_size=1)
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: int = 0
```

Using a full-page token tuple as the `children` key avoids incorrectly merging two pages that share only the first token.

#### `KVCachePool`

Manages the physical page-ID pool `[0, num_pages - 1]` and **does not store** real K/V tensors.

```python
class KVCachePool:
    def __init__(self, num_pages: int, block_size: int = 16) -> None: ...
    def allocate(self, num_pages: int) -> list[int]: ...
    def free(self, page_ids: list[int]) -> None: ...
    def num_free_pages(self) -> int: ...
    def num_allocated_pages(self) -> int: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(num_pages, block_size=16)` | Initialize the free-page set / metadata. Prefer storing `self.num_pages` and `self.block_size`. |
| `allocate(num_pages) -> list[int]` | Allocate `num_pages` distinct physical page IDs. Raise `RuntimeError` or `ValueError` if not enough free pages. |
| `free(page_ids) -> None` | Return pages to the free pool. Raise `ValueError` for invalid IDs, out-of-range IDs, or double frees. |
| `num_free_pages() -> int` | Current free-page count. |
| `num_allocated_pages() -> int` | Current allocated-page count. Tests and `MiniSGLangEngine` call this; a common implementation is `num_pages - num_free_pages()`. |

**Invariant**: at all times, `num_allocated_pages() + num_free_pages() == num_pages`.

#### `RadixCache`

Compressed prefix tree with `lock_ref` protection and LRU eviction.

```python
class RadixCache:
    def __init__(self, kv_pool: KVCachePool | None = None, block_size: int = 1) -> None: ...
    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]: ...
    def insert(self, token_ids: list[int], kv_indices: list[int]) -> int: ...
    def inc_lock_ref(self, node: RadixNode) -> None: ...
    def dec_lock_ref(self, node: RadixNode) -> None: ...
    def evict(self, num_tokens: int) -> int: ...
    def total_cached_tokens(self) -> int: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(kv_pool=None, block_size=1)` | Initialize tree state (e.g. `root`, clock). `block_size=1` is token-level; Part 2 / end-to-end commonly use page-aligned `block_size=16`. |
| `match_prefix(token_ids) -> (matched_kv_indices, last_matched_node)` | Return KV indices for the longest cached prefix and the last matched node; refresh `last_access_time` along the matched path. |
| `insert(token_ids, kv_indices) -> int` | Insert newly computed KV and return the already-cached prefix length before insertion; partially matched edges must **split** correctly. |
| `inc_lock_ref(node)` / `dec_lock_ref(node)` | Walk parent pointers from `node` upward and adjust `lock_ref` (**excluding root**) so running prefixes cannot be evicted. |
| `evict(num_tokens) -> int` | Evict at least `num_tokens` unlocked KV entries in LRU order; return the number actually freed; never evict nodes with `lock_ref > 0`. If `kv_pool` is not `None`, return freed page IDs to it. |
| `total_cached_tokens() -> int` | Total number of cached entries currently in the tree. |

### 2.3 Implementation Hints (No Spoilers)

- **Draw the edge split before coding**: suppose an existing edge is `[t0, t1, t2, t3]` (KV `[k0, k1, k2, k3]`) and a new query is `[t0, t1, t9]`. With match length `lcp = 2`, create a new intermediate node holding `[t0, t1]` / `[k0, k1]`, truncate the original node to `[t2, t3]` / `[k2, k3]`, and hang it under the intermediate node. **Critical**: the new intermediate node’s `lock_ref` must inherit the original node’s `lock_ref`; otherwise requests still using the original node lose ancestor protection.
- **Page alignment vs token alignment**: Part 1 unit tests use `block_size=1` (one KV index per token). Part 2 and end-to-end construct `RadixCache` with `block_size=16`. Prefer whole pages as the caching granularity then: `key` length is a multiple of `block_size`, `value` stores one page ID per `block_size` tokens, and splits happen only on page boundaries. `RadixNode.children` keys are the child’s first-page full token tuple (a 1-element tuple when `block_size=1`), avoiding collisions between pages that share a first token. Keep `evict` / `total_cached_tokens` counting units consistent with the scheduler.
- **Efficient LRU eviction**: a `heapq` of `(last_access_time, id(node), node)` (the `id` avoids comparing `RadixNode` on equal timestamps) plus lazy deletion—re-check that a popped node is still a `lock_ref == 0` leaf—keeps the implementation simple without a hand-rolled doubly linked list.

### 2.4 Thinking & Profiling Deliverable (Deliverable 1)

1. **Prefix hit rate and TTFT experiment**: Build three multi-turn Agent request streams with shared-prefix ratios 0%, 50%, and 80%. Record prefix hit rate and total prefill tokens saved with `RadixCache` on vs off. The current `MiniSGLangEngine` is only for functional validation and still recomputes KV internally on a hit, so measure benefit by tokens saved, not wall-clock time from the engine.
2. **Memory utilization analysis**: Under variable-length sequences (truncated normal or real chat length distributions), compare a paged KV pool vs static `max_seq_len` pre-allocation on peak concurrent requests and wasted memory fraction.

---

## 3. Part 2: Continuous Batching, Chunked Prefill, and Overlap Scheduling

### 3.1 Background and Core Intuition

1. **Arithmetic intensity: Prefill vs Decode**  
   Prefill processes an entire prompt at once ($M = \sum L_{\text{prompt}}$). GEMM dimensions are large → **compute-bound**. Decode emits one token per request per step ($M = B$) and must reread all model weights and the KV cache from HBM every step → classic **memory-bandwidth-bound**.
2. **Why Continuous Batching + Chunked Prefill?**  
   - Static batching waits for the longest request in a batch to finish before admitting new work, leaving many idle bubbles. Continuous batching removes finished requests and inserts new ones at every iteration.
   - But admitting an 8K-token new request for a full prefill alongside ongoing decode can spike single-step latency by hundreds of milliseconds and stall every decoding request (TPOT p99 spikes). **Chunked Prefill** (Sarathi-Serve / SGLang) gives each step a fixed `max_num_batched_tokens` budget: first reserve one token for each running decode request, then spend the remainder on prefill chunks, spreading a long prefill across many steps.
3. **Overlap Scheduling (CPU schedule overlaps GPU execute)**  
   On small models or high-throughput decode, a GPU forward may take only 1–3 ms while Python scheduling, metadata packing, and sampling post-processing can take 0.5–1 ms, leaving GPU bubbles. Overlap scheduling lets the CPU prepare step $t+1$ batch metadata while the GPU runs step $t$, and eliminates in-loop `.item()` / `.cpu()` implicit syncs.

### 3.2 Specs and Exact Interfaces

Implement the following names in `infra2027/part2_scheduler.py`, and wire them through `get_scheduler` / `get_overlap_executor` in `tests/adapters.py`. You may use the provided `infra2027.types.Request`, `ScheduleBatch`, `RequestStatus`, and `SamplingParams`.

#### `Scheduler`

Token-budgeted continuous batching with chunked prefill and preemption.

```python
class Scheduler:
    def __init__(
        self,
        kv_pool: KVCachePool,
        radix_cache: RadixCache | None = None,
        max_num_batched_tokens: int = 512,
        chunked_prefill_size: int = 256,
        max_running_requests: int = 64,
    ) -> None: ...
    def add_request(self, req: Request) -> None: ...
    def has_unfinished_requests(self) -> bool: ...
    def schedule(self) -> ScheduleBatch: ...
    def update_after_step(self, batch: ScheduleBatch, next_tokens: dict[str, int]) -> None: ...
```

| Method / state | Behavioral contract |
|---|---|
| `__init__(...)` | Store `kv_pool`, `radix_cache`, and budget parameters; maintain `waiting: list[Request]` and `running: list[Request]` (or equivalent). |
| `add_request(req)` | Enqueue a new request into waiting. |
| `has_unfinished_requests() -> bool` | Return `True` if waiting or running still has requests. `MiniSGLangEngine` and tests call this. |
| `schedule() -> ScheduleBatch` | Produce the next-step batch. Required fields: `prefill_reqs`, `prefill_chunk_lens`, `decode_reqs`; `input_ids` / `positions` / `is_prefill_mask` are optional. On return, `computed_tokens` must still be the pre-step value. |
| `update_after_step(batch, next_tokens)` | Advance `computed_tokens`, append `output_ids`, and handle completion: free pages or insert into `RadixCache`, and drop `lock_ref`. |

**Budget invariants**:

- `batch.num_prefill_tokens + batch.num_decode_tokens <= max_num_batched_tokens`
- Each prefill chunk ≤ `chunked_prefill_size`
- Concurrent running requests ≤ `max_running_requests`
- **Decode-first**: schedule running decode requests first (1 token each), then spend remaining budget on prefill chunks

**Preemption contract** (aligned with `Request.prefill_len` / `MiniSGLangEngine`):

- When KV pages are exhausted and `RadixCache.evict()` still cannot free enough, preempt one running request (LIFO or lowest priority), free its KV pages, and move it back to `waiting`.
- Keep already generated `output_ids`; reset `computed_tokens` to zero and re-prefill.
- Prefill end is given by `Request.prefill_len`: with no outputs it equals `prompt_len` (sample the first output token on completion); with existing outputs it equals `total_len - 1` (recompute `all_token_ids[:-1]`; on completion **do not sample**—the next step decode uses the last output token normally).
- A prefill chunk is `all_token_ids[computed_tokens : computed_tokens + chunk_len]`.
- Both `Request.is_prefill` and `remaining_prefill_tokens` are defined against `prefill_len`.

#### `OverlapExecutor`

Overlap step $t+1$ CPU scheduling with step $t$ GPU execution while preserving exact stop semantics.

```python
class OverlapExecutor:
    def __init__(
        self,
        scheduler: Scheduler,
        step_fn: Callable[[ScheduleBatch], dict[str, int]],
    ) -> None: ...
    def run_to_completion(self, max_steps: int = 10_000) -> dict[str, list[int]]: ...
```

| Method | Behavioral contract |
|---|---|
| `__init__(scheduler, step_fn)` | Store the scheduler and one-step execute function. `step_fn(batch) -> dict[str, int]` returns host-side `req_id -> next_token`. |
| `run_to_completion(max_steps=10_000) -> dict[str, list[int]]` | Run to completion with 1-step-ahead overlap; never emit past EOS / `max_new_tokens`. If a finished request was scheduled one step early, discard that post-EOS token. Return each `req_id`’s output token list. |

### 3.3 Implementation Hints (No Spoilers)

- **Unify Prefill and Decode position indices**: each request tracks `computed_tokens` (including RadixCache hit length plus completed prefill chunks). If this step is allocated `chunk_len` prefill tokens, their positions are `[computed_tokens, ..., computed_tokens + chunk_len - 1]`. When `computed_tokens == prefill_len`, transition to decode.
- **When to advance state**: on `schedule()` return, `computed_tokens` must still be the pre-step value because the executor uses it for chunk start and whether to sample. Advance only in `update_after_step`.
- **Full prefix hit**: if the entire prompt hits cache, still recompute at least the last prompt token; otherwise you have no logits to sample from.
- **Eliminate implicit sync**: any `if token_id.item() == eos_id:` forces `cudaStreamSynchronize()`. In overlap mode, leave the previous step’s sampling result on GPU, async-copy to pinned host memory (`non_blocking=True`), and only read/check after the next forward has been launched.
- **Deterministic tests**: under greedy decoding (`temperature=0`), sequential single-request inference and Continuous Batching + Chunked Prefill mixed runs must produce identical token sequences.

### 3.4 Thinking & Profiling Deliverable (Deliverable 2)

1. **Chunked Prefill tradeoff curve**: Under a mixed load of long prompts (4K) + short decode (128), sweep `chunked_prefill_size ∈ {256, 512, 1024, ∞}` with `max_num_batched_tokens` at least the chunk size plus decode request count. `ToyMiniLM` runs requests one-by-one and will not show real batching latency, so drive the scheduler with a simulated `step_fn` timed by token count (fixed overhead plus per-token cost). Record TTFT p95, TPOT p95, and throughput, and explain the knee.
2. **Overlap Scheduling analysis**: Explain which step-$t+1$ scheduling state depends on step-$t$ sampling results, and how you handle EOS. For measurement, you may write an async GPU `step_fn` and use PyTorch Profiler or Nsight Systems to compare GPU idle gaps over 20 consecutive decode steps with overlap on vs off.

---

## 4. Part 3: Paged Decode Attention Kernel (Triton)

### 4.1 Background and Core Intuition

In decode, each sequence has one new query vector $q \in \mathbb{R}^{H_q \times D}$ and must attend over that sequence’s historical Key/Value (length $L_b$, stored across physical pages of `k_cache` / `v_cache`):

$$o_{b, h} = \text{softmax}\!\left(\frac{q_{b,h} K_{b, h_{\text{kv}}}^\top}{\sqrt{d}}\right) V_{b, h_{\text{kv}}}, \qquad h_{\text{kv}} = \left\lfloor \frac{h}{G} \right\rfloor$$

where $G = H_q / H_{\text{kv}}$ is the GQA group size. Three optimization layers matter:

1. **Online Softmax (single-pass streaming reduction)**: do not write the length-$L_b$ attention scores back to HBM. While walking physical pages, keep the running max $m$, normalization denominator $l$, and weighted output accumulator $acc$ in registers (all in **FP32**):
   $$m_{\text{new}} = \max(m, m_{\text{blk}}), \quad \alpha = e^{m - m_{\text{new}}}, \quad \beta = e^{m_{\text{blk}} - m_{\text{new}}}$$
   $$l \leftarrow \alpha l + \beta l_{\text{blk}}, \quad acc \leftarrow \alpha \cdot acc + \beta \cdot P_{\text{blk}} V_{\text{blk}}$$
2. **GQA head reuse**: packing the $G$ query heads that share a KV head into one Triton program (or loading a K/V block once for multiple $q$) reduces repeated K/V reads—ideally up to a $G\times$ reduction.
3. **Split-K (FlashDecoding) parallelism**: when batch size $B$ is small (e.g. $B=1$ or $4$) but context is long (e.g. $L=16\text{K}$), tiling only by `(batch, num_heads)` occupies few SMs (H100 has 132; A100 has 108). Split $L_b$ into `num_splits` segments, compute local `(partial_out, lse)` in parallel, then merge with a light Log-Sum-Exp reduction kernel:
   $$\text{LSE}_{\text{total}} = \log \sum_s e^{\text{lse}_s}, \qquad o = \sum_s e^{\text{lse}_s - \text{LSE}_{\text{total}}} \cdot \text{partial\_out}_s$$

### 4.2 Specs and Exact Interfaces

Implement the following function in `infra2027/part3_paged_attention.py`, and wire it through `run_paged_decode_attention` in `tests/adapters.py`.

```python
def paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int = 1,
) -> torch.Tensor:
    ...
```

| Parameter / return | Shape and constraints |
|---|---|
| `q` | `[B, H_q, D]`, `bfloat16` or `float16`, CUDA |
| `k_cache`, `v_cache` | `[num_blocks, H_kv, block_size, D]` |
| `block_table` | `[B, max_num_blocks_per_seq]`, `int32` |
| `context_lens` | `[B]`, `int32` |
| `scale` | optional; default `1 / sqrt(D)` |
| `num_splits` | `1` = single-pass online softmax; `>1` = two-stage Split-K |
| return `out` | `[B, H_q, D]`, same dtype as `q` |

**Must correctly support**: arbitrary `context_lens` not divisible by `block_size`, GQA ($G \in \{1, 4, 8\}$), and Split-K. Numerically compare against `ref_paged_decode_attention` with BF16 `atol=1e-2, rtol=1e-2`; outputs must contain no `NaN`. Unit tests cover `num_splits=1` and `num_splits=4`.

### 4.3 Implementation Hints (No Spoilers)

- **Boundary masking**: slots past `context_len` in the last page must set logits to `-float("inf")` (avoid all-`-inf` blocks producing `NaN`; if a split is entirely past `context_len`, early-`return` and skip it in the reduction).
- **Memory coalescing**: keep the `D` dimension (typically 64 or 128) innermost for contiguous loads; when using `tl.load`, set a sensible `eviction_policy` or `num_warps` for `D` (4 warps is usually enough for decode; too many wastes registers).
- **When to enable Split-K**: first get `num_splits=1` correct and passing tests, then extend to two-stage Split-K and compare latency on small-batch/long-sequence vs large-batch/short-sequence regimes.

### 4.4 Thinking & Profiling Deliverable (Deliverable 3)

1. **HBM bandwidth utilization roofline**: Compute bytes that must be read per decode attention (mainly K/V cache and Q). For `B ∈ {1, 8, 32, 64}` and `context_len ∈ {512, 4096, 8192}` (see `benchmarks/bench_paged_attention.py`), measure effective bandwidth (GB/s) and compare to peak (H100 SXM ~3.35 TB/s, A100 SXM ~2.0 TB/s).
2. **Split-K benefit boundary**: Fix `context_len = 8192`, sweep `num_splits ∈ {1, 4, 8}`, and explain why Split-K helps a lot at $B=1` but can hurt at $B=64$.

---

## 5. Part 4: MoE Grouped GEMM and Block-Scaled FP8 Kernel (DeepGEMM Path)

### 5.1 Background and Core Intuition

In MoE models (e.g. DeepSeek-V3 / Qwen-MoE), each token is routed to Top-$k$ experts, so expert token counts $M_e$ differ. A Python loop calling `torch.matmul` per expert pays heavy launch overhead and underfills SMs. **DeepGEMM** offers two minimal M-Grouped GEMM abstractions for MoE (group only $M$; $N$ and $K$ stay fixed):

1. **Contiguous Layout (Prefill and Training Forward)**  
   Sort active tokens by expert id and concatenate into `A: [M_total, K]`, pad each expert’s start/length to `BLOCK_M` (e.g. 128), and provide `m_indices: [M_total]` (expert $e$ per row). Each `(m_tile, n_tile)` looks up `expert_id = m_indices[m_start]` once and indexes `B[expert_id]`.
2. **Masked Layout (Decode + CUDA Graph; compatible with DeepEP low-latency outputs)**  
   With CUDA Graph during decode, the CPU **does not know** how many tokens each expert actually received this step (the dynamic counts live only on GPU). Copying `expert_counts` back to CPU would break the graph and introduce sync stalls. DeepGEMM’s approach: preallocate fixed-shape `A: [E, M_max, K]` and on-GPU `masked_m: [E]`; launch a max-sized grid, but each program reads `valid_m = masked_m[e]` at entry and **early-exits** if `m_tile_start >= valid_m`. The static graph can capture the launch without doing useless work.
3. **Fine-grained block-scaled FP8 (DeepSeek-V3 / DeepGEMM recipe)**  
   Per-tensor FP8 loses accuracy under activation outliers. DeepSeek-V3 and DeepGEMM use fine-grained block scales:
   - Activations `A` are quantized as $1 \times 128$ (per-token, per-128-channel) `fp8_e4m3fn` with scales `s_a: [M, K // 128]` (FP32);
   - Weights `B` are quantized as $128 \times 128$ blocks of `fp8_e4m3fn` with scales `s_b: [N // 128, K // 128]` (FP32).
   - While iterating $K$ with `BLOCK_K = 128`, **immediately multiply each K-tile MMA result by the matching `s_a * s_b` and promote into an FP32 outer accumulator**:
     $$C_{\text{tile}} = \sum_{k=0}^{K/128 - 1} \Big( \text{MMA}_{\text{fp8}}(A_{\text{tile}, k},\, B_{\text{tile}, k}^\top) \cdot (s_{a, k} \otimes s_{b, k}) \Big)$$
   This both handles outliers and avoids long-$K$ drift from Hopper FP8 WGMMA’s narrow internal accumulator mantissa.

### 5.2 Specs and Exact Interfaces

Implement the following functions in `infra2027/part4_grouped_gemm.py`, and wire them through the corresponding `run_*` helpers in `tests/adapters.py`.

#### Part 4A: Contiguous & Masked M-Grouped GEMM (Triton; A100 & H100)

```python
def m_grouped_gemm_contiguous(
    a: torch.Tensor,
    b: torch.Tensor,
    m_indices: torch.Tensor,
) -> torch.Tensor: ...

def m_grouped_gemm_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    masked_m: torch.Tensor,
) -> torch.Tensor: ...
```

| Function | Input / output contract |
|---|---|
| `m_grouped_gemm_contiguous` | `a: [M_total, K]`, `b: [E, N, K]` (NT), `m_indices: [M_total]` (`int32`; `-1` is padding and the corresponding output row must be 0). Return `c: [M_total, N]` with the same dtype as `a`. In tests, each expert’s row count is a multiple of 128. |
| `m_grouped_gemm_masked` | `a: [E, M_max, K]`, `b: [E, N, K]`, `masked_m: [E]` (`int32`, on GPU). Return `c: [E, M_max, N]`; rows `[0:masked_m[e]]` must be numerically correct; tiles with `m_start >= masked_m[e]` must early-exit with **no host sync** and be capturable by `torch.cuda.CUDAGraph`. |

Both compare to the reference under BF16 with `atol=2e-2, rtol=2e-2`.

#### Part 4B: Block-Scaled FP8 (H100 SM90; A100 tests auto-skip)

```python
def quantize_fp8_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
def quantize_fp8_128x128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
def fp8_block_scaled_gemm_nt(
    a_fp8: torch.Tensor,
    s_a: torch.Tensor,
    b_fp8: torch.Tensor,
    s_b: torch.Tensor,
) -> torch.Tensor: ...
```

| Function | Input / output contract |
|---|---|
| `quantize_fp8_1x128(x)` | `x: [M, K]` → `(fp8_e4m3fn tensor, s_a: [M, K // 128] float32)`. Quantization: `scale = max(amax, 1e-12) / 448`, `q = clamp(x / scale, -448, 448)` then cast to `float8_e4m3fn`. |
| `quantize_fp8_128x128(w)` | `w: [N, K]` → `(fp8_e4m3fn tensor, s_b: [N // 128, K // 128] float32)`, same formula. |
| `fp8_block_scaled_gemm_nt` | `a_fp8: [M, K]`, `s_a: [M, K // 128]`, `b_fp8: [N, K]`, `s_b: [N // 128, K // 128]`; compute $C = A B^\top$; return `[M, N]` `bfloat16`. |

**Numerical alignment**: vs “dequantize `a_fp8, b_fp8` in FP32 then `torch.matmul`”, cosine similarity $> 0.9995$, and relative FP32 error lower than per-tensor FP8.

**Bonus (optional advanced)**: Following the [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) source, try a CUDA/PTX (or CuTe DSL) single dense FP8 GEMM on H100 with TMA async loads + WGMMA + warp specialization, and measure TFLOPS vs your Triton version.

### 5.3 Implementation Hints (No Spoilers)

- **Tile order and L2 hit rate (swizzling)**: assigning `(pid_m, pid_n)` in simple row-major order on a 2D grid thrashs L2; try a `GROUP_SIZE_M = 8` blocked swizzle and measure the effect.
- **Never read `masked_m` on the host in Masked mode**: any `masked_m.max().item()` breaks CUDA Graph capture. Grid size must depend only on static shapes `(E, cdiv(M_max, BLOCK_M), cdiv(N, BLOCK_N))`, with `if pid_m * BLOCK_M >= valid_m: return` inside the kernel.
- **Triton FP8 `tl.dot` notes**: on Hopper, when inputs are `float8_e4m3fn`, prefer an explicit FP32 `acc` or compute `partial = tl.dot(a, b, out_dtype=tl.float32)` then multiply by `s_a[:, None] * s_b[None, :]` into the outer `acc`, so each `BLOCK_K = 128` scale is one register broadcast multiply. If `BLOCK_N` is not 128, index `s_b` by `n // 128` per column.

### 5.4 Thinking & Profiling Deliverable (Deliverable 4)

1. **Grouped GEMM efficiency and routing skew**: Fix total tokens and use `benchmarks/bench_grouped_gemm.py` (`uv run python -m benchmarks.bench_grouped_gemm`) to compare uniform vs skewed routing for Python for-loop `torch.matmul` vs your Contiguous Grouped GEMM (TFLOPS and latency). Optionally rematerialize the same load in Masked layout for a secondary comparison.
2. **CUDA Graph benefit**: In a typical decode setup `E = 8, M_max = 64`, measure Masked Grouped GEMM end-to-end step latency in Eager vs CUDA Graph capture/replay.
3. **FP8 fine-grained scale ablation**: Build an activation matrix with 1% extreme outliers (50× normal magnitude) and quantitatively compare Per-Tensor FP8 vs `1×128 / 128×128` Block-Scaled FP8 against an FP32 baseline (max abs error and relative L2 error).

---

## 6. End-to-End Integration and Submission Checklist

`MiniSGLangEngine` is a provided functional harness. It calls your `Scheduler` and `RadixCache` and drives `ToyMiniLM` through `tests/test_end_to_end.py`. Part 3 and Part 4 kernels are graded separately and do not need to plug into this engine. After all tests pass, write a short lab report (`writeup.md` or PDF) covering the four deliverables below:

| Module | Implementation file & `tests/adapters.py` entry | Grading tests | Lab-report deliverable |
|---|---|---|---|
| Part 1 | `part1_kv_cache.py` → `get_kv_cache_pool`, `get_radix_cache` | `tests/test_part1_kv_radix.py` | 0%/50%/80% shared-prefix hit rate and prefill tokens saved |
| Part 2 | `part2_scheduler.py` → `get_scheduler`, `get_overlap_executor` | `tests/test_part2_scheduler.py`, `tests/test_end_to_end.py` | `chunked_prefill_size` TTFT/TPOT curve + Overlap semantics analysis |
| Part 3 | `part3_paged_attention.py` → `run_paged_decode_attention` | `tests/test_part3_paged_attention.py` | HBM bandwidth utilization across `(B, L)` and Split-K knee analysis |
| Part 4 | `part4_grouped_gemm.py` → `run_m_grouped_gemm_*`, `run_*fp8*` | `tests/test_part4_grouped_gemm.py` | Uniform/skewed routing TFLOPS, CUDA Graph gains, FP8 outlier accuracy ablation |

### Further Reading (core papers and open-source references for this assignment)

- **PagedAttention / vLLM**: Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023)
- **RadixAttention / SGLang**: Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024); [Mini-SGLang](https://github.com/sgl-project/mini-sglang) & [zero-to-sglang](https://datawhalechina.github.io/zero-to-sglang/eng/)
- **Chunked Prefill**: Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (OSDI 2024)
- **Block-Scaled FP8 & MoE Grouped GEMM**: DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024); [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)


---

## Appendix: Names to Implement and Adapter Wiring Quick Reference

All `pytest` tests import only from `tests/adapters.py`. Starter adapters default to `raise NotImplementedError`; after implementing in `infra2027/part*.py`, wire them into the matching adapters.

| Part | Implementation file (names only) | Adapter entry points | Core names to implement |
|---|---|---|---|
| Part 1 | `infra2027/part1_kv_cache.py` | `get_kv_cache_pool`, `get_radix_cache` | `KVCachePool` (including `num_allocated_pages`), `RadixCache`; `RadixNode` is a suggested design |
| Part 2 | `infra2027/part2_scheduler.py` | `get_scheduler`, `get_overlap_executor` | `Scheduler` (including `has_unfinished_requests`), `OverlapExecutor` |
| Part 3 | `infra2027/part3_paged_attention.py` | `run_paged_decode_attention` | `paged_decode_attention` |
| Part 4 | `infra2027/part4_grouped_gemm.py` | `run_m_grouped_gemm_*`, `run_*fp8*` | `m_grouped_gemm_contiguous`, `m_grouped_gemm_masked`, `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_block_scaled_gemm_nt` |

**Exact signatures, parameter types, defaults, return types, and behavioral contracts are defined in Sections 2–5 of this handout.**
