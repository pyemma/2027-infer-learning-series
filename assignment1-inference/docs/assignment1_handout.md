# Infra2027 Assignment 1: Mini-SGLang Inference Engine & MoE/FP8 GPU Kernels

**Version**: 1.2（接口签名以本讲义为准；`infra2027/part{1,2,3,4}_*.py` 仅列出待实现名称）  
**Target Hardware**: Single NVIDIA H100 (SM90, 80GB) 或 A100 (SM80, 80GB) via RunPod / Modal（附本地 CPU sanity 测试）  
**Prerequisites**: 熟悉 PyTorch、Transformer 前向推理、基础 CUDA/Triton 编程（已完成 CS336 水平）

---

## 1. 作业目标与整体架构

现代 LLM 推理系统的性能不再由单一算子决定，而是由**高层的请求调度与 KV 内存管理**和**底层的 GPU Kernel（内存带宽利用、Tensor Core 流水、CUDA Graph 兼容）**共同决定。本作业参照 Stanford CS336 的体例，将推理系统与底层算子合二为一：

1. **Part 1 — Paged KV Cache & RadixAttention Prefix Tree**：实现分页 KV 显存池与基于前缀树的 KV 复用、引用计数和 LRU 淘汰。
2. **Part 2 — Continuous Batching, Chunked Prefill & Overlap Scheduling**：实现基于 token 预算的混合批调度器与 CPU/GPU 重叠调度，消除长 prefill 对 decode 的队头阻塞。
3. **Part 3 — Paged Decode Attention Kernel (Triton)**：手写支持 GQA 与 Split-K（FlashDecoding）的分页 Decode Attention 算子，跑出接近硬件理论上限的 HBM 带宽利用率。
4. **Part 4 — MoE Grouped GEMM & Block-Scaled FP8 Kernel (DeepGEMM 路线)**：实现 Contiguous 与 Masked 两种 M-Grouped GEMM 布局（支持 CUDA Graph 零 host 同步），并在 H100（SM90）上实现 `1×128 / 128×128` 细粒度 Block-Scaled FP8 GEMM。

### 系统数据流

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

### 代码组织与 adapters 接线（CS336 风格）

- `infra2027/part{1,2,3,4}_*.py` **只列出待实现的名称**，不提供类/函数骨架或签名。请对照本讲义（及 PDF）中的精确签名，从零写出实现。
- 所有 `pytest` 与 benchmark **只从** `tests/adapters.py` 导入入口。starter 里每个 adapter 会 `raise NotImplementedError`，直到你把实现接线进去。
- 接线方式：在对应 `part*.py` 写好实现后，在 `tests/adapters.py` 中 `import` 你的类/函数，并在 `get_*` / `run_*` 里构造或调用它们（保持 adapter 函数自身的签名不变）。

### 运行环境与测试命令

以下命令都在 `assignment1-inference/` 目录内执行，请先运行 `cd assignment1-inference`。

#### 方式 A：通过 Modal 在本地一键触发远程 H100 / A100

`assignment1-inference/` 目录下已提供 `modal_run.py`，在本地 Mac 上即可直接调度云端单卡运行：

```bash
# 在单卡 H100 上运行全部测试（默认）
modal run modal_run.py

# 在单卡 A100 上运行指定单测
modal run modal_run.py --gpu A100 --pytest-args "-k paged_attention -v"

# 运行 benchmark 脚本
modal run modal_run.py --gpu H100 --cmd "python -m benchmarks.bench_grouped_gemm"
```

#### 方式 B：在 RunPod 单卡实例上直接运行

```bash
bash scripts/setup_runpod.sh
uv run pytest -v           # 运行全部 GPU + CPU 测试
uv run pytest -v -m cpu    # 仅运行纯 CPU 逻辑测试（适合本地开发调试）
uv run python -m benchmarks.bench_grouped_gemm   # 运行 benchmark
```

> **架构兼容说明**：Part 1–3 与 Part 4A（BF16/FP16 Grouped GEMM）在 A100（SM80）和 H100（SM90）上均可完整运行；Part 4B 中依赖 Hopper 原生 FP8 Tensor Core（`e4m3fn`）的测试会按 `compute_capability >= (9, 0)` 自动 guard。

---

## 2. Part 1：Paged KV Cache 与 RadixAttention 前缀树

### 2.1 基础知识与核心直觉

1. **为什么需要 Paged KV Cache？**  
   如果按 `max_seq_len` 为每个请求预分配连续 KV 显存，短请求会浪费大量显存（内部碎片），动态长度请求频繁释放会导致不连续空洞（外部碎片）。PagedAttention 将 KV Cache 切分为固定大小（`block_size`，如 16 tokens）的物理页（physical blocks），每个序列只需维护一张逻辑页到物理页的映射表 `block_table: list[int]`。
2. **为什么 Agent 场景特别需要 RadixAttention？**  
   在多轮对话、Tool Calling、Few-shot 与 Best-of-N / GRPO rollout 场景中，大量请求共享极长的前缀（System Prompt、工具定义、前序轨迹）。传统的请求级 KV 管理在请求结束后直接释放 KV；SGLang 的 **RadixAttention** 将已计算的 KV 页组织成一棵压缩前缀树（Radix Tree），每条边存储一段 `token_ids` 和对应的物理页 ID（或 token-level KV slot 索引），新请求只需沿树做一次前缀匹配，就能跳过已命中部分的 prefill 计算。
3. **引用计数（`lock_ref`）与 LRU 淘汰不变量**  
   正在运行的请求所依赖的树节点（及其所有祖先节点）必须加锁（`lock_ref > 0`），**绝对不允许被淘汰**。当显存池不足时，只能按最近最少使用（LRU）顺序淘汰 `lock_ref == 0` 的叶子节点；一旦某个叶子被淘汰导致其父节点变成无子节点的叶子且 `lock_ref == 0`，该父节点也进入可淘汰集合。

### 2.2 功能规格与精确接口

在 `infra2027/part1_kv_cache.py` 中实现下列名称，并在 `tests/adapters.py` 的 `get_kv_cache_pool` / `get_radix_cache` 中接线。

#### 建议设计：`RadixNode`（辅助数据结构，可自行调整字段名，但语义需满足 RadixCache 契约）

```python
@dataclass
class RadixNode:
    key: tuple[int, ...] = field(default_factory=tuple)
    value: list[int] = field(default_factory=list)  # KV slot / physical page indices
    parent: RadixNode | None = None
    # children 的 key 是子节点第一页的完整 token 元组
    # （长度为 block_size；block_size=1 时为单元素元组）
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: int = 0
```

`children` 使用整页 token 元组作键，可避免两页首 token 相同却被错误合并的冲突。

#### `KVCachePool`

管理物理页 ID 池 `[0, num_pages - 1]`，**不存放**真实 K/V 张量。

```python
class KVCachePool:
    def __init__(self, num_pages: int, block_size: int = 16) -> None: ...
    def allocate(self, num_pages: int) -> list[int]: ...
    def free(self, page_ids: list[int]) -> None: ...
    def num_free_pages(self) -> int: ...
    def num_allocated_pages(self) -> int: ...
```

| 方法 | 行为契约 |
|---|---|
| `__init__(num_pages, block_size=16)` | 初始化空闲页集合 / 元数据。建议保存 `self.num_pages`、`self.block_size`。 |
| `allocate(num_pages) -> list[int]` | 分配 `num_pages` 个互不相同的物理页 ID。空闲不足时抛出 `RuntimeError` 或 `ValueError`。 |
| `free(page_ids) -> None` | 将页归还空闲池。无效页 ID、越界 ID 或重复释放抛出 `ValueError`。 |
| `num_free_pages() -> int` | 当前空闲页数。 |
| `num_allocated_pages() -> int` | 当前已分配页数。测试与 `MiniSGLangEngine` 会调用它；常见实现为 `num_pages - num_free_pages()`。 |

**不变量**：任意时刻 `num_allocated_pages() + num_free_pages() == num_pages`。

#### `RadixCache`

压缩前缀树，带 `lock_ref` 保护与 LRU 淘汰。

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

| 方法 | 行为契约 |
|---|---|
| `__init__(kv_pool=None, block_size=1)` | 初始化树状态（如 `root`、时钟）。`block_size=1` 时为 token 级；Part 2 / 端到端常用 `block_size=16` 页对齐。 |
| `match_prefix(token_ids) -> (matched_kv_indices, last_matched_node)` | 返回最长已缓存前缀的 KV 索引列表与最后匹配节点；刷新沿途节点的 `last_access_time`。 |
| `insert(token_ids, kv_indices) -> int` | 插入新计算的 KV，返回插入前已缓存的前缀长度；部分匹配边必须正确**分裂（split）**。 |
| `inc_lock_ref(node)` / `dec_lock_ref(node)` | 从 `node` 沿父指针向上增减 `lock_ref`（**不含 root**），保证运行中前缀不被驱逐。 |
| `evict(num_tokens) -> int` | 按 LRU 淘汰至少 `num_tokens` 个未加锁 KV 条目，返回实际释放数量；永不淘汰 `lock_ref > 0` 的节点。若 `kv_pool` 非空，把释放的页 ID 归还给它。 |
| `total_cached_tokens() -> int` | 树中当前缓存的条目总数。 |

### 2.3 实现 Hints（不剧透）

- **边分裂（Node Split）画图再写**：假设现有边为 `[t0, t1, t2, t3]`（对应 KV `[k0, k1, k2, k3]`），新查询为 `[t0, t1, t9]`。匹配长度 `lcp = 2` 时，需要创建一个新的中间节点持有 `[t0, t1]` 与 `[k0, k1]`，原节点截断为 `[t2, t3]` 与 `[k2, k3]` 并挂为中间节点的子节点。**特别注意**：新中间节点的 `lock_ref` 必须继承原节点的 `lock_ref`，否则正在使用原节点的请求会失去祖先保护！
- **页对齐 vs Token 对齐**：Part 1 的单测使用 `block_size=1`，一个 token 对应一个 KV 索引。Part 2 和端到端测试会用 `block_size=16` 构造 `RadixCache`。此时建议以完整页为缓存粒度：`key` 的长度是 `block_size` 的整数倍，`value` 每 `block_size` 个 token 存一个页 ID，分裂只发生在页边界。`RadixNode.children` 的 key 是子节点第一页的完整 token 元组（`block_size=1` 时就是单元素元组），避免首 token 相同的两页冲突。`evict` 和 `total_cached_tokens` 的计数单位请在调度器里保持一致。
- **高效 LRU 淘汰**：可以用 `heapq` 维护 `(last_access_time, id(node), node)`（中间的 `id` 避免时间相同时去比较 `RadixNode`），在弹出时二次校验该节点当前是否仍是 `lock_ref == 0` 的叶子节点（lazy deletion），实现简洁且避免手写复杂双向链表。

### 2.4 思考与 Profiling 验收题（Deliverable 1）

1. **Prefix Hit Rate 与 TTFT 实验**：构造 3 组多轮 Agent 请求流（共享前缀比例分别为 0%、50%、80%），记录开启与关闭 `RadixCache` 时的前缀命中率和总 prefill token 节省比例。当前 `MiniSGLangEngine` 只做功能验证，命中前缀时仍会在内部重算 KV，所以请用节省的 token 数衡量收益，不要用它的墙钟时间。
2. **显存利用率分析**：在变长序列（长度服从截断正态或真实对话分布）下，对比 Paged KV Pool 与按 `max_seq_len` 静态预分配的峰值并发请求数和显存浪费比例。

---

## 3. Part 2：Continuous Batching、Chunked Prefill 与 Overlap Scheduling

### 3.1 基础知识与核心直觉

1. **Prefill 与 Decode 的算术强度差异**  
   Prefill 一次性处理整段 prompt（$M = \sum L_{\text{prompt}}$），GEMM 维度大，属于 **Compute-bound**；Decode 每个请求每步只生成 1 个 token（$M = B$），每步都要把全部模型权重和 KV Cache 从 HBM 读一遍，属于典型的 **Memory-bandwidth-bound**。
2. **为什么需要 Continuous Batching + Chunked Prefill？**  
   - 传统 Static Batching 必须等一个 batch 里最长的请求生成完毕才能接新请求，造成大量空转气泡。Continuous Batching 在每一步（iteration-level）动态移除已完成请求并插入新请求。
   - 但如果一个 8K token 的新请求直接和正在进行的 decode 一起做整段 prefill，单步延迟可能飙升数百毫秒，导致所有正在 decode 的请求出现严重卡顿（TPOT p99 尖峰）。**Chunked Prefill**（Sarathi-Serve / SGLang 核心设计）为每个 step 设定固定的 `max_num_batched_tokens` 预算：先保障 running decode 请求（各占 1 token），剩余预算按 chunk 切分给 prefill 请求，把长 prefill 摊薄到多个 step 中。
3. **Overlap Scheduling（CPU 调度与 GPU 执行重叠）**  
   在小模型或大吞吐 decode 场景下，单步 GPU forward 可能只有 1–3 ms，而 Python 层的调度、元数据打包、采样后处理可能占到 0.5–1 ms，导致 GPU 出现明显空泡。Overlap Scheduling 的思想是：让 CPU 在 GPU 正在执行第 $t$ 步 forward 时，提前准备第 $t+1$ 步的 batch metadata，并消除循环内部的 `.item()` / `.cpu()` 隐式同步。

### 3.2 功能规格与精确接口

在 `infra2027/part2_scheduler.py` 中实现下列名称，并在 `tests/adapters.py` 的 `get_scheduler` / `get_overlap_executor` 中接线。可使用已提供的 `infra2027.types.Request`、`ScheduleBatch`、`RequestStatus`、`SamplingParams`。

#### `Scheduler`

Token 预算连续批调度，含 chunked prefill 与抢占。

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

| 方法 / 状态 | 行为契约 |
|---|---|
| `__init__(...)` | 保存 `kv_pool`、`radix_cache`、预算参数；维护 `waiting: list[Request]` 与 `running: list[Request]`（或等价结构）。 |
| `add_request(req)` | 将新请求加入 waiting。 |
| `has_unfinished_requests() -> bool` | 若 waiting 或 running 中仍有请求则返回 `True`。`MiniSGLangEngine` 与测试会调用它。 |
| `schedule() -> ScheduleBatch` | 产出下一步 batch。必填：`prefill_reqs`、`prefill_chunk_lens`、`decode_reqs`；`input_ids` / `positions` / `is_prefill_mask` 可选。返回时 `computed_tokens` 必须仍是本步开始前的值。 |
| `update_after_step(batch, next_tokens)` | 推进 `computed_tokens`、追加 `output_ids`，处理结束：释放页或写入 `RadixCache`，解除 `lock_ref`。 |

**预算不变量**：

- `batch.num_prefill_tokens + batch.num_decode_tokens <= max_num_batched_tokens`
- 每个 prefill chunk ≤ `chunked_prefill_size`
- 同时运行请求数 ≤ `max_running_requests`
- **Decode-first**：先安排正在 decode 的请求（各 1 token），剩余预算再分给 prefill chunk

**抢占（Preemption）契约**（与 `Request.prefill_len` / `MiniSGLangEngine` 一致）：

- KV 页耗尽且 `RadixCache.evict()` 后仍不足时，按 LIFO（或最低优先级）抢占一个 running 请求，释放其 KV 页并回退到 `waiting`。
- 保留已生成的 `output_ids`，将 `computed_tokens` 归零后重新 prefill。
- Prefill 终点由 `Request.prefill_len` 给出：无输出时等于 `prompt_len`（完成后采样第一个输出 token）；已有输出时等于 `total_len - 1`（重算 `all_token_ids[:-1]`，完成时**不采样**，下一步对最后一个输出 token 做正常 decode）。
- Prefill chunk 为 `all_token_ids[computed_tokens : computed_tokens + chunk_len]`。
- `Request.is_prefill` 与 `remaining_prefill_tokens` 均以 `prefill_len` 为准。

#### `OverlapExecutor`

使第 $t+1$ 步 CPU 调度与第 $t$ 步 GPU 执行重叠，并保证精确停止语义。

```python
class OverlapExecutor:
    def __init__(
        self,
        scheduler: Scheduler,
        step_fn: Callable[[ScheduleBatch], dict[str, int]],
    ) -> None: ...
    def run_to_completion(self, max_steps: int = 10_000) -> dict[str, list[int]]: ...
```

| 方法 | 行为契约 |
|---|---|
| `__init__(scheduler, step_fn)` | 保存调度器与一步执行函数。`step_fn(batch) -> dict[str, int]` 返回主机侧 `req_id -> next_token`。 |
| `run_to_completion(max_steps=10_000) -> dict[str, list[int]]` | 带 1-step-ahead 重叠跑到结束；不得越过 EOS / `max_new_tokens` 多吐 token。若提前调度了已结束请求的一步，拿到 EOS 后必须丢弃。返回每个 `req_id` 的输出 token 列表。 |

### 3.3 实现 Hints（不剧透）

- **统一 Prefill 与 Decode 的位置索引**：每个请求维护 `computed_tokens`（包含 RadixCache 命中的前缀长度与已完成 prefill chunk 的长度）。本步若分配到 `chunk_len` 个 prefill token，其位置编码就是 `[computed_tokens, ..., computed_tokens + chunk_len - 1]`。当 `computed_tokens == prefill_len` 时自动转入 decode 阶段。
- **状态推进时机**：`schedule()` 返回时 `computed_tokens` 必须仍是本步开始前的值，因为执行方靠它判断 chunk 的起点和是否该采样。推进动作放在 `update_after_step` 里。
- **前缀全部命中**：如果整个 prompt 都命中缓存，至少保留最后一个 prompt token 重新计算，否则拿不到采样所需的 logits。
- **消灭隐式同步**：PyTorch 中任何 `if token_id.item() == eos_id:` 都会强行触发 `cudaStreamSynchronize()`。Overlap 模式下，可以把上一步的采样结果先留在 GPU tensor 中异步拷贝到 pinned host memory（`non_blocking=True`），等下一步 forward 发射完再读取检查。
- **测试确定性**：在单元测试里用贪心解码（`temperature=0`）对比：单条顺序推理 vs. Continuous Batching + Chunked Prefill 混跑，输出的 token 序列必须逐字完全一致。

### 3.4 思考与 Profiling 验收题（Deliverable 2）

1. **Chunked Prefill 权衡曲线**：在“长 prompt（4K）+ 短 decode（128）”混合负载下，扫描 `chunked_prefill_size ∈ {256, 512, 1024, ∞}`，并让 `max_num_batched_tokens` 不小于该 chunk 加上 decode 请求数。`ToyMiniLM` 逐条执行请求，测不出真实的批处理延迟，因此请用一个按 token 数计时的模拟 `step_fn`（固定开销加上每 token 成本）驱动调度器，记录 TTFT p95、TPOT p95 与吞吐，解释拐点出现的原因。
2. **Overlap Scheduling 分析**：说明第 $t+1$ 步调度时哪些状态依赖第 $t$ 步的采样结果，以及你如何处理 EOS。若要做实测，可以自己写一个异步 GPU `step_fn`，用 PyTorch Profiler 或 Nsight Systems 对比开启/关闭重叠时连续 20 个 decode step 的 GPU 空闲间隔。

---

## 4. Part 3：Paged Decode Attention Kernel（Triton）

### 4.1 基础知识与核心直觉

在 Decode 阶段，每个序列只有 1 个新 Query 向量 $q \in \mathbb{R}^{H_q \times D}$，需要与该序列历史的全部 Key/Value（长度为 $L_b$，分散存储在 `k_cache` 和 `v_cache` 的多个物理页中）计算注意力：

$$o_{b, h} = \text{softmax}\!\left(\frac{q_{b,h} K_{b, h_{\text{kv}}}^\top}{\sqrt{d}}\right) V_{b, h_{\text{kv}}}, \qquad h_{\text{kv}} = \left\lfloor \frac{h}{G} \right\rfloor$$

其中 $G = H_q / H_{\text{kv}}$ 为 GQA 分组数。关键优化点有三层：

1. **Online Softmax（单遍流式归约）**：不需要把长度为 $L_b$ 的注意力分数写回 HBM。遍历每个物理页时，在寄存器中维护当前的局部最大值 $m$、归一化分母 $l$ 与加权输出累加器 $acc$（全部用 **FP32**）：
   $$m_{\text{new}} = \max(m, m_{\text{blk}}), \quad \alpha = e^{m - m_{\text{new}}}, \quad \beta = e^{m_{\text{blk}} - m_{\text{new}}}$$
   $$l \leftarrow \alpha l + \beta l_{\text{blk}}, \quad acc \leftarrow \alpha \cdot acc + \beta \cdot P_{\text{blk}} V_{\text{blk}}$$
2. **GQA Head 复用**：如果把同一个 KV head 对应的 $G$ 个 Query heads 打包在同一个 Triton program 内（或加载一次 K/V block 给多个 $q$ 复用），可以减少对同一份 K/V 的重复读取，理想情况下最多减少 $G$ 倍。
3. **Split-K（FlashDecoding）并行化**：当 batch size $B$ 很小（如 $B=1$ 或 $4$）但上下文很长（如 $L=16\text{K}$）时，仅按 `(batch, num_heads)` 切分 grid 只能占满极少数 SM（H100 有 132 个 SM，A100 有 108 个 SM）。将 $L_b$ 切成 `num_splits` 段，由不同 program 并行计算局部 `(partial_out, lse)`，再通过一个轻量 reduction kernel 用 Log-Sum-Exp 合并：
   $$\text{LSE}_{\text{total}} = \log \sum_s e^{\text{lse}_s}, \qquad o = \sum_s e^{\text{lse}_s - \text{LSE}_{\text{total}}} \cdot \text{partial\_out}_s$$

### 4.2 功能规格与精确接口

在 `infra2027/part3_paged_attention.py` 中实现下列函数，并在 `tests/adapters.py` 的 `run_paged_decode_attention` 中接线。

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

| 参数 / 返回 | 形状与约束 |
|---|---|
| `q` | `[B, H_q, D]`，`bfloat16` 或 `float16`，CUDA |
| `k_cache`, `v_cache` | `[num_blocks, H_kv, block_size, D]` |
| `block_table` | `[B, max_num_blocks_per_seq]`，`int32` |
| `context_lens` | `[B]`，`int32` |
| `scale` | 可选；默认 `1 / sqrt(D)` |
| `num_splits` | `1` 单遍 online softmax；`>1` 两阶段 Split-K |
| 返回 `out` | `[B, H_q, D]`，dtype 与 `q` 相同 |

**必须正确支持**：任意非 `block_size` 整倍数的 `context_lens`、GQA（$G \in \{1, 4, 8\}$）、以及 Split-K。数值上与 `ref_paged_decode_attention` 对比，BF16 下 `atol=1e-2, rtol=1e-2`，输出不得含 `NaN`。单测覆盖 `num_splits=1` 与 `num_splits=4`。

### 4.3 实现 Hints（不剧透）

- **边界 Masking**：最后一页中超出 `context_len` 的 slot 必须把 logits 设为 `-float("inf")`（注意不要让全 `-inf` 块产生 `NaN`，若某个 split 完全超出 `context_len`，直接提前 `return` 并在 reduction 中跳过）。
- **访存合并（Memory Coalescing）**：确保 `D` 维（通常是 64 或 128）在最内层连续加载；`tl.load` 时为 `D` 维指定 `eviction_policy` 或合理的 `num_warps`（decode 场景通常 4 warps 足够，过多 warps 反而浪费寄存器）。
- **何时开启 Split-K**：先写通 `num_splits=1` 的基础版本并通过对应单测，再扩展到两阶段 Split-K，并对比两者在小 batch 长序列与大 batch 短序列下的延迟差异。

### 4.4 思考与 Profiling 验收题（Deliverable 3）

1. **HBM 带宽利用率 Roofline**：计算每次 decode attention 必须读取的字节数（主要是 K/V cache 与 Q），在 `B ∈ {1, 8, 32, 64}`、`context_len ∈ {512, 4096, 8192}`（见 `benchmarks/bench_paged_attention.py`） 下测出你的 kernel 实测有效带宽（GB/s），并与所在 GPU 的理论峰值（H100 SXM ~3.35 TB/s，A100 SXM ~2.0 TB/s）对比。
2. **Split-K 收益边界**：固定 `context_len = 8192`，扫描 `num_splits ∈ {1, 4, 8}`，解释为什么在 $B=1$ 时 Split-K 加速显著，而在 $B=64$ 时反而可能变慢。

---

## 5. Part 4：MoE Grouped GEMM 与 Block-Scaled FP8 Kernel（DeepGEMM 路线）

### 5.1 基础知识与核心直觉

在 MoE 模型（如 DeepSeek-V3 / Qwen-MoE）中，每个 token 会被路由到 Top-$k$ 个专家，导致不同专家收到的 token 数 $M_e$ 各不相同。如果用 Python 循环对每个专家调用一次 `torch.matmul`，会带来严重的 kernel launch 开销和 SM 欠饱和。**DeepGEMM** 给出了两种针对 MoE 的极简 M-Grouped GEMM 抽象（仅 $M$ 维分组，$N$ 和 $K$ 固定）：

1. **Contiguous Layout（用于 Prefill 与 Training Forward）**  
   将所有活跃 token 按专家编号排序并拼接成一个连续张量 `A: [M_total, K]`，每个专家的起始/长度对齐到 `BLOCK_M`（如 128），再配一个 `m_indices: [M_total]`（标明每一行属于哪个 expert $e$）。这样每个 `(m_tile, n_tile)` 只需查一次 `expert_id = m_indices[m_start]`，即可定位到对应的专家权重 `B[expert_id]`。
2. **Masked Layout（用于 Decode + CUDA Graph，可对接 DeepEP 的 low-latency 输出）**  
   在 Decode 阶段启用 CUDA Graph 时，CPU **不知道**本步每个专家实际收到了多少 token（动态数量只在 GPU 上）。若为了切分任务而把 `expert_counts` 拷回 CPU，就会破坏 CUDA Graph 并引入同步停顿。DeepGEMM 的解法是：预先分配固定形状的张量 `A: [E, M_max, K]` 和 GPU 上的 `masked_m: [E]`；kernel 按最大网格发射，但每个 program 在入口处读取 `valid_m = masked_m[e]`，若 `m_tile_start >= valid_m` 则**立刻提前退出（early exit）**，既保证静态图可捕获，又不做无效计算。
3. **Fine-Grained Block-Scaled FP8（DeepSeek-V3 / DeepGEMM 配方）**  
   Per-tensor FP8 量化在存在激活异常值（outliers）时精度损失严重。DeepSeek-V3 与 DeepGEMM 采用细粒度分块缩放：
   - 激活 `A` 按 $1 \times 128$（per-token, per-128-channel）量化为 `fp8_e4m3fn`，配缩放因子 `s_a: [M, K // 128]`（FP32）；
   - 权重 `B` 按 $128 \times 128$ 分块量化为 `fp8_e4m3fn`，配缩放因子 `s_b: [N // 128, K // 128]`（FP32）。
   - 在沿 $K$ 维以 `BLOCK_K = 128` 迭代累加时，**每个 K-tile 乘完后立即乘以对应的 `s_a * s_b` 并提升（promote）到 FP32 外层累加器**：
     $$C_{\text{tile}} = \sum_{k=0}^{K/128 - 1} \Big( \text{MMA}_{\text{fp8}}(A_{\text{tile}, k},\, B_{\text{tile}, k}^\top) \cdot (s_{a, k} \otimes s_{b, k}) \Big)$$
   这既解决了激活异常值问题，又规避了 Hopper FP8 WGMMA 内部累加器尾数位宽偏低带来的长 $K$ 精度漂移。

### 5.2 功能规格与精确接口

在 `infra2027/part4_grouped_gemm.py` 中实现下列函数，并在 `tests/adapters.py` 的对应 `run_*` 中接线。

#### Part 4A：Contiguous & Masked M-Grouped GEMM（Triton，A100 & H100）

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

| 函数 | 输入 / 输出契约 |
|---|---|
| `m_grouped_gemm_contiguous` | `a: [M_total, K]`，`b: [E, N, K]`（NT），`m_indices: [M_total]`（`int32`，`-1` 为 padding，对应输出行必须为 0）。返回 `c: [M_total, N]`，dtype 与 `a` 相同。测试中每个专家行数是 128 的整数倍。 |
| `m_grouped_gemm_masked` | `a: [E, M_max, K]`，`b: [E, N, K]`，`masked_m: [E]`（`int32`，在 GPU 上）。返回 `c: [E, M_max, N]`；`[0:masked_m[e]]` 行数值正确；`m_start >= masked_m[e]` 的 tile 必须 early-exit 且**无 host sync**，可被 `torch.cuda.CUDAGraph` 捕获。 |

两者在 BF16 下与参考实现容差为 `atol=2e-2, rtol=2e-2`。

#### Part 4B：Block-Scaled FP8（H100 SM90；A100 测试自动跳过）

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

| 函数 | 输入 / 输出契约 |
|---|---|
| `quantize_fp8_1x128(x)` | `x: [M, K]` → `(fp8_e4m3fn 张量, s_a: [M, K // 128] float32)`。量化：`scale = max(amax, 1e-12) / 448`，`q = clamp(x / scale, -448, 448)` 后转 `float8_e4m3fn`。 |
| `quantize_fp8_128x128(w)` | `w: [N, K]` → `(fp8_e4m3fn 张量, s_b: [N // 128, K // 128] float32)`，同一量化公式。 |
| `fp8_block_scaled_gemm_nt` | `a_fp8: [M, K]`，`s_a: [M, K // 128]`，`b_fp8: [N, K]`，`s_b: [N // 128, K // 128]`；计算 $C = A B^\top$，返回 `[M, N]` 的 `bfloat16`。 |

**数值对齐**：与“先将 `a_fp8, b_fp8` 在 FP32 中反量化再 `torch.matmul`”对比，余弦相似度 $> 0.9995$，且相对 FP32 误差低于 per-tensor FP8。

**Bonus（进阶选做）**：对照 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) 源码，用 CUDA/PTX（或 CuTe DSL）在 H100 上体验 TMA 异步加载 + WGMMA + warp specialization 的单层密集 FP8 GEMM，测与 Triton 版本的 TFLOPS 差距。

### 5.3 实现 Hints（不剧透）

- **Tile 顺序与 L2 Cache 命中率（Swizzling）**：在 2D grid 上按简单的行主序分配 `(pid_m, pid_n)` 会导致 L2 cache 频繁抖动；可以尝试 `GROUP_SIZE_M = 8` 的分块 swizzle 顺序，并实测它带来的变化。
- **Masked 模式切勿在 Host 侧读取 `masked_m`**：任何 `masked_m.max().item()` 都会让 CUDA Graph 捕获直接失败！grid 尺寸必须只依赖静态形状 `(E, cdiv(M_max, BLOCK_M), cdiv(N, BLOCK_N))`，把 `if pid_m * BLOCK_M >= valid_m: return` 写在 kernel 内部。
- **Triton FP8 `tl.dot` 注意事项**：在 Hopper 上调用 `tl.dot(a, b)` 时，若输入为 `float8_e4m3fn`，建议显式传 `acc`（FP32）或先计算单步 `partial = tl.dot(a, b, out_dtype=tl.float32)` 再乘 `s_a[:, None] * s_b[None, :]` 累加到外层 `acc`，这样每个 `BLOCK_K = 128` 的缩放因子只需在寄存器中做一次向量广播乘法。若 `BLOCK_N` 与 128 不同，要按 `n // 128` 找到每一列对应的 `s_b`。

### 5.4 思考与 Profiling 验收题（Deliverable 4）

1. **Grouped GEMM 效率与路由偏斜测试**：固定总 token 数，用 `benchmarks/bench_grouped_gemm.py`（`uv run python -m benchmarks.bench_grouped_gemm`）对比均匀路由与偏斜路由下 Python for-loop `torch.matmul` 和你的 Contiguous Grouped GEMM 的 TFLOPS 与延迟。可以再把同一组负载改成 Masked 布局做补充对比。
2. **CUDA Graph 收益实测**：在 `E = 8, M_max = 64` 的典型 decode 场景下，测量 Masked Grouped GEMM 在 Eager 模式与 CUDA Graph 捕获回放模式下的端到端 step 延迟。
3. **FP8 细粒度缩放精度消融**：构造含 1% 极端异常值（幅度为正常值 50×）的激活矩阵，定量对比 Per-Tensor FP8 与 `1×128 / 128×128` Block-Scaled FP8 相对 FP32 baseline 的最大绝对误差与相对 L2 误差。

---

## 6. 端到端整合与提交清单

`MiniSGLangEngine` 是已经写好的功能验证脚手架，它会调用你的 `Scheduler` 和 `RadixCache`，用 `ToyMiniLM` 跑通 `tests/test_end_to_end.py`。Part 3 和 Part 4 的 kernel 单独验收，不需要接入这个引擎。全部测试通过后，整理一份简短的实验报告（`writeup.md` 或 PDF），包含以下 4 项验收结果：

| 模块 | 实现文件与 `tests/adapters.py` 入口 | 验收单测文件 | 实验报告交付物 |
|---|---|---|---|
| Part 1 | `part1_kv_cache.py` → `get_kv_cache_pool`, `get_radix_cache` | `tests/test_part1_kv_radix.py` | 0%/50%/80% 共享前缀命中率与节省的 prefill token |
| Part 2 | `part2_scheduler.py` → `get_scheduler`, `get_overlap_executor` | `tests/test_part2_scheduler.py`, `tests/test_end_to_end.py` | `chunked_prefill_size` TTFT/TPOT 曲线 + Overlap 语义分析 |
| Part 3 | `part3_paged_attention.py` → `run_paged_decode_attention` | `tests/test_part3_paged_attention.py` | 不同 `(B, L)` 下的 HBM 带宽利用率与 Split-K 拐点分析 |
| Part 4 | `part4_grouped_gemm.py` → `run_m_grouped_gemm_*`, `run_*fp8*` | `tests/test_part4_grouped_gemm.py` | 均匀/偏斜路由 TFLOPS、CUDA Graph 收益、FP8 异常值精度消融 |

### 延伸阅读（本作业对应核心论文与开源参考）

- **PagedAttention / vLLM**: Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023)
- **RadixAttention / SGLang**: Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024); [Mini-SGLang](https://github.com/sgl-project/mini-sglang) & [zero-to-sglang](https://datawhalechina.github.io/zero-to-sglang/eng/)
- **Chunked Prefill**: Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (OSDI 2024)
- **Block-Scaled FP8 & MoE Grouped GEMM**: DeepSeek-AI, *DeepSeek-V3 Technical Report* (2024); [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)


---

## 附录：待实现名称与 adapters 接线速查

所有 `pytest` 测试只从 `tests/adapters.py` 导入。starter 中 adapters 默认 `raise NotImplementedError`；你在 `infra2027/part*.py` 写好实现后，把它们接线进对应 adapter。

| Part | 实现文件（仅列名称） | Adapter 入口 | 核心待实现名称 |
|---|---|---|---|
| Part 1 | `infra2027/part1_kv_cache.py` | `get_kv_cache_pool`, `get_radix_cache` | `KVCachePool`（含 `num_allocated_pages`）、`RadixCache`；`RadixNode` 为建议设计 |
| Part 2 | `infra2027/part2_scheduler.py` | `get_scheduler`, `get_overlap_executor` | `Scheduler`（含 `has_unfinished_requests`）、`OverlapExecutor` |
| Part 3 | `infra2027/part3_paged_attention.py` | `run_paged_decode_attention` | `paged_decode_attention` |
| Part 4 | `infra2027/part4_grouped_gemm.py` | `run_m_grouped_gemm_*`, `run_*fp8*` | `m_grouped_gemm_contiguous`, `m_grouped_gemm_masked`, `quantize_fp8_1x128`, `quantize_fp8_128x128`, `fp8_block_scaled_gemm_nt` |

**精确签名、参数类型、默认值、返回类型与行为契约以本讲义第 2–5 节为准。**
