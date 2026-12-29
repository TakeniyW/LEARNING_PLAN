# 推理优化与vLLM

> 摘要：大模型推理不是「一次前向」，而是 prefill 与 decode 两种完全不同的负载。本文讲清 TTFT/TPOT 从哪来、连续批处理与 PagedAttention 怎么提吞吐、显存怎么估、vLLM 怎么起、压测怎么做。　更新：2026-11-24

## 解决什么问题

同一张 A100 跑 7B 模型，用最朴素的 `transformers.generate()` 一次只能服务一个请求，吞吐可能只有每秒几十个 token；换成 vLLM，同样的卡能跑到每秒上千 token，并发几十路。差距不在模型，而在**调度与显存管理**。

推理优化的目标有三个，而且彼此冲突：**降延迟**（每个请求更快）、**提吞吐**（单位时间服务更多请求）、**省显存**（装下更长上下文与更多并发）。理解 prefill/decode 的差异，是做出正确取舍的前提。

## 核心做法

### 1. Prefill 与 Decode：两种负载

一次生成分两个阶段：

- **Prefill（预填充）**：把整段 prompt 一次性送进模型，并行计算所有位置，产出第一个 token 和完整的 KV Cache。它是**计算密集**的，耗时随 prompt 长度增长，直接决定 TTFT（Time To First Token，首字延迟）。
- **Decode（解码）**：每次只输入上一步新生成的 1 个 token，读取全部 KV Cache 计算下一个 token。它是**显存带宽密集**的，每步耗时基本恒定，决定 TPOT（Time Per Output Token，每输出 token 时间）。

两个关键指标：

```text
TTFT ≈ prefill 时间（受 prompt 长度、batch 内其他请求影响）
TPOT ≈ 单步 decode 时间（受模型大小、KV Cache 读取量影响）
端到端延迟 ≈ TTFT + TPOT × 输出 token 数
吞吐（tokens/s） ≈ 并发数 × 平均输出长度 / 总耗时
```

一个反直觉结论：**把请求攒成大 batch 能显著提吞吐，但会拉高 TTFT**。所以线上通常按场景定策略——聊天重 TTFT，离线批处理重吞吐。

实际工程中还要区分两类 SLO：交互式场景通常要求 TTFT 在 1 秒内、TPOT 在 50ms 内（约每秒 20 字），用户才感觉「跟得上」；批处理场景只约束总时长与单位成本，可以把 batch 开到最大。同一套模型服务两类流量时，建议拆分实例或在网关层做优先级队列，让交互请求优先进入 prefill，避免被长文档任务拖住。

### 2. 连续批处理（Continuous Batching）

静态批处理要等一个 batch 里所有请求都生成完才能接下一批，短请求被长请求拖住。连续批处理改为**每次 decode 步都重新组批**：谁生成完就立刻移出，空出的位置马上填入新请求。这是 vLLM 吞吐领先的核心机制之一。

### 3. PagedAttention

朴素实现要求每个请求的 KV Cache 在显存中连续存放，并按最大长度预留，碎片率极高（实测有效利用率常低于 50%）。PagedAttention 借鉴操作系统虚拟内存：把 KV Cache 切成固定大小的 block，用 block table 做逻辑到物理的映射，按需分配，显存浪费降到 4% 以下，从而支持更大 batch 与更长上下文。

### 4. 前缀缓存（Prefix Caching）

系统提示词、few-shot 示例、长文档在大量请求中重复。开启前缀缓存后，相同前缀的 KV 只算一次并复用，TTFT 可下降数倍。这也是「把稳定内容放 system prompt 前面」的工程依据——前缀必须完全一致才能命中。

### 5. 张量并行（Tensor Parallelism）

单卡装不下时，把每层权重按列/行切分到多卡，每层做一次 AllReduce。TP 度通常等于单机 GPU 数（2/4/8），跨机通信开销大，不建议跨节点。TP 越大，单卡显存压力越小，但通信占比上升，吞吐提升不是线性的。

## 关键参数与配置：显存估算

显存由三部分组成：

```text
总显存 ≈ 权重 + KV Cache + 激活与框架开销
权重 = 参数量 × 每参数字节（bf16=2, int8=1, int4=0.5）
KV 每 token = 2 × 层数 × KV头数 × head_dim × 字节数
KV 总量 = KV每token × 序列长度 × 并发数
```

以 Qwen2.5-7B（28 层、GQA 4 个 KV 头、head_dim 128、bf16）为例：

- 权重 ≈ 7B × 2B = 14GB；
- 每 token KV = 2 × 28 × 4 × 128 × 2 = 57,344 B ≈ 56KB；
- 单条 8K 上下文 ≈ 56KB × 8192 ≈ 448MB；
- 若 32 路并发、平均 4K 上下文 ≈ 56KB × 4096 × 32 ≈ 7GB。

24GB 卡上：14GB 权重 + 7GB KV + 开销 ≈ 21GB，`--gpu-memory-utilization 0.9` 刚好可行。若换成 32K 上下文，KV 会暴涨到 56GB，单卡放不下，需要 GQA 更激进的模型、KV 量化或张量并行。

| 场景 | 优化优先级 |
|---|---|
| 在线聊天、重首字延迟 | 前缀缓存 > 限制 prompt 长度 > 小 TP |
| 离线批量生成 | 连续批处理 > 大 batch > 高 `max-num-seqs` |
| 长文档问答 | PagedAttention > KV 量化 > 分块检索 |
| 单卡装不下 | 量化权重 > 张量并行 |

## 代码/命令示例

启动 OpenAI 兼容服务：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen7b \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --enable-prefix-caching \
  --port 8000
```

调用（与 OpenAI SDK 完全兼容）：

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="qwen7b",
    messages=[{"role": "user", "content": "用三句话解释 PagedAttention"}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

压测（vLLM 自带 benchmark，命令名随版本略有变化，以当前版本文档为准）：

```bash
vllm bench serve \
  --model qwen7b --base-url http://localhost:8000 \
  --dataset-name sharegpt --num-prompts 500 \
  --request-rate 10 --max-concurrency 32
```

关注输出中的 `Request throughput`、`Output token throughput`、`Mean TTFT`、`Mean TPOT`、`P99 TTFT`。压测要跑三档：低并发（测延迟上限）、目标并发（测 SLA）、极限并发（测拐点）。

读结果时抓住三条曲线：并发上升初期，吞吐近似线性增长而延迟基本不变；越过拐点后，吞吐见顶、延迟陡增，说明 batch 已打满或 KV 不足；继续加压则出现排队与超时。拐点对应的并发数，就是这台机器的**安全容量**，线上按它的 70%–80% 配置限流。

调度参数的经验起点：`--max-num-seqs` 取「显存能容纳的并发数 × 0.8」，`--max-num-batched-tokens` 控制单步 prefill 的 token 上限，长 prompt 多时调小可缓解 decode 饥饿。这两个值与 `--max-model-len` 共同决定显存分配，改动一个就要重测，不能凭感觉叠加。

## 效果与代价

vLLM 相对朴素实现，吞吐通常提升 5–20 倍，显存利用率从不足 50% 提升到 90% 以上。代价是：预热与编译时间、`max-model-len` 设得过大会挤压并发、前缀缓存会额外占用显存做哈希索引、TP 带来跨卡同步开销。

判断优化是否有效，别看单请求耗时，要看**在 SLA 内的吞吐**：例如「P99 TTFT < 1s、TPOT < 50ms 时，每秒最多处理多少请求」。这个数字才是容量规划的依据。

## 常见坑

- **`--max-model-len` 直接拉满模型上限**：KV Cache 按最大长度预留，并发直接归零。按业务实际长度设置。
- **`--gpu-memory-utilization` 设 0.98**：留给 CUDA context 与临时激活的空间不足，启动即 OOM。
- **前缀顺序不稳定**：把时间戳、用户 ID 放在 system prompt 最前面，前缀缓存永远命中不了。
- **压测用固定短 prompt**：真实分布是长短混合，固定长度会高估吞吐。
- **忽略 prefill 抢占**：长 prompt 涌入时 decode 被饿死，P99 延迟飙升，需配合 chunked prefill（`--enable-chunked-prefill`）。
- **多卡用 pipeline 而非 TP**：单机内 TP 通常更优，PP 适合跨机但延迟高。
- **把 TP 当线性加速**：TP=8 的吞吐远不到 TP=1 的 8 倍。

## 相关条目

- [KV Cache与投机解码](KV-Cache与投机解码.md)
- [vLLM与推理引擎](../../07-工具框架/训练与推理框架/vLLM与推理引擎.md)
- [量化与知识蒸馏](../训练与微调/量化与知识蒸馏.md)
- [私有化部署与运维](../工程实践与运维/私有化部署与运维.md)
- [总目录](../../00-AI知识库总目录.md)
