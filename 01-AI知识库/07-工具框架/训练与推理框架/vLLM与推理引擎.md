# vLLM 与推理引擎

> 摘要：vLLM 是面向大模型在线服务的高吞吐推理引擎，凭借 PagedAttention 与连续批处理把显存利用率和并发能力显著提高，并提供 OpenAI 兼容接口。本文讲清它的原理、启动参数、调参与选型。　更新：2026-11-24

## 定位

训练解决「模型会不会」，推理解决「模型能不能扛住真实流量」。一个 7B 模型用朴素写法逐条生成，显存被 KV Cache 的碎片浪费掉大半，GPU 利用率可能只有两三成；换成专门的推理引擎，同样的卡能服务数倍并发。vLLM 就是这类引擎里生态最活跃的一个，由伯克利团队发起，主打「高吞吐 + 易接入」：对外暴露与 OpenAI `/v1/chat/completions` 兼容的接口，现有代码改个 `base_url` 就能接。

它解决的核心问题是**显存中的 KV Cache 管理**与**请求调度**，而不是模型结构本身。所以它既能跑开源权重，也能配合量化、张量并行，是私有化部署和批量推理的常见选择。

## 核心能力

- **PagedAttention**：把 KV Cache 切成固定大小的块（block），像操作系统分页一样按需分配、非连续存储，显著减少显存碎片，允许多个请求共享公共前缀的块。
- **连续批处理（Continuous Batching）**：不等整批请求都结束才换批，而是每步动态把新请求塞进空位、把已完成的踢出，长请求不再拖累短请求。
- **前缀缓存（Prefix Caching）**：相同系统提示或长文档前缀只算一次，适合 RAG、多轮对话。
- **OpenAI 兼容服务**：`vllm serve` 一条命令起服务，支持流式输出、函数调用（依模型模板而定）。
- **量化支持**：AWQ、GPTQ、FP8 等，取决于模型与硬件，具体支持列表以当前版本文档为准。
- **分布式**：张量并行（TP）、流水线并行（PP），多卡张量并行常用。

## 快速上手

安装并在单卡启动一个 7B 指令模型：

```bash
pip install vllm
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name qwen \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

双卡张量并行、限制并发与批大小：

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct \
  --tensor-parallel-size 2 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --api-key sk-local
```

调用时它就是标准 OpenAI 客户端：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-local")
resp = client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "用三句话解释 PagedAttention"}],
    temperature=0.7,
)
print(resp.choices[0].message.content)
```

离线批量推理可以直接用 Python API：

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", max_model_len=4096)
outs = llm.generate(["你好", "解释一下 KV Cache"],
                    SamplingParams(temperature=0.7, max_tokens=256))
for o in outs:
    print(o.outputs[0].text)
```

注意：vLLM 的 Python 接口在版本间有过调整（如 `LLM.generate` 的入参形式），以当前版本文档为准。

## 关键概念

| 参数 | 作用 | 调大/调小的代价 |
|---|---|---|
| `--gpu-memory-utilization` | 允许引擎占用的显存比例 | 调大可放更多 KV，过高易 OOM |
| `--max-model-len` | 单请求最大上下文 | 调大占用更多 KV 显存 |
| `--max-num-seqs` | 同时在跑的请求上限 | 调大吞吐升、单请求延迟可能升高 |
| `--max-num-batched-tokens` | 单步最多处理的 token 数 | 影响 prefill 与 decode 的平衡 |
| `--tensor-parallel-size` | 张量并行卡数 | 需整除注意力头数，跨机通信成本高 |
| `--enable-prefix-caching` | 复用公共前缀 KV | 提升命中率，略增显存管理开销 |
| `--quantization` | 量化方式 | 省显存、可能略降精度 |

- **Prefill 与 Decode**：前者一次性处理输入（算力密集），后者逐 token 生成（显存带宽密集）。TTFT（首字延迟）主要看 prefill，TPOT（每 token 时间）主要看 decode。
- **吞吐 vs 延迟**：批越大吞吐越高，但单请求排队更久。在线服务要按 SLA 设上限，离线批处理可以拉满。

## 与替代方案对比

| 引擎 | 定位 | 优势 | 局限 |
|---|---|---|---|
| vLLM | 通用高吞吐在线/离线服务 | 生态成熟、OpenAI 兼容、量化与并行齐全 | 极致低延迟不如专用编译方案 |
| SGLang | 高吞吐 + 结构化生成 | RadixAttention 前缀复用强、约束解码好 | 生态相对新，部分特性依赖版本 |
| TensorRT-LLM | NVIDIA 官方编译优化 | 特定 GPU 上延迟/吞吐极致 | 编译流程重、模型适配有门槛、绑定 NVIDIA |
| Ollama | 本地单机体验 | 一条命令拉模型、开箱即用 | 并发与吞吐弱，不适合生产多租户 |

一句话区分：**Ollama 给个人本地用，vLLM/SGLang 给服务端并发用，TensorRT-LLM 给追求极致性能且有工程投入的团队用**。三者不是互斥，团队常在小规模验证用 Ollama、上线用 vLLM。

## 压测与调参建议

1. **先定指标**：在线看 P95 首字延迟与 TPOT；离线看 tokens/s 与总耗时。指标不同，最优参数完全不同。
2. **压测工具**：vLLM 仓库自带 `benchmarks/` 下的脚本（如 `benchmark_serving.py`），也可用通用工具按 OpenAI 协议压。压测要覆盖真实输入/输出长度分布，别只用短 prompt。
3. **逐步加压**：从低并发开始，记录吞吐与延迟曲线，找到拐点再定 `max-num-seqs`。
4. **先保正确再提速**：量化、前缀缓存都会改变数值或行为，先用小样本对齐输出质量再上线。
5. **监控显存与排队**：显存逼近上限会触发抢占（preemption），表现为延迟抖动，需留出余量。

## 适用与不适用

**适用**：私有化部署开源模型对外提供 API；RAG/Agent 后端需要高并发；批量离线生成（打标、合成数据、评测）；需要 OpenAI 兼容层做多模型切换。

**不适用**：只有单用户偶尔用（Ollama 更省心）；模型是闭源 API（直接用厂商服务）；需要极致的单请求低延迟且愿意投入编译优化（考虑 TensorRT-LLM）。显存小于模型权重的场景（如 70B 单卡）需先量化或加卡，引擎无法凭空解决。

## 相关条目

- [总目录](../../00-AI知识库总目录.md)
- [PyTorch与训练生态](PyTorch与训练生态.md)
- [推理优化与vLLM](../../04-方法技术/推理与部署/推理优化与vLLM.md)
- [KV Cache与投机解码](../../04-方法技术/推理与部署/KV-Cache与投机解码.md)
- [私有化部署与运维](../../04-方法技术/工程实践与运维/私有化部署与运维.md)
