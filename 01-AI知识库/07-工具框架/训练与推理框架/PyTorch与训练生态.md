# PyTorch 与训练生态

> 摘要：PyTorch 是当前大模型训练与微调的事实标准框架，本文讲清它的张量与自动求导内核、数据加载与分布式训练组件，以及 Transformers、Accelerate、DeepSpeed、peft、trl 组成的训练生态，并给出可直接运行的最小训练循环。　更新：2026-11-24

## 定位

PyTorch 是 Meta 主导的开源深度学习框架，核心设计是「动态图 + Python 优先」：计算图在每次前向传播时即时构建，调试时可以像写普通 Python 一样打断点、打印中间张量。这一特性让它在研究迭代和自定义模型结构时远比静态图框架顺手，也使它成为大语言模型预训练、微调与推理实现的主流底座。绝大多数开源模型（Llama、Qwen、DeepSeek 等）的官方权重和训练脚本都首先提供 PyTorch 版本。

它本身只负责「张量计算 + 自动求导 + 优化器 + 分布式通信」，不包含模型库。真正的训练能力来自上层生态：Hugging Face 的 `transformers` 提供模型与分词器，`peft` 提供 LoRA 等参数高效微调，`trl` 提供 SFT/DPO/PPO 训练器，`accelerate` 与 `DeepSpeed` 负责把训练摊到多卡多机。理解这层分工，比记住单个 API 更重要。

## 核心能力

| 能力 | 说明 | 核心 API |
|---|---|---|
| 张量计算 | GPU/CPU 统一的多维数组，支持广播与向量化 | `torch.Tensor`、`torch.tensor` |
| 自动求导 | 记录前向图，反向自动计算梯度 | `loss.backward()`、`torch.autograd` |
| 模型封装 | 参数、子模块、前向逻辑的组织单元 | `nn.Module`、`nn.Sequential` |
| 数据管道 | 批量、打乱、多进程加载、拼接 | `Dataset`、`DataLoader` |
| 混合精度 | bf16/fp16 前向反向，降低显存、提升吞吐 | `torch.amp.autocast`、`GradScaler` |
| 分布式 | 数据并行（DDP）与分片并行（FSDP） | `torch.distributed`、`torchrun` |
| 图编译 | 把 Python 前向编译为融合算子，减少开销 | `torch.compile` |

## 快速上手

安装（GPU 版本需匹配本机 CUDA，下面的 cu124 只是示例，具体以官网选择器为准）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

一个完整的、可直接运行的最小训练循环：

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(1024, 32)
w_true = torch.randn(32, 1)
y = X @ w_true + 0.01 * torch.randn(1024, 1)

loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

for epoch in range(5):
    for xb, yb in loader:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    print(f"epoch={epoch} loss={loss.item():.4f}")
```

混合精度训练（bf16 无需梯度缩放，fp16 才需要 `GradScaler`）：

```python
scaler = torch.amp.GradScaler("cuda")          # fp16 时启用
for xb, yb in loader:
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(model(xb), yb)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
```

单机多卡启动：把上述脚本改成读取 `LOCAL_RANK` 并 `DistributedDataParallel(model)` 包装后，用

```bash
torchrun --nproc_per_node=8 train.py
```

启动即可，不需要手写 `torch.distributed.launch`。多机场景加 `--nnodes`、`--node_rank`、`--rdzv_endpoint` 等参数，以当前版本文档为准。

显存不够时，优先按「混合精度 → 梯度累积 → 梯度检查点 → 分布式分片」的顺序尝试：梯度累积用多个小批凑等效大批，不省激活显存；梯度检查点用重算换显存，会慢一些；FSDP 把参数与优化器状态切分，是训练大模型的关键手段。调参前先用 `torch.cuda.max_memory_allocated()` 量出真实峰值，避免盲目试错。

## 关键概念

- **张量（Tensor）**：带 dtype 与 device 的多维数组。CPU 与 GPU 张量不能直接混算，需 `.to(device)` 显式迁移。
- **自动求导**：只有 `requires_grad=True` 的张量才会被记录进计算图；推理时用 `with torch.no_grad():` 关闭记录以省显存。
- **`nn.Module`**：模型的基本单元，`parameters()` 递归收集可训练参数，`state_dict()` 保存权重，`train()/eval()` 切换 Dropout、BatchNorm 行为。
- **DataLoader**：`num_workers>0` 时用子进程预取数据；Windows 上自定义 Dataset 需注意多进程序列化问题。
- **DDP vs FSDP**：DDP 每卡保存完整模型副本、只切分数据，适合单卡放得下的模型；FSDP 把参数、梯度、优化器状态分片到各卡，是训练大模型的主流方式。目前 PyTorch 提供 FSDP2（基于 `fully_shard` 的 API），新旧 API 有差异，以当前版本文档为准。
- **`torch.compile`**：一行加速前向，但首次编译有开销，动态 shape 场景需谨慎配置。

## 与替代方案对比

| 维度 | PyTorch | TensorFlow | JAX |
|---|---|---|---|
| 计算图 | 动态图（默认 eager） | 静态图为主，TF2 提供 eager | 函数式 + JIT 编译 |
| 上手成本 | 低，接近普通 Python | 中等，概念较多 | 高，需理解函数式与 `vmap/grad` |
| 大模型生态 | 最丰富（HF 全套、DeepSpeed、vLLM） | 较弱 | 中等（Flax、MaxText） |
| 分布式 | DDP/FSDP 成熟 | `tf.distribute` | `pjit/shard_map` 灵活但学习陡 |
| 典型使用者 | 研究 + 工业训练/微调 | 传统生产部署、部分企业 | 学术研究、TPU 集群 |

## 适用与不适用

**适用**：需要自定义模型结构或训练逻辑；做 LoRA/全参微调；复现论文；对接 Hugging Face 生态；教学演示。

**不适用**：只想调用现成 API 做推理（应直接用推理引擎或云服务）；纯推理高并发场景（应看 [vLLM与推理引擎](vLLM与推理引擎.md)）；团队完全没有 Python/GPU 运维能力时，直接买托管训练服务更划算。

训练生态中，`transformers` 负责模型与分词，`datasets` 负责数据，`accelerate` 抹平单卡/多卡/多机差异，`peft` 实现 LoRA/QLoRA，`trl` 提供 `SFTTrainer`、`DPOTrainer` 等高层训练器，`DeepSpeed` 提供 ZeRO 显存优化。真实项目通常组合使用，而不是全部自己写。

## 相关条目

- [总目录](../../00-AI知识库总目录.md)
- [vLLM与推理引擎](vLLM与推理引擎.md)
- [预训练与后训练范式](../../02-概念原理/预训练与后训练范式.md)
- [LoRA与参数高效微调](../../04-方法技术/训练与微调/LoRA与参数高效微调.md)
- [推理优化与vLLM](../../04-方法技术/推理与部署/推理优化与vLLM.md)
