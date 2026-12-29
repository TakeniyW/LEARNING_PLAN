# LoRA与参数高效微调

> 摘要：不改全量权重，只训练一对低秩矩阵，就能把 7B 模型的微调显存从「多卡 80G」压到「单卡 24G」甚至「单卡 12G」。本文讲清 LoRA 的数学、参数怎么选、QLoRA 怎么省、权重怎么合、多个 LoRA 怎么同时服务。　更新：2026-11-24

## 解决什么问题

全参数微调 7B 模型，仅权重就需要约 14GB（bf16），加上梯度、优化器状态（Adam 的 fp32 一阶二阶矩）与激活值，实际需求往往超过 80GB。中小团队既没有八卡机器，也不想为每个业务场景存一份完整权重。

参数高效微调（PEFT）的思路是：**冻结原权重，只训练极少量新增参数**。LoRA（Low-Rank Adaptation）是目前最主流的一种，它把权重更新约束为低秩分解，可训练参数通常只有原模型的 0.1%–1%，显存与存储成本同比下降，且推理时可以「合并回原权重」，不增加延迟。

## 核心做法

### 1. 原理：ΔW = B·A

对一个线性层权重 `W ∈ R^{d×k}`，全参微调学的是 `W + ΔW`。LoRA 假设 `ΔW` 是低秩的，用两个小矩阵相乘近似：

```text
W' = W + (α / r) · B · A
其中 A ∈ R^{r×k}，B ∈ R^{d×r}，r ≪ min(d, k)
```

`A` 用高斯初始化，`B` 初始化为零，因此训练开始时 `ΔW = 0`，模型行为与原模型完全一致，不会一上来就破坏基座能力。前向时相当于在原层旁边并行一条「降维-升维」的旁路，输出相加。

`α/r` 是缩放系数：调大 `α` 等价于放大 LoRA 分支的影响，常见做法是 `α = 2r`，改动 `r` 时保持比例不变。

### 2. 关键参数

| 参数 | 含义 | 经验取值 | 说明 |
|---|---|---|---|
| `r` | 秩，决定容量 | 8 / 16 / 32 / 64 | 任务越复杂、数据越多，`r` 越大；简单风格迁移 8 足够 |
| `lora_alpha` | 缩放系数 | 16 / 32（约 2r） | 与 `r` 联动，改 `r` 时同步调 |
| `lora_dropout` | 旁路 dropout | 0.05 ~ 0.1 | 小数据防过拟合；大数据可设 0 |
| `target_modules` | 加在哪些层 | `q_proj,k_proj,v_proj,o_proj` + MLP 的 `gate_proj,up_proj,down_proj` | 只加 q/v 效果有限，全线性层通常更好 |
| `bias` | 是否训练偏置 | `none` | 一般不动 |
| `task_type` | 任务类型 | `CAUSAL_LM` | 决定包装哪类模型 |

### 3. QLoRA：4bit 基座 + LoRA

QLoRA 把冻结的基座权重量化到 4bit（NF4），前向时反量化到 bf16 计算，梯度只流向 LoRA 旁路。它让 7B 模型可以在单张 12–16GB 显卡上微调，代价是训练速度略慢、精度有轻微损失。

三个要点：`bnb_4bit_quant_type="nf4"`、`bnb_4bit_compute_dtype=torch.bfloat16`、`bnb_4bit_use_double_quant=True`（双重量化进一步省显存）。加载后必须调用 `prepare_model_for_kbit_training`，否则 LayerNorm 等层会以 fp32 参与训练导致显存暴涨。

### 4. 两个变体一句话

- **AdaLoRA**：按重要性动态分配各层秩，把参数预算倾斜给关键层，同等参数量下效果略优。
- **DoRA**：把权重分解为「幅度 + 方向」，LoRA 只更新方向、单独学习幅度，小秩下更接近全参微调。

二者在 `peft` 中均可通过配置开关启用（DoRA 用 `use_dora=True`），以当前版本文档为准。

## 关键参数与配置：显存估算

以 7B 模型、bf16 基座、单条序列 2048 token 估算（含激活值，仅供起步参考，实际随 batch 与序列长度变化）：

| 方案 | 权重 | 可训练参数 | 优化器状态 | 近似总显存 | 典型硬件 |
|---|---|---|---|---|---|
| 全参微调 | 14 GB | 7B | ~84 GB（Adam fp32） | 80 GB+（需分片） | 多卡 A100/H100 |
| LoRA（bf16） | 14 GB | ~20M | <1 GB | 18–24 GB | 单卡 24G |
| QLoRA（4bit） | ~4 GB | ~20M | <1 GB | 8–12 GB | 单卡 12–16G |
| QLoRA + 梯度检查点 | ~4 GB | ~20M | <1 GB | 6–9 GB | 单卡 8–12G |

显存不够时的优先级：先开梯度检查点（省激活、慢约 20%–30%），再降 `max_length`，再降 batch 用梯度累积，最后才上 QLoRA。

## 代码/命令示例

用 `peft` + `transformers` 做 QLoRA 微调（关键片段）：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

name = "Qwen/Qwen2.5-7B-Instruct"
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)

cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, cfg)
model.print_trainable_parameters()   # 典型输出：trainable 0.6% 左右
```

训练超参：LoRA 学习率一般在 1e-4 ~ 3e-4（比全参高一个量级），epoch 2–3，warmup 3%。训练完成后保存的只是适配器：

```python
model.save_pretrained("lora-out")      # 只存 adapter_model.safetensors + 配置
```

合并回完整权重（便于用任何推理引擎加载）：

```python
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
merged = PeftModel.from_pretrained(base, "lora-out").merge_and_unload()
merged.save_pretrained("merged-model")
```

不合并、直接多 LoRA 服务，vLLM 支持一个基座挂多个适配器：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-lora \
  --lora-modules sql=lora-out-sql json=lora-out-json \
  --max-lora-rank 32
```

请求时用 `"model": "sql"` 指定适配器即可，基座权重只驻留一份。

多 LoRA 的组织要点：每个业务一个适配器、命名带业务前缀（`sql`、`json`、`cs-bot`），并在服务层做「用户 → 适配器」的映射；基座升级时，所有适配器都要在新基座上重训，不能直接沿用——层名可能变化，权重维度也可能不同。适配器体积通常只有几十到几百 MB，适合放进模型仓库统一版本管理。

训练量怎么估：经验上每个任务需要「覆盖任务类型的样本数 × 5~10 倍」的总样本量才能稳定收敛；若 500 条高质量样本就能达到目标，说明任务接近基座已有能力，只需「激活」而非「教会」。每 100 步在留出集上评一次，loss 连续 3 次不降就提前停止，比硬跑满 epoch 更省算力。

## 效果与代价

LoRA 在多数指令遵循、风格迁移、格式化任务上能逼近全参微调；在需要大量新知识注入或强推理改变的任务上，明显弱于全参。代价是：`r` 太小时容量不足、学习率没调好会「学不进去」；多 LoRA 服务会带来轻微调度开销；合并后无法再拆分（除非保留适配器）。

另一个隐性代价是**评估口径**：LoRA 训练 loss 下降很快，容易给人「已经学好」的错觉，但适配器可能只学到了表层格式。务必用未参与训练的留出集和真实业务样本做对比，而不是盯着训练曲线。

判断是否训好：对比 LoRA 权重范数是否异常增长（爆炸征兆）、留出集 loss 是否早停、业务测试集胜率是否提升。训练 loss 降到 0.1 以下基本可以判定为背数据。

## 常见坑

- **`target_modules` 选错**：不同模型层名不同（Llama 是 `q_proj`，部分模型是 `query`），选错会报「no target modules found」或只加到了少数层，效果大打折扣。先用 `print(model)` 确认名字。
- **学习率照搬全参**：用 1e-5 训 LoRA 往往几乎不动，应从 2e-4 起调。
- **`α` 与 `r` 脱钩**：只调 `r` 不调 `α`，等于悄悄改变了有效学习率。
- **QLoRA 忘了 `prepare_model_for_kbit_training`**：显存不降反升。
- **合并时精度丢失**：在 4bit 基座上直接合并会引入量化误差，应加载 bf16 基座再合并。
- **同一基座挂多个 LoRA 但 `max-lora-rank` 设小了**：加载失败或截断。
- **忘记保存 tokenizer**：适配器目录里没有 tokenizer，部署时 chat template 对不上。

## 相关条目

- [预训练与监督微调](预训练与监督微调.md)
- [量化与知识蒸馏](量化与知识蒸馏.md)
- [推理优化与vLLM](../推理与部署/推理优化与vLLM.md)
- [PyTorch与训练生态](../../07-工具框架/训练与推理框架/PyTorch与训练生态.md)
- [总目录](../../00-AI知识库总目录.md)
