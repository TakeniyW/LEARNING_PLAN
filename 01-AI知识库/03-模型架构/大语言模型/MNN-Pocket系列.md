# MNN-Pocket系列

> 摘要：介绍阿里巴巴 MNN 团队 2026 年 11 月开源的端侧小模型 MNN-Pocket-0.3B——约 3 亿参数、INT4 部署包 173MB、iPhone 上约 350 token/s，并给出从零开始的 Windows、Linux、macOS、Android 四平台下载与本地部署步骤。　更新：2026-11-24

## 概览

MNN-Pocket-0.3B 是阿里巴巴 MNN 团队（淘宝、天猫技术团队）于 2026 年 11 月 4 日开源的轻量语言模型，采用 Apache-2.0 许可。它不是一个"把大模型裁小"的产物，而是团队提出的"手机应用原生大模型"思路的第一个公开实践：先确定手机应用能接受的资源预算（速度、内存、功耗），再反过来决定参数规模、层数、词表、训练方法和推理引擎。

几个最能说明定位的数字：

| 指标 | 数值 |
|---|---|
| 参数量 | 361.55M（对外称约 300M） |
| 部署体积 | INT4（W4A16）QAT 的 MNN 包 173 MB |
| 解码速度 | iPhone 18 Pro 约 350 token/s；iPad Pro M5（Metal）466 token/s |
| 峰值内存 | iPad Pro M5 上相对基线增加 228 MB（512 token 上下文） |
| 上下文 | 训练 40,960 位置，部署支持 32K |
| 语言 | 中文、英文 |
| 许可 | Apache-2.0 |
| 底座 | Qwen3 系分词器与架构路线 |

把它和同门的 Qwen3-0.6B 放在一起，体积少约 49%，峰值内存增量少约 47%，解码速度快约 1.63 倍。这意味着它可以被塞进 App 安装包、烧进嵌入式设备，或在树莓派一类的小板子上常驻。

MNN-Pocket 不是一个单文件，而是一个家族，按训练阶段和部署格式分成多个仓库入口：

| 版本 | 用途 | 什么时候下 |
|---|---|---|
| `-Base` | 预训练底座，供继续预训练 | 要做领域继续预训练 |
| `-SFT` | 监督微调检查点，研究中间态 | 做消融实验 |
| `MNN-Pocket-0.3B` | 通用指令微调版（BF16 safetensors） | 用 Transformers 验证或微调 |
| `-GGUF` | llama.cpp 格式，F16 / Q8_0 / Q4_1 | 桌面用 llama.cpp、LM Studio |
| `-MNN` | INT4 W4A16 QAT 的端侧构建 | 手机、嵌入式、追求 173MB |
| `-Dec` | 非自回归决策模型，LoRA + pointer head | 分类、候选打分类任务 |

容易下错的有两处。第一，GGUF 仓库里只有 Q4_1 来自 QAT 检查点，Q8_0 和 F16 来自 BF16 检查点；想要"小体积且不掉点"，应选 Q4_1。第二，`-MNN` 是编译后的端侧格式，不能喂给 Transformers；原始 safetensors 也不能直接喂给 MNN，两条路要用不同文件。

## 发展脉络

MNN（Mobile Neural Network）本身是阿里 2019 年开源的轻量深度学习推理框架，已集成进淘宝、天猫、优酷、钉钉、闲鱼等 30 多个 App，覆盖直播、短视频、搜索推荐、拍立淘等 70 多个场景，GitHub Star 约 1.6 万。围绕大模型，团队在 MNN 之上扩展出 MNN-LLM，支持 200 多款模型的导出与推理，累计下载超过百万次。

端侧大模型此前已有 1B、4B、27B 稠密模型，以及总参数约 30B、激活约 3B 的 MoE 模型。但对淘宝这类高频应用来说，模型必须和业务共享算力、内存与带宽，还要在持续调用下控制时延、功耗和温升。MNN 团队因此把目标写成四条硬约束：

- 速度：指定设备与上下文下，解码吞吐超过 200 token/s；
- 内存：指定测试条件下峰值内存低于 300 MB；
- 功耗：典型负载下单次推理增量能耗不超过参考电池能量的万分之一，即 100 次推理耗电不超过 1%；
- 能力：在指定业务场景上达到 8B 级模型的效果，重点强化指令遵循。

时间线可以概括为：

| 时间 | 事件 |
|---|---|
| 2019 | MNN 开源，成为阿里端侧推理基础设施 |
| 2023—2025 | MNN-LLM 逐步支持主流开源模型，MNN Chat App 发布，覆盖 Android / iOS |
| 2026-11-04 | 开源 MNN-Pocket-0.3B，含 Base、SFT、指令版、GGUF、MNN、Dec 多个入口 |
| 2026-11 | 发布技术报告（arXiv 2611.12311），公开架构、训练与评测细节 |

这次发布的意义不只是一个模型，而是演示了一条可复用的方法：多教师蒸馏压规模、QAT 压精度损失、专用推理栈压内存、再按设备形态出多种格式。这条路径可以套到其他尺寸的模型上。

## 架构要点

MNN-Pocket-0.3B 是 decoder-only 的稠密 Transformer，架构参数如下：

| 项目 | 数值 |
|---|---|
| 参数量 | 361.55M（标注约 300M） |
| 层数 | 28 |
| 隐藏维度 | 896 |
| 注意力 | 14 个查询头，GQA 2 个 KV 头，head_dim 64 |
| FFN 中间维度 | 2560（SiLU） |
| 位置数 | 40,960（部署按 32K 使用） |
| 词表 | 65,536 |
| Embedding | 输入输出 tied |
| 原生精度 | bfloat16 |
| 端侧精度 | INT4 W4A16（block 64，MNN 构建） |

有三处设计值得单独说明：

- **GQA 只保留 2 个 KV 头。** 14 个查询头对 2 个 KV 头，压缩比 7:1。KV Cache 直接决定长上下文的内存占用，32K 上下文下这一项省下的内存很可观。
- **28 层、896 维，是"窄而深"的配置。** 同参数量下宽而浅的模型并行度更高、推理更快，窄而深的模型表达力更强。团队测试发现从 16 层加到 28 层能力提升明显，继续加到 36 层评测均分不再提高，解码吞吐却从 355 token/s 降到 323 token/s，最终停在 28 层。
- **词表从约 151K 精简到 64K，缩减约 57%。** 词嵌入和输出投影在 0.3B 模型里占比很高，裁剪时用覆盖中英文、代码、数学和指令格式的语料筛选词条，并保留特殊 Token、字节回退 Token 与必要的 BPE 合并依赖，避免序列变长抵消收益。

端侧体积和速度不只靠模型结构，还靠模型与引擎协同：

- **W4A16 量化**：权重 4 bit、激活 16 bit。激活值动态范围随输入变化，压到 4 bit 掉点明显；权重是静态的，可以精细校准。
- **block 64 分组量化**：每 64 个权重一组，各自一个缩放因子，在精度和元数据开销之间取平衡。
- **QAT（量化感知训练）**：训练时就让模型知道最终会被压成 4 bit，权重分布主动适应约束，因此 INT4 版本只比 BF16 掉 0.41 分。
- **MNN 引擎优化**：CPU 侧针对 Arm 点积与矩阵指令定制低比特内核，GPU 侧按架构优化缓存访问、计算分块和线程配置，另有高通 Hexagon 专用后端；通过 QKV、FFN 算子融合、GPU 命令复用、KV Cache 量化、mmap 按需加载和低内存模式降低访存与调度开销。
- **投机解码**：支持一次提 8 个候选 Token 的草稿配置，并有专用 GPU 内核。

部署产物是标准的 MNN LLM 模型目录，常见文件包括：

```text
MNN-Pocket-0.3B-MNN/
├── config.json          # 运行时配置：后端、线程、采样参数
├── llm.mnn              # 计算图
├── llm.mnn.weight       # 量化权重
├── llm_config.json      # 模型结构配置
└── tokenizer.mtok       # 分词器
```

## 训练与数据

MNN-Pocket-0.3B 的训练可以拆成四段：多阶段预训练、SFT 迭代、多教师蒸馏、量化感知训练。

**预训练。** 数据按领域、文本形式、知识密度、难度、质量五个维度标注分级：质量分 Q1—Q3，知识密度分 D1—D3，难度分 H1—H3，再组合成分桶，通过候选配方试验调整各阶段采样比例。整个预训练约 4.1T token、四个阶段：建立语言与知识基础，强化中文、数学与代码，用高质量数据退火巩固，最后把上下文扩展到 32K。

**SFT。** 构建约 316 万条样本，覆盖知识问答、数学、编程、中文任务与开放式生成，并配套一个"SFT Loop Engine"闭环：训练、评测、失败归因、分配数据配额、合成与筛查、再训练。合成环节不直接读取原始评测题，并做去重和泄漏检查。

**多教师 On-Policy 蒸馏（MOPD）。** 数学、代码、知识、指令遵循各有优化目标，直接混合训练会互相干扰。团队用四条经过领域强化学习优化的教师路线，按样本领域选择教师共同监督一个 0.3B 学生模型。关键在于 On-Policy：学生先生成，教师读取学生实际产生的上下文再给 Token 分布监督。这一步把 11 项评测平均分从 35.79 提升到 50.00。

**QAT。** 通过 Self-OPD 与量化感知训练，让 W4A16 学生模型在自身生成的上下文上对齐冻结的 BF16 模型，把量化损失压到 0.41 分。

| 阶段 | 规模/方法 | 结果 |
|---|---|---|
| 预训练 | 约 4.1T token，四阶段 | 建立中英文、数学、代码基础，支持 32K |
| SFT | 约 316 万条样本 + 闭环迭代 | 学会按指令完成任务 |
| MOPD | 四教师 On-Policy 蒸馏 | 平均分 35.79 → 50.00 |
| QAT | Self-OPD + W4A16 | 平均分 50.00 → 49.59 |

值得一提的是，教师模型只在训练阶段存在，部署时只保留一个 0.3B 学生模型，不增加端侧存储与推理开销。下面两节分别展开量化与蒸馏的具体机制。

## 量化原理：173MB 是怎么算出来的

### 体积账：从 600MB 到 173MB

361.55M 是模型卡给出的参数统计值。一种与 173MB 体积吻合的解释是：这个统计把 tied 的输入嵌入和输出投影算了两遍，文件里实际只存约 303M 个唯一权重。按这个口径，BF16 存权重约 600MB；直接换成 INT4，理论上是 150MB 左右。实际部署包 173MB，多出来的部分是分组量化的缩放因子、零点，以及计算图、分词器和配置。可以把账拆开看：

| 形态 | 权重占用（约） | 说明 |
|---|---|---|
| BF16 原始 | 600MB | 303M 个唯一权重 × 2 字节 |
| INT4 纯权重 | 151MB | 303M × 0.5 字节 |
| 加分组缩放与零点 | 170MB | 每 64 个权重配 16bit scale + 16bit zero，折合 0.5 bit/权重 |
| 加计算图、分词器、配置 | 173MB | 官方公布的部署包体积 |

这里有两个容易混淆的点。第一，模型卡写 361.55M，但输入嵌入和输出投影是 tied 的，文件里只存一份；按 303M 个唯一权重、4.5 bit 有效位宽估算约 170MB，与 173MB 吻合。第二，173MB 不是"纯权重"，把 `llm.mnn`、`llm_config.json`、`tokenizer.mtok` 都算进去了，所以不能拿 361.55M × 0.5 字节直接对账。以上分项是按公开配置推算，官方只给了 173MB 总量。

### 非对称分组量化的数学表达

MNN-Pocket 的权重量化是"非对称、分组、4 bit"。对第 g 组 64 个权重：

```text
s_g = (w_max - w_min) / 15
z_g = round(-w_min / s_g)
q   = clamp(round(w / s_g) + z_g, 0, 15)
ŵ   = (q - z_g) × s_g
```

各符号的含义：

| 符号 | 含义 | 存储 |
|---|---|---|
| `s_g` | 该组的缩放因子 | fp16，每组一个 |
| `z_g` | 零点，把浮点 0 映射到整数域 | fp16 或整数，每组一个 |
| `q` | 量化后的 4 bit 整数 | 每权重 4 bit |
| `ŵ` | 反量化回来的近似权重 | 推理时临时计算，不落盘 |

三个设计选择都有明确理由：

- **非对称而不是对称。** 权重分布并不严格对称，且常有离群值，非对称量化用零点平移量化区间，同样 4 bit 下能覆盖更有效的数值范围；代价是每组多存一个零点。
- **分组而不是逐张量。** 整层共用一个 scale 时，少数大幅值权重会把其他权重压到很粗的格子里；分组后每组独立定标，离群值只影响自己那一组。组越小越准，但元数据越多、访存越碎。
- **64 是折中值。** 每组 64 个权重配 32 bit 元数据，平均只增加 0.5 bit/权重；若用 32，精度略好但元数据翻倍；若用 128 或 256，元数据省了，离群值的影响却会扩散到更多权重。

### 为什么是 W4A16，而不是 W4A8 或 W4A4

W4A16 指权重 4 bit、激活 16 bit。四种常见组合的取舍如下：

| 方案 | 权重/激活位宽 | 权重体积（约） | 主要风险 | 结论 |
|---|---|---|---|---|
| W8A16 | 8 / 16 | 约 320MB | 精度几乎无损，但体积接近翻倍 | 不满足 173MB 目标 |
| W4A16 | 4 / 16 | 173MB | 需要 QAT 兜底 | 最终采用 |
| W4A8 | 4 / 8 | 173MB | 激活动态范围大，需要校准与整数内核 | 收益有限，未采用 |
| W4A4 | 4 / 4 | 173MB | 激活离群值会显著掉点 | 未采用 |

关键在端侧解码的计算特征。batch-one 解码时，每生成一个 Token 都要把全部权重从内存读一遍，性能由内存带宽而非峰值算力决定。权重从 BF16 的 600MB 压到 173MB，单 Token 的权重访存量降到约 29%，这是速度提升的主要来源。反过来，激活量化不改变权重文件大小，只减少激活的搬运与计算量；在解码阶段权重访存占主导，W4A8 的额外收益有限，却要引入激活校准、整数矩阵乘内核和更多精度风险，因此没有采用。

### QAT：把 4 bit 的误差压到 0.41 分

直接对训练好的 BF16 模型做训练后量化（PTQ），300M 级别的模型通常会掉几分。MNN-Pocket 的做法是量化感知训练（QAT），分三步：

1. **PTQ 初始化。** 用非对称 INT4、group 64 把 BF16 权重量化一遍，作为 QAT 的起点。
2. **前向模拟量化，反向直通。** 前向把权重反量化成 BF16 再参与矩阵乘，让模型"感受"到量化误差；反向用直通估计器（STE）把梯度直接传给背后的浮点权重：

```text
前向：ŵ = dequant(quant(w))        # 量化-反量化，数值上等价于加了量化噪声
反向：∂L/∂w ≈ ∂L/∂ŵ                # 跳过 round/clamp 的不可导点
```

3. **Self-OPD 对齐。** 冻结 BF16 模型作教师，让 INT4 学生在自己生成的上下文上做 Top-K reverse KL 对齐（细节见下一节），只更新学生。训练完导出的就是最终的 INT4 权重。

这样做的效果是：BF16 平均分 50.00，INT4 平均分 49.59，只掉 0.41 分；在 C-Eval、IFEval 等科目上 INT4 甚至略高于 BF16，属于量化噪声范围内的正常波动。对 0.3B 模型来说，这个损失已经接近"免费"。

### 推理时怎么算：反量化、低比特内核与 KV Cache

量化只解决存储，真正跑起来还要解决"怎么算得快"：

- **反量化融合。** 不在内存里还原完整 BF16 权重，而是在低比特投影内核里边读边反量化，读完即算，避免额外的中间张量。
- **阶段感知内核。** Prefill 阶段是矩阵-矩阵乘，暴露 Prompt 维度并行性，走 GEMM 友好的路径；Decode 阶段是矩阵-向量乘，受内存带宽约束，走 GEMV 与权重流式加载优化的路径。两者用不同内核，而不是一套内核硬套。
- **算子融合。** QKV 投影、FFN 的 gate/up/down 等相邻算子合并，减少中间结果落盘和 kernel 调度次数。
- **后端特化。** CPU 用 Arm 点积与低比特矩阵指令，GPU 按 Metal / OpenCL 架构调缓存分块与线程配置，另有高通 Hexagon 后端。
- **KV Cache 优化。** MNN 提供 KV Cache 量化与复用。KV Cache 的大小可以按公式估算：

```text
每 Token KV = 2（K 和 V）× 28 层 × 2 个 KV 头 × 64 维 × 2 字节 ≈ 14KB
512 Token   ≈ 7MB
32K Token   ≈ 450MB（BF16，未量化）
```

GQA 只保留 2 个 KV 头，把 32K 上下文的 KV Cache 从"十四个头的 3GB 级"压到 450MB 级；再叠加 KV Cache 量化，才能把长上下文控制在手机可接受的范围。官方公布的 512 Token 下 228MB 峰值增量，主要由 173MB 权重、约 7MB KV 和运行时缓冲构成。需要说明的是，官方没有公开 KV Cache 量化的具体位宽，这里是按公开架构参数做的估算。

## 蒸馏细节：四个教师教一个 0.3B 学生

### 蒸馏在后训练中的位置

后训练是三段式：SFT 教会模型按指令作答；MOPD 把数学、代码、知识、指令遵循四方面能力压进一个 BF16 学生；Self-OPD + QAT 再把 BF16 学生的行为迁移到 INT4 学生。教师只在训练期存在，部署包中只有学生，因此蒸馏不增加端侧体积。

### 为什么用 On-Policy 和 Reverse KL

传统蒸馏让教师在固定轨迹上给监督，学生训练时看到的是"教师走对的路"，推理时却要面对自己走错后的前缀，这就是曝光偏差（exposure bias）。MOPD 改成 On-Policy：学生先自己生成回答，教师读取学生实际产生的前缀，再在每个位置上给出 Token 分布。学生错到哪里，教师就在哪里纠。

损失函数是 GKD 风格的 Top-K reverse KL。对第 t 个位置：

```text
ℓ_t = Σ_{v ∈ V} p_θ,t(v) · log( p_θ,t(v) / q_{d,t}(v) )

L_MOPD(θ) = E_{(x,d)~D} E_{y~p_θ(·|x)} [ (1/|y|) Σ_t ℓ_t ]
```

式中的 `p` 与 `q` 都是只在候选集 V 上重新归一化后的分布。符号含义：

| 符号 | 含义 |
|---|---|
| `V` | 教师在该位置概率最高的 K 个 Token 组成的候选集 |
| `p_θ,t` | 学生分布，在 V 上重新归一化 |
| `q_{d,t}` | 领域 d 的教师分布，同样在 V 上重新归一化 |
| `d` | 样本的领域标签，决定路由到哪个教师 |
| `y ~ p_θ` | 学生自己生成的回答，采样自给定输入 x 的学生分布，是 On-Policy 的来源 |

这里有三层设计意图：

- **Reverse KL 是 mode-seeking 的。** `KL(学生 || 教师)` 会让学生把概率质量集中到教师的高概率模式上；forward KL 是 mode-covering 的，会逼学生覆盖教师分布的整个尾部。对容量只有 0.3B 的学生来说，尾部根本学不动，强行覆盖反而稀释有限容量，所以选 reverse KL。
- **只在 Top-K 上算。** 教师词表有 64K，尾部概率既小又噪声大；取 Top-K 后重归一化，既省算力，又让监督集中在真正重要的候选上。
- **分布监督比策略梯度稳。** 策略梯度只用采样到的那个 Token 的 log 概率差作优势，方差大；分布匹配对 K 个候选同时给信号，方差更低，训练更稳。

技术报告没有公开 K 的取值、蒸馏温度和损失插值系数，也没有给出 MOPD 单独的学习率，这部分无法精确复现。

### 四个教师与路由

MOPD 的四条教师路线分别经过领域强化学习优化，按样本的领域标签路由：

| 教师 | 强化的能力 | 对应的评测 |
|---|---|---|
| 数学教师 | 算术、应用题、多步推导 | GSM8K、MGSM-zh、MATH500 |
| 代码教师 | 函数级代码生成与补全 | HumanEval、MBPP |
| 知识教师 | 中英文事实性知识 | C-Eval、CMMLU、MMLU-Redux |
| 指令遵循教师 | 格式约束、条件满足 | IFEval、IFEval-zh |

如果把这些目标混在一个教师里，数学的"逐步推导"和指令遵循的"严格格式"会互相打架；拆成四个教师、按领域路由，每个教师只在自己擅长的分布上给监督，学生再把这些能力合并。这就是 MOPD 相比单教师蒸馏的主要增益来源。

训练循环可以简化成下面这样：

```text
for (x, d) in 训练集:
    y = 学生.generate(x)                 # On-Policy 采样
    with no_grad:
        q = 教师[d].topk_logits(x, y, K) # 教师读取学生的前缀
    p = 学生.logits(x, y)
    loss = mean_t RKL(p_t[V], q_t[V])    # 只在 Top-K 上算 reverse KL
    更新(学生)                            # 教师全程冻结
```

### MOPD 的收益

11 项基准平均分从 35.79 提升到 50.00，提升 14.21 分；11 项里 10 项提升、1 项持平。提升最大的是中文数学、中文指令遵循和数学推理，正是四个教师各自强化的方向。这也解释了为什么一个小模型能在 IFEval-zh 上拿到 74.59，超过不少 0.5B 级模型。

### Self-OPD：从 BF16 到 INT4 的最后一步

MOPD 结束后，BF16 学生的能力已经定型。接下来要解决的是"压成 4 bit 后别掉太多"，做法是 Self-OPD：

1. 把 MOPD 后的 BF16 学生冻结，作为 self-teacher；
2. 用 PTQ 初始化一个 INT4 学生（非对称 INT4、group 64、W4A16）；
3. 让 INT4 学生自己生成回答，BF16 教师在同样的前缀上给 Top-K 分布；
4. 用和 MOPD 相同的 reverse KL 对齐，只更新 INT4 学生；
5. 导出最终的 INT4 权重，教师丢弃。

和 MOPD 的区别在于：MOPD 是"多教师、跨能力"，解决的是能力从哪来；Self-OPD 是"单教师、同架构"，解决的是量化误差。因为教师和学生共享分词器、架构和大部分行为，两者的分布差距主要来自数值精度，reverse KL 的 mode-seeking 特性恰好适合"保住主要行为、不被量化噪声带偏"。

工程上还有两个细节：token embedding 和 LM head 是 tied 的，量化时共享同一份量化权重，避免存两份；QAT 阶段只更新学生，教师始终冻结，显存主要花在教师前向与学生反向。最终效果是 50.00 → 49.59，量化损失 0.41 分。

### 复现边界

- 四个教师模型没有随发布提供，MOPD 无法逐比特复现；可以用 Qwen、DeepSeek 等开源模型做领域教师，按同样流程近似。
- Top-K 的 K、蒸馏温度、各领域损失权重在报告正文中没有公开，需要自行调参。
- QAT 的数据量、学习率、训练步数未单独披露，只能从"在 student rollout 上做 on-policy 对齐"这一描述推断流程。
- 如果只是想把现成模型跑起来，不需要复现蒸馏；直接用官方 INT4 包即可。只有要做领域继续训练或换量化配置时，才需要走 `llmexport` 自行导出并重新做 QAT。

## 能力与评测

技术报告用 11 项中英基准做平均，MNN-Pocket-0.3B 得 50.00，INT4 版本 49.59。下表选取几个有代表性的对比对象（同表完整数据见模型卡）：

| 基准 | MNN-Pocket-0.3B | INT4 | Gemma-3-270M | MiniCPM4-0.5B | Qwen3-0.6B |
|---|---|---|---|---|---|
| 平均 | 50.00 | 49.59 | 6.42 | 46.81 | 44.28 |
| C-Eval | 38.86 | 40.27 | 6.84 | 67.98 | 44.06 |
| CMMLU | 40.11 | 39.65 | 4.94 | 66.04 | 44.50 |
| MMLU-Redux | 44.00 | 43.40 | 13.58 | 52.85 | 51.63 |
| BBH | 47.38 | 46.63 | 8.09 | 47.61 | 41.94 |
| IFEval | 73.20 | 74.12 | 20.15 | 52.13 | 56.93 |
| IFEval-zh | 74.59 | 72.49 | 17.02 | 30.30 | 50.35 |
| GSM8K | 54.36 | 52.84 | 0.00 | 42.46 | 45.49 |
| MGSM-zh | 51.20 | 48.80 | 0.00 | 37.60 | 40.00 |
| MATH500 | 35.40 | 35.40 | 0.00 | 23.00 | 45.20 |
| HumanEval | 53.66 | 53.66 | 0.00 | 48.17 | 36.59 |
| MBPP | 37.20 | 38.20 | 0.00 | 46.80 | 30.40 |

读这张表要注意三点。第一，平均分口径是 11 项混合平均，模型卡没有逐项给出权重，跨厂商数字不宜直接横比。第二，它的强项是指令遵循（IFEval 73.20 / IFEval-zh 74.59）和中文数学、代码，知识密集型任务（C-Eval、CMMLU）明显弱于更大的模型。第三，INT4 与 BF16 的差距只有 0.41 分，说明量化版本可以放心作为交付版本。

端侧速度（512 token 上下文，INT4）：

| 设备 | 后端 | Prefill（token/s） | Decode（token/s） |
|---|---|---|---|
| iPad Pro M5 | Metal | 8,721 | 466 |
| iPad Pro M5 | CPU | 2,228 | 231 |
| 骁龙 8 Gen 5 | OpenCL | 3,403 | 138 |
| 骁龙 8 Gen 5 | CPU | 930 | 251 |
| iPhone 18 Pro | MNN | 未披露 | 约 350 |

官方还给出能耗数据：一加 13（骁龙 8 至尊版）、CPU 4 线程、输入 1024 输出 128 的负载下，平均增量能耗约 2.7 J/轮，按 6000mAh 电池计算，100 次任务累计约占电量 0.3%。

能力边界官方写得很直白：与所有十亿参数以下的模型一样，不建议用于推理密集型任务，例如高等数学和长程代码生成。

## 优缺点

**优点：**

- 部署体积小，173MB 可以随 App 分发，下载与更新成本低；
- 解码速度快，旗舰机上接近云端服务的流畅度；
- 峰值内存低，给业务页面、图片、视频留出空间；
- 完全离线，数据不出设备，无调用成本；
- QAT 把量化损失压到 0.41 分，交付版本与训练版本能力基本一致；
- Apache-2.0，可商用；同时提供 Transformers、llama.cpp、MNN 三种格式，适配面广；
- 开源了 Base、SFT 检查点，方便研究者做继续训练与消融。

**缺点与限制：**

- 能力上限明确，知识密集与复杂推理弱于 0.5B—0.6B 的模型；
- 只重点支持中文和英文，其他语言分词效率低；
- 部署上下文上限 32K，不是训练时的 40,960；
- 466 token/s 是 iPad Pro M5 的旗舰数据，中端机差距明显；
- 发布较新，第三方教程、量化变体和社区工具仍在积累；
- Dec 版本的评测数据、候选集构造方式与 DFlash2 接受率未公开，实际收益需自行验证；
- 纯端侧不等于零维护，模型分发、版本升级、设备发热降频都要在工程上处理。

## 适用场景

官方给出的三个方向是端侧助手、数据抽取、轻量 agentic pipeline。结合实际能力，可以落到这些任务：

| 场景 | 说明 |
|---|---|
| App 内离线助手 | 设备上的轻量对话、指令响应、帮助中心问答 |
| 结构化抽取 | 从评论、工单、聊天记录中抽字段，要求忠实原文、格式稳定 |
| 文本分类与候选排序 | 意图识别、标签判断、候选打分，可用 Dec 版本一次前向完成 |
| 电商评论观点挖掘 | 输出属性词、观点词、类别、情感极性 |
| 端侧预处理 | 在把请求发往云端大模型前，先做意图判断、改写、脱敏 |
| 嵌入式与 IoT | 树莓派、智能眼镜、车机等内存受限设备 |

不适合：高等数学、复杂代码生成、长程多步规划、知识密集型问答。合理架构是"端侧小模型 + 云端大模型"混合：高频、低延迟、隐私敏感的任务放端侧，复杂任务再上云。

## 相关条目

- [Qwen系列](Qwen系列.md)：MNN-Pocket 采用 Qwen3 系分词器与架构路线，可对照阅读尺寸谱系与 GQA 设计。
- [量化与知识蒸馏](../../04-方法技术/训练与微调/量化与知识蒸馏.md)：W4A16、QAT、多教师蒸馏的原理。
- [KV Cache与投机解码](../../04-方法技术/推理与部署/KV-Cache与投机解码.md)：GQA 与 8-draft 投机解码的内存和速度机制。
- [推理优化与vLLM](../../04-方法技术/推理与部署/推理优化与vLLM.md)：服务端的 Prefill/Decode 指标口径，便于与端侧数据对照。
- [私有化部署与运维](../../04-方法技术/工程实践与运维/私有化部署与运维.md)：把端侧模型纳入交付与运维体系时参考。
- [术语-推理与部署](../../01-术语/术语-推理与部署.md)：Token、量化、投机解码等词条。

## 开源获取与本地部署

下面按"先选路线、再下载、再分平台操作"的顺序写，命令可以直接复制。四平台的部署都给出两条路线：llama.cpp（不用编译，最适合零基础）和 MNN 原生（体积最小、速度最快，需要编译）。

### 第 0 步：先做三个决定

**决定一：跑在哪里。**

| 目标 | 推荐路线 | 原因 |
|---|---|---|
| Windows / Linux / macOS 桌面，想最快跑起来 | llama.cpp + GGUF | 有预编译包，解压即用 |
| Windows / Linux / macOS，追求 173MB 和最快速度 | MNN 原生 + `-MNN` | 官方引擎，低内存模式，算子融合 |
| Android 手机，零基础 | MNN Chat App | 装 APK，App 内下载模型 |
| Android 手机，要自己控制模型文件 | MNN Chat + adb 导入 | 不依赖模型市场 |
| 嵌入式 / 树莓派 | MNN 原生 | 可交叉编译，体积小 |

**决定二：下哪个包。** 桌面用 llama.cpp 就下 GGUF 的 Q4_1；手机和 MNN 原生就下 `MNN-Pocket-0.3B-MNN`；要微调或验证输出就下原始 safetensors。

**决定三：准备什么。**

- 磁盘：至少 2GB 空闲（模型 + 工具链）；
- 内存：桌面建议 8GB 以上，手机 6GB 以上、8GB 更稳；
- 软件：桌面装 Git（可选）、Python 3.10+（只在用 ModelScope 命令行下载或自行导出时需要）；
- 手机：建议 Android 10 以上、近两年的中高端机型。

### 第 1 步：下载模型

模型同时发布在 ModelScope 与 Hugging Face，国内访问 ModelScope 更稳定。入口：

- ModelScope 集合：`https://modelscope.cn/collections/MNN/MNN-Pocket-03B`
- ModelScope 指令版：`https://modelscope.cn/models/MNN/MNN-Pocket-0.3B`
- ModelScope 端侧版：`https://modelscope.cn/models/MNN/MNN-Pocket-0.3B-MNN`
- Hugging Face：`https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B`

**方式 A：网页下载（最简单）。** 打开上面的模型页，进入"文件"标签，逐个下载。`-MNN` 仓库下载后约 173—174MB，需要保持目录结构完整。

**方式 B：git + Git LFS（推荐，能一次拿全）。**

```bash
# 安装 Git LFS（只需一次）
git lfs install

# 下载端侧 INT4 版本
git clone https://modelscope.cn/models/MNN/MNN-Pocket-0.3B-MNN.git

# 如果需要原始 BF16 权重（约 600MB 级）
git clone https://modelscope.cn/models/MNN/MNN-Pocket-0.3B.git
```

克隆后务必检查文件大小。如果只有几 KB，说明 LFS 没有生效，文件是空的指针文件，需要重新执行 `git lfs pull`。

**方式 C：ModelScope 命令行（支持断点续传）。**

```bash
python -m pip install -U modelscope
modelscope download --model MNN/MNN-Pocket-0.3B-MNN --local_dir ./MNN-Pocket-0.3B-MNN
```

**方式 D：GGUF（给 llama.cpp 用）。** 从 `https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-GGUF` 或 ModelScope 对应仓库下载，选择文件名带 `Q4_1` 的那个（约 200MB 级）。不要选 Q8_0 或 F16，它们来自 BF16 检查点，享受不到 QAT 的收益。

下载完成后核对目录。MNN 格式应包含 `config.json`、`llm.mnn`、`llm.mnn.weight`、`llm_config.json`、`tokenizer.mtok` 等文件；GGUF 只有一个 `.gguf` 文件。

### 第 2 步：Windows 部署

#### 路线 A：llama.cpp（零基础推荐，不用编译）

1. 打开 `https://github.com/ggml-org/llama.cpp/releases`，在最新 Release 的 Assets 里选择：
   - 没有独立显卡：文件名含 `win-cpu-x64` 的压缩包；
   - NVIDIA 显卡：文件名含 `win-cuda` 的压缩包（需要较新的显卡驱动）。
2. 解压到一个短路径，例如 `D:\llama`（避免中文和空格路径）。
3. 把下载好的 `MNN-Pocket-0.3B-Q4_1.gguf` 放到 `D:\models`。
4. 在开始菜单搜索 PowerShell 并打开，执行：

```powershell
cd D:\llama
.\llama-cli.exe -m D:\models\MNN-Pocket-0.3B-Q4_1.gguf -cnv -ngl 99 -c 8192
```

参数含义：`-m` 指定模型文件；`-cnv` 进入对话模式并自动套用模型内置的聊天模板；`-ngl 99` 表示所有层都交给 GPU（没有 GPU 时该参数不生效，可删掉）；`-c 8192` 是上下文长度，内存紧张时改成 4096。

5. 看到加载日志结束后出现 `>` 提示符，输入中文问题回车即可。输入 `/exit` 退出。

如果想在浏览器里用图形界面，改用服务模式：

```powershell
.\llama-server.exe -m D:\models\MNN-Pocket-0.3B-Q4_1.gguf --port 8080 -c 8192
```

然后浏览器打开 `http://127.0.0.1:8080`。这个服务同时兼容 OpenAI 接口，其他客户端可以把 Base URL 填成 `http://127.0.0.1:8080/v1`，API Key 随便填一个非空字符串。

#### 路线 B：MNN 原生（173MB，最快，需要编译）

1. 安装 Git for Windows，以及 Visual Studio 2022 社区版（安装时勾选"使用 C++ 的桌面开发"）。VS 会自带 CMake 和 Ninja。
2. 在开始菜单打开"x64 Native Tools Command Prompt for VS 2022"（必须是这个命令行，普通 cmd 找不到编译器）。
3. 执行下面的命令。如果提示找不到 `ninja`，先下载 ninja.exe 放进 PATH，或直接跳到本节的"Visual Studio 工程方式"：

```bat
git clone https://github.com/alibaba/MNN.git
cd MNN
mkdir build
cd build
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
ninja
```

三个开关都有用：`MNN_BUILD_LLM` 决定是否生成 `llm_demo`；`MNN_LOW_MEMORY` 开启低内存模式，权重按需加载；`MNN_SUPPORT_TRANSFORMER_FUSE` 开启 Transformer 算子融合，否则推理会慢一截。

4. 编译完成后，`build` 目录下会有 `llm_demo.exe`（以及 `MNN.dll` 等动态库）。运行：

```bat
cd build
.\llm_demo.exe D:\models\MNN-Pocket-0.3B-MNN\config.json
```

注意第一个参数是 `config.json` 的完整路径，不是模型目录；传目录会报错。

5. 如果不想用 Ninja，也可以让 CMake 生成 Visual Studio 工程：

```bat
cmake .. -G "Visual Studio 17 2022" -A x64 -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
```

然后用 Visual Studio 打开 `build\MNN.sln`，把配置切到 Release / x64，只编译 `llm_demo` 目标。生成的可执行文件在 `build\Release\llm_demo.exe`，运行时需要把 `MNN.dll` 等库放在同一目录。

#### 路线 C：图形界面（可选）

不想碰命令行，可以用 LM Studio 加载 GGUF：安装后选择本地模型文件，调到 CPU 或 GPU 推理即可。它适合试玩，不适合当作最终交付形态。

### 第 3 步：Linux 部署

以下命令以 Ubuntu / Debian 为例，其他发行版把 `apt` 换成对应包管理器。

#### 路线 A：llama.cpp

最快的方式是下载官方预编译包：在 llama.cpp 的 Release 页面选择文件名含 `ubuntu-x64` 的压缩包，解压后直接运行。想用最新代码则从源码编译：

```bash
sudo apt update
sudo apt install -y build-essential cmake git libcurl4-openssl-dev

git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_NATIVE=ON
cmake --build build -j

./build/bin/llama-cli -m /path/to/MNN-Pocket-0.3B-Q4_1.gguf -cnv -ngl 99 -c 8192
```

服务模式：

```bash
./build/bin/llama-server -m /path/to/MNN-Pocket-0.3B-Q4_1.gguf --host 0.0.0.0 --port 8080 -c 8192
```

#### 路线 B：MNN 原生

```bash
sudo apt update
sudo apt install -y build-essential cmake git

git clone https://github.com/alibaba/MNN.git
cd MNN
mkdir build && cd build
cmake .. -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
make -j$(nproc)
```

如果 CPU 支持 AVX512，可加 `-DMNN_AVX512=ON`（需要 GCC 9 以上）；有 NVIDIA 显卡可加 `-DMNN_CUDA=ON`；有 OpenCL 设备可加 `-DMNN_OPENCL=ON`。编译完成后：

```bash
./llm_demo /path/to/MNN-Pocket-0.3B-MNN/config.json
```

交互式对话直接在上面回车输入；也可以准备一个 `prompt.txt`，用 `./llm_demo config.json prompt.txt` 做批量推理。想测不同后端和线程数的性能，用同一目录下的 `llm_bench`。

在树莓派等 ARM 板子上，直接把源码拷过去按同样步骤编译即可。173MB 的模型常驻内存对 4GB 板子压力不大，但解码速度取决于具体芯片，不要拿旗舰手机的数据做预期。

### 第 4 步：macOS 部署

#### 路线 A：llama.cpp（最省事）

```bash
# 先装 Homebrew（已装可跳过），再装 llama.cpp
brew install llama.cpp

llama-cli -m /path/to/MNN-Pocket-0.3B-Q4_1.gguf -cnv -ngl 99 -c 8192
```

Apple Silicon 上 `-ngl 99` 会走 Metal，统一内存越大越宽松。服务模式用 `llama-server -m ... --port 8080`。

#### 路线 B：MNN 原生

```bash
xcode-select --install        # 安装命令行工具
brew install cmake

git clone https://github.com/alibaba/MNN.git
cd MNN
mkdir build && cd build
cmake .. -DMNN_BUILD_LLM=ON -DMNN_METAL=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON -DCMAKE_OSX_ARCHITECTURES=arm64
make -j8

./llm_demo /path/to/MNN-Pocket-0.3B-MNN/config.json
```

Apple Silicon 必须显式指定 `-DCMAKE_OSX_ARCHITECTURES=arm64`，否则可能编出 x86_64 版本，在 M 系列上要通过 Rosetta 运行，速度大打折扣。想让推理走 GPU，把模型目录里 `config.json` 的 `backend_type` 改成 `metal`。

从网上下载的可执行文件如果被系统拦截，执行 `xattr -dr com.apple.quarantine /path/to/文件` 解除隔离后再运行。

#### 路线 C：图形界面（可选）

`llama-server` 起来后，用 Chatbox、LM Studio 等支持 OpenAI 兼容接口的客户端连接 `http://127.0.0.1:8080/v1` 即可。MNN Chat 官方目前只有 Android 和 iOS 版本，没有 macOS 桌面版，macOS 想用官方 App 只能在 iOS 模拟器里跑，不推荐。

### 第 5 步：Android 部署

#### 路线 A：装 MNN Chat App（零基础推荐）

1. 下载 APK：`https://meta.alicdn.com/data/mnn/apks/mnn_chat_0_8_3.apk`，或在 Google Play 搜索 MNN Chat（包名 `com.alibaba.mnnllm.android.release`）。
2. 在手机上允许"安装未知来源应用"，完成安装。
3. 打开 App，进入模型列表 / 模型市场，搜索 `MNN-Pocket`。找到 0.3B 条目后下载，建议用 Wi-Fi，文件约 173MB。
4. 下载完成后进入聊天页。在设置里可以调整后端（CPU / OpenCL）、线程数（一般 4—6）、采样参数。
5. 输入一句中文测试，例如"用三句话介绍杭州"。

说明：模型市场里的条目会随版本更新，若当前版本搜不到 MNN-Pocket，用下面的路线 B 手动导入。

#### 路线 B：手动导入本地模型（不依赖模型市场）

1. 在电脑上下载 `MNN-Pocket-0.3B-MNN` 整个文件夹，确认文件齐全。
2. 手机打开"开发者选项"和"USB 调试"（设置 → 关于手机 → 连续点击版本号 7 次，再回到系统设置开启）。
3. 数据线连接电脑。电脑安装 adb（Windows 可下载 platform-tools 压缩包并加入 PATH；macOS/Linux 可用 `brew install android-platform-tools` 或 `apt install adb`）。
4. 在电脑终端执行：

```bash
adb devices
# 手机上会弹出授权提示，点"允许"

adb shell mkdir -p /data/local/tmp/mnn_models
adb push MNN-Pocket-0.3B-MNN /data/local/tmp/mnn_models/
```

5. 回到 App，使用"添加本地模型 / Add Local Model"，选择刚推送的目录。不同版本的入口文字和扫描路径可能不同，以 App 内提示为准。

#### 路线 C：从源码构建 App（进阶，零基础可跳过）

需要 Android Studio、NDK（版本与 `app/build.gradle` 保持一致，当前为 `27.2.12479018`）和 `ANDROID_NDK` 环境变量。

```bash
git clone https://github.com/alibaba/MNN.git
cd MNN/project/android
mkdir build_64 && cd build_64
../build_64.sh "-DMNN_LOW_MEMORY=true -DMNN_CPU_WEIGHT_DEQUANT_GEMM=true -DMNN_BUILD_LLM=true -DMNN_SUPPORT_TRANSFORMER_FUSE=true -DMNN_ARM82=true -DMNN_USE_LOGCAT=true -DMNN_OPENCL=true -DLLM_SUPPORT_VISION=true -DMNN_BUILD_OPENCV=true -DMNN_IMGCODECS=true -DLLM_SUPPORT_AUDIO=true -DMNN_BUILD_AUDIO=true -DMNN_BUILD_DIFFUSION=ON -DMNN_SEP_BUILD=OFF -DCMAKE_SHARED_LINKER_FLAGS='-Wl,-z,max-page-size=16384' -DCMAKE_INSTALL_PREFIX=."
make install

cd ../../../apps/Android/MnnLlmChat
./installDebug.sh
```

#### 路线 D：纯命令行跑（进阶）

用 NDK 编译出 Android 版 `llm_demo` 与动态库后，按下面的方式推到设备运行：

```bash
# 把编译产物 libMNN.so、llm_demo 及同目录依赖的 .so 一起推入
adb push libMNN.so llm_demo /data/local/tmp/MNN/
adb push MNN-Pocket-0.3B-MNN /data/local/tmp/MNN/

adb shell 'cd /data/local/tmp/MNN && export LD_LIBRARY_PATH=.:$LD_LIBRARY_PATH && ./llm_demo MNN-Pocket-0.3B-MNN/config.json'
```

#### Android 上的性能提示

- 旗舰芯片和中端芯片差距很大，350 token/s 是 iPhone 18 Pro 的数据，中端安卓机可能只有几十 token/s；
- 部分机型 OpenCL 后端比 CPU 快，部分机型相反，建议在设置里各试一次；
- 手机发热会触发降频，长时间连续推理速度会下降，这是正常现象；
- 上下文开太大（例如 32K）会显著增加内存占用，日常 4K—8K 足够。

### 第 6 步：第一次跑通怎么验证

无论哪条路线，第一次运行建议按这个顺序检查：

1. 启动时日志里出现模型加载完成、后端类型、线程数；
2. 输入"你好，请用一句话介绍你自己"，能在几秒内开始输出中文；
3. 输出内容通顺、不重复、不胡言乱语；
4. 多轮追问一句"刚才你说了什么"，能延续上下文（需要开启 KV Cache 复用，MNN 的 `config.json` 里 `reuse_kv` 设为 `true`）。

采样参数建议与官方示例一致：`temperature=0.8`、`top_p=0.8`、`top_k=20`。做数据抽取这类确定性任务时关掉随机采样（`do_sample=False`，或把 temperature 调到接近 0）。

### 第 7 步：常见问题排查

| 现象 | 最可能的原因 | 处理办法 |
|---|---|---|
| 找不到 `llm_demo` | 没有开 `-DMNN_BUILD_LLM=ON` | 重新 cmake，确认开关，再编译 |
| 传入模型目录报错 | 第一个参数必须是 `config.json` 路径 | 补全文件名 |
| 峰值内存很高 | 没有开 `-DMNN_LOW_MEMORY=ON` | 重新编译 |
| 推理明显偏慢 | 没有开 `-DMNN_SUPPORT_TRANSFORMER_FUSE=ON` | 重新编译并对比耗时 |
| Windows 双击 exe 闪退 | 缺少 `MNN.dll` 或 VC++ 运行库 | 把 dll 放到 exe 同目录，安装 VC++ 运行库 |
| Transformers 报模型类型不支持 | 误用了 `-MNN` 版本 | 换成原始 safetensors |
| 回答质量差、格式乱 | 聊天模板没套对 | 用 `apply_chat_template`，不要手拼 ChatML |
| GGUF 效果不如预期 | 选了 Q8_0 / F16 | 换 Q4_1 |
| 长文本被截断 | 超过 32K 上限 | 缩短输入，部署上限不是 40,960 |
| 中端机吞吐远低于 466 token/s | 那是 iPad Pro M5 的数据 | 按自己设备实测，降低上下文 |
| `git clone` 后模型只有几 KB | Git LFS 没装或没拉取 | 执行 `git lfs install` 后 `git lfs pull` |
| macOS 提示无法验证开发者 | 二进制被隔离 | `xattr -dr com.apple.quarantine 文件` |
| 手机 App 搜不到模型 | 版本模型市场未收录 | 用 adb 导入本地模型 |
| `adb devices` 看不到设备 | 未授权或驱动缺失 | 手机上点允许，Windows 安装厂商驱动 |

### 第 8 步：许可与合规

模型采用 Apache-2.0 许可，允许商用与修改，但分发时需要保留许可证与版权声明。需要注意：

- Apache-2.0 不等于免除内容责任，生成内容仍要符合所在地区的法律法规与平台规则；
- 离线运行只解决数据不出设备的问题，不解决生成内容合规问题，涉及医疗、金融、未成年人等场景仍需人工审核与风控；
- 若把模型打进 App 分发，应同步更新隐私政策，说明本地推理与数据流向；
- 模型卡明确不建议用于高等数学、长程代码生成等推理密集型任务，选型时不要超出能力边界。

## 参考来源

- 微信公众号文章（本次任务原文）：`https://mp.weixin.qq.com/s/t7eo6L5czdsJ_mWC8Jo6Zg`
- MNN 开源仓库（含发布公告与编译说明）：`https://github.com/alibaba/MNN`
- MNN 文档（LLM 部署、主库编译、预转换模型下载）：`https://mnn-docs.readthedocs.io/en/latest/`
- ModelScope 模型集合：`https://modelscope.cn/collections/MNN/MNN-Pocket-03B`
- ModelScope 端侧版本：`https://modelscope.cn/models/MNN/MNN-Pocket-0.3B-MNN`
- Hugging Face 模型卡：`https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B`
- 技术报告：`https://arxiv.org/pdf/2611.12311`
- MNN Chat Android 说明与版本下载：`https://github.com/alibaba/MNN/tree/master/apps/Android/MnnLlmChat`
- 三平台部署路径解析（第三方整理，含完整命令与排查表）：`https://bbs.huaweicloud.com/blogs/7c33ccb6d2c14780abe38c6346913001`
- 官方发布报道（量子位转载）：`http://feng.ifeng.com/c/8xoBEVaMoty`
