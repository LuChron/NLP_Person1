# 1号实验报告：训练数据组合与困难样本增强

## 1. 研究问题

训练数据的采样方式会不会影响多模态大模型的 GUI 元素定位能力？基础模型用 `Qwen3-VL-4B-Instruct`，训练数据来自 SeeClick，测试集是完整 ScreenSpot。实验比较三种训练数据配置：

1. `SeeClick-Base-10k`：保留原始可用样本分布的随机子集。
2. `SeeClick-Balanced-10k`：按数据来源和目标框大小进行平衡采样。
3. `SeeClick-Hard-10k`：提高小目标、窄目标和屏幕边缘目标的比例。

具体回答三个问题：

- 普通 SeeClick LoRA 微调能否超过未经微调的基础模型；
- 分布平衡能否改善跨平台定位效果；
- 困难样本增强是否优于普通随机采样和均衡采样。

## 2. 数据与任务定义

### 2.1 训练数据

下载的 SeeClick 数据包括 Web、RICO、Widget Captioning 和 RICOSCA 文件。经过图片匹配、标注解析和格式转换后，得到 269,827 条可用训练记录。本次正式三组训练集实际包含 `ricosca` 和 `widget` 两类来源；Web 部分没有进入最终可用训练划分，所以本文结果不能视为完整 SeeClick Web 数据上的训练结果。

原始边界框为 `[0,1]` 范围的归一化 `xyxy` 坐标。转换时统一到 `[0,1000]` 坐标系，取边界框中心作为训练点击点：

```text
x = (x1 + x2) / 2
y = (y1 + y2) / 2
```

模型目标输出统一为：

```json
{“action”: “click”, “x”: 500, “y”: 500}
```

### 2.2 三种训练数据配置

目标大小按 `[0,1000]` 坐标系中的边界框面积划分：

```text
small:  area < 20,000
medium: 20,000 <= area < 80,000
large:  area >= 80,000
```

困难样本满足以下任一条件：

- 目标框面积小于 20,000；
- 目标框宽度或高度小于 50；
- 目标中心位于屏幕边缘区域，即 `x < 120`、`x > 880`、`y < 120` 或 `y > 880`。

三组数据的实际统计如下。

| 训练集 | 样本数 | RICOSCA | Widget | Small | Medium | Large | 困难样本比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SeeClick-Base-10k | 10,000 | 6,473 | 3,527 | 6,500 | 3,121 | 379 | 77.89% |
| SeeClick-Balanced-10k | 9,996 | 4,998 | 4,998 | 3,332 | 3,332 | 3,332 | 48.69% |
| SeeClick-Hard-10k | 10,000 | 6,010 | 3,990 | 6,765 | 2,196 | 1,039 | 84.40% |

Balanced 版本按”来源 × 目标大小”六个桶等量采样，每桶 1,666 条，实际总数为 9,996 而非 10,000。Hard 版本由 70% 困难样本和 30% Balanced 样本组成；后者本身也包含部分困难样本，最终困难比例为 84.40%。

### 2.3 测试集

测试集为完整 ScreenSpot，共 1,272 条：

| 维度 | 类别 | 数量 |
|---|---|---:|
| 平台 | Desktop | 334 |
| 平台 | Mobile | 502 |
| 平台 | Web | 436 |
| 类型 | Icon | 575 |
| 类型 | Text | 697 |

ScreenSpot 只用于测试。图片、指令和标注由同一数据源逐行生成，避免图片与标注错配。评测统一使用 `[0,1000]` 坐标：模型输出 `pred_1000`，真实框为 `gt_bbox_1000`。

## 3. 模型与训练设置

四组实验使用相同基础模型和推理提示词，三个 LoRA 实验除训练数据外保持配置一致。

| 参数 | 设置 |
|---|---|
| 基础模型 | Qwen3-VL-4B-Instruct |
| GPU | NVIDIA A10 24GB |
| 微调方法 | LoRA |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| 目标模块 | q/k/v/o、gate/up/down projection |
| 数值精度 | BF16 |
| Batch size | 1 |
| 梯度累积 | 16 |
| 有效 batch size | 16 |
| 学习率 | 1e-5 |
| Epoch | 1 |
| 优化器 | AdamW |
| 学习率调度 | Cosine，warmup 20 steps |
| 最大序列长度 | 2,048 |
| 最大视觉 token | 512 |
| 优化步数 | 625 |

训练时只对 assistant 的 JSON 答案计算语言模型损失，用户提示、图片 token 和 padding 均设为 `-100`。高分辨率 GUI 截图会产生大量视觉 token，所以限制最大视觉 token 为 512，避免 assistant 答案在序列长度 2,048 处被截断。

训练前做了单 batch、5 step 和 20 step 检查。修复后的首个 batch 含 22 个有效标签 token，文本为合法点击 JSON；20 step 的 loss 从 2.135 降至 1.988。三组正式训练均完成 625 step，loss 记录如下：

| 训练集 | 首段 loss | 末段 loss | 状态 |
|---|---:|---:|---|
| SeeClick-Base-10k | 2.053 | 0.324 | 正常收敛 |
| SeeClick-Balanced-10k | 2.060 | 0.353 | 正常收敛 |
| SeeClick-Hard-10k | 2.093 | 0.328 | 正常收敛 |

## 4. 评测方法

### 4.1 指标

- **Parse Success Rate**：输出能否解析为 `[0,1000]` 范围内的点击点。
- **Click Accuracy**：在解析成功的样本中，预测点落入真实边界框的比例。
- **Overall Accuracy**：命中样本数除以全部样本数，解析失败计为错误。
- **Normalized Center Distance**：预测点到真实框中心的距离除以图片对角线，越小越好。

`Click Accuracy` 不包含解析失败样本，所以必须和 `Parse Success Rate`、`Overall Accuracy` 一起报告。本文以 `Overall Accuracy` 作为端到端指标。

### 4.2 对照设置

实验包含一个不加载 LoRA 的基础模型 baseline，以及三个 LoRA 模型。四个模型均在同一份 1,272 条 ScreenSpot 数据上推理，结果可直接比较。

## 5. 实验结果

### 5.1 总体结果

| 实验 | Parse Success | Click Accuracy | Overall Accuracy | 平均中心距离 | 中位中心距离 |
|---|---:|---:|---:|---:|---:|
| Base-Qwen3VL | **99.06%** | 85.95% | **85.14%** | 0.0409 | 0.0038 |
| SeeClick-Base-10k | 97.72% | 85.68% | 83.73% | 0.0410 | **0.0029** |
| SeeClick-Balanced-10k | 98.03% | 83.40% | 81.76% | 0.0429 | **0.0028** |
| SeeClick-Hard-10k | 97.48% | **86.45%** | 84.28% | **0.0392** | **0.0029** |

基础模型的 Overall Accuracy 最高（85.14%）。Hard 模型的条件 Click Accuracy 最高（86.45%），平均中心距离也最低，但其解析率比基础模型低 1.58 个百分点，最终 Overall Accuracy 为 84.28%，仍比基础模型低 0.86 个百分点。

### 5.2 分平台结果

| 实验 | Desktop | Mobile | Web |
|---|---:|---:|---:|
| Base-Qwen3VL | 87.43% | **86.06%** | **82.34%** |
| SeeClick-Base-10k | 88.02% | 83.27% | 80.96% |
| SeeClick-Balanced-10k | 86.23% | 81.08% | 79.13% |
| SeeClick-Hard-10k | **89.22%** | 83.86% | 80.96% |

Hard 模型在 Desktop 上达到 89.22%，比基础模型高 1.79 个百分点，也是四组最高；但 Mobile 和 Web 仍低于基础模型。当前困难样本定义更有利于桌面界面的边缘按钮、小图标和窗口控件，但没有带来稳定的跨平台提升。

### 5.3 分目标类型结果

| 实验 | Icon | Text |
|---|---:|---:|
| Base-Qwen3VL | **77.91%** | **91.10%** |
| SeeClick-Base-10k | 75.83% | 90.24% |
| SeeClick-Balanced-10k | 73.91% | 88.24% |
| SeeClick-Hard-10k | 76.35% | 90.82% |

所有模型在 Text 上的表现都好于 Icon。Hard 在三个 LoRA 模型中对 Icon 和 Text 都最好，但仍未超过基础模型。调整数据采样比例不足以弥补基础模型已有的通用视觉定位能力。

### 5.4 同样本配对变化

只看总体百分比可能有遗漏，所以又比较了各 LoRA 模型相对基础模型在同一批样本上的命中变化。

| 实验 | 新增命中 | 丢失命中 | 净变化 |
|---|---:|---:|---:|
| SeeClick-Base-10k | 33 | 51 | -18 |
| SeeClick-Balanced-10k | 23 | 66 | -43 |
| SeeClick-Hard-10k | 39 | 50 | -11 |

三个 LoRA 模型都修正了部分基础模型错误，但也破坏了一些原本正确的预测。Hard 的净损失最小，说明困难增强比普通采样和均衡采样更能保留基础能力，但当前训练策略还不足以带来总体提升。

## 6. 结果分析

### 6.1 困难样本增强有效，但提升有限

在三个 LoRA 模型内部，Hard 的结果最好：相对 Base-10k，Click Accuracy 提升 0.77 个百分点，Overall Accuracy 提升 0.55 个百分点，平均中心距离从 0.0410 降至 0.0392。Desktop、Mobile、Icon 和 Text 指标也均高于 Base-10k。困难样本增强对定位精度有一致的正向作用。

但 Hard 仍未超过未经微调的基础模型 Overall Accuracy。主要原因不是坐标精度，而是输出解析率下降。Hard 在已解析样本上的 Click Accuracy（86.45%）高于基础模型，但更多格式失败抵消了这部分收益。

### 6.2 均衡采样没有带来提升

Balanced 的 Overall Accuracy 为 81.76%，四组最低。原始 Base-10k 本身包含 77.89% 困难样本和 65.00% 小目标，Balanced 将 Small、Medium、Large 调整为各三分之一，困难样本比例降至 48.69%。这种”形式上的均衡”改变了原本与 GUI 点击任务较相关的样本结构，模型对小目标和边缘控件的训练强度随之下降。

均衡采样不能只追求类别数量相等，还应参考测试分布和错误类型。当前 ScreenSpot 标注没有输出可直接使用的 `target_size` 分类统计，无法进一步证明 Balanced 对不同大小目标的具体影响——这是本实验的限制之一。

### 6.3 基础模型已经很强

Qwen3-VL-4B-Instruct 未经本任务微调就在 ScreenSpot 上达到 85.14% Overall Accuracy。10k 规模的单 epoch LoRA 容易在适应训练集的同时损伤已有能力。这不代表 SeeClick 数据无效，而是说明在强基础模型上继续提升需要更谨慎的策略——例如降低学习率、冻结更多模块、混入通用指令数据，或者用基础模型的失败样本做针对性训练。

### 6.4 实现过程中的质量控制

实验初期出现过两类会导致错误结论的问题：一是 ScreenSpot 图片与标注来源不一致，以及 `[0,1]` 边界框被误当成像素坐标，导致准确率接近 0；二是高分辨率图片产生过多视觉 token，使 assistant 答案在长度 2,048 处被截断，标签全部被 mask。最终版本统一使用 `gt_bbox_1000` 评测，将最大视觉 token 限制为 512，只对 assistant JSON 计算 loss。三组训练的 loss 和预测文件均通过检查，所以本文只报告修复后的 `v2` 结果。

## 7. 结论

1. Qwen3-VL-4B-Instruct 基础模型已经具备较强的 GUI grounding 能力，在完整 ScreenSpot 上达到 85.14% Overall Accuracy。
2. 三种 10k SeeClick LoRA 均完成正常训练，但没有超过基础模型的端到端总体准确率。
3. 困难样本增强是三种 LoRA 数据策略中最有效的。Hard 达到 86.45% Click Accuracy 和 0.0392 平均中心距离，在 Desktop 上达到 89.22%。
4. 均衡采样表现最差。机械地平衡来源和目标大小不一定有利，采样策略应围绕实际错误分布设计。
5. LoRA 模型的主要损失来自解析率下降。后续应加强输出格式约束，并用基础模型失败样本做增量微调，而不是继续扩大随机训练数据规模。

困难增强对 LoRA 模型内部比较有效，但尚未带来相对强基础模型的总体提升。这个结果回答了实验的核心问题，同时也说明数据质量、困难样本定义和输出格式稳定性比单纯增加训练样本数量更重要。

## 8. 局限性与后续工作

- 三个训练集约为 10k 规模，只占 269,827 条可用训练记录的一部分。
- 本次正式训练划分只包含 RICOSCA 和 Widget，尚未纳入 Web 训练样本。
- `target_size` 在当前 ScreenSpot 评测输出中为 unknown，无法直接报告测试集 Small/Medium/Large 指标。
- 三组 LoRA 只训练 1 epoch，尚未比较不同学习率、rank 和冻结策略。
- Parse Success Rate 仍比基础模型低约 1 至 2 个百分点，需要改进解码约束或输出格式训练。

后续可以考虑：

1. 从 baseline 的错误样本中挖掘真正困难的训练样本，而非只使用目标框尺寸和位置启发式。
2. 在 LoRA 训练中混入部分通用指令数据，降低灾难性遗忘。
3. 用 constrained decoding 或更宽容但不改变坐标语义的 JSON parser，提高端到端解析率。
4. 补充 SeeClick Web 数据转换，重新验证跨平台分布。
5. 对同一样本结果做置信区间或显著性检验，判断较小差异是否稳定。

## 9. 交付物

| 内容 | 路径 |
|---|---|
| 本地分析包 | `online_outputs/person1_analysis_results.tar.gz` |
| Base LoRA 权重 | `online_outputs/seeclick_base_10k_v2_lora.tar.gz` |
| Balanced LoRA 权重 | `online_outputs/seeclick_balanced_10k_v2_lora.tar.gz` |
| Hard LoRA 权重 | `online_outputs/seeclick_hard_10k_v2_lora.tar.gz` |
| 四组完整预测 | 分析包中的 `experiments/person1/*/predictions_full.jsonl` |
| 最终对比结果 | 分析包中的 `outputs/person1/comparison_3x10k_v2.json` |
| 最终训练代码 | 分析包中的 `src/train/train_lora.py` |

三个权重归档和分析归档均通过 gzip 完整性检查。四组预测文件均包含 1,272 条记录，三个正式 trainer state 均为 625 step，loss 为有限值并正常下降。
