# ScreenSpot 单步 GUI 定位并行实施方案

## 1. 项目目标

使用 `Qwen3-VL-4B-Instruct` 完成单步 GUI 元素定位：

- 输入：一张手机、网页或桌面 GUI 截图，以及一条操作指令。
- 输出：目标控件的点击坐标。
- 训练：使用公开 GUI grounding 数据进行 LoRA 指令微调。
- 测试：使用 ScreenSpot。
- 主指标：Click Accuracy，即预测点是否落在真实目标边界框内。
- 实验平台：华为云 ModelArts GPU Notebook。
- 并行条件：五名成员各自拥有独立账号，可以同时创建和使用各自的 GPU Notebook。

最终研究问题：

> 如何从训练数据、坐标表示、推理结构、图像分辨率和预测纠错五个角度提高多模态模型的 GUI 元素定位能力？

## 2. 项目边界

本项目首先只完成单步定位，不要求模型连续操作真实设备。

基本任务示例：

```text
输入：GUI 截图 + “点击右上角的搜索按钮”
输出：{"action": "click", "x": 913, "y": 82}
```

坐标统一归一化到 `[0,1000]`：

```text
x = 原图横坐标 / 原图宽度 × 1000
y = 原图纵坐标 / 原图高度 × 1000
```

如果单步定位完成顺利，再将最佳模型扩展为支持 `click`、`type`、`scroll` 等动作的简单 Visual Agent。

---

# 3. 总体技术路线

```text
公开 GUI Grounding 训练数据
            ↓
统一数据格式和坐标系统
            ↓
Qwen3-VL-4B 原始模型基线
            ↓
公共 LoRA 定位基线
            ↓
五条实验支线并行研究
            ↓
统一验证与 ScreenSpot 测试
            ↓
选择有效且兼容的方法组合
            ↓
最终模型、Demo、报告和 PPT
```

训练数据可以优先从 SeeClick 项目提供的数据开始。RICO 原始数据不能直接当作指令微调数据使用，只有完成“截图、操作指令、目标控件”配对转换后才加入训练。

ScreenSpot 只作为测试集，不得混入训练数据。模型选择和超参数调整应在训练数据内部划分出的验证集上完成。

---

# 4. 全组共同完成的公共基线

公共基线是五条支线的共同起点，建议全组集中用前 2 至 3 个工作日完成。

## 4.0 已确定的实验环境

根据 ModelArts Notebook 资源规格页面，项目使用 NVIDIA GPU 资源，而不是昇腾 NPU。

每名成员优先选择：

```text
规格：modelarts.bm.gpu.v100NV32
GPU：1 × Tesla V100 PCIe
显存：32GB
CPU：8 vCPUs
内存：64GB
```

五名成员各自拥有独立账号，因此五条支线可以在五个 Notebook 上同时训练和测试。

实际环境已经验证：

```text
GPU：Tesla V100 PCIe
显存：32510 MiB
NVIDIA Driver：470.57.02
nvidia-smi 显示的 CUDA 上限：11.4
预置 Python：3.9.11
```

当前预置环境中的 `PyTorch 2.1.0+cu121` 与驱动不兼容，`torch.cuda.is_available()` 返回 `False`。不能直接使用该预置 PyTorch 进行训练。

统一环境原则：

- 五个人必须选择相同的基础镜像或使用相同的环境安装脚本。
- PyTorch、Transformers、PEFT、Qwen-VL 工具包等依赖版本必须一致。
- 使用 CUDA 训练栈，不使用 CANN、`torch-npu` 或 Ascend-Powered-Engine。
- 默认采用 FP16。Tesla V100 不支持 BF16。
- 不安装或启用 FlashAttention 2，V100 不属于其主要支持的 Ampere 及更新架构。
- 模型注意力实现优先使用 PyTorch SDPA；如果出现兼容问题则使用 eager attention。
- 每台 Notebook 创建后运行 `nvidia-smi` 并保存输出，确认五台实例配置一致。
- 正式训练前运行统一的环境检查脚本，避免五个人的环境版本不同。

五个人统一新建独立 Conda 环境，不修改预置的 `PyTorch-2.1.0` 环境：

```bash
conda create -n qwen3vl python=3.10 -y
conda activate qwen3vl
python -m pip install --upgrade pip

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu118

pip install transformers==4.57.0 accelerate==1.7.0 peft==0.17.1 \
  qwen-vl-utils==0.0.14 datasets pillow scipy
```

选择 CUDA 11.8 版本的 PyTorch，是因为 NVIDIA R470 驱动不能运行 CUDA 12.x，而 CUDA 11.x 支持同一主版本内的兼容运行。安装后必须以实际 CUDA 检测结果为准。

如果 ModelArts 访问 PyTorch 官方源速度过慢，可以直接安装阿里云镜像中的 wheel。该镜像页面不是标准 pip 包索引，不能使用 `--index-url`，必须使用完整文件地址：

```bash
pip install \
  "https://mirrors.aliyun.com/pytorch-wheels/cu118/torch-2.6.0%2Bcu118-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu118/torchvision-0.21.0%2Bcu118-cp310-cp310-linux_x86_64.whl"
```

当前静态图像任务不需要安装 `torchaudio`。

暂不安装官方依赖列表中的 `flash_attn`、`torchcodec` 和 DeepSpeed：

- 当前任务只处理静态截图，不需要 `torchcodec`。
- V100 不适合 FlashAttention 2。
- 单卡 LoRA 的第一阶段不需要 DeepSpeed。

安装后运行：

```bash
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("Runtime CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GiB:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    print("FP16 test:", (x @ x).mean().item())
PY
```

只有当 `CUDA available: True` 且 FP16 测试完成后，才进入模型下载和训练阶段。如果 CUDA 11.8 的 PyTorch 仍无法初始化，则说明该 ModelArts 资源的宿主驱动限制无法通过用户环境解决，需要改用驱动更新的 GPU 资源规格或联系平台管理员。

当前环境已经通过验证：

```text
PyTorch：2.6.0+cu118
CUDA runtime：11.8
CUDA available：True
GPU：Tesla V100-PCIE-32GB
可用显存：约 31.75GB
FP16 矩阵计算：通过
```

建议初始训练配置：

```yaml
model: Qwen3-VL-4B-Instruct
precision: fp16
finetuning: lora
attention_implementation: sdpa
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing: true
lora_rank: 16
```

这只是公共起始配置。正式训练前先使用 100 至 500 条样本进行 smoke test，根据实际显存占用再确定图片像素范围、最大序列长度和 LoRA target modules。

## 4.1 存储目录与持久化

每名成员创建 ModelArts Notebook 时，将持久化工作目录 `/home/ma-user/work` 的容量设置为 **50GB**。

ModelArts 已明确提示：

- Notebook 停止后，`/home/ma-user/work` 中的数据会保留。
- 其他目录中的内容可能被清理。
- `/modelarts` 在当前实例中为只读目录。
- `/cache` 虽然空间很大，但停止 Notebook 后会被清理。

因此，模型、数据、代码、配置、LoRA 权重和实验结果全部放入持久化工作目录，不将 `/modelarts`、`/cache` 或 `/data` 作为正式成果的唯一存储位置。

五个人统一项目根目录：

```text
/home/ma-user/work/gui-project
```

初始化目录：

```bash
mkdir -p /home/ma-user/work/gui-project/{hf_cache,data,outputs,checkpoints,logs,environment}
```

统一环境变量：

```bash
export PROJECT_ROOT=/home/ma-user/work/gui-project
export HF_HOME=/home/ma-user/work/gui-project/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
```

需要长期生效时写入 `~/.bashrc`：

```bash
echo 'export PROJECT_ROOT=/home/ma-user/work/gui-project' >> ~/.bashrc
echo 'export HF_HOME=/home/ma-user/work/gui-project/hf_cache' >> ~/.bashrc
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
source ~/.bashrc
```

50GB 容量的使用规划：

| 内容 | 建议空间 |
|---|---:|
| Qwen3-VL-4B 模型缓存 | 约 10GB |
| 基础训练数据与 ScreenSpot | 约 10 至 20GB |
| LoRA 权重与 checkpoint | 约 5 至 10GB |
| 日志、预测结果和图片 | 约 5GB |
| 预留空间 | 至少 5GB |

空间管理要求：

- 每周执行 `df -h` 和 `du -sh ~/work/gui-project/*`。
- 训练完成后删除无用的中间 checkpoint，只保留最佳权重和必要的对照权重。
- 不在项目目录中重复保存同一份基础模型。
- 五个人各自保存自己支线的权重，不互相复制全部模型。
- 代码必须提交 Git。
- 关键权重、结果表和最终图片仍建议备份到 OBS，避免误删 Notebook。

Conda 环境不在持久化的 `~/work` 中：

```text
/home/ma-user/anaconda3/envs/qwen3vl
```

Notebook 停止后该环境可能被清理。因此必须将以下文件保存在持久化项目目录和 Git 仓库中：

```text
requirements-lock.txt
scripts/install_env.sh
```

环境丢失时通过安装脚本重建，不依赖手工回忆安装步骤。

## 4.2 必须共同确定的内容

- 基础模型：`Qwen3-VL-4B-Instruct`。
- 训练方式：LoRA。
- 基础训练数据版本：`train_base_v1`。
- 公共验证集：`val_base_v1`。
- 最终测试集：固定版本的 ScreenSpot。
- 坐标格式：`[0,1000]` 整数点击点。
- 随机种子：固定一个主种子。
- 公共提示词、输出格式和评测程序。
- 文件命名、实验编号和结果表格式。

## 4.3 统一依赖与模型版本

第一个成功搭建环境的人生成：

```bash
conda activate qwen3vl
pip freeze > /home/ma-user/work/gui-project/requirements-lock.txt
```

其他四个人必须使用相同的环境安装流程和同一份锁定文件，不得自行升级关键库。

统一记录：

```text
Python 版本
PyTorch 版本
CUDA runtime
Transformers 版本
PEFT 版本
Accelerate 版本
qwen-vl-utils 版本
```

基础模型固定为：

```text
Qwen/Qwen3-VL-4B-Instruct
```

首次下载成功后记录模型仓库的 commit hash 或 snapshot 目录名。五个人使用同一模型快照，避免模型仓库更新后出现结果差异。

## 4.4 统一代码仓库

全组使用一个 Git 仓库。建议分支：

```text
main                    公共基线和稳定代码
person1-data            数据组合与困难样本
person2-coordinate      坐标表示
person3-structured      结构化两阶段定位
person4-resolution      高分辨率和小目标
person5-consistency     一致性与自纠错
```

公共模块只在 `main` 中维护：

- 数据基础格式。
- 坐标转换。
- 模型加载。
- 公共训练入口。
- 公共推理入口。
- ScreenSpot 评测。
- 实验配置读取。

各成员只在自己的方法目录和配置文件中开发，避免五个人同时修改公共核心文件。

## 4.5 统一数据格式

原始统一格式：

```json
{
  "id": "sample_000001",
  "image": "images/sample_000001.png",
  "instruction": "点击右上角的搜索按钮",
  "bbox_pixel": [1420, 36, 1500, 112],
  "point_1000": [947, 69],
  "platform": "web",
  "target_type": "icon",
  "source": "seeclick"
}
```

转换成 Qwen 训练对话后：

```json
{
  "image": "images/sample_000001.png",
  "conversations": [
    {
      "from": "human",
      "value": "<image>\n请根据指令定位需要点击的元素。指令：点击右上角的搜索按钮。只输出 JSON。"
    },
    {
      "from": "gpt",
      "value": "{\"action\":\"click\",\"x\":947,\"y\":69}"
    }
  ]
}
```

所有坐标统一使用 `[0,1000]`：

- 训练标签使用 `[0,1000]`。
- 模型输出使用 `[0,1000]`。
- 评测时再根据原图宽高还原像素坐标。
- 禁止部分支线使用 `[0,1]`、部分支线使用像素坐标。

公共数据版本固定为：

```text
train_base_v1
val_base_v1
ScreenSpot-test
```

`ScreenSpot-test` 只用于最终测试：

- 不参与训练。
- 不用于学习率、训练轮数等超参数选择。
- 不根据测试结果反复调整方法。
- 方法选择使用 `val_base_v1`。

## 4.6 公共输出格式

```json
{
  "id": "sample_000001",
  "action": "click",
  "x": 947,
  "y": 69
}
```

解析失败时也必须保留记录：

```json
{
  "id": "sample_000001",
  "parse_success": false,
  "raw_output": "模型原始输出"
}
```

## 4.7 公共基线配置

正式并行前必须固定：

- 随机种子。
- LoRA rank 和 alpha。
- LoRA target modules。
- 学习率。
- batch size 和梯度累积。
- 训练步数或 epoch。
- 图片最小与最大像素。
- 最大文本长度。
- 公共提示词。
- 输出 JSON 格式。
- 推理生成参数。
- 评测脚本版本。

公共配置统一写入：

```text
configs/baseline.yaml
```

各成员的主对照实验默认继承该配置，只覆盖自己研究的变量。

## 4.8 公共基线实验

至少完成以下两个基线：

| 实验编号 | 方法 |
|---|---|
| B0 | 原始 Qwen3-VL-4B，零样本直接定位 |
| B1 | 使用基础 GUI 数据进行 Point-SFT LoRA 微调 |

先用少量数据完成 smoke test，再用公共验证集尝试少量学习率配置。选择能够稳定训练的配置后立即冻结，五个人的主实验都以该配置为基础，避免各自随意修改导致结果无法比较。

## 4.9 公共评测指标

主指标：

- Click Accuracy。

辅助指标：

- Parse Success Rate：输出能够被正确解析的比例。
- Normalized Center Distance：预测点到目标框中心的归一化距离。
- 平均推理时间。
- 单样本峰值显存。

分类结果至少包括：

- Mobile、Desktop、Web。
- Text、Icon。
- Small、Medium、Large Target。

小、中、大目标的面积阈值必须在实验开始前固定，并写入公共配置。

## 4.10 实验记录格式

每个实验目录至少包含：

```text
config.yaml
environment.txt
train.log
predictions.jsonl
metrics.json
README.md
```

其中：

- `config.yaml`：完整训练和推理参数。
- `environment.txt`：Python、PyTorch、CUDA、GPU 和关键依赖版本。
- `train.log`：完整训练日志。
- `predictions.jsonl`：模型原始输出、解析结果和真实标注。
- `metrics.json`：总体和分类指标。
- `README.md`：实验目的、变量、结果和结论。

失败实验也要登记，不能只保留最优结果。

## 4.11 五条支线启动门槛

以下条件全部满足后，五个人才能正式进入独立支线：

1. 五台 Notebook 均能识别 Tesla V100 并完成 FP16 测试。
2. 五个人的关键依赖版本一致。
3. `/modelarts` 持久性已验证，或已经配置 OBS 备份。
4. Qwen3-VL-4B 能够在单卡 FP16 环境成功加载。
5. 使用一张 GUI 截图完成端到端推理。
6. `[0,1000]` 坐标转换通过测试。
7. 公共训练数据、验证集和 ScreenSpot 测试集版本冻结。
8. B0 零样本基线能够完整运行。
9. 100 至 500 条数据的 LoRA smoke test 能够保存并重新加载权重。
10. 公共评测脚本能读取预测文件并输出 Click Accuracy。

未满足这些条件前，不建议五个人分别修改训练代码，否则会把公共环境或接口问题重复五次。

---

# 5. 五人并行技术分工

每个人都必须完成一条闭环：

> 数据或标签处理 → 方法实现 → 训练或推理 → 自动评测 → 结果分析

每个人的实验必须与公共基线 B1 比较。

## 1 号：训练数据组合与困难样本增强

### 研究目标

研究训练数据的组成和困难样本增强是否能提高模型的泛化能力。

### 具体实施

1. 从公开 GUI grounding 数据生成基础训练集。
2. 按平台、目标类型和目标面积统计训练数据。
3. 制作三个训练版本：
   - `D1-Base`：公共基础训练数据。
   - `D1-Balanced`：对平台、Text/Icon 和目标大小进行重采样。
   - `D1-Hard`：在 Balanced 基础上增加困难样本。
4. 困难样本至少包括：
   - 小目标过采样。
   - 同屏相似图标。
   - 无文字图标。
   - 指令同义改写。
5. 使用完全相同的 LoRA 参数分别训练三个模型。
6. 比较总体结果和困难类别结果。

### 最小实验矩阵

| 实验编号 | 训练数据 | 其他设置 |
|---|---|---|
| P1-1 | D1-Base | 公共配置 |
| P1-2 | D1-Balanced | 公共配置 |
| P1-3 | D1-Hard | 公共配置 |

### 必须交付

- 数据生成与重采样脚本。
- 三份数据清单及统计文件。
- 至少两个新 LoRA 权重。
- 数据消融结果表。
- 各类别准确率柱状图。
- 至少 10 组增强前后案例。

### 验收标准

- 数据版本可以通过一条命令重新生成。
- 不同实验只有训练数据不同。
- 能说明增强对哪些类别有效、对哪些类别无效。

---

## 2 号：点击点、边界框与网格坐标表示

### 研究目标

研究哪种空间输出表示最适合 Qwen3-VL 学习 GUI 定位。

### 具体实施

1. 基于同一批训练样本生成三种标签：
   - `Point`：输出 `[x,y]`。
   - `Box`：输出 `[x1,y1,x2,y2]`，评测时取中心点。
   - `Grid`：先输出网格编号，再输出格内坐标。
2. 网格方案先固定为 `10×10`，避免同时引入过多变量。
3. 为三种格式分别实现：
   - 标签转换。
   - 提示词。
   - 输出解析。
   - 原图坐标还原。
4. 使用相同训练数据、训练步数和 LoRA 参数训练。
5. 比较 Click Accuracy、解析成功率和定位距离。

### 最小实验矩阵

| 实验编号 | 输出表示 |
|---|---|
| P2-1 | Point |
| P2-2 | Box |
| P2-3 | 10×10 Grid + 格内坐标 |

### 必须交付

- 三种标签转换与解析程序。
- 三个 LoRA 权重。
- 三种表示的指标对比表。
- 定位距离分布图。
- 同一截图上的三种预测可视化。

### 验收标准

- 三种方法使用完全相同的训练样本。
- 坐标正反转换通过自动测试。
- 能解释某种表示更好的原因，而不只报告总准确率。

---

## 3 号：直接定位与结构化两阶段定位

### 研究目标

研究先明确目标语义和大致区域，再输出精确坐标，能否减少相似控件混淆。

### 具体实施

1. 实现公共的 Direct Point 基线。
2. 根据真实框位置自动生成九宫格粗区域标签：
   - top-left、top、top-right。
   - left、center、right。
   - bottom-left、bottom、bottom-right。
3. 构造结构化输出：

```json
{
  "target": "搜索按钮",
  "region": "top-right",
  "x": 947,
  "y": 69
}
```

4. 制作两种改进：
   - `Region-then-Point`：先预测粗区域，再预测点。
   - `Target-Region-Point`：先提取目标语义，再预测区域和点。
5. 分别训练并测试。
6. 专门统计同屏相似控件、Text 和 Icon 的结果。

### 最小实验矩阵

| 实验编号 | 推理结构 |
|---|---|
| P3-1 | Direct Point |
| P3-2 | Region → Point |
| P3-3 | Target → Region → Point |

### 必须交付

- 粗区域标签生成脚本。
- 两阶段训练与推理代码。
- 至少两个新 LoRA 权重。
- 相似控件专项结果。
- 目标语义、区域和最终坐标案例图。

### 验收标准

- 中间监督标签可以自动生成，不依赖人工逐条标注。
- 能分别统计区域判断正确率和最终点击准确率。
- 能区分“区域判断错误”和“区域正确但精确定位错误”。

---

## 4 号：高分辨率与小目标定位

### 研究目标

研究整图缩放造成的信息损失，并提高小按钮和小图标的定位能力。

### 具体实施

1. 按目标框面积划分 Small、Medium、Large。
2. 实现三种图像输入方式：
   - `Resize`：整图按公共配置输入。
   - `Tiling`：将截图切成带重叠的固定区域。
   - `Coarse-to-Fine`：先预测粗区域，再裁剪放大并二次预测。
3. 实现局部坐标向原图 `[0,1000]` 坐标的还原。
4. 优先复用公共 LoRA，先研究推理策略。
5. 如果推理改进不足，再训练一个包含裁剪图的小目标专用 LoRA。
6. 同时记录准确率、延迟和显存，避免只提高精度但成本不可接受。

### 最小实验矩阵

| 实验编号 | 输入策略 |
|---|---|
| P4-1 | Resize |
| P4-2 | Overlap Tiling |
| P4-3 | Coarse-to-Fine |

### 必须交付

- 目标大小划分脚本。
- 图片切块、裁剪和坐标还原模块。
- 三种方法的精度、速度和显存结果。
- Small/Medium/Large 分类柱状图。
- 至少 10 个小目标可视化案例。

### 验收标准

- 坐标还原通过构造样例测试。
- 单独报告小目标准确率。
- 报告额外推理成本，不能只展示最优准确率。

---

## 5 号：预测一致性、自纠错与单步 Demo

### 研究目标

研究模型能否发现不可靠的预测，并通过重复预测或验证提高稳定性。

### 具体实施

1. 建立单次确定性预测结果。
2. 对同一样本进行多次采样，得到多个候选点。
3. 根据候选点之间的距离定义一致性分数：
   - 候选点集中：高置信。
   - 候选点分散：低置信。
4. 实现三种策略：
   - `Single`：单次预测。
   - `Retry`：低一致性时重新预测。
   - `Aggregate`：多次预测后取几何中位点或主簇中心。
5. 实现越界检查、JSON 修复和异常回退。
6. 制作一个单步 Demo：上传截图、输入指令、显示预测点和置信信息。

### 最小实验矩阵

| 实验编号 | 预测策略 |
|---|---|
| P5-1 | Single |
| P5-2 | Low-confidence Retry |
| P5-3 | Multi-sample Aggregate |

### 必须交付

- 多次采样和坐标聚合代码。
- 一致性分数计算代码。
- 不同阈值下的精度与推理成本曲线。
- 自纠错成功、失败和改错案例。
- 可运行的单步 GUI 定位 Demo。

### 验收标准

- 置信度来自可计算的一致性指标，不能只让模型随意输出一个数字。
- 必须统计纠正错误数和把正确结果改错的数量。
- Demo 能显示截图、指令、预测点和原始模型输出。

---

# 6. 代码仓库建议

```text
gui-grounding/
├── README.md
├── requirements.txt
├── configs/
│   ├── baseline.yaml
│   ├── person1_data.yaml
│   ├── person2_coordinate.yaml
│   ├── person3_reasoning.yaml
│   ├── person4_resolution.yaml
│   └── person5_consistency.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── manifests/
├── src/
│   ├── common/
│   ├── data/
│   ├── train/
│   ├── infer/
│   ├── evaluate/
│   ├── visualization/
│   └── methods/
│       ├── data_augmentation/
│       ├── coordinate_representation/
│       ├── structured_grounding/
│       ├── high_resolution/
│       └── self_correction/
├── experiments/
│   ├── baseline/
│   ├── person1/
│   ├── person2/
│   ├── person3/
│   ├── person4/
│   └── person5/
├── outputs/
│   ├── predictions/
│   ├── metrics/
│   ├── figures/
│   └── cases/
└── demo/
```

每个实验目录至少保存：

```text
config.yaml
train.log
metrics.json
predictions.jsonl
README.md
```

模型权重不直接提交到 Git 仓库，应存放在统一对象存储或 ModelArts 输出目录，并在实验 README 中记录地址和版本。

---

# 7. 统一实验规则

## 7.1 公平比较

- 单项实验只改变一个主要变量。
- 主实验使用同一训练集、训练步数和随机种子。
- 不允许根据 ScreenSpot 测试结果反复调整训练设置。
- 方法选择使用公共验证集。
- 最优方案最后再完整运行 ScreenSpot。

## 7.2 可复现要求

- 所有训练和推理参数进入 YAML 配置。
- 记录基础模型版本、代码提交号和数据清单哈希。
- 保存原始模型输出，不只保存解析后的坐标。
- 记录失败实验，不能只保留最优结果。
- 最终候选方法建议使用三个随机种子复验；普通消融可先使用一个固定种子。

## 7.3 每个人的最低成果量

- 至少三组可比较实验。
- 至少一个独立方法实现。
- 至少一张主结果表。
- 至少两张结果图。
- 至少 10 个可视化案例。
- 一段明确结论和局限性分析。

---

# 8. 推荐进度

以下是 15 个工作日的参考安排，可按实际截止时间等比例压缩或延长。

## 第 1 至 3 天：公共基线

- 五个人分别创建相同规格的 GPU Notebook，并将持久化 `~/work` 设置为 50GB。
- 保存各自的 `nvidia-smi` 和 Python 环境检查结果。
- 使用统一脚本安装相同版本的依赖。
- 初始化 `/home/ma-user/work/gui-project` 项目目录。
- 完成数据格式、坐标转换和公共评测。
- 跑通 B0 和小规模 B1。
- 冻结公共基线代码、数据版本和实验配置。

## 第 4 至 6 天：各支线最小实验

- 每个人先跑通自己最简单的一组方法。
- 检查训练、推理和评测接口。
- 不急于大规模调参。

## 第 7 至 11 天：正式实验

- 完成每人至少三组实验。
- 生成分类指标和可视化案例。
- 每天更新统一实验登记表。

## 第 12 至 13 天：复验与组合

- 复验各支线最优结果。
- 选择两到三个有效且兼容的方法组合。
- 运行最终组合方法。

## 第 14 至 15 天：整理成果

- 统一结果表、图片风格和术语。
- 完成 Demo。
- 汇总报告、PPT 和展示录屏。

---

# 9. 最终组合方案

五条支线不需要全部合并。根据验证集结果，只选择有效且兼容的方法。

推荐组合顺序：

1. 选择 1 号效果最好的训练数据。
2. 选择 2 号效果最好的坐标表示。
3. 判断 3 号结构化定位能否与该表示兼容。
4. 只对小目标或低置信样本启用 4 号的高分辨率策略。
5. 最后加入 5 号的低置信重试或聚合策略。

最终至少比较：

| 方法 | 说明 |
|---|---|
| B0 | 原始模型零样本 |
| B1 | 公共 LoRA 基线 |
| Best Single | 最佳单项改进 |
| Final Combined | 两到三个有效方法组合 |

如果组合模型没有超过最佳单项方法，也应如实报告，并分析训练目标冲突、推理链过长或误差累积等原因。

---

# 10. 最终交付物

## 代码

- 数据转换与清洗。
- LoRA 训练。
- 批量推理。
- ScreenSpot 评测。
- 五条支线方法。
- 可视化与 Demo。

## 模型与实验

- 公共 LoRA 基线。
- 各支线主要 LoRA 权重或方法配置。
- 最终组合模型或组合推理配置。
- 完整实验日志和预测结果。

## 报告中的核心结果

- 原始模型与微调模型对比。
- 五条支线的消融实验。
- 分平台、Text/Icon、目标大小结果。
- 成功案例和失败案例。
- 方法局限性和未来扩展。

## PPT 展示建议

- 一页任务与数据。
- 一页公共基线和整体架构。
- 五个人各一至两页独立实验。
- 一页最终组合结果。
- 一页 Demo、错误案例和结论。

---

# 11. 环境状态与剩余检查

## 已确认

- 使用华为云 ModelArts Notebook。
- 使用 NVIDIA GPU 资源，不使用昇腾 NPU。
- 推荐规格为 `modelarts.bm.gpu.v100NV32`。
- 每个 Notebook 配置 1 张 Tesla V100 PCIe、32GB 显存、8 vCPU 和 64GB 内存。
- 每个人创建 50GB 的持久化 `/home/ma-user/work`。
- 项目根目录统一为 `/home/ma-user/work/gui-project`。
- 模型、数据、代码和实验结果存放在持久化工作目录。
- `/modelarts` 为只读目录，`/cache` 停机后清理，均不作为正式项目目录。
- 五名成员各自拥有账号和资源，可以真正并行开展五条实验支线。
- 训练技术栈使用 CUDA、PyTorch 和 Qwen3-VL 的 LoRA 微调流程。
- 宿主机驱动为 `470.57.02`，不能使用 CUDA 12.x PyTorch。
- 预置 `PyTorch 2.1.0+cu121` 环境已确认不可用。
- 项目统一新建 `qwen3vl` Conda 环境，使用 `PyTorch 2.6.0+cu118`。
- 训练采用 FP16，不使用 BF16 和 FlashAttention 2。
- Conda 环境可能在停机后消失，使用 `requirements-lock.txt` 和 `install_env.sh` 重建。

## 创建 Notebook 后进行一次性检查

每个人在终端执行：

```bash
nvidia-smi
conda activate qwen3vl
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

只有五个人均输出 `torch.cuda.is_available() == True` 后，才能冻结公共环境并进入基线阶段。
