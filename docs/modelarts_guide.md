# ModelArts 华为云操作指南

> 如何将本地项目同步到华为云 ModelArts 并在 GPU 上跑 LoRA 训练

## 1. 创建 Notebook

1. 登录华为云 ModelArts
2. 创建 Notebook 实例：
   - 规格：**`modelarts.bm.gpu.v100NV32`**（1× Tesla V100 32GB）
   - 存储：**50GB**（持久化 `/home/ma-user/work`）
   - 镜像：PyTorch 基础镜像（或自建 conda 环境）

## 2. 环境搭建

```bash
# 创建独立 conda 环境
conda create -n qwen3vl python=3.10 -y
conda activate qwen3vl

# 安装 PyTorch (CUDA 11.8 适配 V100 驱动)
pip install \
  "https://mirrors.aliyun.com/pytorch-wheels/cu118/torch-2.6.0%2Bcu118-cp310-cp310-linux_x86_64.whl" \
  "https://mirrors.aliyun.com/pytorch-wheels/cu118/torchvision-0.21.0%2Bcu118-cp310-cp310-linux_x86_64.whl"

# 安装其他依赖
pip install transformers==4.57.0 accelerate==1.7.0 peft==0.17.1 \
  qwen-vl-utils==0.0.14 datasets pillow scipy pyyaml

# 验证 GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 应输出: True Tesla V100-PCIE-32GB
```

## 3. 同步代码和数据

### 方式 A：直接上传（推荐）
```bash
# 在本地打包代码和数据
cd /media/zhao/Data1/task/major_course/nlp/Lab/final_project
# 只打包代码和切分好的数据（不含原始大图）
tar czf gui-project.tar.gz \
  src/ configs/ data/splits/ data/processed/ \
  requirements.txt README.md
```
然后在 ModelArts Web 界面上传 `gui-project.tar.gz` 到 `/home/ma-user/work/`，解压。

### 方式 B：Git 同步
```bash
# 在 ModelArts 上
cd /home/ma-user/work
git clone <你的仓库地址> gui-project
cd gui-project
# 数据需单独下载（见下一步）
```

## 4. 下载训练数据（ModelArts 上）

如果需要在 ModelArts 上下载更多数据：

```bash
# 下载 ScreenSpot 测试集
cd /home/ma-user/work/gui-project
git clone https://huggingface.co/datasets/benwiesel/ScreenSpot data/raw/screenspot
cd data/raw/screenspot
git lfs pull  # 拉取图片

# 下载 OS-Atlas 数据（可选）
cd /home/ma-user/work/gui-project
pip install huggingface_hub
huggingface-cli download OS-Copilot/OS-Atlas-data \
  --include "mobile_domain/rico_imgs.zip" --repo-type dataset \
  --local-dir data/raw/os_atlas
# 解压
cd data/raw/os_atlas/mobile_domain
unzip rico_imgs.zip -d rico_imgs
```

## 5. 1号数据 + 3号训练

### 你（1号）在 ModelArts 上只需要做：

```bash
# 进入项目
cd /home/ma-user/work/gui-project

# 确认数据已到位
ls data/splits/D1-Base_qwen_train.jsonl
ls data/splits/D1-Balanced_qwen_train.jsonl
ls data/splits/D1-Hard_qwen_train.jsonl
ls data/splits/screenspot_eval.jsonl

# 如果需要重新处理数据
python -m src.data.build_pipeline --steps all
```

### 把数据交给 3 号训练：

三个 Qwen 格式的训练文件在 `data/splits/` 下：
- `D1-Base_qwen_train.jsonl` — 96,354 条
- `D1-Balanced_qwen_train.jsonl` — 82,091 条
- `D1-Hard_qwen_train.jsonl` — 109,455 条

3 号直接用这些文件，配合公共 LoRA 训练脚本，**保持所有超参数不变，只换数据文件**。

### 训练完成后评测：

```bash
# 拿到 3 号的预测结果，放到：
mkdir -p experiments/person1/{D1-Base,D1-Balanced,D1-Hard}

# 将预测结果复制到对应目录的 predictions.jsonl

# 运行对比
python -m src.evaluate.run_comparison
```

## 6. 预期训练配置

```yaml
model: Qwen/Qwen3-VL-4B-Instruct
precision: fp16
finetuning: lora
attention_implementation: sdpa
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing: true
lora_rank: 16
lora_alpha: 32
learning_rate: 2e-4
num_train_epochs: 3
```

## 7. 注意事项

1. **V100 不支持 BF16**，必须用 FP16
2. **V100 不支持 FlashAttention 2**，使用 SDPA 或 eager
3. 每个人**独立账号**，五条支线可以同时跑
4. 所有成果保存在 `/home/ma-user/work/`（持久化目录）
5. Conda 环境在停机后可能丢失，用 `requirements-lock.txt` 重建
6. 先跑 100-500 条 smoke test，再跑全量
