# 1号实验工作方案：SeeClick 训练 + ScreenSpot 测试

> 当前目标：基础模型保持 `Qwen/Qwen3-VL-4B-Instruct` 不变，先在 ScreenSpot 上跑基础模型 baseline，再用 SeeClick 做 LoRA 微调，最后在同一份 ScreenSpot 测试集上比较效果。

---

## 0. 这次实验和之前的区别

之前跑的 D1-Base / D1-Balanced / D1-Hard 是 Widget Captioning/RICO 相关训练集，和 ScreenSpot GUI grounding 的任务分布不匹配，200 条测试结果接近 0% 不能作为最终实验结论。

这次重新开始，实验定义改为：

| 项目 | 设置 |
|---|---|
| 基础模型 | Qwen3-VL-4B-Instruct |
| 训练集 | SeeClick |
| 测试集 | ScreenSpot |
| 主指标 | Click Accuracy，即预测点击点是否落在真实 bbox 内 |
| 对照组 | 不加载 LoRA 的基础模型 |
| 实验组 | SeeClick-LoRA |

关键原则：

1. ScreenSpot 只做测试，不参与训练。
2. 先跑基础模型 baseline，再训练 LoRA。
3. baseline 和 LoRA 必须用同一份 ScreenSpot 样本评测。
4. 训练前先做 20 条 smoke test，确认输出坐标格式和评测脚本没问题。
5. 如果 LoRA 没有提升，也要如实分析，不能改数值。

---

## 1. ModelScope Notebook 怎么选

你截图里的页面选 **GPU环境**，不要选 CPU。

推荐：

- 环境：GPU环境
- 显存：24GB
- 镜像：优先选带 CUDA + PyTorch 的镜像
- 如果 GPU 镜像里有 Python 3.10 或 3.11，优先选它
- 如果只有 `ubuntu22.04-cuda12.8.1-py312-torch...`，也可以先用，后面用 venv/conda 隔离依赖

原因：

- CPU 只能做数据处理，不能实际跑 Qwen3-VL-4B 推理和训练。
- 24GB 显存可以跑基础模型推理和 SeeClick-LoRA；正式实验要用 SeeClick 全量训练集。
- 免费 GPU 剩余额度约 36 小时，时间比较紧，所以用 1 epoch、低 rank、batch size 1 控制成本，不能用抽样训练集替代正式训练。

---

## 2. 上传什么

上传代码和标注文件，不上传大图和大模型权重。

在本地打包：

```bash
cd /media/zhao/Data1/task/major_course/nlp/Lab/final_project

tar czf person1_modelscope_code.tar.gz \
  src/ \
  configs/ \
  data/splits/ \
  requirements.txt \
  README.md

ls -lh person1_modelscope_code.tar.gz
```

上传到 ModelScope Notebook 后，在云端解压。

---

## 3. 云端初始化环境

在 ModelScope Notebook 终端执行：

```bash
cd /mnt/workspace
mkdir -p gui-project
cd gui-project

# 如果上传后压缩包在 /mnt/workspace，执行：
tar xzf /mnt/workspace/person1_modelscope_code.tar.gz

# 缓存目录放到 workspace，避免重启后重复下载
export HF_HOME=/mnt/workspace/hf_cache
export TRANSFORMERS_CACHE=/mnt/workspace/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HOME"
```

如果 `/mnt/workspace` 不存在，先执行：

```bash
pwd
```

然后把上面的 `/mnt/workspace` 替换成 Notebook 当前的持久化目录。

安装依赖：

```bash
python -m pip install -U pip

python -m pip install \
  transformers==4.57.0 \
  accelerate==1.7.0 \
  peft==0.17.1 \
  qwen-vl-utils==0.0.14 \
  datasets pillow scipy pyyaml matplotlib tqdm
```

如果后面要做 4bit QLoRA，再尝试安装：

```bash
python -m pip install bitsandbytes
```

先验证 GPU 和 PyTorch：

```bash
nvidia-smi

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
PY
```

必须看到 `cuda available: True` 才继续。

---

## 4. 下载并验证基础模型

先只验证模型能加载，不训练。

```bash
cd /mnt/workspace/gui-project

export HF_HOME=/mnt/workspace/hf_cache
export TRANSFORMERS_CACHE=/mnt/workspace/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

python - <<'PY'
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

model_id = "Qwen/Qwen3-VL-4B-Instruct"

processor = AutoProcessor.from_pretrained(model_id)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    attn_implementation="sdpa",
)
print("model load ok")
PY
```

如果这里报 CUDA / driver / torch 版本问题，先不要训练，先修环境。

---

## 5. 准备 ScreenSpot 测试集

目标目录：

```text
data/raw/screenspot/
├── ScreenSpot_combined.json
└── images/
```

如果项目里已经有 `data/splits/screenspot_eval.jsonl`，还需要把对应图片补齐到 `data/raw/screenspot/images/`。

### 方式 A：从同一个数据源重建（推荐）

不要混用一个来源的 `ScreenSpot_combined.json` 和另一个来源的 `images/`。必须从同一个 dataset row 同时生成图片和 `screenspot_eval.jsonl`，否则会出现“指令是 close，但图片是 iPad App Library”这种错配，评测结果会接近 0。

注意：`rootsautomation/ScreenSpot` 的 `bbox` 是归一化 xyxy 坐标，范围是 `[0,1]`。必须使用最新版 `src/data/build_screenspot_from_dataset.py`，它会把归一化 bbox 乘以图片宽高转成像素框。旧脚本会把 bbox 直接 round 成 `[1,1,2,2]` 这类错误小框，导致 Click Accuracy 永远接近 0。

为和队友 `person3` 的评测口径一致，最新版构建脚本会同时写入：

```text
bbox_pixel: 像素 xyxy
bbox_1000: 归一化到 [0,1000] 的 xyxy
point_1000: bbox 中心点
```

最新版评测脚本优先用 `pred_1000` 和 `gt_bbox_1000` 判断点是否落框；如果没有 `gt_bbox_1000`，才退回像素坐标评测。

队友仓库里的 `75.8%/80%` 不是基础模型 baseline：`PERSON3_RESULTS_DRAFT.md` 写的是 P3 Direct Point LoRA 训练后在 D1-Base_val_1000 上 75.8%；ScreenSpot 全量是 44.72%，其中 web 子集 89.22%，desktop/mobile 很低。不要把这些数和未微调基础模型 baseline 直接比较。

云端网络能连 Hugging Face / 镜像时，执行：

```bash
cd /mnt/workspace/gui-project

rm -rf data/raw/screenspot/images
mkdir -p data/raw/screenspot/images

python -m src.data.build_screenspot_from_dataset \
  --dataset rootsautomation/ScreenSpot \
  --split test \
  --image_dir data/raw/screenspot/images \
  --output data/splits/screenspot_eval.jsonl
```

构建完成后检查：

```bash
python - <<'PY'
import json
from pathlib import Path
from PIL import Image

img_root = Path("data/raw/screenspot/images")
rows = [json.loads(x) for x in open("data/splits/screenspot_eval.jsonl", encoding="utf-8")]
print("samples:", len(rows))
print("images:", len(list(img_root.glob("*"))))

bad = []
for s in rows:
    path = img_root / s["image"]
    if not path.exists():
        bad.append((s["image"], "missing"))
        continue
    w, h = Image.open(path).size
    x1, y1, x2, y2 = s["bbox_pixel"]
    if (w, h) != (s["img_w"], s["img_h"]) or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        bad.append((s["image"], (w, h), s["bbox_pixel"], s["instruction"]))

print("bad:", len(bad))
print("first:", rows[0])
PY
```

`bad` 必须是 0。然后随机打开前几张图，确认图片内容和 instruction 语义对得上。

### 方式 B：本地重建后打包上传（云端无网络时用）

如果云端报：

```text
[Errno 101] Network is unreachable
```

说明 ModelScope 实例不能访问 Hugging Face。不要在云端继续重试，改成本地重建 ScreenSpot，再上传到云端。

在本地执行：

```bash
cd /media/zhao/Data1/task/major_course/nlp/Lab/final_project

# 安装本地构建依赖；如果已经装过可以跳过
python -m pip install -U datasets pillow

# 删除旧的错配图片，重新从同一个 dataset row 生成图片和标注
rm -rf data/raw/screenspot/images
mkdir -p data/raw/screenspot/images

python -m src.data.build_screenspot_from_dataset \
  --dataset rootsautomation/ScreenSpot \
  --split test \
  --image_dir data/raw/screenspot/images \
  --output data/splits/screenspot_eval.jsonl

# 必须确认 bad=0
python - <<'PY'
import json
from pathlib import Path
from PIL import Image

img_root = Path("data/raw/screenspot/images")
rows = [json.loads(x) for x in open("data/splits/screenspot_eval.jsonl", encoding="utf-8")]

bad = []
for s in rows:
    path = img_root / s["image"]
    if not path.exists():
        bad.append((s["image"], "missing"))
        continue
    w, h = Image.open(path).size
    x1, y1, x2, y2 = s["bbox_pixel"]
    if (w, h) != (s["img_w"], s["img_h"]) or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        bad.append((s["image"], (w, h), s["bbox_pixel"], s["instruction"]))

print("samples:", len(rows))
print("images:", len(list(img_root.glob("*"))))
print("bad:", len(bad))
print("first:", rows[0])
PY

tar czf screenspot_data_fixed.tar.gz \
  data/raw/screenspot/images/ \
  data/splits/screenspot_eval.jsonl

ls -lh screenspot_data_fixed.tar.gz
```

上传到 ModelScope 的 `/mnt/workspace/gui-project/` 后，在云端执行：

```bash
cd /mnt/workspace/gui-project

# 清掉旧的错配图片和旧评测文件
rm -rf data/raw/screenspot/images
rm -f data/splits/screenspot_eval.jsonl

tar xzf screenspot_data_fixed.tar.gz

# 云端也检查一次，bad 必须是 0
python - <<'PY'
import json
from pathlib import Path
from PIL import Image

img_root = Path("data/raw/screenspot/images")
rows = [json.loads(x) for x in open("data/splits/screenspot_eval.jsonl", encoding="utf-8")]
bad = []
for s in rows:
    path = img_root / s["image"]
    if not path.exists():
        bad.append((s["image"], "missing"))
        continue
    w, h = Image.open(path).size
    x1, y1, x2, y2 = s["bbox_pixel"]
    if (w, h) != (s["img_w"], s["img_h"]) or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        bad.append((s["image"], (w, h), s["bbox_pixel"], s["instruction"]))
print("samples:", len(rows))
print("images:", len(list(img_root.glob("*"))))
print("bad:", len(bad))
print("first:", rows[0])
PY
```

不要再使用已经发现错配的旧 `screenspot_data.tar.gz`，要用 `screenspot_data_fixed.tar.gz`。

### 方式 C：云端直接用 datasets 保存图片（不推荐）

如果云端执行 `load_dataset` 报：

```text
ConnectionError: Couldn't reach 'rootsautomation/ScreenSpot' on the Hub
```

说明 ModelScope 实例连不上 Hugging Face，不是代码问题，直接改用方式 A。

网络可用时才尝试：

```bash
cd /mnt/workspace/gui-project

python - <<'PY'
import os
from datasets import load_dataset

out_dir = "data/raw/screenspot/images"
os.makedirs(out_dir, exist_ok=True)

ds = load_dataset("rootsautomation/ScreenSpot", split="test")
print("rows:", len(ds))
print("columns:", ds.column_names)

saved = 0
for row in ds:
    image = row.get("image")
    filename = row.get("file_name") or row.get("filename") or row.get("image_path")
    if image is None or filename is None:
        continue
    image.save(os.path.join(out_dir, filename))
    saved += 1

print("saved images:", saved)
PY
```

然后验证评测文件第一条图片能找到：

```bash
python - <<'PY'
import json
from pathlib import Path

img_root = Path("data/raw/screenspot/images")
s = json.loads(open("data/splits/screenspot_eval.jsonl", encoding="utf-8").readline())
print(s["image"], (img_root / s["image"]).exists())
PY
```

输出必须是 `True`。

如果输出 `False`，说明图片文件名和本地标注不一致，先不要推理，要先修 ScreenSpot 对齐。

---

## 6. 先跑基础模型 baseline

现有 `src/infer/run_inference.py` 默认要求 `--lora_path`，不能直接用于基础模型 baseline。基础模型 baseline 要用新增脚本：

```text
src/infer/run_inference_base.py
```

如果云端执行时报：

```text
/usr/local/bin/python: No module named src.infer.run_inference_base
```

说明当前云端代码包里还没有这个脚本。处理办法不是重新下载模型，也不是重新准备数据，而是把本地新增的文件补到云端同路径：

```text
本地: /media/zhao/Data1/task/major_course/nlp/Lab/final_project/src/infer/run_inference_base.py
云端: /mnt/workspace/gui-project/src/infer/run_inference_base.py
```

补完后在云端确认：

```bash
cd /mnt/workspace/gui-project
ls src/infer/run_inference_base.py
```

能看到这个文件后，再继续下面的 baseline。

### 6.1 定位本地模型缓存

如果已经出现过：

```text
model load ok
```

说明基础模型已经下载到某个本地缓存目录。后面跑 baseline 时不要再用远程模型名直接加载，否则 `transformers` 会反复访问 `hf-mirror.com` 检查 `processor_config.json`，网络差时会卡住。

先在云端定位本地 snapshot 目录：

```bash
cd /mnt/workspace/gui-project

MODEL_DIR=$(find /mnt/workspace /root/.cache /home -type d \
  -path "*/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/*" \
  2>/dev/null | head -n 1)

echo "$MODEL_DIR"
ls "$MODEL_DIR" | head
```

正常情况下，`echo "$MODEL_DIR"` 会输出类似：

```text
/mnt/workspace/hf_cache/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/xxxx
```

或者：

```text
/root/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/xxxx
```

再检查关键文件：

```bash
ls "$MODEL_DIR"/config.json
ls "$MODEL_DIR"/model-00001-of-00002.safetensors
ls "$MODEL_DIR" | grep -E "processor|preprocessor|tokenizer"
```

如果 `MODEL_DIR` 是空的，或者上面文件不存在，说明模型缓存没找对，先不要跑 baseline。

找到本地模型目录后，关闭联网检查：

```bash
unset HF_ENDPOINT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

目标输出：

```text
experiments/person1/base_qwen3vl/predictions_200.jsonl
```

先跑 20 条 smoke：

```bash
python -m src.infer.run_inference_base \
  --base_model "$MODEL_DIR" \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/base_qwen3vl/predictions_20.jsonl \
  --max_samples 20
```

再评测：

```bash
python - <<'PY'
import json
from src.evaluate.metrics import evaluate_predictions, print_results

preds = [json.loads(x) for x in open("experiments/person1/base_qwen3vl/predictions_20.jsonl", encoding="utf-8")]
res = evaluate_predictions(preds)
print_results(res)
PY
```

如果 20 条里面：

- `parse_success_rate` 很低：说明提示词或坐标解析有问题。
- `parse_success_rate` 高但 Click Accuracy 接近 0：要抽样看可视化，确认坐标系是否错了。

如果出现：

```text
推理完成: 20 条
解析成功: 0/20 (0.0%)
```

并且 `predictions_20.jsonl` 里的 `raw_output` 不是空，而是包含 `elements`、`error`、`coordinate`，或者类似 `{"action":"click","x":500,500}` 这种坏 JSON，说明模型已经完成推理，但输出格式没有被当前解析器识别。此时不要继续跑 200 条，也不要开始 LoRA 训练，先替换云端这两个文件为本地最新版：

```text
src/infer/run_inference_base.py
src/infer/run_inference.py
```

替换后可以直接重跑 20 条：

```bash
rm -f experiments/person1/base_qwen3vl/predictions_20.jsonl

python -m src.infer.run_inference_base \
  --base_model "$MODEL_DIR" \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/base_qwen3vl/predictions_20.jsonl \
  --max_samples 20
```

重跑后再评测。如果解析率仍然很低，再抽 3 条 `raw_output` 看模型到底输出了什么。

也可以不重跑模型，只用新版解析器后处理已有 `raw_output`。原则是：`parse_success_rate` 只是格式解析成功率，不是模型定位准确率；报告里最终看 `Overall Accuracy`。

smoke 没问题后跑 200 条：

```bash
python -m src.infer.run_inference_base \
  --base_model "$MODEL_DIR" \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/base_qwen3vl/predictions_200.jsonl \
  --max_samples 200
```

这一步是后面 LoRA 对比的基准，必须保存。

---

## 7. 准备 SeeClick 训练集

目标目录：

```text
data/raw/seeclick/
├── train.jsonl
└── images/
```

SeeClick 每条样本需要包含：

```json
{"image": "xxx.png", "instruction": "...", "output": "click (0.49, 0.40)", "data_source": "web"}
```

转换为项目统一格式：

```bash
python - <<'PY'
from src.data.seeclick_converter import convert_seeclick

convert_seeclick(
    jsonl_path="data/raw/seeclick/train.jsonl",
    image_root="data/raw/seeclick/images",
    output_path="data/processed/seeclick_unified.jsonl",
)
PY
```

再导出为 Qwen 训练格式：

```bash
python - <<'PY'
import json
from src.data.processor import save_qwen_jsonl

samples = [json.loads(x) for x in open("data/processed/seeclick_unified.jsonl", encoding="utf-8")]
save_qwen_jsonl(samples, "data/splits/seeclick_train_qwen.jsonl")
PY
```

验证前 3 条：

```bash
head -3 data/splits/seeclick_train_qwen.jsonl
```

必须看到：

- `image`
- `conversations`
- human 里有 `<image>`
- gpt 输出类似 `{"action": "click", "x": 490, "y": 400}`

---

## 8. SeeClick-LoRA 训练

先只跑 100 条 smoke：

```bash
head -100 data/splits/seeclick_train_qwen.jsonl > /tmp/seeclick_smoke.jsonl

python -m src.train.train_lora \
  --model_id "$MODEL_DIR" \
  --data /tmp/seeclick_smoke.jsonl \
  --image_root data/raw/seeclick/images \
  --output experiments/person1/seeclick_lora_smoke \
  --epochs 1 \
  --max_steps 20 \
  --batch_size 1 \
  --grad_accum 4 \
  --lora_rank 8 \
  --fp16
```

smoke 能保存 `lora_final/` 后，再跑正式训练。

注意：下面这一步才是正式实验，必须使用 `data/splits/seeclick_train_qwen.jsonl` 全量 SeeClick 训练集。不要用 5k/10k 抽样结果写报告；抽样只能用于 smoke test。

```bash
python -m src.train.train_lora \
  --model_id "$MODEL_DIR" \
  --data data/splits/seeclick_train_qwen.jsonl \
  --image_root data/raw/seeclick/images \
  --output experiments/person1/seeclick_lora_full \
  --epochs 1 \
  --batch_size 1 \
  --grad_accum 4 \
  --lora_rank 8 \
  --lr 1e-4 \
  --fp16
```

如果训练时间或显存压力太大，优先调整这些参数，而不是减少训练样本：

- `--epochs 1` 保持不变，不要加 epoch。
- `--lora_rank 8` 保持保守，不要一开始用 16/32。
- `--batch_size 1` 保持不变。
- 必要时把 `--grad_accum 4` 改成 `--grad_accum 2`，但这会改变有效 batch。
- 如果代码支持图片像素上限，再降低输入图片分辨率。

---

## 9. LoRA 后在同一份 ScreenSpot 上评测

先评测 200 条，和 baseline 对齐：

```bash
python -m src.infer.run_inference \
  --base_model "$MODEL_DIR" \
  --lora_path experiments/person1/seeclick_lora_full/lora_final \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/seeclick_lora_full/predictions_200.jsonl \
  --max_samples 200
```

然后比较 baseline 和 LoRA：

```bash
python - <<'PY'
import json
from src.evaluate.metrics import evaluate_predictions, compare_experiments

paths = {
    "Base-Qwen3VL": "experiments/person1/base_qwen3vl/predictions_200.jsonl",
    "SeeClick-LoRA-Full": "experiments/person1/seeclick_lora_full/predictions_200.jsonl",
}

results = {}
for name, path in paths.items():
    preds = [json.loads(x) for x in open(path, encoding="utf-8")]
    results[name] = evaluate_predictions(preds)

compare_experiments(results, "outputs/person1_seeclick_comparison_200.json")
PY
```

如果 200 条结果合理，再跑完整 ScreenSpot：

```bash
python -m src.infer.run_inference_base \
  --base_model "$MODEL_DIR" \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/base_qwen3vl/predictions_full.jsonl

python -m src.infer.run_inference \
  --base_model "$MODEL_DIR" \
  --lora_path experiments/person1/seeclick_lora_full/lora_final \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/seeclick_lora_full/predictions_full.jsonl
```

---

## 10. 需要新增或检查的代码

当前仓库里已经有：

- `src/data/seeclick_converter.py`
- `src/data/processor.py`
- `src/evaluate/metrics.py`
- `src/infer/run_inference.py`
- `src/train/train_lora.py`

但新实验至少还需要确认这两点：

1. 新增 `src/infer/run_inference_base.py`
   - 和 `run_inference.py` 基本相同
   - 不加载 `PeftModel`
   - 输出字段保持一致，方便同一个评测脚本计算指标

2. 检查 `src/train/train_lora.py`
   - 训练数据是 `seeclick_train_qwen.jsonl`
   - 图片路径是 `data/raw/seeclick/images`
   - Qwen3-VL 的 image token 和真实图片数量必须一致
   - LoRA + gradient checkpointing 时要有：

```python
model.config.use_cache = False
model = get_peft_model(model, lora_config)
model.enable_input_require_grads()
```

否则可能出现：

```text
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

---

## 11. 最终要交付什么

不提交大模型权重，不提交 SeeClick/ScreenSpot 原图。

建议提交：

```text
src/
configs/
data/splits/screenspot_eval.jsonl
data/splits/seeclick_train_qwen.jsonl     # 如果体积允许；不允许就只提交生成脚本和说明
experiments/person1/base_qwen3vl/predictions_200.jsonl
experiments/person1/seeclick_lora_full/predictions_200.jsonl
outputs/person1_seeclick_comparison_200.json
docs/report_person1.md
docs/plan_person1_complete.md
requirements.txt
README.md
```

LoRA 权重如果超过提交限制，可以不放进主压缩包，单独上传网盘或让队友按命令复现。报告里说明：

```text
LoRA adapter 权重未放入主提交包，原因是课程平台单文件大小限制。实验结果由保存的 predictions_*.jsonl 和评测脚本复现。
```

---

## 12. 当前下一步

如果你已经看到：

```text
model load ok
pc_...png True
```

说明基础模型和 ScreenSpot 图片都已经 OK。当前下一步不是重新加载模型，也不是重新下载 ScreenSpot，而是补齐 baseline 脚本、定位本地模型目录，然后跑 20 条基础模型推理：

```bash
cd /mnt/workspace/gui-project
ls src/infer/run_inference_base.py
```

如果文件不存在，先上传/粘贴本地的：

```text
src/infer/run_inference_base.py
```

然后定位本地模型缓存：

```bash
MODEL_DIR=$(find /mnt/workspace /root/.cache /home -type d \
  -path "*/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/*" \
  2>/dev/null | head -n 1)

echo "$MODEL_DIR"
ls "$MODEL_DIR"/config.json
ls "$MODEL_DIR"/model-00001-of-00002.safetensors
ls "$MODEL_DIR" | grep -E "processor|preprocessor|tokenizer"
```

如果 `MODEL_DIR` 有值且文件存在，关闭联网检查：

```bash
unset HF_ENDPOINT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

然后运行 baseline：

```bash
python -m src.infer.run_inference_base \
  --base_model "$MODEL_DIR" \
  --eval_data data/splits/screenspot_eval.jsonl \
  --image_root data/raw/screenspot/images \
  --output experiments/person1/base_qwen3vl/predictions_20.jsonl \
  --max_samples 20
```

这一步完成后，再计算 20 条 baseline 的 Click Accuracy，确认坐标解析和评测流程正确。
