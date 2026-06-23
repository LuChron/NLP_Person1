#!/bin/bash
# ──────────────────────────────────────────────────────
# 一键推理 + 评测三个版本（1号实验）
# 用法: bash src/infer/run_all_eval.sh
# ──────────────────────────────────────────────────────
set -e

# 配置
BASE_MODEL="Qwen/Qwen3-VL-4B-Instruct"
IMAGE_ROOT="data/raw/screenspot/images"
EVAL_DATA="data/splits/screenspot_eval.jsonl"
OUTPUT_DIR="experiments/person1"

echo "=============================================="
echo "1号实验: 三版本 ScreenSpot 推理 + 评测"
echo "开始时间: $(date)"
echo "=============================================="

# 1. 推理 D1-Base
echo ""
echo ">>> 推理 D1-Base"
python -m src.infer.run_inference \
  --lora_path $OUTPUT_DIR/D1-Base/lora_final \
  --eval_data $EVAL_DATA \
  --image_root $IMAGE_ROOT \
  --output $OUTPUT_DIR/D1-Base/predictions.jsonl

# 2. 推理 D1-Balanced
echo ""
echo ">>> 推理 D1-Balanced"
python -m src.infer.run_inference \
  --lora_path $OUTPUT_DIR/D1-Balanced/lora_final \
  --eval_data $EVAL_DATA \
  --image_root $IMAGE_ROOT \
  --output $OUTPUT_DIR/D1-Balanced/predictions.jsonl

# 3. 推理 D1-Hard
echo ""
echo ">>> 推理 D1-Hard"
python -m src.infer.run_inference \
  --lora_path $OUTPUT_DIR/D1-Hard/lora_final \
  --eval_data $EVAL_DATA \
  --image_root $IMAGE_ROOT \
  --output $OUTPUT_DIR/D1-Hard/predictions.jsonl

# 4. 对比
echo ""
echo ">>> 实验对比"
python -m src.evaluate.run_comparison \
  --base $OUTPUT_DIR/D1-Base/predictions.jsonl \
  --balanced $OUTPUT_DIR/D1-Balanced/predictions.jsonl \
  --hard $OUTPUT_DIR/D1-Hard/predictions.jsonl \
  --output outputs/comparison

echo ""
echo "=============================================="
echo "全部完成！"
echo "结果:"
echo "  对比表: outputs/comparison/comparison_report.md"
echo "  对比图: outputs/comparison/figures/"
echo "=============================================="
