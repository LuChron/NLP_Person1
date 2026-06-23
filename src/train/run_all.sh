#!/bin/bash
# ──────────────────────────────────────────────────────
# 一键训练三个数据版本（1号实验）
# 用法: bash src/train/run_all.sh
# ──────────────────────────────────────────────────────
set -e

# 配置 —— 根据实际路径修改
MODEL_ID="Qwen/Qwen3-VL-4B-Instruct"
IMAGE_ROOT="data/raw/os_atlas/mobile_domain/rico_imgs/combined"
DATA_DIR="data/splits"
OUTPUT_DIR="experiments/person1"

# 训练参数
LR=2e-4
EPOCHS=3
BATCH_SIZE=1
GRAD_ACCUM=8
LORA_RANK=16

echo "=============================================="
echo "1号实验: 三版本 LoRA 训练"
echo "开始时间: $(date)"
echo "=============================================="

# 训练 D1-Base
echo ""
echo ">>> 训练 D1-Base ($(wc -l < $DATA_DIR/D1-Base_train_qwen.jsonl) 条)"
python -m src.train.train_lora \
  --data $DATA_DIR/D1-Base_train_qwen.jsonl \
  --image_root $IMAGE_ROOT \
  --model_id $MODEL_ID \
  --output $OUTPUT_DIR/D1-Base \
  --lr $LR \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --grad_accum $GRAD_ACCUM \
  --lora_rank $LORA_RANK \
  --fp16

# 训练 D1-Balanced
echo ""
echo ">>> 训练 D1-Balanced ($(wc -l < $DATA_DIR/D1-Balanced_train_qwen.jsonl) 条)"
python -m src.train.train_lora \
  --data $DATA_DIR/D1-Balanced_train_qwen.jsonl \
  --image_root $IMAGE_ROOT \
  --model_id $MODEL_ID \
  --output $OUTPUT_DIR/D1-Balanced \
  --lr $LR \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --grad_accum $GRAD_ACCUM \
  --lora_rank $LORA_RANK \
  --fp16

# 训练 D1-Hard
echo ""
echo ">>> 训练 D1-Hard ($(wc -l < $DATA_DIR/D1-Hard_train_qwen.jsonl) 条)"
python -m src.train.train_lora \
  --data $DATA_DIR/D1-Hard_train_qwen.jsonl \
  --image_root $IMAGE_ROOT \
  --model_id $MODEL_ID \
  --output $OUTPUT_DIR/D1-Hard \
  --lr $LR \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --grad_accum $GRAD_ACCUM \
  --lora_rank $LORA_RANK \
  --fp16

echo ""
echo "=============================================="
echo "训练全部完成！"
echo "权重保存在:"
echo "  $OUTPUT_DIR/D1-Base/lora_final"
echo "  $OUTPUT_DIR/D1-Balanced/lora_final"
echo "  $OUTPUT_DIR/D1-Hard/lora_final"
echo "=============================================="
