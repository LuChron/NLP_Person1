#!/usr/bin/env python3
"""
Qwen3-VL-4B LoRA 训练脚本 — 1号: 训练数据组合实验

用法:
  # 训练一个版本
  python -m src.train.train_lora --data data/splits/D1-Base_train_qwen.jsonl \
    --image_root data/raw/os_atlas/mobile_domain/rico_imgs/combined \
    --output experiments/person1/D1-Base

  # 一键训练三个版本
  bash src/train/run_all.sh

依赖:
  pip install torch==2.6.0+cu118 transformers==4.57.0 accelerate peft datasets
"""

import argparse
import json
import os
import sys
import torch
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset
from PIL import Image


# ── 参数 ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Qwen3-VL-4B LoRA 训练")
    # 数据
    parser.add_argument("--data", required=True, help="训练数据 JSONL (Qwen 对话格式)")
    parser.add_argument("--val_data", default=None, help="验证数据 JSONL (可选)")
    parser.add_argument("--image_root", required=True, help="图片根目录")
    # 模型
    parser.add_argument("--model_id", default="Qwen/Qwen3-VL-4B-Instruct", help="基础模型")
    # LoRA
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    # 训练
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--min_visual_tokens", type=int, default=256)
    parser.add_argument("--max_visual_tokens", type=int, default=512)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    # 其他
    parser.add_argument("--resume_from", default=None, help="恢复训练的 checkpoint")
    return parser.parse_args()


# ── 数据加载 ──────────────────────────────────────────

def load_qwen_data(jsonl_path: str, image_root: str) -> Dataset:
    """加载 Qwen 对话格式的 JSONL 数据。"""
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    print(f"  加载数据: {len(samples)} 条")

    # 构建 messages 格式
    dataset_dict = {"messages": [], "images": []}
    for s in samples:
        img_path = os.path.join(image_root, s["image"])
        if not os.path.isfile(img_path):
            continue

        conv = s["conversations"]
        # Qwen3-VL 要求的 messages 格式
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": _extract_text(conv[0]["value"])},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": conv[1]["value"]}],
            },
        ]
        dataset_dict["messages"].append(messages)
        dataset_dict["images"].append(img_path)

    ds = Dataset.from_dict(dataset_dict)
    print(f"  有效样本: {len(ds)} 条")
    return ds


def _extract_text(value: str) -> str:
    """从 human 值中提取纯文本，去掉所有 <image> 占位符。"""
    return value.replace("<image>", "").strip()


# ── 数据预处理 ────────────────────────────────────────

class PreprocessCollator:
    """将 messages 转为模型输入，SFT 只训练 assistant 回答部分。"""

    def __init__(self, processor, max_length=2048):
        self.processor = processor
        self.max_length = max_length

    @staticmethod
    def _keep_single_image_pad(text: str) -> str:
        """每条样本只有一张图，避免 processor 产生多余 image placeholder。"""
        token = "<|image_pad|>"
        first = text.find(token)
        if first < 0:
            return text
        return text[: first + len(token)] + text[first + len(token) :].replace(token, "")

    @staticmethod
    def _find_subsequence(seq: list[int], sub: list[int]) -> int | None:
        """返回 sub 在 seq 中首次出现的位置。"""
        if not sub or len(sub) > len(seq):
            return None
        limit = len(seq) - len(sub) + 1
        for i in range(limit):
            if seq[i : i + len(sub)] == sub:
                return i
        return None

    def __call__(self, batch):
        messages_list = [item["messages"] for item in batch]
        answer_texts = [
            item["messages"][-1]["content"][0]["text"].strip()
            for item in batch
        ]

        # 所有文本先做 apply_chat_template
        full_texts = [
            self._keep_single_image_pad(
                self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
            for messages in messages_list
        ]

        images = [Image.open(item["images"]).convert("RGB") for item in batch]

        # ─── 同一次 tokenize 带图片（保证 image pad 数一致） ───
        inputs = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = torch.full_like(inputs["input_ids"], -100)

        # SFT 只训练 assistant 的 JSON 答案。不要用 prompt 长度切分：
        # Qwen3-VL 会按图片尺寸展开 image token，单独编码 prompt 容易和 full 输入长度不一致。
        for i, answer in enumerate(answer_texts):
            variants = [
                answer,
                "\n" + answer,
                answer + "<|im_end|>",
                "\n" + answer + "<|im_end|>",
            ]
            input_ids = inputs["input_ids"][i].tolist()
            span = None
            for variant in variants:
                answer_ids = self.processor.tokenizer(
                    variant,
                    add_special_tokens=False,
                ).input_ids
                start = self._find_subsequence(input_ids, answer_ids)
                if start is not None:
                    span = (start, start + len(answer_ids))
                    break

            if span is None:
                raise ValueError(
                    "Cannot locate assistant answer tokens in encoded input. "
                    f"answer={answer!r}; full_text_head={full_texts[i][:500]!r}"
                )

            start, end = span
            labels[i, start:end] = inputs["input_ids"][i, start:end]

        inputs["labels"] = labels

        # ─── 第一次 batch 打印 label 统计（排查天文 loss） ───
        if not hasattr(self, "_debug_printed"):
            self._debug_printed = True
            valid = (labels != -100).sum().item()
            total = labels.numel()
            print(f"\n[DEBUG Collator] 首 batch 统计:")
            print(f"  labels shape: {labels.shape}")
            print(f"  有效 label 数 / 总数: {valid} / {total} ({valid/total:.2%})")
            if valid > 0:
                mask = labels != -100
                val_ids = labels[mask]
                print(f"  有效 label id 范围: [{val_ids.min().item()}, {val_ids.max().item()}]")
                print(f"  有效 label 文本片段: {self.processor.decode(val_ids[:50])}")
            # 打印一条 assistant 应该预测的文本
            print(f"  完整对话模板实例:\n{full_texts[0][:200]}")

        return inputs


# ── 评测 ──────────────────────────────────────────────

def compute_metrics_for_trainer(eval_pred):
    """训练过程中的简单评测（仅作参考，精确评测用 evaluate/ 下的脚本）。"""
    return {"dummy": 0.0}


# ── 训练 ──────────────────────────────────────────────

def train():
    args = parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置
    print(f"\n{'='*50}")
    print(f"训练配置")
    print(f"{'='*50}")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")
    print()

    # 1. 加载数据和模型
    print("加载数据...")
    train_ds = load_qwen_data(args.data, args.image_root)

    if args.val_data:
        print("加载验证数据...")
        val_ds = load_qwen_data(args.val_data, args.image_root)
    else:
        val_ds = None

    print("加载模型...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16 if args.fp16 else torch.bfloat16 if args.bf16 else "auto",
        device_map="auto",
        attn_implementation="sdpa",  # V100 不支持 FlashAttention2
    )
    model.config.use_cache = False
    processor = AutoProcessor.from_pretrained(args.model_id)
    # Qwen3-VL uses a 32x spatial compression ratio. Limit visual tokens so the
    # assistant JSON answer is not truncated out of the sequence.
    processor.image_processor.size = {
        "shortest_edge": args.min_visual_tokens * 32 * 32,
        "longest_edge": args.max_visual_tokens * 32 * 32,
    }

    # 2. LoRA 配置
    print("配置 LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    # 3. 训练参数
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        fp16=args.fp16,
        bf16=args.bf16,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        eval_strategy="no" if val_ds is None else "steps",
        eval_steps=200,
        remove_unused_columns=False,
        dataloader_num_workers=0,   # V100 上避免多进程问题
        report_to="none",
        seed=args.seed,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_steps=20,
    )

    # 数据预处理
    collator = PreprocessCollator(processor, max_length=args.max_length)

    # 4. 训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=processor,
    )

    print(f"\n开始训练...")
    trainer.train(resume_from_checkpoint=args.resume_from)

    # 5. 保存
    trainer.save_model(str(output_dir / "lora_final"))
    processor.save_pretrained(str(output_dir / "lora_final"))
    print(f"模型保存到: {output_dir / 'lora_final'}")


if __name__ == "__main__":
    train()
