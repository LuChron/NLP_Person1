#!/usr/bin/env python3
"""
批量推理脚本 — 在 ScreenSpot 上评测 LoRA 模型

用法:
  # 评测一个 LoRA 权重
  python -m src.infer.run_inference \
    --lora_path experiments/person1/D1-Base/lora_final \
    --eval_data data/splits/screenspot_eval.jsonl \
    --image_root data/raw/screenspot/images \
    --output experiments/person1/D1-Base/predictions.jsonl

  # 一键评测三个版本
  bash src/infer/run_all_eval.sh
"""

import argparse
import json
import os
import re
import sys
import torch
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor,
)
from peft import PeftModel
from PIL import Image
from tqdm import tqdm


# ── 提示词模板 ────────────────────────────────────────

SYS_PROMPT = "You are a GUI grounding assistant. Locate the target element on the screen."
USER_PROMPT = (
    "<image>\n"
    "You are a GUI grounding model. Find the screen element that should be clicked.\n"
    "Use normalized coordinates in the range 0-1000, where (0,0) is the top-left "
    "and (1000,1000) is the bottom-right of the image.\n"
    "Instruction: {instruction}\n"
    "Return exactly one JSON object and nothing else:\n"
    "{\"action\":\"click\",\"x\":500,\"y\":500}"
)


# ── 坐标解析 ──────────────────────────────────────────

def _walk_for_coordinate(obj) -> tuple[int, int] | None:
    if isinstance(obj, dict):
        for x_key in ("x", "X", "col", "column"):
            for y_key in ("y", "Y", "row"):
                if x_key in obj and y_key in obj:
                    return int(float(obj[x_key])), int(float(obj[y_key]))
        for key in ("coordinate", "coordinates", "point", "position", "click"):
            value = obj.get(key)
            if isinstance(value, list) and len(value) >= 2:
                if isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
                    return int(float(value[0])), int(float(value[1]))
        for value in obj.values():
            found = _walk_for_coordinate(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            return int(float(obj[0])), int(float(obj[1]))
        for value in obj:
            found = _walk_for_coordinate(value)
            if found is not None:
                return found
    return None


def _iter_json_objects(text: str):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
            yield obj
        except json.JSONDecodeError:
            continue


def parse_coordinate(output_text: str) -> tuple[int, int] | None:
    """
    从模型输出中解析 (x, y) 坐标。

    支持的格式:
      {"action": "click", "x": 947, "y": 69}
      click (947, 69)
      (947, 69)
    """
    # 尝试完整或嵌套 JSON，兼容 {"elements":[{"coordinate":[x,y]}]}。
    for obj in _iter_json_objects(output_text):
        found = _walk_for_coordinate(obj)
        if found is not None:
            return found

    keyed_arr_match = re.search(
        r'["\']?(?:coordinate|coordinates|point|position)["\']?\s*:\s*\[\s*(\d+)\s*[,，]\s*(\d+)\s*\]',
        output_text,
        re.IGNORECASE,
    )
    if keyed_arr_match:
        return (int(keyed_arr_match.group(1)), int(keyed_arr_match.group(2)))

    # 尝试 click (x, y) 格式
    try:
        click_match = re.search(r'click\s*\((\d+)\s*[,，]\s*(\d+)\)', output_text)
        if click_match:
            return (int(click_match.group(1)), int(click_match.group(2)))
    except (ValueError, AttributeError):
        pass

    # 尝试纯 (x, y) 格式
    try:
        coord_match = re.search(r'\((\d+)\s*[,，]\s*(\d+)\)', output_text)
        if coord_match:
            return (int(coord_match.group(1)), int(coord_match.group(2)))
    except (ValueError, AttributeError):
        pass

    try:
        kv_match = re.search(r'["\']?x["\']?\s*[:=]\s*(\d+)[,，\s]+["\']?y["\']?\s*[:=]\s*(\d+)', output_text)
        if kv_match:
            return (int(kv_match.group(1)), int(kv_match.group(2)))
    except (ValueError, AttributeError):
        pass

    try:
        malformed_x_pair = re.search(
            r'["\']x["\']\s*:\s*(\d+)\s*[,，]\s*(\d+)\s*(?:[}\]]|$)',
            output_text,
        )
        if malformed_x_pair:
            return (int(malformed_x_pair.group(1)), int(malformed_x_pair.group(2)))
    except (ValueError, AttributeError):
        pass

    return None


def parse_coordinate_1000(output_text: str) -> tuple[int, int] | None:
    """
    解析坐标并确保在 [0, 1000] 范围内。
    """
    coord = parse_coordinate(output_text)
    if coord:
        x, y = coord
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            return (x, y)
    return None


# ── 推理 ──────────────────────────────────────────────

def load_model(lora_path: str, base_model_id: str = "Qwen/Qwen3-VL-4B-Instruct"):
    """加载 LoRA 模型。"""
    print(f"加载基础模型: {base_model_id}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    print(f"加载 LoRA 权重: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)
    processor = AutoProcessor.from_pretrained(base_model_id)
    return model, processor


def run_inference(
    model,
    processor,
    image_path: str,
    instruction: str,
    max_new_tokens: int = 128,
    temperature: float = 0.1,
) -> tuple[str | None, str]:
    """
    对一张图片执行单步推理。

    Returns:
        (coord_1000_or_None, raw_output)
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        return None, f"IMAGE_ERROR: {e}"

    # 构造对话
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": USER_PROMPT.replace("{instruction}", instruction)},
            ],
        }
    ]

    # 应用 chat template
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[img],
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    # 生成
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=False,
            top_p=None,
        )

    # 解码
    output_text = processor.batch_decode(
        [out_ids[len(in_ids):] for in_ids, out_ids in
         zip(inputs.input_ids, generated_ids)],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    # 解析坐标
    coord = parse_coordinate_1000(output_text)
    return coord, output_text


def inference_main():
    parser = argparse.ArgumentParser(description="ScreenSpot 批量推理")
    parser.add_argument("--lora_path", required=True, help="LoRA 权重路径")
    parser.add_argument("--base_model", default="Qwen/Qwen3-VL-4B-Instruct", help="基础模型")
    parser.add_argument("--eval_data", required=True, help="评测数据 JSONL (screenspot_eval.jsonl)")
    parser.add_argument("--image_root", required=True, help="图片根目录")
    parser.add_argument("--output", required=True, help="预测结果输出路径")
    parser.add_argument("--max_samples", type=int, default=None, help="最大推理样本数（调试用）")
    parser.add_argument("--batch_size", type=int, default=1, help="批大小（当前固定为1）")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # 加载评测数据
    eval_samples = []
    with open(args.eval_data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                eval_samples.append(json.loads(line))

    if args.max_samples:
        eval_samples = eval_samples[:args.max_samples]

    print(f"\n{'='*50}")
    print(f"ScreenSpot 批量推理")
    print(f"{'='*50}")
    print(f"  模型: {args.lora_path}")
    print(f"  评测集: {len(eval_samples)} 条")
    print(f"  输出: {args.output}")

    # 加载模型
    model, processor = load_model(args.lora_path, args.base_model)
    model.eval()

    # 推理
    predictions = []
    for s in tqdm(eval_samples, desc="推理"):
        img_path = os.path.join(args.image_root, s["image"])
        instruction = s["instruction"]

        coord, raw_output = run_inference(
            model, processor, img_path, instruction,
            max_new_tokens=args.max_new_tokens,
        )

        # 将 [0,1000] 坐标还原为像素坐标
        img_w, img_h = s["img_w"], s["img_h"]
        pred_pixel = None
        if coord:
            pred_pixel = [
                round(coord[0] / 1000 * img_w),
                round(coord[1] / 1000 * img_h),
            ]

        pred_entry = {
            "id": s["id"],
            "image": s["image"],
            "instruction": s["instruction"],
            "gt_bbox": s["bbox_pixel"],
            "gt_bbox_1000": s.get("bbox_1000"),
            "gt_point_1000": s["point_1000"],
            "pred_xy": pred_pixel,
            "pred_1000": list(coord) if coord else None,
            "parse_success": coord is not None,
            "raw_output": raw_output,
            "platform": s["platform"],
            "target_type": s["target_type"],
            "img_w": img_w,
            "img_h": img_h,
        }
        predictions.append(pred_entry)

    # 保存预测结果
    with open(args.output, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # 统计
    success = sum(1 for p in predictions if p["parse_success"])
    print(f"\n  推理完成: {len(predictions)} 条")
    print(f"  解析成功: {success}/{len(predictions)} ({success/max(len(predictions),1):.1%})")
    print(f"  保存到: {args.output}")


if __name__ == "__main__":
    inference_main()
