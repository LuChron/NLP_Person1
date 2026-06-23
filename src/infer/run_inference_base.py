#!/usr/bin/env python3
"""
ScreenSpot baseline inference with the base Qwen3-VL model.

This script keeps the output format aligned with src.infer.run_inference,
but does not load a LoRA adapter.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


USER_PROMPT = (
    "<image>\n"
    "You are a GUI grounding model. Find the screen element that should be clicked.\n"
    "Use normalized coordinates in the range 0-1000, where (0,0) is the top-left "
    "and (1000,1000) is the bottom-right of the image.\n"
    "Instruction: {instruction}\n"
    "Return exactly one JSON object and nothing else:\n"
    "{\"action\":\"click\",\"x\":500,\"y\":500}"
)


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


def parse_coordinate_lenient(output_text: str) -> dict | None:
    """宽容版解析：返回 {x, y, source}，失败返回 None。"""
    # 1) 完整或嵌套 JSON，对 Qwen 的 {"elements":[{"coordinate":[x,y]}]} 输出有效。
    for obj in _iter_json_objects(output_text):
        found = _walk_for_coordinate(obj)
        if found is not None:
            return {"x": found[0], "y": found[1], "source": "json"}

    # 2) 散装键值：coordinate: [x, y] / point: [x, y]
    keyed_arr_match = re.search(
        r'["\']?(?:coordinate|coordinates|point|position)["\']?\s*:\s*\[\s*(\d+)\s*[,，]\s*(\d+)\s*\]',
        output_text,
        re.IGNORECASE,
    )
    if keyed_arr_match:
        return {
            "x": int(keyed_arr_match.group(1)),
            "y": int(keyed_arr_match.group(2)),
            "source": "keyed_array",
        }

    # 3) click(x, y)
    click_match = re.search(r"click\s*\((\d+)\s*[,，]\s*(\d+)\)", output_text, re.IGNORECASE)
    if click_match:
        return {"x": int(click_match.group(1)), "y": int(click_match.group(2)), "source": "click"}

    # 4) JSON 散装键值：x: 数字, y: 数字（无花括号）
    kv_match = re.search(r'["\']?x["\']?\s*[:=]\s*(\d+)[,，\s]+["\']?y["\']?\s*[:=]\s*(\d+)', output_text)
    if kv_match:
        return {"x": int(kv_match.group(1)), "y": int(kv_match.group(2)), "source": "kv"}

    # 5) 坏 JSON: {"action":"click","x":500,500}
    malformed_x_pair = re.search(
        r'["\']x["\']\s*:\s*(\d+)\s*[,，]\s*(\d+)\s*(?:[}\]]|$)',
        output_text,
    )
    if malformed_x_pair:
        return {
            "x": int(malformed_x_pair.group(1)),
            "y": int(malformed_x_pair.group(2)),
            "source": "malformed_x_pair",
        }

    # 6) 裸 (x, y)
    coord_match = re.search(r"\((\d+)\s*[,，]\s*(\d+)\)", output_text)
    if coord_match:
        return {"x": int(coord_match.group(1)), "y": int(coord_match.group(2)), "source": "paren"}

    return None


def parse_coordinate_1000(output_text: str) -> tuple[int, int] | None:
    result = parse_coordinate_lenient(output_text)
    if result is None:
        return None
    x, y = result["x"], result["y"]
    if 0 <= x <= 1000 and 0 <= y <= 1000:
        return x, y
    return None


def load_model(base_model_id: str):
    print(f"加载基础模型: {base_model_id}")
    processor = AutoProcessor.from_pretrained(base_model_id)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    return model, processor


def run_inference(
    model,
    processor,
    image_path: str,
    instruction: str,
    max_new_tokens: int = 128,
) -> tuple[tuple[int, int] | None, str]:
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        return None, f"IMAGE_ERROR: {e}"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": USER_PROMPT.replace("{instruction}", instruction)},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[img],
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    output_text = processor.batch_decode(
        [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    return parse_coordinate_1000(output_text), output_text


def main():
    parser = argparse.ArgumentParser(description="ScreenSpot baseline inference")
    parser.add_argument("--base_model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--eval_data", required=True)
    parser.add_argument("--image_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    samples = []
    with open(args.eval_data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if args.max_samples:
        samples = samples[:args.max_samples]

    print("\n" + "=" * 50)
    print("ScreenSpot 基础模型推理")
    print("=" * 50)
    print(f"  基础模型: {args.base_model}")
    print(f"  评测集: {len(samples)} 条")
    print(f"  输出: {args.output}")

    model, processor = load_model(args.base_model)

    debug_shown = 0
    predictions = []
    for s in tqdm(samples, desc="推理"):
        img_path = os.path.join(args.image_root, s["image"])
        coord, raw_output = run_inference(
            model,
            processor,
            img_path,
            s["instruction"],
            max_new_tokens=args.max_new_tokens,
        )

        # —— debug：打印前 3 条的 raw_output 和解析结果 ——
        if debug_shown < 3:
            lenient = parse_coordinate_lenient(raw_output)
            print(f"\n  [DEBUG #{debug_shown+1}] id={s['id']}, instruction={s['instruction']!r}")
            print(f"  [DEBUG] raw_output = {raw_output[:300]}")
            print(f"  [DEBUG] parse_coordinate_lenient = {lenient}")
            print(f"  [DEBUG] parse_coordinate_1000 = {coord}")
            debug_shown += 1

        pred_pixel = None
        if coord is not None:
            pred_pixel = [
                round(coord[0] / 1000 * s["img_w"]),
                round(coord[1] / 1000 * s["img_h"]),
            ]

        predictions.append(
            {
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
                "img_w": s["img_w"],
                "img_h": s["img_h"],
            }
        )

    with open(args.output, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")

    success = sum(1 for pred in predictions if pred["parse_success"])
    print(f"\n  推理完成: {len(predictions)} 条")
    print(f"  解析成功: {success}/{len(predictions)} ({success / max(len(predictions), 1):.1%})")
    print(f"  保存到: {args.output}")

    # —— 失败原因汇总 ——
    no_match = 0
    out_of_range = 0
    for pred in predictions:
        if not pred["parse_success"]:
            lenient = parse_coordinate_lenient(pred["raw_output"])
            if lenient is None:
                no_match += 1
            else:
                out_of_range += 1
    if no_match or out_of_range:
        print(f"  失败分析: 无法匹配格式={no_match}, 坐标超出[0,1000]范围={out_of_range}")


if __name__ == "__main__":
    main()
