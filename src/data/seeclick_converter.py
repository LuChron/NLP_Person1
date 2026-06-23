"""
SeeClick / ScreenSpot 数据格式转换器

将 SeeClick 预训练数据和 ScreenSpot 测试数据转换为项目统一格式。

SeeClick JSON（每行）:
  {"image": "path", "instruction": "...", "output": "click (0.49, 0.40)", "data_source": "web"}

ScreenSpot JSON（每项）:
  {"img_filename": "x.png", "annotations": [{"bbox": [x,y,w,h], "instruction": "...", "data_type": "icon", "data_source": "iOS"}]}

统一格式:
  {"id": "...", "image": "...", "instruction": "...", "bbox_pixel": [x1,y1,x2,y2],
   "point_1000": [x,y], "platform": "mobile", "target_type": "icon", "source": "seeclick"}
"""

import json
import os
from pathlib import Path
from typing import Optional

from PIL import Image

from src.common.coord import (
    bbox_to_point_1000,
    is_bbox_valid,
)
from src.data.processor import to_unified_format, save_jsonl


# ── 平台映射表 ────────────────────────────────────────

SCREENSPOT_SOURCE_TO_PLATFORM = {
    "iOS": "mobile",
    "Android": "mobile",
    "macOS": "desktop",
    "Windows": "desktop",
    "Web": "web",
}

SCREENSPOT_TYPE_MAP = {
    "icon": "icon",
    "text": "text",
}

# SeeClick 预训练数据的 data_source 到 platform 映射
SEECLICK_SOURCE_TO_PLATFORM = {
    "web": "web",
    "mobile": "mobile",
    "ios": "mobile",
    "android": "mobile",
    "desktop": "desktop",
    "macos": "desktop",
    "windows": "desktop",
}


# ── BBOX 格式工具 ─────────────────────────────────────

def _xywh_to_xyxy(bbox: list[int]) -> list[int]:
    """[x, y, w, h] → [x1, y1, x2, y2]"""
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


# ── ScreenSpot 解析 ──────────────────────────────────

def parse_screenspot_json(
    json_path: str,
    image_root: str,
) -> list[dict]:
    """
    解析 ScreenSpot JSON 标注文件。

    ScreenSpot 文件结构:
    [
      {
        "img_filename": "xxx.png",
        "annotations": [
          {"bbox": [x,y,w,h], "instruction": "...", "data_type": "icon", "data_source": "iOS"},
          ...
        ]
      },
      ...
    ]
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    for item in raw:
        img_file = item["img_filename"]
        for ann in item["annotations"]:
            # 提取字段
            bbox_xywh = ann["bbox"]
            bbox_xyxy = _xywh_to_xyxy(bbox_xywh)
            instruction = ann["instruction"].strip()
            target_type = SCREENSPOT_TYPE_MAP.get(
                ann.get("data_type", ""), "other"
            )
            source_platform = ann.get("data_source", "Web")
            platform = SCREENSPOT_SOURCE_TO_PLATFORM.get(
                source_platform, "web"
            )
            source_name = ann.get("data_source", "screenspot")

            img_path = os.path.join(image_root, img_file)
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
            except Exception:
                continue

            if not is_bbox_valid(bbox_xyxy, w, h):
                continue

            point_x, point_y = bbox_to_point_1000(bbox_xyxy, w, h)

            sample = {
                "id": f"screenspot_{img_file}_{len(samples):04d}",
                "image": img_file,
                "instruction": instruction,
                "bbox_pixel": bbox_xyxy,
                "point_1000": [point_x, point_y],
                "platform": platform,
                "target_type": target_type,
                "source": "screenspot",
            }
            samples.append(sample)

    print(f"[ScreenSpot] 解析 {json_path}: {len(samples)} 条")
    return samples


# ── SeeClick预训练数据解析 ─────────────────────────────

def parse_seeclick_jsonl(
    jsonl_path: str,
    image_root: str,
    source_name: str = "seeclick",
) -> list[dict]:
    """
    解析 SeeClick 预训练 JSONL 数据。

    SeeClick 格式（每行）:
      {"image": "path/to/img.png", "instruction": "... 点击?",
       "output": "click (0.49, 0.40)", "data_source": "web"}

    output 中的坐标是 [0,1] 归一化的。
    """
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue

            img_rel = raw.get("image", "")
            if not img_rel:
                continue

            # 将 output 解析为归一化坐标
            output = raw.get("output", "")
            norm_x, norm_y = _parse_seeclick_output(output)
            if norm_x is None:
                continue

            instruction = raw.get("instruction", "").strip()
            if not instruction:
                continue

            # 从 instruction 中提取 "如果..." 前缀的处理
            # SeeClick 的 instruction 通常以 "In the interface, ..." 开头
            # 简化成纯指令文本
            instruction = _clean_seeclick_instruction(instruction)

            img_path = os.path.join(image_root, img_rel)
            try:
                with Image.open(img_path) as img:
                    w_px, h_px = img.size
            except Exception:
                continue

            # 归一化 [0,1] → [0,1000]
            point_1000 = [
                round(norm_x * 1000),
                round(norm_y * 1000),
            ]
            if not (0 <= point_1000[0] <= 1000 and 0 <= point_1000[1] <= 1000):
                continue

            data_source = raw.get("data_source", "web").lower()
            platform = SEECLICK_SOURCE_TO_PLATFORM.get(data_source, "web")
            target_type = raw.get("data_type", "other")

            sample = {
                "id": f"{source_name}_{i:06d}",
                "image": img_rel,
                "instruction": instruction,
                "bbox_pixel": None,  # SeeClick 预训练数据没有边界框
                "point_1000": point_1000,
                "platform": platform,
                "target_type": target_type,
                "source": source_name,
            }
            samples.append(sample)

    print(f"[SeeClick] 解析 {jsonl_path}: {len(samples)} 条")
    return samples


def _parse_seeclick_output(output: str) -> tuple[Optional[float], Optional[float]]:
    """
    解析 SeeClick 的 output 格式: "click (0.49, 0.40)"

    Returns:
        (norm_x, norm_y) 或 (None, None)
    """
    if not output or not output.startswith("click"):
        return None, None
    try:
        # 提取括号内的坐标
        content = output[output.find("(") + 1 : output.find(")")]
        parts = content.split(",")
        if len(parts) == 2:
            return float(parts[0].strip()), float(parts[1].strip())
    except (ValueError, IndexError):
        pass
    return None, None


def _clean_seeclick_instruction(instruction: str) -> str:
    """简化 SeeClick 的 instruction 文本。"""
    # 去掉常见的模板前缀
    prefixes = [
        "In the interface, if I want to ",
        "In the interface, ",
        "If I want to ",
    ]
    for prefix in prefixes:
        if instruction.startswith(prefix):
            instruction = instruction[len(prefix):].strip()
            break
    # 去掉末尾的 "where should I click?"
    suffixes = [
        ", where should I click?",
        " where should I click?",
        ", where should I click",
        "?",
    ]
    for suffix in suffixes:
        if instruction.endswith(suffix):
            instruction = instruction[: -len(suffix)]
            break
    return instruction.strip()


# ── 批量转换入口 ──────────────────────────────────────

def convert_screenspot(
    annotation_dir: str,
    image_root: str,
    output_path: str,
) -> list[dict]:
    """
    批量转换 ScreenSpot 测试集。

    加载 annotation_dir 下所有 screenspot_*.json 文件，转换为统一格式。
    """
    all_samples = []
    for fname in sorted(os.listdir(annotation_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(annotation_dir, fname)
        samples = parse_screenspot_json(fpath, image_root)
        all_samples.extend(samples)

    save_jsonl(all_samples, output_path)
    return all_samples


def convert_seeclick(
    jsonl_path: str,
    image_root: str,
    output_path: str,
) -> list[dict]:
    """
    转换 SeeClick 预训练数据为统一格式。

    Args:
        jsonl_path: SeeClick JSONL 文件路径
        image_root: 图片根目录
        output_path: 输出 JSONL 路径
    """
    samples = parse_seeclick_jsonl(jsonl_path, image_root)
    save_jsonl(samples, output_path)
    return samples
