"""
OS-Atlas 数据格式转换器

将 OS-Atlas-data (Hugging Face) 的 GUI grounding 数据转换为项目统一格式。

支持的子集:
  - widget_captioning:  {img_filename, instruction, bbox}  bbox=[l,t,r,b] [0,1]
  - seeclick_web:       {img_filename, url, elements: [{instruction, bbox, data_type}]}
  - ricosca:            {img_filename, instruction, bbox}  bbox=[l,t,r,b] [0,1]

统一格式:
  {id, image, instruction, bbox_pixel, point_1000, platform, target_type, source}
"""

import json
import os
from pathlib import Path
from typing import Optional

from PIL import Image

from src.common.coord import pixel_to_point_1000
from src.data.processor import save_jsonl


# ── 平台映射 ──────────────────────────────────────────

def _infer_platform(source: str, img_filename: str = "") -> str:
    """根据数据源和文件名推断平台。"""
    if source == "widget_captioning" or source == "ricosca":
        return "mobile"
    elif source == "seeclick_web":
        return "web"
    return "web"


def _infer_target_type(data_type: str = "") -> str:
    """推断目标类型。"""
    dt = data_type.lower() if data_type else ""
    if dt in ("icon", "text"):
        return dt
    return "text"  # 默认 text


# ── bbox [0,1] → 像素坐标 ────────────────────────────

def bbox_norm_to_pixel(bbox_norm: list[float], img_w: int, img_h: int) -> list[int]:
    """
    将归一化 [0,1] 的 bbox [left, top, right, bottom] 转为像素坐标。

    Returns:
        [x1, y1, x2, y2] 像素坐标
    """
    left, top, right, bottom = bbox_norm
    return [
        round(left * img_w),
        round(top * img_h),
        round(right * img_w),
        round(bottom * img_h),
    ]


# ── Widget Captioning 解析 ────────────────────────────

def parse_widget_captioning(
    json_path: str,
    image_root: str,
    source_name: str = "widget_captioning",
) -> list[dict]:
    """
    解析 Widget Captioning 数据。

    格式: [{img_filename, instruction, bbox}]
      - bbox: [left, top, right, bottom] [0,1] 归一化
      - instruction: 操作指令文本
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    image_cache: dict[str, tuple[int, int]] = {}  # 缓存图片尺寸

    for i, item in enumerate(raw):
        img_file = item["img_filename"]
        if not img_file:
            continue

        instruction = item.get("instruction", "").strip()
        if not instruction:
            continue

        bbox_norm = item.get("bbox")
        if not bbox_norm or len(bbox_norm) != 4:
            continue

        # 获取图片尺寸
        if img_file not in image_cache:
            img_path = os.path.join(image_root, img_file)
            if not os.path.isfile(img_path):
                continue
            try:
                with Image.open(img_path) as img:
                    image_cache[img_file] = img.size
            except Exception:
                continue
        img_w, img_h = image_cache[img_file]

        # bbox 转像素
        bbox_pixel = bbox_norm_to_pixel(bbox_norm, img_w, img_h)

        # 检查框是否有效
        x1, y1, x2, y2 = bbox_pixel
        if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
            continue

        # 点到 [0,1000]
        point_x, point_y = pixel_to_point_1000(
            (x1 + x2) / 2, (y1 + y2) / 2, img_w, img_h
        )

        sample = {
            "id": f"{source_name}_{i:07d}",
            "image": img_file,
            "instruction": instruction,
            "bbox_pixel": bbox_pixel,
            "point_1000": [point_x, point_y],
            "platform": _infer_platform(source_name, img_file),
            "target_type": "text",  # Widget Captioning 主要是 text
            "source": source_name,
        }
        samples.append(sample)

    print(f"[{source_name}] 解析完成: {len(samples)}/{len(raw)} 条有效")
    return samples


# ── SeeClick Web 解析 ────────────────────────────────

def parse_seeclick_web(
    json_path: str,
    image_root: str,
    source_name: str = "seeclick_web",
    max_samples: Optional[int] = None,
) -> list[dict]:
    """
    解析 SeeClick Web 数据。

    格式: [{img_filename, url, elements: [{instruction, bbox, data_type}]}]
    每张图片可能包含多个标注元素。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    image_cache: dict[str, tuple[int, int]] = {}

    for img_idx, item in enumerate(raw):
        img_file = item["img_filename"]
        if not img_file:
            continue

        elements = item.get("elements", [])
        if not elements:
            continue

        # 获取图片尺寸
        if img_file not in image_cache:
            img_path = os.path.join(image_root, img_file)
            if not os.path.isfile(img_path):
                continue
            try:
                with Image.open(img_path) as img:
                    image_cache[img_file] = img.size
            except Exception:
                continue
        img_w, img_h = image_cache[img_file]

        for elem_idx, elem in enumerate(elements):
            instruction = elem.get("instruction", "").strip()
            if not instruction:
                continue

            bbox_norm = elem.get("bbox")
            if not bbox_norm or len(bbox_norm) != 4:
                continue

            # bbox 转像素
            bbox_pixel = bbox_norm_to_pixel(bbox_norm, img_w, img_h)

            x1, y1, x2, y2 = bbox_pixel
            if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
                continue

            point_x, point_y = pixel_to_point_1000(
                (x1 + x2) / 2, (y1 + y2) / 2, img_w, img_h
            )

            data_type = elem.get("data_type", "")
            target_type = _infer_target_type(data_type)

            sample = {
                "id": f"{source_name}_{img_idx:06d}_{elem_idx:03d}",
                "image": img_file,
                "instruction": instruction,
                "bbox_pixel": bbox_pixel,
                "point_1000": [point_x, point_y],
                "platform": _infer_platform(source_name, img_file),
                "target_type": target_type,
                "source": source_name,
            }
            samples.append(sample)

            if max_samples and len(samples) >= max_samples:
                break

        if max_samples and len(samples) >= max_samples:
            break

    print(f"[{source_name}] 解析完成: {len(samples)} 条")
    return samples


# ── RICOSCA 解析 ─────────────────────────────────────

def parse_ricosca(
    json_path: str,
    image_root: str,
    source_name: str = "ricosca",
) -> list[dict]:
    """
    解析 RICOSCA 数据。

    格式: [{img_filename, instruction, bbox}]  bbox=[l,t,r,b] [0,1]
    与 Widget Captioning 格式相同。
    """
    return parse_widget_captioning(json_path, image_root, source_name)


# ── 批量转换 ─────────────────────────────────────────

def convert_all(
    annotations: dict[str, str],
    image_root: str,
    output_dir: str,
    max_samples: Optional[int] = None,
) -> list[dict]:
    """
    批量转换多个 OS-Atlas 子集。

    Args:
        annotations: {source_name: annotation_json_path, ...}
        image_root: 图片根目录（所有子集共用）
        output_dir: 统一格式输出目录
        max_samples: 可选，每个子集最大样本数

    Returns:
        合并后的统一格式样本列表
    """
    all_samples = []
    for source_name, json_path in annotations.items():
        json_path = os.path.abspath(json_path)
        if not os.path.isfile(json_path):
            print(f"[警告] 找不到标注文件: {json_path}")
            continue

        if source_name == "seeclick_web":
            samples = parse_seeclick_web(
                json_path, image_root, source_name, max_samples
            )
        elif source_name == "widget_captioning":
            samples = parse_widget_captioning(json_path, image_root, source_name)
        elif source_name == "ricosca":
            samples = parse_ricosca(json_path, image_root, source_name)
        else:
            print(f"[警告] 未知数据源: {source_name}")
            continue

        # 保存单个子集
        os.makedirs(output_dir, exist_ok=True)
        subset_path = os.path.join(output_dir, f"{source_name}.jsonl")
        save_jsonl(samples, subset_path)
        all_samples.extend(samples)

    # 保存合并
    if all_samples:
        merged_path = os.path.join(output_dir, "all.jsonl")
        save_jsonl(all_samples, merged_path)

    return all_samples
