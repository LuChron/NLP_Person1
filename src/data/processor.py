"""
数据处理器 — GUI Grounding 数据清洗、转换、统计、切分

负责:
  1. 将不同来源的原始数据转换为统一 JSON 格式
  2. 清洗（坏图、空指令、越界框、重复样本）
  3. 统计分布（平台 / 类型 / 大小）
  4. 按比例切分训练集和验证集
  5. 导出为 Qwen 训练对话格式
"""

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from src.common.coord import (
    bbox_to_point_1000,
    is_bbox_valid,
)

# ── 常量 ──────────────────────────────────────────────

TARGET_SIZE_THRESHOLDS = {
    "small": (0, 32**2),       # 面积 ≤ 32×32
    "medium": (32**2, 96**2),  # 32×32 < 面积 ≤ 96×96
    "large": (96**2, float("inf")),
}

PLATFORMS = ["mobile", "desktop", "web"]
TARGET_TYPES = ["text", "icon", "other"]


# ── 数据样本结构 ──────────────────────────────────────

SAMPLE_SCHEMA = {
    "id": str,           # 唯一标识
    "image": str,        # 图片路径（相对于 data/ 目录）
    "instruction": str,  # 操作指令
    "bbox_pixel": list,  # [x1, y1, x2, y2] 像素坐标
    "point_1000": list,  # [x, y] 归一化点击坐标
    "platform": str,     # mobile / desktop / web
    "target_type": str,  # text / icon / other
    "source": str,       # 数据来源，如 seeclick
}


# ── 目标大小分类 ──────────────────────────────────────

def classify_target_size(bbox_pixel: list[int], img_w: int, img_h: int) -> str:
    """
    根据边界框面积占总面积比例划分目标大小。
    使用固定像素阈值以避免缩放依赖。

    返回 "small" / "medium" / "large"。
    """
    x1, y1, x2, y2 = bbox_pixel
    area = (x2 - x1) * (y2 - y1)
    if area <= TARGET_SIZE_THRESHOLDS["small"][1]:
        return "small"
    elif area <= TARGET_SIZE_THRESHOLDS["medium"][1]:
        return "medium"
    else:
        return "large"


# ── 清洗 ──────────────────────────────────────────────

def clean_samples(
    samples: list[dict],
    image_root: str,
    verbose: bool = True,
) -> list[dict]:
    """
    清洗样本列表，移除不合格样本。

    检查项:
      - 图片文件存在且可打开
      - 指令非空
      - 边界框在图片范围内
      - 无重复 ID
    """
    seen_ids: set[str] = set()
    clean = []
    stats = Counter()

    for s in samples:
        sid = s.get("id", "")

        # 重复 ID
        if sid in seen_ids:
            stats["dup_id"] += 1
            continue
        seen_ids.add(sid)

        # 空指令
        if not s.get("instruction", "").strip():
            stats["empty_instruction"] += 1
            continue

        # 图片存在
        img_path = os.path.join(image_root, s.get("image", ""))
        if not os.path.isfile(img_path):
            stats["missing_image"] += 1
            continue
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
        except Exception:
            stats["bad_image"] += 1
            continue

        # 边界框有效
        bbox = s.get("bbox_pixel")
        if not bbox or len(bbox) != 4:
            stats["missing_bbox"] += 1
            continue
        if not is_bbox_valid(bbox, img_w, img_h):
            stats["invalid_bbox"] += 1
            continue

        # 通过
        clean.append(s)

    if verbose:
        total = len(samples)
        kept = len(clean)
        print(f"[清洗] {total} → {kept} ({total - kept} 条被移除)")
        for reason, count in stats.most_common():
            print(f"       {reason}: {count}")

    return clean


# ── 统计 ──────────────────────────────────────────────

def compute_statistics(samples: list[dict], image_root: str) -> dict:
    """
    计算数据集的详细统计信息。

    返回嵌套字典:
      total, by_platform, by_type, by_size, by_source
    """
    platform_counter: dict[str, int] = defaultdict(int)
    type_counter: dict[str, int] = defaultdict(int)
    size_counter: dict[str, int] = defaultdict(int)
    source_counter: dict[str, int] = defaultdict(int)

    for s in samples:
        platform_counter[s.get("platform", "unknown")] += 1
        type_counter[s.get("target_type", "unknown")] += 1
        source_counter[s.get("source", "unknown")] += 1

        # 计算大小
        img_path = os.path.join(image_root, s["image"])
        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception:
            continue
        size_label = classify_target_size(s["bbox_pixel"], w, h)
        size_counter[size_label] += 1

    return {
        "total": len(samples),
        "by_platform": dict(platform_counter),
        "by_type": dict(type_counter),
        "by_size": dict(size_counter),
        "by_source": dict(source_counter),
    }


def print_statistics(stats: dict) -> None:
    """打印统计信息。"""
    print(f"\n{'='*40}")
    print(f"总样本数: {stats['total']}")
    print(f"{'='*40}")
    print(f"\n按平台: {dict(stats['by_platform'])}")
    print(f"按类型: {dict(stats['by_type'])}")
    print(f"按大小: {dict(stats['by_size'])}")
    print(f"按来源: {dict(stats['by_source'])}")
    print()


# ── 格式转换 ──────────────────────────────────────────

def to_unified_format(
    raw_samples: list[dict],
    image_root: str,
    source_name: str,
) -> list[dict]:
    """
    将原始数据转换为统一格式。

    Args:
        raw_samples: 每项至少含 image, instruction, bbox_pixel, platform, target_type
        image_root: 图片根目录（用于获取图片尺寸）
        source_name: 数据来源标识

    Returns:
        统一格式的样本列表。
    """
    unified = []
    for i, s in enumerate(raw_samples):
        img_path = os.path.join(image_root, s["image"])
        try:
            with Image.open(img_path) as img:
                w, h = img.size
        except Exception:
            continue

        bbox = s["bbox_pixel"]
        x, y = bbox_to_point_1000(bbox, w, h)

        sample = {
            "id": s.get("id", f"{source_name}_{i:06d}"),
            "image": s["image"],
            "instruction": s["instruction"].strip(),
            "bbox_pixel": [int(v) for v in bbox],
            "point_1000": [int(x), int(y)],
            "platform": s.get("platform", "unknown"),
            "target_type": s.get("target_type", "other"),
            "source": source_name,
        }
        unified.append(sample)
    return unified


def to_qwen_conversation(sample: dict) -> dict:
    """
    将统一格式样本转换为 Qwen 训练对话格式。

    输出:
    {
      "image": "images/xxx.png",
      "conversations": [
        {"from": "human", "value": "<image>\\n请根据指令定位...指令：xxx。只输出 JSON。"},
        {"from": "gpt", "value": '{"action":"click","x":947,"y":69}'}
      ]
    }
    """
    instruction = sample["instruction"]
    x, y = sample["point_1000"]

    human_value = (
        "<image>\n"
        f"请根据指令定位需要点击的元素。指令：{instruction}。"
        "只输出 JSON。"
    )
    gpt_value = json.dumps({"action": "click", "x": x, "y": y}, ensure_ascii=False)

    return {
        "image": sample["image"],
        "conversations": [
            {"from": "human", "value": human_value},
            {"from": "gpt", "value": gpt_value},
        ],
    }


# ── 数据集切分 ────────────────────────────────────────

def train_val_split(
    samples: list[dict],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """
    按比例随机切分训练集和验证集。

    Returns:
        (train_samples, val_samples)
    """
    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    val_count = max(1, round(len(samples) * val_ratio))
    val_idx = set(indices[:val_count])
    train = [samples[i] for i in indices if i not in val_idx]
    val = [samples[i] for i in indices if i in val_idx]
    return train, val


# ── 导出 ──────────────────────────────────────────────

def save_jsonl(samples: list[dict], path: str) -> None:
    """保存为 JSONL（每行一个 JSON）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[保存] {len(samples)} 条 → {path}")


def save_qwen_jsonl(samples: list[dict], path: str) -> None:
    """保存为 Qwen 训练对话格式的 JSONL。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            conv = to_qwen_conversation(s)
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")
    print(f"[保存] {len(samples)} 条 Qwen 格式 → {path}")


def save_statistics(stats: dict, path: str) -> None:
    """保存统计信息为 JSON。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[保存] 统计信息 → {path}")
