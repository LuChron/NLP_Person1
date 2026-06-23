#!/usr/bin/env python3
"""
将 ScreenSpot 测试集转换为评测格式。

用法:
  python -m src.data.convert_screenspot_eval

输出:
  data/splits/screenspot_eval.jsonl  — 评测用统一格式（含标注信息）
  data/splits/screenspot_eval_images/  — 图片软链接（可选）
"""

import json
import os
import sys
from pathlib import Path
from PIL import Image

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.coord import bbox_to_point_1000, is_bbox_valid
from src.data.processor import save_jsonl


# ── ScreenSpot 平台映射 ──────────────────────────────

DATA_SOURCE_TO_PLATFORM = {
    "ios": "mobile",
    "android": "mobile",
    "windows": "desktop",
    "macos": "desktop",
    "gitlab": "web",
    "shop": "web",
    "forum": "web",
    "tool": "web",
}


def convert_screenspot_for_eval(
    json_path: str,
    image_root: str,
    output_path: str,
):
    """
    将 ScreenSpot_combined.json 转为统一评测格式。

    每条样本包含:
      - id, image, instruction
      - bbox_pixel, point_1000  (标注信息)
      - platform, target_type
      - img_w, img_h            (用于还原像素坐标)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    image_cache: dict[str, tuple[int, int]] = {}

    for item in raw:
        img_file = item["image"]
        img_path = os.path.join(image_root, img_file)

        # 缓存图片尺寸
        if img_file not in image_cache:
            if not os.path.isfile(img_path):
                print(f"  [警告] 图片不存在: {img_path}")
                continue
            try:
                with Image.open(img_path) as img:
                    image_cache[img_file] = img.size
            except Exception as e:
                print(f"  [警告] 图片无法打开: {img_path} — {e}")
                continue

        img_w, img_h = image_cache[img_file]

        for ann in item["annotations"]:
            bbox_xywh = ann["bounding_box"]  # [x, y, w, h]
            bbox_xyxy = [bbox_xywh[0], bbox_xywh[1],
                         bbox_xywh[0] + bbox_xywh[2],
                         bbox_xywh[1] + bbox_xywh[3]]

            if not is_bbox_valid(bbox_xyxy, img_w, img_h):
                continue

            instruction = ann.get("objective_reference", "").strip()
            if not instruction:
                continue

            point_x, point_y = bbox_to_point_1000(bbox_xyxy, img_w, img_h)

            data_source = ann.get("data_source", "").lower()
            platform = DATA_SOURCE_TO_PLATFORM.get(data_source, "web")
            target_type = ann.get("data_type", "text")

            sample_id = f"screenspot_{img_file}_{len(samples):04d}"

            sample = {
                "id": sample_id,
                "image": img_file,
                "instruction": instruction,
                "bbox_pixel": bbox_xyxy,
                "point_1000": [point_x, point_y],
                "platform": platform,
                "target_type": target_type,
                "source": "screenspot",
                "img_w": img_w,       # 保留原图尺寸，用于还原像素坐标
                "img_h": img_h,
            }
            samples.append(sample)

    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_jsonl(samples, output_path)

    # 统计
    from collections import Counter
    platforms = Counter(s["platform"] for s in samples)
    types = Counter(s["target_type"] for s in samples)
    print(f"\n  ScreenSpot 评测集: {len(samples)} 条")
    print(f"  平台分布: {dict(platforms)}")
    print(f"  类型分布: {dict(types)}")
    print(f"  图片目录: {image_root} ({len(image_cache)} 张)")

    return samples


def main():
    # 路径
    SCREENSHOT_DIR = PROJECT_ROOT / "data" / "raw" / "screenspot"
    JSON_PATH = SCREENSHOT_DIR / "ScreenSpot_combined.json"
    IMAGE_ROOT = SCREENSHOT_DIR / "images"
    OUTPUT_PATH = PROJECT_ROOT / "data" / "splits" / "screenspot_eval.jsonl"

    if not JSON_PATH.exists():
        print(f"[错误] 找不到 ScreenSpot 标注: {JSON_PATH}")
        print("请先下载: git clone https://huggingface.co/datasets/benwiesel/ScreenSpot")
        return

    print("=" * 50)
    print("转换 ScreenSpot → 评测格式")
    print("=" * 50)
    convert_screenspot_for_eval(str(JSON_PATH), str(IMAGE_ROOT), str(OUTPUT_PATH))
    print(f"\n✅ 完成! 评测文件: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
