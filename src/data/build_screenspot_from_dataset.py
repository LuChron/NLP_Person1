#!/usr/bin/env python3
"""
Build ScreenSpot eval data from a single Hugging Face dataset source.

This avoids mixing annotations from one ScreenSpot release with images from
another release. The rootsautomation/ScreenSpot dataset stores the image,
filename, instruction, bbox, data type, and data source in the same row.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.coord import bbox_to_point_1000, is_bbox_valid


SOURCE_TO_PLATFORM = {
    "ios": "mobile",
    "android": "mobile",
    "macos": "desktop",
    "windows": "desktop",
    "gitlab": "web",
    "shop": "web",
    "forum": "web",
    "tool": "web",
    "web": "web",
}


def _bbox_to_xyxy(bbox, img_w: int, img_h: int):
    """Accept normalized xyxy, pixel xyxy, or pixel xywh."""
    if len(bbox) != 4:
        raise ValueError(f"bad bbox length: {bbox}")

    values = [float(v) for v in bbox]

    # rootsautomation/ScreenSpot stores bbox as normalized xyxy in [0, 1].
    if max(values) <= 1.5:
        x1, y1, x2, y2 = values
        return [
            int(round(x1 * img_w)),
            int(round(y1 * img_h)),
            int(round(x2 * img_w)),
            int(round(y2 * img_h)),
        ]

    x1, y1, x2, y2 = [int(round(v)) for v in values]
    if x2 > x1 and y2 > y1:
        return [x1, y1, x2, y2]

    # Fallback for original ScreenSpot xywh format.
    w, h = x2, y2
    return [x1, y1, x1 + w, y1 + h]


def build_screenspot(
    dataset_name: str,
    split: str,
    image_dir: str,
    output_path: str,
):
    ds = load_dataset(dataset_name, split=split)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    samples = []
    skipped = 0
    for i, row in enumerate(ds):
        image = row.get("image")
        filename = row.get("file_name") or row.get("filename") or row.get("image_path")
        instruction = row.get("instruction") or row.get("objective_reference")
        bbox = row.get("bbox") or row.get("bounding_box")

        if image is None or not filename or not instruction or bbox is None:
            skipped += 1
            continue

        img_path = os.path.join(image_dir, filename)
        image.save(img_path)
        img_w, img_h = image.size

        try:
            bbox_xyxy = _bbox_to_xyxy(bbox, img_w, img_h)
        except Exception:
            skipped += 1
            continue

        if not is_bbox_valid(bbox_xyxy, img_w, img_h):
            skipped += 1
            continue

        source = (
            row.get("data_source")
            or row.get("data_souce")
            or row.get("source")
            or "web"
        )
        source_lower = str(source).lower()
        platform = SOURCE_TO_PLATFORM.get(source_lower, "web")
        target_type = row.get("data_type") or row.get("target_type") or "unknown"
        point_x, point_y = bbox_to_point_1000(bbox_xyxy, img_w, img_h)
        bbox_1000 = [
            int(round(bbox_xyxy[0] / img_w * 1000)),
            int(round(bbox_xyxy[1] / img_h * 1000)),
            int(round(bbox_xyxy[2] / img_w * 1000)),
            int(round(bbox_xyxy[3] / img_h * 1000)),
        ]

        samples.append(
            {
                "id": f"screenspot_{filename}_{len(samples):04d}",
                "image": filename,
                "instruction": str(instruction).strip(),
                "bbox_pixel": bbox_xyxy,
                "bbox_1000": bbox_1000,
                "point_1000": [point_x, point_y],
                "platform": platform,
                "target_type": str(target_type).lower(),
                "source": "screenspot",
                "img_w": img_w,
                "img_h": img_h,
            }
        )

    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"dataset: {dataset_name}:{split}")
    print(f"samples: {len(samples)}")
    print(f"skipped: {skipped}")
    print(f"images: {image_dir}")
    print(f"output: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="rootsautomation/ScreenSpot")
    parser.add_argument("--split", default="test")
    parser.add_argument("--image_dir", default="data/raw/screenspot/images")
    parser.add_argument("--output", default="data/splits/screenspot_eval.jsonl")
    args = parser.parse_args()

    build_screenspot(args.dataset, args.split, args.image_dir, args.output)


if __name__ == "__main__":
    main()
