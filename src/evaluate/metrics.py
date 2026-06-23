"""
评测指标 — GUI 定位核心指标计算

指标:
  - Click Accuracy: 预测点是否落在真实边界框内
  - Parse Success Rate: 输出能被正确解析的比例
  - Normalized Center Distance: 预测点到框中心的归一化距离
  - 按平台/类型/大小分类评测
"""

import json
import math
import os
from collections import Counter, defaultdict
from typing import Optional

import numpy as np


def click_accuracy(
    pred_x: int, pred_y: int,
    gt_bbox: list[int],
) -> bool:
    """
    判断预测点是否落在真实边界框内。

    Args:
        pred_x, pred_y: 预测点击坐标（像素）
        gt_bbox: [x1, y1, x2, y2] 像素坐标

    Returns:
        True 如果点在框内。
    """
    x1, y1, x2, y2 = gt_bbox
    return x1 <= pred_x <= x2 and y1 <= pred_y <= y2


def center_distance(
    pred_x: int, pred_y: int,
    gt_bbox: list[int],
    img_w: int, img_h: int,
) -> float:
    """
    计算预测点到框中心的归一化距离。

    距离归一化到 [0, sqrt(2)]，除以图片对角线长度。

    Args:
        pred_x, pred_y: 预测点击坐标（像素）
        gt_bbox: [x1, y1, x2, y2] 像素坐标
        img_w, img_h: 图片宽高

    Returns:
        归一化距离（越小越好）。
    """
    cx = (gt_bbox[0] + gt_bbox[2]) / 2
    cy = (gt_bbox[1] + gt_bbox[3]) / 2
    dist = math.sqrt((pred_x - cx) ** 2 + (pred_y - cy) ** 2)
    diagonal = math.sqrt(img_w ** 2 + img_h ** 2)
    return dist / diagonal


def evaluate_predictions(
    predictions: list[dict],
    image_size_map: dict[str, tuple[int, int]] = None,
) -> dict:
    """
    全面评测预测结果。

    Args:
        predictions: 每项含:
            - id: 样本 ID
            - gt_bbox: 真实框 [x1,y1,x2,y2]（像素）
            - pred_xy: 预测点 [x, y]（像素）或 None（解析失败）
            - parse_success: 是否成功解析
            - platform: 平台（mobile/desktop/web）
            - target_type: 类型（text/icon）
            - target_size: 大小（small/medium/large）
            - img_w, img_h: 图片宽高
        image_size_map: 可选，图片尺寸映射 {img_path: (w, h)}

    Returns:
        评测结果字典
    """
    total = len(predictions)
    if total == 0:
        return {"error": "empty predictions"}

    parse_success_count = 0
    click_accuracy_count = 0
    center_distances = []

    # 分类统计
    by_platform: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    by_type: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    by_size: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})

    for pred in predictions:
        # 解析成功率
        if pred.get("parse_success", True) and pred.get("pred_xy") is not None:
            parse_success_count += 1
        else:
            # 解析失败计为定位错误，分别计入各分类
            pf = pred.get("platform", "unknown")
            tt = pred.get("target_type", "unknown")
            ts = pred.get("target_size", "unknown")
            by_platform[pf]["total"] += 1
            by_type[tt]["total"] += 1
            by_size[ts]["total"] += 1
            continue

        pred_xy = pred["pred_xy"]
        gt_bbox = pred["gt_bbox"]
        img_w = pred.get("img_w", image_size_map.get(pred.get("image", ""), (1920, 1080))[0] if image_size_map else 1920)
        img_h = pred.get("img_h", image_size_map.get(pred.get("image", ""), (1920, 1080))[1] if image_size_map else 1080)

        # Click Accuracy. Prefer normalized [0,1000] evaluation when available,
        # matching the Person3 evaluation style and avoiding image-size ambiguity.
        pred_1000 = pred.get("pred_1000")
        gt_bbox_1000 = pred.get("gt_bbox_1000")
        if pred_1000 is not None and gt_bbox_1000 is not None:
            is_correct = click_accuracy(pred_1000[0], pred_1000[1], gt_bbox_1000)
        else:
            is_correct = click_accuracy(pred_xy[0], pred_xy[1], gt_bbox)
        if is_correct:
            click_accuracy_count += 1

        # Center Distance
        dist = center_distance(pred_xy[0], pred_xy[1], gt_bbox, img_w, img_h)
        center_distances.append(dist)

        # 分类统计（兼容 target_type / type, target_size / size 两种字段名）
        pf = pred.get("platform", "unknown")
        tt = pred.get("target_type") or pred.get("type", "unknown")
        ts = pred.get("target_size") or pred.get("size", "unknown")
        by_platform[pf]["total"] += 1
        by_type[tt]["total"] += 1
        by_size[ts]["total"] += 1
        if is_correct:
            by_platform[pf]["correct"] += 1
            by_type[tt]["correct"] += 1
            by_size[ts]["correct"] += 1

    # 汇总
    results = {
        "total_samples": total,
        "parse_success_rate": round(parse_success_count / total, 4),
        "click_accuracy": round(click_accuracy_count / max(parse_success_count, 1), 4),
        "overall_accuracy": round(click_accuracy_count / total, 4),
        "mean_center_distance": round(float(np.mean(center_distances)), 4) if center_distances else None,
        "median_center_distance": round(float(np.median(center_distances)), 4) if center_distances else None,
    }

    # 分类准确率
    results["by_platform"] = {
        k: round(v["correct"] / max(v["total"], 1), 4)
        for k, v in sorted(by_platform.items())
    }
    results["by_type"] = {
        k: round(v["correct"] / max(v["total"], 1), 4)
        for k, v in sorted(by_type.items())
    }
    results["by_size"] = {
        k: round(v["correct"] / max(v["total"], 1), 4)
        for k, v in sorted(by_size.items())
    }
    results["category_counts"] = {
        "by_platform": {k: v["total"] for k, v in sorted(by_platform.items())},
        "by_type": {k: v["total"] for k, v in sorted(by_type.items())},
        "by_size": {k: v["total"] for k, v in sorted(by_size.items())},
    }

    return results


def print_results(results: dict):
    """打印评测结果。"""
    print(f"\n{'='*50}")
    print("评测结果")
    print(f"{'='*50}")
    print(f"总样本数:          {results['total_samples']}")
    print(f"解析成功率:         {results['parse_success_rate']:.2%}")
    print(f"Click Accuracy:    {results['click_accuracy']:.2%}")
    print(f"Overall Accuracy:  {results['overall_accuracy']:.2%}")
    if results.get("mean_center_distance"):
        print(f"平均中心距离:       {results['mean_center_distance']:.4f}")
        print(f"中位中心距离:       {results['median_center_distance']:.4f}")

    for category, name in [("by_platform", "平台"), ("by_type", "类型"), ("by_size", "大小")]:
        if results.get(category):
            print(f"\n按{name}:")
            for k, v in results[category].items():
                cnt = results["category_counts"][category].get(k, 0)
                print(f"  {k:12s}: {v:.2%} ({cnt} 条)")
    print()


def save_results(results: dict, path: str):
    """保存评测结果为 JSON。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[保存] 评测结果 → {path}")


def compare_experiments(
    results_dict: dict[str, dict],
    output_path: Optional[str] = None,
):
    """
    比较多个实验的评测结果。

    Args:
        results_dict: {"实验名": 评测结果字典, ...}
        output_path: 可选，保存路径
    """
    print(f"\n{'='*60}")
    print("实验对比")
    print(f"{'='*60}")
    header = f"{'实验':20s} {'CA':>8s} {'解析率':>8s} {'总体':>8s} {'平均距离':>10s}"
    print(header)
    print("-" * 60)

    comparison = {}
    for name, res in results_dict.items():
        ca = res.get("click_accuracy", 0)
        ps = res.get("parse_success_rate", 0)
        overall = res.get("overall_accuracy", 0)
        dist = res.get("mean_center_distance", 0)
        dist_str = f"{dist:.4f}" if dist else "N/A"
        print(f"{name:20s} {ca:>8.2%} {ps:>8.2%} {overall:>8.2%} {dist_str:>10s}")
        comparison[name] = {
            "click_accuracy": ca,
            "parse_success_rate": ps,
            "overall_accuracy": overall,
        }

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"[保存] 实验对比 → {output_path}")
