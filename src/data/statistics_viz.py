"""
数据统计与可视化 — 数据集分布图、对比图、案例图

功能:
  1. 绘制单版本统计图（platform/type/size 分布）
  2. 绘制多版本对比图（三个 D1 版本样本数对比）
  3. 绘制预测点与真实框可视化

依赖: matplotlib, numpy, Pillow
"""

import json
import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端，适用于服务器
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


# ── 颜色方案 ──────────────────────────────────────────

COLORS = {
    "mobile": "#4C72B0",
    "desktop": "#DD8452",
    "web": "#55A868",
    "text": "#4C72B0",
    "icon": "#DD8452",
    "other": "#C44E52",
    "small": "#4C72B0",
    "medium": "#DD8452",
    "large": "#55A868",
    "D1-Base": "#4C72B0",
    "D1-Balanced": "#DD8452",
    "D1-Hard": "#C44E52",
}


def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


# ── 1. 单版本统计柱状图 ──────────────────────────────

def plot_version_stats(
    stats: dict,
    version_name: str,
    output_path: str,
):
    """
    绘制一个数据版本的统计柱状图（三面板：platform / type / size）。
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle(f"Dataset Statistics — {version_name} (Total: {stats['total']})", fontsize=14)

    categories = [
        ("by_platform", "Platform", COLORS),
        ("by_type", "Target Type", COLORS),
        ("by_size", "Target Size", COLORS),
    ]

    for ax, (key, xlabel, color_map) in zip(axes, categories):
        data = stats.get(key, {})
        if not data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue

        labels = list(data.keys())
        values = list(data.values())
        bar_colors = [color_map.get(k, "#888888") for k in labels]

        bars = ax.bar(labels, values, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=15)

        # 在柱子上标数值
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                str(v),
                ha="center", va="bottom", fontsize=9,
            )

    plt.tight_layout()
    _ensure_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[可视化] 保存 → {output_path}")


# ── 2. 多版本对比柱状图 ──────────────────────────────

def plot_version_comparison(
    stats_dict: dict[str, dict],
    output_path: str,
):
    """
    绘制三个版本的样本数对比图。

    Args:
        stats_dict: {"D1-Base": stats, "D1-Balanced": stats, "D1-Hard": stats}
    """
    versions = list(stats_dict.keys())
    totals = [stats_dict[v]["total"] for v in versions]

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = [COLORS.get(v, "#888888") for v in versions]
    bars = ax.bar(versions, totals, color=bar_colors, edgecolor="white", linewidth=0.8)

    ax.set_ylabel("Total Samples")
    ax.set_title("Dataset Version Comparison")

    for bar, v in zip(bars, totals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(totals) * 0.01,
            str(v),
            ha="center", va="bottom", fontsize=11,
        )

    plt.tight_layout()
    _ensure_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[可视化] 版本对比 → {output_path}")


# ── 3. 分类准确率对比图 ──────────────────────────────

def plot_category_comparison(
    category_results: dict[str, dict[str, float]],
    output_path: str,
    title: str = "Click Accuracy by Category",
):
    """
    绘制不同版本在不同类别上的 Click Accuracy 对比。

    Args:
        category_results: {"D1-Base": {"mobile": 0.85, "desktop": 0.72, ...},
                           "D1-Hard": {"mobile": 0.87, ...}}
    """
    versions = list(category_results.keys())
    categories_set = set()
    for v in versions:
        categories_set.update(category_results[v].keys())
    all_categories = sorted(categories_set)

    x = np.arange(len(all_categories))
    width = 0.8 / len(versions)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, version in enumerate(versions):
        values = [category_results[version].get(cat, 0) for cat in all_categories]
        offset = (i - (len(versions) - 1) / 2) * width
        bars = ax.bar(
            x + offset, values, width,
            label=version,
            color=COLORS.get(version, f"C{i}"),
            edgecolor="white", linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(all_categories, rotation=15)
    ax.set_ylabel("Click Accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    _ensure_dir(output_path)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[可视化] 分类对比 → {output_path}")


# ── 4. 预测结果可视化（在原图上画点 / 框）─────────────

def visualize_prediction(
    image_path: str,
    gt_point: tuple[int, int],
    pred_point: Optional[tuple[int, int]] = None,
    gt_bbox: Optional[tuple[int, int, int, int]] = None,
    save_path: Optional[str] = None,
    title: str = "",
):
    """
    在 GUI 截图上绘制真实框/点和预测点。

    Args:
        image_path: 原图路径
        gt_point: 真实点击坐标 (x, y)（像素坐标）
        pred_point: 预测点击坐标（像素坐标，可选）
        gt_bbox: 真实边界框 (x1,y1,x2,y2)（像素坐标，可选）
        save_path: 保存路径，为 None 则显示
        title: 图片标题
    """
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # 真实框（绿色）
    if gt_bbox:
        draw.rectangle(gt_bbox, outline="#2ECC71", width=3)

    # 真实点击点（绿色实心圆）
    if gt_point:
        r = 8
        draw.ellipse(
            (gt_point[0] - r, gt_point[1] - r, gt_point[0] + r, gt_point[1] + r),
            fill="#2ECC71", outline="#27AE60", width=2,
        )

    # 预测点击点（红色十字）
    if pred_point:
        r = 10
        draw.line(
            (pred_point[0] - r, pred_point[1], pred_point[0] + r, pred_point[1]),
            fill="#E74C3C", width=3,
        )
        draw.line(
            (pred_point[0], pred_point[1] - r, pred_point[0], pred_point[1] + r),
            fill="#E74C3C", width=3,
        )
        # 画虚线圆
        for i in range(0, 360, 15):
            rad = np.deg2rad(i)
            draw.ellipse(
                (pred_point[0] - r - 2, pred_point[1] - r - 2,
                 pred_point[0] + r + 2, pred_point[1] + r + 2),
                outline="#E74C3C", width=1,
            )
        # 距离标注
        if gt_point:
            dx = pred_point[0] - gt_point[0]
            dy = pred_point[1] - gt_point[1]
            dist = np.sqrt(dx**2 + dy**2)
            draw.line((gt_point[0], gt_point[1], pred_point[0], pred_point[1]),
                      fill="#F39C12", width=2,)
            mid = ((gt_point[0] + pred_point[0]) // 2, (gt_point[1] + pred_point[1]) // 2)
            draw.text((mid[0] + 10, mid[1] - 15), f"{dist:.0f}px", fill="#F39C12")

    if title:
        draw.text((10, 10), title, fill="#FFFFFF", stroke_width=2, stroke_fill="#000000")

    if save_path:
        _ensure_dir(save_path)
        img.save(save_path)
        print(f"[可视化] 案例图 → {save_path}")
    else:
        img.show()


# ── 5. 批量生成案例图 ───────────────────────────────

def batch_visualize_cases(
    predictions: list[dict],
    image_root: str,
    output_dir: str,
    max_cases: int = 20,
):
    """
    批量生成预测结果可视化案例。

    Args:
        predictions: 预测结果列表，每项含 id, image, gt_point, pred_point, gt_bbox
        image_root: 图片根目录
        output_dir: 输出目录
        max_cases: 最大案例数
    """
    os.makedirs(output_dir, exist_ok=True)
    count = 0
    for pred in predictions[:max_cases]:
        img_path = os.path.join(image_root, pred["image"])
        if not os.path.isfile(img_path):
            continue

        save_path = os.path.join(output_dir, f"case_{pred['id']}.png")
        visualize_prediction(
            image_path=img_path,
            gt_point=tuple(pred.get("gt_point", [0, 0])),
            pred_point=tuple(pred.get("pred_point", [0, 0])),
            gt_bbox=tuple(pred.get("gt_bbox", [0, 0, 0, 0])),
            save_path=save_path,
            title=f"GT: {pred.get('gt_point')}  Pred: {pred.get('pred_point')}",
        )
        count += 1
    print(f"[批量案例] 生成 {count} 张案例图 → {output_dir}")

