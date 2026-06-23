#!/usr/bin/env python3
"""
一键实验对比脚本 — 1号: 数据组合与困难样本增强

流程:
  1. 读取三个版本的预测结果 (predictions.jsonl)
  2. 计算 Click Accuracy 及各分类指标
  3. 生成对比表 + 对比图

用法:
  # 直接运行（需要有预测结果）
  python -m src.evaluate.run_comparison

  # 指定预测结果路径
  python -m src.evaluate.run_comparison \
    --base     experiments/person1/D1-Base/predictions.jsonl \
    --balanced experiments/person1/D1-Balanced/predictions.jsonl \
    --hard     experiments/person1/D1-Hard/predictions.jsonl \
    --output   outputs/

预测结果格式 (JSONL, 每行):
  {
    "id": "...",
    "image": "xxx.png",
    "gt_bbox": [x1,y1,x2,y2],
    "pred_xy": [x,y] | null,      // null 表示解析失败
    "parse_success": true | false,
    "platform": "mobile",
    "target_type": "icon",
    "target_size": "small",
    "img_w": 1920, "img_h": 1080
  }
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate.metrics import evaluate_predictions, print_results, compare_experiments, save_results
from src.data.statistics_viz import plot_category_comparison, plot_version_comparison, plot_version_stats
from src.data.processor import save_jsonl


def load_predictions(path: str) -> list[dict]:
    """加载预测结果 JSONL。"""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    print(f"  加载 {path}: {len(samples)} 条")
    return samples


def run_comparison(
    pred_paths: dict[str, str],
    output_dir: str,
    screenspot_eval_path: str = None,
):
    """
    运行实验对比分析。

    Args:
        pred_paths: {"实验名": "预测结果路径", ...}
        output_dir: 输出目录
        screenspot_eval_path: ScreenSpot 评测集路径（用于获取标注信息）
    """
    os.makedirs(output_dir, exist_ok=True)

    # 加载 ScreenSpot 标注信息（如果提供）
    gt_map = {}
    if screenspot_eval_path and os.path.isfile(screenspot_eval_path):
        with open(screenspot_eval_path) as f:
            for line in f:
                s = json.loads(line)
                gt_map[s["id"]] = s
        print(f"加载 ScreenSpot 标注: {len(gt_map)} 条")

    # 评测每个版本
    results_dict = {}
    for name, pred_path in pred_paths.items():
        print(f"\n{'='*50}")
        print(f"实验: {name}")
        print(f"{'='*50}")

        predictions = load_predictions(pred_path)

        # 补充标注信息（如果提供）
        if gt_map:
            for pred in predictions:
                gt = gt_map.get(pred.get("id", ""))
                if gt:
                    for key in ["gt_bbox", "platform", "target_type", "target_size", "img_w", "img_h"]:
                        if key not in pred or pred[key] is None:
                            if key == "gt_bbox":
                                pred[key] = gt.get("bbox_pixel")
                            else:
                                pred[key] = gt.get(key)

        # 评测
        results = evaluate_predictions(predictions)
        print_results(results)

        # 保存
        exp_dir = os.path.join(output_dir, name)
        os.makedirs(exp_dir, exist_ok=True)
        save_results(results, os.path.join(exp_dir, "metrics.json"))
        results_dict[name] = results

    # 实验对比
    comparison_path = os.path.join(output_dir, "comparison.json")
    compare_experiments(results_dict, comparison_path)

    # 生成对比图
    print(f"\n{'='*50}")
    print("生成对比图")
    print(f"{'='*50}")

    # 1. 总体 Click Accuracy 对比
    names = list(results_dict.keys())
    ca_values = [results_dict[n].get("click_accuracy", 0) for n in names]
    plot_version_comparison(
        {n: {"total": int(results_dict[n]["overall_accuracy"] * 10000)}
         for n in names},
        # 替换为自定义对比图
        os.path.join(output_dir, "figures", "ca_comparison.png"),
    )

    # 2. 分类准确率对比
    for category, cat_name in [("by_platform", "platform"), ("by_type", "type"), ("by_size", "size")]:
        cat_results = {}
        for name in names:
            cat_results[name] = results_dict[name].get(category, {})
        if cat_results:
            plot_category_comparison(
                cat_results,
                os.path.join(output_dir, "figures", f"ca_by_{cat_name}.png"),
                title=f"Click Accuracy by {cat_name.capitalize()}",
            )

    # 3. 汇总表（Markdown）
    md_path = os.path.join(output_dir, "comparison_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 实验对比报告\n\n")
        f.write(f"| 实验 | Overall Acc | Click Acc | Parse Rate |")
        f.write(f" Mobile | Desktop | Web | Text | Icon | Small | Medium | Large |\n")
        f.write(f"|-----|:----------:|:---------:|:----------:|")
        f.write(f":-----:|:-------:|:---:|:----:|:---:|:-----:|:------:|:-----:|\n")

        for name in names:
            r = results_dict[name]
            row = [
                name,
                f"{r.get('overall_accuracy', 0):.2%}",
                f"{r.get('click_accuracy', 0):.2%}",
                f"{r.get('parse_success_rate', 0):.2%}",
                f"{r.get('by_platform', {}).get('mobile', 0):.2%}",
                f"{r.get('by_platform', {}).get('desktop', 0):.2%}",
                f"{r.get('by_platform', {}).get('web', 0):.2%}",
                f"{r.get('by_type', {}).get('text', 0):.2%}",
                f"{r.get('by_type', {}).get('icon', 0):.2%}",
                f"{r.get('by_size', {}).get('small', 0):.2%}",
                f"{r.get('by_size', {}).get('medium', 0):.2%}",
                f"{r.get('by_size', {}).get('large', 0):.2%}",
            ]
            f.write("| " + " | ".join(row) + " |\n")

        f.write("\n\n## 结论\n\n")
        f.write("（训练完成后填入分析结论）\n")

    print(f"\n✅ 对比报告 → {md_path}")
    print(f"   对比图 → {os.path.join(output_dir, 'figures/')}")


def main():
    parser = argparse.ArgumentParser(description="实验对比 — 1号: 数据组合与困难样本增强")
    parser.add_argument("--base", default=None, help="D1-Base 预测结果路径")
    parser.add_argument("--balanced", default=None, help="D1-Balanced 预测结果路径")
    parser.add_argument("--hard", default=None, help="D1-Hard 预测结果路径")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "outputs" / "comparison"), help="输出目录")
    parser.add_argument("--screenspot", default=str(PROJECT_ROOT / "data" / "splits" / "screenspot_eval.jsonl"), help="ScreenSpot 评测集路径")
    args = parser.parse_args()

    # 如果没指定，尝试默认路径
    pred_paths = {}
    default_mapping = {
        "D1-Base": args.base or str(PROJECT_ROOT / "experiments" / "person1" / "D1-Base" / "predictions.jsonl"),
        "D1-Balanced": args.balanced or str(PROJECT_ROOT / "experiments" / "person1" / "D1-Balanced" / "predictions.jsonl"),
        "D1-Hard": args.hard or str(PROJECT_ROOT / "experiments" / "person1" / "D1-Hard" / "predictions.jsonl"),
    }

    for name, path in default_mapping.items():
        if os.path.isfile(path):
            pred_paths[name] = path
            print(f"✓ {name}: {path}")
        else:
            print(f"✗ {name}: 未找到 ({path})")

    if not pred_paths:
        print("\n⚠ 没有找到预测结果文件。训练完成后，将预测结果放到:")
        for name, path in default_mapping.items():
            print(f"   {name} → {path}")
        print("\n然后重新运行: python -m src.evaluate.run_comparison")
        return

    run_comparison(pred_paths, args.output, args.screenspot)


if __name__ == "__main__":
    main()
