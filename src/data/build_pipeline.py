#!/usr/bin/env python3
"""
数据处理主流程 — 1号: 训练数据组合与困难样本增强

流程:
  1. 下载原始数据标注（如果不存在）
  2. 下载图片（如果不存在）
  3. 转换为统一格式
  4. 清洗
  5. 统计与可视化
  6. 构建 D1-Base / D1-Balanced / D1-Hard
  7. 导出 Qwen 训练格式

用法:
  python -m src.data.build_pipeline                    # 全流程
  python -m src.data.build_pipeline --steps convert     # 只做转换
  python -m src.data.build_pipeline --help              # 查看参数
"""

import argparse
import json
import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.processor import (
    clean_samples,
    compute_statistics,
    print_statistics,
    save_jsonl,
    save_qwen_jsonl,
    train_val_split,
)
from src.data.os_atlas_converter import convert_all
from src.methods.data_augmentation.builder import DatasetBuilder


# ── 路径配置 ──────────────────────────────────────────

class Paths:
    """项目路径配置。"""

    # 项目根目录
    PROJECT = PROJECT_ROOT

    # 原始数据
    RAW = PROJECT / "data" / "raw"
    SCREENSHOT = RAW / "screenspot"
    SCREENSHOT_IMAGES = SCREENSHOT / "images"
    SCREENSHOT_ANNOTATIONS = SCREENSHOT / "ScreenSpot_combined.json"

    # OS-Atlas 数据（从 Hugging Face 下载）
    OS_ATLAS_ANNOTATIONS = RAW / "os_atlas" / "mobile_domain"
    OS_ATLAS_IMAGES = RAW / "os_atlas" / "mobile_domain" / "rico_imgs" / "combined"

    # 处理后的数据
    PROCESSED = PROJECT / "data" / "processed"
    SPLITS = PROJECT / "data" / "splits"
    MANIFESTS = PROJECT / "data" / "manifests"

    # 输出
    OUTPUTS = PROJECT / "outputs"
    FIGURES = OUTPUTS / "figures"
    STATS = OUTPUTS / "metrics"

    # 配置
    CONFIG = PROJECT / "configs" / "person1_data.yaml"


def ensure_dirs():
    """创建必要的目录。"""
    for d in [Paths.RAW, Paths.PROCESSED, Paths.SPLITS, Paths.MANIFESTS,
              Paths.FIGURES, Paths.STATS, Paths.OUTPUTS]:
        os.makedirs(d, exist_ok=True)


# ── 步骤 1: 下载数据 ─────────────────────────────────

def step_download():
    """
    检查数据是否存在，提示下载方式。

    OS-Atlas 数据需从 Hugging Face 下载:
      annotations: OS-Copilot/OS-Atlas-data
      images:      mobile_domain/rico_imgs.zip (6.1GB)

    命令:
      huggingface-cli download OS-Copilot/OS-Atlas-data \
        --include "mobile_domain/*" --repo-type dataset \
        --local-dir ./data/raw/os_atlas
    """
    print("\n" + "=" * 50)
    print("步骤 1: 检查数据")
    print("=" * 50)

    # 检查标注文件
    wc_json = Paths.OS_ATLAS_ANNOTATIONS / "widget_captioning.json"
    sw_json = Paths.OS_ATLAS_ANNOTATIONS / "seeclick_web.json"

    if wc_json.exists():
        print(f"  ✓ Widget Captioning 标注: {wc_json}")
    else:
        print(f"  ✗ 缺少标注文件，需下载:")
        print(f"    huggingface-cli download OS-Copilot/OS-Atlas-data \\")
        print(f"      --include \"mobile_domain/widget_captioning.json\" \\")
        print(f"      --repo-type dataset --local-dir {Paths.RAW / 'os_atlas'}")

    # 检查图片
    img_dir = Paths.OS_ATLAS_IMAGES
    if img_dir.exists() and any(img_dir.iterdir()):
        img_count = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
        print(f"  ✓ 图片目录: {img_dir} ({img_count} 张)")
    else:
        print(f"  ✗ 缺少图片，需下载 rico_imgs.zip 并解压到 {img_dir}")

    # 检查 ScreenSpot
    if Paths.SCREENSHOT_ANNOTATIONS.exists():
        with open(Paths.SCREENSHOT_ANNOTATIONS) as f:
            ss_data = json.load(f)
        print(f"  ✓ ScreenSpot 测试集: {len(ss_data)} 条")
    else:
        print(f"  ✗ 缺少 ScreenSpot 测试集")


# ── 步骤 2: 转换为统一格式 ───────────────────────────

def step_convert():
    """
    将 OS-Atlas 原始数据转换为统一格式。
    """
    print("\n" + "=" * 50)
    print("步骤 2: 转换为统一格式")
    print("=" * 50)

    # 检查标注文件
    wc_json = Paths.OS_ATLAS_ANNOTATIONS / "widget_captioning.json"
    img_dir = Paths.OS_ATLAS_IMAGES

    if not wc_json.exists():
        print("  ✗ 标注文件不存在，跳过")
        return []

    if not img_dir.exists() or not any(img_dir.iterdir()):
        print("  ✗ 图片目录不存在或为空，跳过")
        print(f"    请先下载并解压到: {img_dir}")
        return []

    # 转换
    annotations = {
        "widget_captioning": str(wc_json),
    }

    # 如果有 seeclick_web 标注，也加入
    sw_json = Paths.OS_ATLAS_ANNOTATIONS / "seeclick_web.json"
    # seeclick_web 的图片单独下载，需要检查
    # 这里暂时只处理 widget_captioning

    samples = convert_all(
        annotations,
        image_root=str(img_dir),
        output_dir=str(Paths.PROCESSED),
    )

    print(f"  转换完成: {len(samples)} 条")
    return samples


# ── 步骤 3: 清洗 ─────────────────────────────────────

def step_clean(samples: list[dict]) -> list[dict]:
    """
    清洗数据并统计。
    """
    print("\n" + "=" * 50)
    print("步骤 3: 清洗与统计")
    print("=" * 50)

    # 清洗
    cleaned = clean_samples(
        samples,
        image_root=str(Paths.OS_ATLAS_IMAGES),
        verbose=True,
    )

    # 统计
    stats = compute_statistics(cleaned, str(Paths.OS_ATLAS_IMAGES))
    print_statistics(stats)

    # 保存
    save_jsonl(cleaned, str(Paths.PROCESSED / "cleaned.jsonl"))
    with open(Paths.STATS / "cleaned_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return cleaned


# ── 步骤 4: 构建三个数据版本 ─────────────────────────

def step_build_versions(samples: list[dict]):
    """
    构建 D1-Base, D1-Balanced, D1-Hard 三个数据版本。
    """
    print("\n" + "=" * 50)
    print("步骤 4: 构建三个数据版本")
    print("=" * 50)

    builder = DatasetBuilder(
        image_root=str(Paths.OS_ATLAS_IMAGES),
        output_dir=str(Paths.PROJECT / "data"),
        seed=42,
        val_ratio=0.05,
        small_target_ratio=2.0,
        paraphrase_prob=0.3,
    )

    versions = builder.build_all(samples)

    # 版本间对比
    print("\n" + "=" * 50)
    print("数据版本对比")
    print("=" * 50)
    print(f"{'版本':<20s} {'样本数':>10s}")
    print("-" * 35)
    for name, data in versions.items():
        print(f"{name:<20s} {len(data):>10d}")

    return versions


# ── 步骤 5: 导出 Qwen 训练格式 ───────────────────────

def step_export_qwen(versions: dict):
    """
    导出为 Qwen 训练对话格式。
    """
    print("\n" + "=" * 50)
    print("步骤 5: 导出 Qwen 训练格式")
    print("=" * 50)

    for version_name, samples in versions.items():
        train, val = train_val_split(samples, val_ratio=0.05, seed=42)

        # 训练集
        qwen_path = Paths.SPLITS / f"{version_name}_qwen_train.jsonl"
        save_qwen_jsonl(train, str(qwen_path))

        # 验证集
        val_path = Paths.SPLITS / f"{version_name}_val.jsonl"
        save_jsonl(val, str(val_path))

        print(f"  {version_name}: train={len(train)}, val={len(val)}")


# ── 主流程 ────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="数据构建 Pipeline — 1号: 训练数据组合与困难样本增强"
    )
    parser.add_argument(
        "--steps", nargs="+",
        choices=["download", "convert", "clean", "build", "export", "all"],
        default=["all"],
        help="要执行的步骤（默认全部）"
    )
    args = parser.parse_args()

    steps = args.steps
    if "all" in steps:
        steps = ["download", "convert", "clean", "build", "export"]

    ensure_dirs()

    samples = []

    for step in steps:
        if step == "download":
            step_download()
        elif step == "convert":
            samples = step_convert()
        elif step == "clean":
            if not samples:
                # 尝试读取已有的清洗后数据
                cleaned_path = Paths.PROCESSED / "cleaned.jsonl"
                if cleaned_path.exists():
                    samples = []
                    with open(cleaned_path) as f:
                        for line in f:
                            if line.strip():
                                samples.append(json.loads(line))
                    print(f"  读取已有清洗数据: {len(samples)} 条")
                else:
                    print("  ✗ 无已有数据，请先执行 convert 步骤")
                    return
            samples = step_clean(samples)
        elif step == "build":
            if not samples:
                print("  ✗ 无数据，跳过 build")
                return
            versions = step_build_versions(samples)
        elif step == "export":
            if 'versions' not in locals():
                print("  ✗ 无版本数据，跳过 export")
                return
            step_export_qwen(versions)

    print("\n" + "=" * 50)
    print("Pipeline 完成 ✓")
    print("=" * 50)


if __name__ == "__main__":
    main()
