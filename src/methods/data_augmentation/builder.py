"""
数据版本构建器 — 生成 1 号的三个训练数据版本

版本:
  D1-Base:      基础 SeeClick GUI grounding 数据
  D1-Balanced:  对 platform / target_type / target_size 做重采样平衡
  D1-Hard:      在 Balanced 基础上 + 困难样本增强

用法:
  builder = DatasetBuilder(image_root, output_dir)
  builder.build_all()
"""

import json
import os
import random
from collections import Counter, defaultdict
from typing import Optional

from PIL import Image

from src.data.processor import (
    classify_target_size,
    clean_samples,
    compute_statistics,
    print_statistics,
    save_jsonl,
    save_qwen_jsonl,
    save_statistics,
    train_val_split,
)
from src.methods.data_augmentation.augment import HardSampleAugmenter


class DatasetBuilder:
    """数据集构建器。"""

    def __init__(
        self,
        image_root: str,
        output_dir: str,
        seed: int = 42,
        val_ratio: float = 0.05,
        small_target_ratio: float = 2.0,
        paraphrase_prob: float = 0.3,
    ):
        """
        Args:
            image_root: 图片根目录
            output_dir: 输出目录（processed/splits/manifests 等）
            seed: 随机种子
            val_ratio: 验证集比例
            small_target_ratio: 小目标过采样倍率
            paraphrase_prob: 指令改写概率
        """
        self.image_root = image_root
        self.output_dir = output_dir
        self.seed = seed
        self.val_ratio = val_ratio
        self.rng = random.Random(seed)

        self.augmenter = HardSampleAugmenter(
            image_root=image_root,
            seed=seed,
            small_target_oversample_ratio=small_target_ratio,
            paraphrase_prob=paraphrase_prob,
        )

    # ── 版本 D1-Base ─────────────────────────────────

    def build_base(self, raw_samples: list[dict]) -> list[dict]:
        """
        构建 D1-Base: 基础清洗后的数据。
        """
        print(f"\n{'='*50}")
        print("构建 D1-Base")
        print(f"{'='*50}")

        # 清洗
        cleaned = clean_samples(raw_samples, self.image_root)

        # 统计
        stats = compute_statistics(cleaned, self.image_root)
        print_statistics(stats)

        # 保存
        base_dir = os.path.join(self.output_dir, "processed", "D1-Base")
        splits_dir = os.path.join(self.output_dir, "splits")

        save_jsonl(cleaned, os.path.join(base_dir, "all.jsonl"))
        save_statistics(stats, os.path.join(base_dir, "stats.json"))

        # 切分
        train, val = train_val_split(cleaned, val_ratio=self.val_ratio, seed=self.seed)
        save_jsonl(train, os.path.join(splits_dir, "D1-Base_train.jsonl"))
        save_jsonl(val, os.path.join(splits_dir, "D1-Base_val.jsonl"))
        save_qwen_jsonl(train, os.path.join(splits_dir, "D1-Base_train_qwen.jsonl"))

        print(f"[D1-Base] 训练: {len(train)}, 验证: {len(val)}")
        return cleaned

    # ── 版本 D1-Balanced ─────────────────────────────

    def build_balanced(self, base_samples: list[dict]) -> list[dict]:
        """
        构建 D1-Balanced: 按 platform / target_type / target_size 重采样。

        对样本数较少的类别进行上采样，较多样本类别进行下采样，
        使得各平台、类型、大小的分布更均衡。
        """
        print(f"\n{'='*50}")
        print("构建 D1-Balanced")
        print(f"{'='*50}")

        # 按三个维度分组
        groups = defaultdict(list)
        for s in base_samples:
            img_path = os.path.join(self.image_root, s["image"])
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
            except Exception:
                continue
            size_label = classify_target_size(s["bbox_pixel"], w, h)
            key = (s["platform"], s["target_type"], size_label)
            groups[key].append(s)

        # 目标每个分组达到的样本数（取中位数）
        group_sizes = [len(v) for v in groups.values()]
        target_count = int(sorted(group_sizes)[len(group_sizes) // 2])
        target_count = max(target_count, 50)  # 至少 50 条

        balanced = []
        for key, group in groups.items():
            if len(group) >= target_count:
                # 下采样
                selected = self.rng.sample(group, target_count)
            else:
                # 上采样（重复）
                repeats = (target_count // len(group)) + 1
                selected = (group * repeats)[:target_count]
            balanced.extend(selected)

        self.rng.shuffle(balanced)

        # 统计
        stats = compute_statistics(balanced, self.image_root)
        print_statistics(stats)

        # 保存
        balanced_dir = os.path.join(self.output_dir, "processed", "D1-Balanced")
        splits_dir = os.path.join(self.output_dir, "splits")

        save_jsonl(balanced, os.path.join(balanced_dir, "all.jsonl"))
        save_statistics(stats, os.path.join(balanced_dir, "stats.json"))

        train, val = train_val_split(balanced, val_ratio=self.val_ratio, seed=self.seed)
        save_jsonl(train, os.path.join(splits_dir, "D1-Balanced_train.jsonl"))
        save_jsonl(val, os.path.join(splits_dir, "D1-Balanced_val.jsonl"))
        save_qwen_jsonl(train, os.path.join(splits_dir, "D1-Balanced_train_qwen.jsonl"))

        print(f"[D1-Balanced] 训练: {len(train)}, 验证: {len(val)}")
        return balanced

    # ── 版本 D1-Hard ─────────────────────────────────

    def build_hard(self, balanced_samples: list[dict]) -> list[dict]:
        """
        构建 D1-Hard: 在 Balanced 基础上增加困难样本增强。

        增强策略:
          1. 小目标过采样
          2. 指令同义改写
        """
        print(f"\n{'='*50}")
        print("构建 D1-Hard")
        print(f"{'='*50}")

        # 增强
        hard_samples = self.augmenter.augment(
            balanced_samples,
            do_oversample=True,
            do_paraphrase=True,
        )

        # 统计
        stats = compute_statistics(hard_samples, self.image_root)
        print_statistics(stats)

        # 保存
        hard_dir = os.path.join(self.output_dir, "processed", "D1-Hard")
        splits_dir = os.path.join(self.output_dir, "splits")

        save_jsonl(hard_samples, os.path.join(hard_dir, "all.jsonl"))
        save_statistics(stats, os.path.join(hard_dir, "stats.json"))

        train, val = train_val_split(hard_samples, val_ratio=self.val_ratio, seed=self.seed)
        save_jsonl(train, os.path.join(splits_dir, "D1-Hard_train.jsonl"))
        save_jsonl(val, os.path.join(splits_dir, "D1-Hard_val.jsonl"))
        save_qwen_jsonl(train, os.path.join(splits_dir, "D1-Hard_train_qwen.jsonl"))

        print(f"[D1-Hard] 训练: {len(train)}, 验证: {len(val)}")
        return hard_samples

    # ── 一键构建所有版本 ─────────────────────────────

    def build_all(self, raw_samples: list[dict]) -> dict:
        """
        构建全部三个数据版本。

        Args:
            raw_samples: 原始 SeeClick 样本列表

        Returns:
            {"base": ..., "balanced": ..., "hard": ...} 各版本样本列表
        """
        base = self.build_base(raw_samples)
        balanced = self.build_balanced(base)
        hard = self.build_hard(balanced)
        return {"base": base, "balanced": balanced, "hard": hard}
