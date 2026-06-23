"""
困难样本增强模块 — 1 号核心方法

增强策略:
  1. 小目标过采样 (Small-target Oversampling)
  2. 相似图标样本 (Similar-icon Augmentation)
  3. 无文字图标样本 (No-text Icon Augmentation)
  4. 指令同义改写 (Instruction Paraphrasing)

使用方法:
  augmenter = HardSampleAugmenter(image_root)
  enhanced = augmenter.augment(samples)
"""

import json
import os
import random
import re
from collections import defaultdict
from typing import Optional

import numpy as np
from PIL import Image

from src.data.processor import classify_target_size


class HardSampleAugmenter:
    """困难样本增强器。"""

    # 指令同义改写模板
    PARAPHRASE_TEMPLATES = {
        "click": [
            "点击{target}",
            "点一下{target}",
            "按下{target}",
            "单击{target}",
            "轻触{target}",
            "选中{target}",
            "按一下{target}",
            "触摸{target}",
        ],
        "tap": [
            "点击{target}",
            "轻点{target}",
            "触摸{target}",
            "点一下{target}",
        ],
    }

    # 常见 GUI 操作目标的同义词
    TARGET_SYNONYMS = {
        "按钮": ["按钮", "按键", "图标", "键"],
        "搜索": ["搜索", "查找", "查询", "搜寻", "搜一下"],
        "菜单": ["菜单", "选项", "功能表"],
        "返回": ["返回", "后退", "回退", "回去"],
        "关闭": ["关闭", "关掉", "关上", "退出"],
        "确认": ["确认", "确定", "同意", "好"],
        "取消": ["取消", "放弃", "撤销", "算了"],
        "保存": ["保存", "存储", "存档", "存一下"],
        "删除": ["删除", "删掉", "移除", "去除"],
        "编辑": ["编辑", "修改", "更改", "改动"],
        "添加": ["添加", "增加", "新增", "加上"],
        "设置": ["设置", "设定", "配置", "选项"],
    }

    def __init__(
        self,
        image_root: str,
        seed: int = 42,
        small_target_oversample_ratio: float = 2.0,
        paraphrase_prob: float = 0.5,
    ):
        """
        Args:
            image_root: 图片根目录
            seed: 随机种子
            small_target_oversample_ratio: 小目标过采样倍率
            paraphrase_prob: 指令改写的概率
        """
        self.image_root = image_root
        self.rng = random.Random(seed)
        self.small_target_oversample_ratio = small_target_oversample_ratio
        self.paraphrase_prob = paraphrase_prob

    # ── 1. 小目标过采样 ──────────────────────────────

    def oversample_small_targets(
        self, samples: list[dict]
    ) -> list[dict]:
        """
        对小目标样本进行过采样。

        对 classify 为 small 的样本，按 oversample_ratio 复制多份。
        """
        small_samples = []
        other_samples = []

        for s in samples:
            img_path = os.path.join(self.image_root, s["image"])
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
            except Exception:
                other_samples.append(s)
                continue

            size_label = classify_target_size(s["bbox_pixel"], w, h)
            if size_label == "small":
                small_samples.append(s)
            else:
                other_samples.append(s)

        # 计算需要复制的份数
        extra_count = int(len(small_samples) * (self.small_target_oversample_ratio - 1))
        extra = self.rng.choices(small_samples, k=extra_count) if extra_count > 0 else []

        augmented = other_samples + small_samples + extra
        self.rng.shuffle(augmented)

        print(
            f"[小目标过采样] "
            f"原始 small: {len(small_samples)}, "
            f"新增: {len(extra)}, "
            f"总计: {len(augmented)}"
        )
        return augmented

    # ── 2. 指令同义改写 ──────────────────────────────

    def paraphrase_instruction(self, instruction: str) -> str:
        """
        对指令进行同义改写。

        例如:
          "点击搜索按钮" → "点一下搜索图标"
          "点击右上角的搜索按钮" → "轻触右上角的搜索图标"
        """
        # 提取操作动词
        for verb, templates in self.PARAPHRASE_TEMPLATES.items():
            for t in templates:
                # 提取 target（花括号后面的部分）
                target_match = re.search(re.escape(t).replace(r"\{target\}", r"(.+)"), instruction)
                if target_match:
                    target = target_match.group(1).strip()
                    # 对 target 中的关键词做同义词替换
                    new_target = self._replace_synonyms(target)
                    # 选择另一个模板
                    other_templates = [x for x in self.PARAPHRASE_TEMPLATES[verb] if x != t]
                    if other_templates:
                        new_template = self.rng.choice(other_templates)
                        new_instruction = new_template.format(target=new_target)
                        return new_instruction

        # 如果没有匹配到，尝试简单的局部替换
        return self._simple_replace(instruction)

    def _replace_synonyms(self, text: str) -> str:
        """替换 text 中的关键词为同义词。"""
        for keyword, synonyms in self.TARGET_SYNONYMS.items():
            if keyword in text:
                replacement = self.rng.choice(synonyms)
                text = text.replace(keyword, replacement, 1)
                break
        return text

    def _simple_replace(self, text: str) -> str:
        """简单的局部替换。"""
        # 替换 "点击" → "点一下" / "按下" 等
        replacements = [
            ("点击", self.rng.choice(["点一下", "按下", "单击", "轻触"])),
            ("打开", self.rng.choice(["开启", "启动", "进入"])),
            ("输入", self.rng.choice(["键入", "填写", "填入"])),
        ]
        for old, new in replacements:
            if old in text:
                text = text.replace(old, new, 1)
                break
        return text

    def augment_instructions(
        self, samples: list[dict]
    ) -> list[dict]:
        """
        对部分样本的指令进行同义改写。

        改写后的样本作为新样本添加（不替换原样本）。
        """
        augmented = list(samples)  # 保留原样本
        added = 0
        for s in samples:
            if self.rng.random() < self.paraphrase_prob:
                new_inst = self.paraphrase_instruction(s["instruction"])
                if new_inst != s["instruction"]:
                    new_sample = dict(s)
                    new_sample["id"] = s["id"] + "_paraphrased"
                    new_sample["instruction"] = new_inst
                    augmented.append(new_sample)
                    added += 1

        print(f"[指令改写] 新增 {added} 条改写样本")
        return augmented

    # ── 3. 统一增强入口 ──────────────────────────────

    def augment(
        self,
        samples: list[dict],
        do_oversample: bool = True,
        do_paraphrase: bool = True,
    ) -> list[dict]:
        """
        执行所有增强策略。

        Args:
            samples: 统一格式的样本列表
            do_oversample: 是否做小目标过采样
            do_paraphrase: 是否做指令改写

        Returns:
            增强后的样本列表
        """
        result = samples

        if do_oversample:
            result = self.oversample_small_targets(result)

        if do_paraphrase:
            result = self.augment_instructions(result)

        print(f"[增强完成] {len(samples)} → {len(result)} 条")
        return result
