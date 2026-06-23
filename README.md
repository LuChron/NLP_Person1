# GUI ScreenSpot 单步定位

> NLP 课程大作业 · 选题一 · 基于多模态大模型的视觉推理

使用 **Qwen3-VL-4B-Instruct** 完成 GUI 元素单步定位。

## 项目结构

```
├── configs/           # 实验配置文件 (YAML)
│   └── person1_data.yaml
├── data/
│   ├── raw/           # 原始数据（不直接修改）
│   │   ├── screenspot/          # ScreenSpot 测试集
│   │   └── os_atlas/            # OS-Atlas 训练数据
│   ├── processed/     # 清洗转换后的数据
│   │   ├── D1-Base/
│   │   ├── D1-Balanced/
│   │   └── D1-Hard/
│   └── splits/        # 训练/验证/评测切分
├── src/
│   ├── common/        # 公共模块
│   │   └── coord.py           # 坐标转换 ([0,1000])
│   ├── data/          # 数据处理
│   │   ├── processor.py       # 清洗、统计、格式转换
│   │   ├── seeclick_converter.py   # SeeClick 格式转换
│   │   ├── os_atlas_converter.py   # OS-Atlas 格式转换
│   │   ├── convert_screenspot_eval.py # ScreenSpot 转评测格式
│   │   ├── statistics_viz.py  # 统计可视化
│   │   └── build_pipeline.py  # 🚀 一键处理流程
│   ├── evaluate/      # 评测
│   │   ├── metrics.py         # Click Accuracy 计算
│   │   └── run_comparison.py  # 🚀 实验对比
│   ├── methods/       # 各成员方法
│   │   └── data_augmentation/ # 1号: 困难样本增强
│   │       ├── augment.py     # 增强策略
│   │       └── builder.py     # 三个版本构建
│   ├── train/         # 训练（3号）
│   ├── infer/         # 推理（2号负责）
│   └── visualization/ # 可视化
├── experiments/       # 实验结果
│   ├── baseline/      # 公共基线
│   └── person1/       # 1号实验
├── outputs/           # 输出
│   ├── figures/       # 统计图
│   └── comparison/    # 对比结果
└── docs/              # 文档
    └── report_person1.md
```

## 快速开始

### 环境

```bash
conda create -n qwen3vl python=3.10 -y
conda activate qwen3vl
pip install -r requirements.txt
```

### 数据处理（1号任务）

```bash
# 一键完成：转换 → 清洗 → 建三个版本 → 导出 Qwen 格式
python -m src.data.build_pipeline --steps all
```

### ScreenSpot 评测格式转换

```bash
python -m src.data.convert_screenspot_eval
```

### 实验对比（训练后运行）

```bash
# 三个版本的预测结果放在:
# experiments/person1/D1-Base/predictions.jsonl
# experiments/person1/D1-Balanced/predictions.jsonl
# experiments/person1/D1-Hard/predictions.jsonl

python -m src.evaluate.run_comparison
```

## 五位成员分工

| 编号 | 研究方向 | 负责人 |
|------|----------|--------|
| 1号 | 训练数据组合与困难样本增强 | ✅ |
| 2号 | 坐标表示方式（点/框/网格） | |
| 3号 | 结构化两阶段定位 | |
| 4号 | 高分辨率与小目标定位 | |
| 5号 | 置信度、自纠错与 Demo | |

## 公共约定

- **坐标范围**: `[0, 1000]`（归一化）
- **模型**: `Qwen/Qwen3-VL-4B-Instruct`
- **训练**: LoRA FP16
- **测试集**: ScreenSpot（只用于最终测试，不参与训练）
- **主指标**: Click Accuracy
