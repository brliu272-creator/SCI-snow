# SCI-Snow: Progressive Snow Image Enhancement

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

基于 **SCI (Self-Calibrated Illumination)** 的渐进式冰雪道路图像增强方案。

> 2026 辽宁省大学生数学建模竞赛 A 题方案 —— 针对冰雪路况下清晰/轻度积雪/重度积雪三种场景的端到端图像增强。

---

## 核心思路

```
输入图像 → 退化因素诊断 → SCI 光照增强 → 分级递进处理 → 增强输出
                ↓                              ↓
        低光/雾霾/眩光检测         轻度去雪 / 重度恢复
```

| 阶段 | 内容 | 模型 |
|------|------|------|
| **Step 1** | 退化因素诊断 | 基于统计特征的雾霾/低光/眩光分析 |
| **Step 2** | Q1 清晰场景增强 | SCI（自校准光照增强网络，CVPR 2022） |
| **Step 3** | Q2 渐进式冰雪增强 | LightDeSnow（轻度去雪）+ HeavyEnhancer（重度恢复） |
| **Step 4** | 评价对比 | NIQE / BRISQUE / EPI / TexSim / Brightness |
| **Step 5** | 结果可视化 | 三场景对比图 + 训练曲线 + 架构图 |

---

## 项目结构

```
.
├── config.py                 # 全局配置（路径、超参数）
├── main.py                   # 主入口，一键运行全流程
├── train_q1.py               # Q1：清晰场景增强训练
├── train_q2.py               # Q2：渐进式冰雪增强训练
├── plot_figures.py           # 论文配图生成
├── regenerate_diagrams.py    # 图表重绘脚本
├── demo_full.py              # 全流程演示
├── demo_single_scenes.py     # 单场景演示
├── _speed.py                 # 推理速度测试
├── run.bat                   # Windows 一键运行脚本
├── requirements.txt          # Python 依赖
│
├── data/                     # 数据加载
│   └── dataset.py            # RoadDataset + DataLoader
│
├── models/                   # 模型定义
│   ├── sci.py                # SCI 自校准光照增强网络
│   ├── losses.py             # 四合一自监督损失函数
│   └── diagnosis.py          # 退化因素诊断模块
│
├── evaluation/               # 评价指标
│   └── metrics.py            # NIQE / BRISQUE / EPI / TexSim
│
└── output/                   # 输出目录（自动创建）
    ├── checkpoints/          # 模型权重保存
    └── results/              # 结果图片
```

---

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+（推荐 CUDA 11.8+）
- Windows / Linux / macOS

### 安装

```bash
git clone https://github.com/你的用户名/SCI-Snow.git
cd SCI-Snow
pip install -r requirements.txt
```

### 准备数据

将数据集按如下结构放置在 `config.py` 中 `DATA_DIR` 指定的路径下：

```
DATA_DIR/
├── train/
│   ├── clear/      # 清晰场景训练图
│   ├── light/      # 轻度积雪训练图
│   └── heavy/      # 重度积雪训练图
├── val/
│   ├── clear/
│   ├── light/
│   └── heavy/
└── test/
    ├── clear/
    ├── light/
    └── heavy/
```

> **注意**：需要在 `config.py` 中修改 `DATA_DIR` 为你的实际数据路径。

### 一键运行

```bash
# 运行全部流程（诊断 → 训练 → 评估 → 可视化）
python main.py --step all --device cuda

# 或分步运行
python main.py --step diagnosis    # 仅退化诊断
python main.py --step q1           # 仅 Q1 训练
python main.py --step q2           # 仅 Q2 训练
python main.py --step eval         # 仅评价
python main.py --step demo         # 单张推理演示
```

Windows 用户也可直接双击 `run.bat`。

### 生成论文配图

```bash
python plot_figures.py
```

---

## 评价指标

| 指标 | 含义 | 越低越好? |
|------|------|-----------|
| **NIQE** | 自然图像质量评价（无参考） | 越低越好 |
| **BRISQUE** | 空间域无参考质量评价 | 越低越好 |
| **EPI** | 边缘保持指数 | 越接近 1 越好 |
| **TexSim** | 纹理相似度（基于局部方差余弦相似度） | 越接近 1 越好 |
| **Brightness** | 平均亮度 | 适中为佳 |

---

## 技术细节

### SCI 网络架构

采用轻量 U-Net 风格编码器-解码器，参数 < 0.5M，通过多阶段迭代自校准实现：

```
I → IllumNet → L1 → I/L1 → IllumNet → L2 → I/(L1*L2) → ... → Final
```

### 损失函数（全部自监督，无需 GT）

| 损失项 | 权重 | 作用 |
|--------|------|------|
| Spatial Consistency | 1.0 | 保持邻域像素关系不变 |
| Exposure Control | 10.0 | 控制局部亮度趋近 E=0.6 |
| Color Constancy | 0.5 | 灰度世界假设，平衡 RGB |
| TV Smoothness | 200.0 | 光照图平滑正则化 |

---

## 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@misc{sci-snow2026,
  author = {你的名字},
  title = {SCI-Snow: Progressive Snow Image Enhancement},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub Repository},
  howpublished = {\url{https://github.com/你的用户名/SCI-Snow}}
}
```

SCI 原始论文：

```bibtex
@inproceedings{ma2022toward,
  title={Toward Fast, Flexible, and Robust Low-Light Image Enhancement},
  author={Ma, Long and Ma, Tengyu and Liu, Risheng and Fan, Xin and Luo, Zhongxuan},
  booktitle={CVPR},
  year={2022}
}
```

---

## License

MIT License - 详见 [LICENSE](LICENSE) 文件。