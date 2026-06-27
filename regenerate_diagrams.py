"""
重新生成被切坏的图1和图3
- 图1: SCI网络架构图
- 图3: 分级递进流程图

修复要点:
  - 加大 figsize 高度，预留底部空间
  - 用 subplots_adjust 确保不裁切
  - 中文字体 + 清晰排版
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
import numpy as np
import os

# ═══════════════════════════════════════════
# 全局设置
# ═══════════════════════════════════════════
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = r"C:/Users/13066/Desktop/2026辽宁省大学生数模竞赛A题/A题方案/output/results"
os.makedirs(OUT, exist_ok=True)

# 配色
BLUE  = '#4A90D9'
GREEN = '#5CB85C'
ORANGE = '#F0AD4E'
RED   = '#D9534F'
PURPLE = '#9B59B6'
GRAY  = '#95A5A6'
DARK  = '#2C3E50'
LIGHT_BG = '#F8F9FA'


def draw_box(ax, x, y, w, h, text, color=BLUE, fontsize=9, text_color='white',
             linewidth=2, edgecolor=None, alpha=0.9):
    """绘制一个圆角矩形框"""
    if edgecolor is None:
        edgecolor = color
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.2", facecolor=color,
                          edgecolor=edgecolor, linewidth=linewidth, alpha=alpha)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fontsize, color=text_color, fontweight='bold',
            wrap=True)
    return rect


def draw_arrow(ax, x1, y1, x2, y2, color=DARK, lw=1.5, style='->'):
    """绘制箭头"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color,
                               lw=lw, connectionstyle='arc3,rad=0'))


def draw_arrow_down(ax, x, y1, y2, color=DARK, lw=1.5):
    """垂直向下箭头"""
    draw_arrow(ax, x, y1, x, y2, color, lw)


# ═══════════════════════════════════════════
# 图1: SCI 网络架构图
# ═══════════════════════════════════════════
def draw_fig1_sci_architecture():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis('off')
    ax.set_facecolor(LIGHT_BG)

    # --- 标题 ---
    ax.text(8, 8.6, 'SCI (Self-Calibrated Illumination) 网络架构',
            ha='center', va='center', fontsize=16, fontweight='bold', color=DARK)

    # === 左侧: 输入 ===
    draw_box(ax, 0.5, 6.5, 2.0, 0.8, '输入图像 I\n(低光/冰雪)', BLUE, fontsize=9)

    # === 中间: IlluminationNet (U-Net) ===
    # Encoder 左侧
    enc_x = 3.2
    draw_box(ax, enc_x, 6.8, 1.6, 0.6, 'e1: Conv+ReLU\n3→32', '#3498DB', fontsize=7)
    draw_box(ax, enc_x, 5.8, 1.6, 0.6, 'e2: Conv+ReLU\n32→32', '#2980B9', fontsize=7)
    draw_box(ax, enc_x, 4.8, 1.6, 0.6, 'e3: Conv+ReLU\n32→64', '#2471A3', fontsize=7)
    draw_box(ax, enc_x, 3.8, 1.6, 0.6, 'e4: Conv+ReLU\n64→64', '#1F618D', fontsize=7)
    draw_box(ax, enc_x, 2.8, 1.6, 0.6, 'e5: Conv+ReLU\n64→128', '#1A5276', fontsize=7)
    draw_box(ax, enc_x, 1.8, 1.6, 0.6, 'e6: Conv+ReLU\n128→128', '#154360', fontsize=7)

    # MaxPool 标记
    for y_pos in [5.45, 3.45]:
        ax.text(enc_x + 0.8, y_pos, 'MaxPool\n↓2×', ha='center', va='center',
                fontsize=7, color=GRAY, fontstyle='italic')

    # Bottleneck
    ax.text(5.2, 2.1, 'Bottleneck\n128-ch', ha='center', va='center',
            fontsize=8, color=DARK, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#E8DAEF', edgecolor=PURPLE, alpha=0.7))

    # Decoder 右侧
    dec_x = 6.0
    # d5
    draw_box(ax, dec_x, 3.3, 1.8, 0.65, 'd5: Upsample+Concat\n192→64', '#1A5276', fontsize=7)
    # d4
    draw_box(ax, dec_x, 4.3, 1.8, 0.65, 'd4: Upsample+Concat\n96→32', '#2471A3', fontsize=7)
    # d3
    draw_box(ax, dec_x, 5.3, 1.8, 0.65, 'd3: Concat\n64→32', '#2980B9', fontsize=7)
    # d2
    draw_box(ax, dec_x, 6.3, 1.8, 0.65, 'd2: Concat+Input\n35→32', '#3498DB', fontsize=7)

    # Skip connections (虚线)
    for (enc_y, dec_y, label_y) in [(5.8, 4.3, 5.05), (6.8, 6.3, 6.55)]:
        ax.plot([enc_x + 1.6, dec_x], [enc_y + 0.3, dec_y + 0.32],
                '--', color=GRAY, linewidth=1, alpha=0.7)
        ax.text(enc_x + 2.0, label_y, 'skip', fontsize=7, color=GRAY, fontstyle='italic')

    # Output layer
    draw_box(ax, dec_x, 7.2, 1.8, 0.55, 'Conv+Sigmoid\n32→3', GREEN, fontsize=7)

    # 光照图输出
    draw_box(ax, 8.5, 6.5, 1.8, 0.8, '光照图 L\n(逐通道)', ORANGE, fontsize=9)

    # === 右侧: 增强公式 ===
    draw_box(ax, 11.0, 6.5, 2.0, 0.8, '增强: I / L\n(逐元素除)', '#E74C3C', fontsize=9)

    # === SCI 迭代 stages ===
    ax.text(13.5, 7.8, 'SCI 自校准迭代', fontsize=11, fontweight='bold', color=DARK)
    stage_y = 7.2
    for s in range(3):
        x_s = 13.0 + s * 1.0
        draw_box(ax, x_s, stage_y - s * 0.9, 0.85, 0.5,
                 f'Stage {s+1}', BLUE if s < 2 else GREEN, fontsize=8)

    # 迭代回路
    ax.annotate('', xy=(11.2, 6.0), xytext=(13.5, 5.8),
                arrowprops=dict(arrowstyle='->', color=PURPLE, lw=2,
                               connectionstyle='arc3,rad=0.3'))
    ax.text(12.3, 5.3, '迭代反馈', fontsize=8, color=PURPLE, fontstyle='italic')

    # --- 底部: 损失函数说明 ---
    loss_text = ('损失函数: L = λ1·L_spatial + λ2·L_exposure + λ3·L_color + λ4·L_TV    |    超参: stages=3, ch=32, lr=1e-4')
    ax.text(8, 0.5, loss_text, ha='center', va='center', fontsize=9,
            color=DARK, style='italic',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#EBF5FB', edgecolor=BLUE, alpha=0.6))

    # --- 图注 ---
    ax.text(0.5, 8.6, '(a) IlluminationNet 编码器-解码器结构', fontsize=9, color=DARK, fontweight='bold')
    ax.text(12.5, 8.6, '(b) 自校准迭代流程', fontsize=9, color=DARK, fontweight='bold')

    # 调整布局 — 关键: 给底部留足空间
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02)

    out_path = os.path.join(OUT, '图1_SCI网络架构图.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=LIGHT_BG, edgecolor='none')
    plt.close(fig)
    print(f'图1 saved: {out_path}')


# ═══════════════════════════════════════════
# 图3: 分级递进流程图
# ═══════════════════════════════════════════
def draw_fig3_progressive_flow():
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 11)
    ax.axis('off')
    ax.set_facecolor(LIGHT_BG)

    # --- 标题 ---
    ax.text(9, 10.5, '分级递进式冰雪图像增强流程 (Q2)',
            ha='center', va='center', fontsize=17, fontweight='bold', color=DARK)

    # === 第一层: 输入 ===
    draw_box(ax, 7.0, 9.2, 3.0, 0.9, '输入图像\n(Clear / Light Snow / Heavy Ice)',
             DARK, fontsize=10, text_color='white')

    # 向下箭头
    draw_arrow_down(ax, 8.5, 9.2, 8.7, DARK, 2)

    # === 第二层: Q1 SCI 基础增强 ===
    draw_box(ax, 6.5, 7.8, 4.0, 1.0, 'Stage 1: SCI 基础增强 (Q1)\n自校准光照估计 → I/L 全局提亮',
             BLUE, fontsize=9)

    # 向下分叉
    draw_arrow_down(ax, 8.5, 7.8, 7.3, DARK, 1.5)

    # === 第三层: 冰雪程度判别 ===
    draw_box(ax, 6.0, 6.3, 5.0, 1.0,
             '冰雪程度判别\nSobel 高频能量 → 轻度 (有纹理) / 重度 (纹理湮没)',
             PURPLE, fontsize=9)

    # 分叉箭头
    # 左分支: 轻度
    ax.annotate('', xy=(4.0, 5.2), xytext=(7.0, 6.3),
                arrowprops=dict(arrowstyle='->', color=GREEN, lw=2,
                               connectionstyle='arc3,rad=0.2'))
    ax.text(5.0, 5.7, '轻度', fontsize=9, color=GREEN, fontweight='bold')

    # 右分支: 重度
    ax.annotate('', xy=(13.0, 5.2), xytext=(10.0, 6.3),
                arrowprops=dict(arrowstyle='->', color=RED, lw=2,
                               connectionstyle='arc3,rad=-0.2'))
    ax.text(12.0, 5.7, '重度', fontsize=9, color=RED, fontweight='bold')

    # === 左: 轻度分支 ===
    draw_box(ax, 1.0, 3.8, 5.5, 1.2,
             'Stage 2a: 轻度冰雪处理\nLightDeSnow — 残差去雪模块\n3层Conv (10K参数), Res-Out = In + f(In)',
             GREEN, fontsize=8)

    # 左分支内部细节
    ax.text(3.75, 3.3, '冻结SCI权重, 仅训练去雪头', fontsize=7, color=GRAY, fontstyle='italic')

    # === 右: 重度分支 ===
    draw_box(ax, 11.0, 3.8, 6.0, 1.2,
             'Stage 2b: 重度冰雪增强\nHeavyEnhancer — SCI + 后处理模块\n微调SCI + 2层Conv后处理(32→32→3)',
             RED, fontsize=8)

    ax.text(14.0, 3.3, '端到端微调, 纹理保持损失加权×3', fontsize=7, color=GRAY, fontstyle='italic')

    # 向下汇聚
    draw_arrow_down(ax, 3.75, 3.8, 2.5, GREEN, 1.5)
    draw_arrow_down(ax, 14.0, 3.8, 2.5, RED, 1.5)

    # 汇聚线
    ax.plot([3.75, 9.0], [2.5, 2.5], '-', color=DARK, lw=1.5)
    ax.plot([14.0, 9.0], [2.5, 2.5], '-', color=DARK, lw=1.5)
    draw_arrow_down(ax, 9.0, 2.5, 2.1, DARK, 1.5)

    # === 输出 ===
    draw_box(ax, 6.5, 1.0, 5.0, 1.0, '增强输出\n三场景统一增强结果',
             '#E74C3C', fontsize=10, text_color='white')

    # --- 右侧: 损失函数说明 ---
    ax.text(17.5, 6.0, '损失函数\n─────────\nL = L_sci\n  + λ_t * L_texture\n\nλ_t(轻度)=2.0\nλ_t(重度)=3.0',
            ha='center', va='center', fontsize=8, color=DARK,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEF9E7', edgecolor=ORANGE, alpha=0.8))

    # --- 底部: 模块参数 ---
    params_text = ('LightDeSnow: ~10K 参数  |  HeavyEnhancer: SCI (~0.5M) + Post (~10K)  |  推理速度: 轻度~15ms  重度~45ms (RTX 3060)')
    ax.text(9, 0.3, params_text, ha='center', va='center', fontsize=9,
            color=DARK, style='italic',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#EBF5FB', edgecolor=BLUE, alpha=0.6))

    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.02)

    out_path = os.path.join(OUT, '图3_分级递进流程图.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor=LIGHT_BG, edgecolor='none')
    plt.close(fig)
    print(f'图3 saved: {out_path}')


# ═══════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════
if __name__ == '__main__':
    draw_fig1_sci_architecture()
    draw_fig3_progressive_flow()
    print('\n全部完成!')
