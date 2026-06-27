"""
SCI 损失函数 — 全自监督, 不需要配对 GT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCILoss(nn.Module):
    """SCI 四项损失: 空间一致性 + 曝光控制 + 颜色恒常 + 光照平滑"""
    
    def __init__(self, w_spatial=1.0, w_exposure=10.0, w_color=0.5, w_tv=200.0):
        super().__init__()
        self.w_spatial = w_spatial
        self.w_exposure = w_exposure
        self.w_color = w_color
        self.w_tv = w_tv
        self.E = 0.6

    def spatial_consistency(self, enhanced, original):
        """保持增强前后邻域像素差的相对关系不变"""
        def to_gray(x):
            return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        e_gray = to_gray(enhanced)
        o_gray = to_gray(original)
        # 用 AvgPool 代替 conv, 避免边缘尺寸问题
        pool = nn.AvgPool2d(4, 4)
        e_pool = pool(e_gray)
        o_pool = pool(o_gray)
        # 水平 + 垂直邻域差, 裁剪到相同尺寸再相加
        dx_e = torch.abs(e_pool[:, :, :-1, :-1] - e_pool[:, :, 1:, :-1])
        dy_e = torch.abs(e_pool[:, :, :-1, :-1] - e_pool[:, :, :-1, 1:])
        dx_o = torch.abs(o_pool[:, :, :-1, :-1] - o_pool[:, :, 1:, :-1])
        dy_o = torch.abs(o_pool[:, :, :-1, :-1] - o_pool[:, :, :-1, 1:])
        d_e = dx_e + dy_e
        d_o = dx_o + dy_o
        return torch.mean((d_e - d_o).pow(2))

    def exposure_control(self, enhanced):
        """局部平均亮度趋近 E=0.6"""
        pool = F.avg_pool2d(enhanced, kernel_size=16, stride=16)
        return torch.mean((pool - self.E).pow(2))

    def color_constancy(self, enhanced):
        """灰色世界假设: R,G,B 三通道均值应趋于相等"""
        mean_rgb = torch.mean(enhanced, dim=[2, 3])  # (B, 3)
        mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
        return torch.mean((mr - mg).pow(2) + (mr - mb).pow(2) + (mg - mb).pow(2))

    def tv_loss(self, illum):
        """光照图的总变差: 鼓励平滑 (在灰度上计算)"""
        gray = 0.299 * illum[:, 0:1] + 0.587 * illum[:, 1:2] + 0.114 * illum[:, 2:3]
        dx = torch.mean(torch.abs(gray[:, :, :, :-1] - gray[:, :, :, 1:]))
        dy = torch.mean(torch.abs(gray[:, :, :-1, :] - gray[:, :, 1:, :]))
        return dx + dy

    def forward(self, enhanced_list, illum_list, original):
        """
        enhanced_list: 各阶段增强结果
        illum_list:   各阶段光照图 (SCI 直接输出; 非 SCI 模型可为占位)
        original:     原始输入
        """
        loss = 0.0
        n = len(enhanced_list)
        for i, enhanced in enumerate(enhanced_list):
            # 后阶段权重更高
            w = (i + 1) / n
            L_spa = self.spatial_consistency(enhanced, original)
            L_exp = self.exposure_control(enhanced)
            L_col = self.color_constancy(enhanced)
            L_tv = self.tv_loss(original / enhanced.clamp(0.01))  # 光照 ≈ I / enhanced
            loss += w * (self.w_spatial * L_spa +
                         self.w_exposure * L_exp +
                         self.w_color * L_col +
                         self.w_tv * L_tv)
        return loss
