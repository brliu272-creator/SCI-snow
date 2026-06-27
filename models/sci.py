"""
SCI (Self-Calibrated Illumination) — 自监督微光增强
CVPR 2022: "Toward Fast, Flexible, and Robust Low-Light Image Enhancement"

核心思路: 网络估计光照分量 L, 增强图像 = I / L
自校准: 同一网络迭代多次, 每次用上次输出作为输入, 逐步收敛
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
#  基础卷积块
# ============================================================
class ConvBlock(nn.Module):
    """Conv + ReLU"""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))


# ============================================================
#  光照估计网络 (核心)
# ============================================================
class IlluminationNet(nn.Module):
    """估计输入图像的光照分量 L
    
    结构: 轻量 U-Net 风格, 总参数量 < 0.5M
    输入 I ∈ [0,1]^(B×3×H×W)
    输出 L ∈ [0,1]^(B×3×H×W)  — 逐通道光照图
    """
    def __init__(self, ch=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        # Encoder
        self.e1 = ConvBlock(3, ch)             # 3→32
        self.e2 = ConvBlock(ch, ch)             # 32→32
        self.e3 = ConvBlock(ch, ch * 2)         # 32→64
        self.e4 = ConvBlock(ch * 2, ch * 2)     # 64→64
        self.e5 = ConvBlock(ch * 2, ch * 4)     # 64→128
        self.e6 = ConvBlock(ch * 4, ch * 4)     # 128→128
        # Decoder skips (match resolution):
        # u5(H/4→H/2) + e4(H/2): 128+64=192 → 64(H/2)
        # u4(H/2→H)   + e2(H):   64+32=96  → 32(H)
        # d4(H)        + e1(H):   32+32=64  → 32(H)
        # d3(H)        + x(H):    32+3=35   → 32(H)
        self.d5 = ConvBlock(ch * 4 + ch * 2, ch * 2)  # 192→64
        self.d4 = ConvBlock(ch * 2 + ch,     ch)      # 96→32
        self.d3 = ConvBlock(ch + ch,         ch)      # 64→32
        self.d2 = ConvBlock(ch + 3,          ch)      # 35→32
        self.out = nn.Sequential(
            nn.Conv2d(ch, 3, 3, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        e1 = self.e1(x)                          # 32, H
        e2 = self.e2(e1)                         # 32, H
        p2 = self.pool(e2)                       # 32, H/2
        e3 = self.e3(p2)                         # 64, H/2
        e4 = self.e4(e3)                         # 64, H/2
        p4 = self.pool(e4)                       # 64, H/4
        e5 = self.e5(p4)                         # 128, H/4
        e6 = self.e6(e5)                         # 128, H/4
        u5 = F.interpolate(e6, scale_factor=2, mode="bilinear", align_corners=False)
        d5 = self.d5(torch.cat([u5, e4], dim=1)) # 192→64, H/2
        u4 = F.interpolate(d5, scale_factor=2, mode="bilinear", align_corners=False)
        d4 = self.d4(torch.cat([u4, e2], dim=1)) # 96→32, H
        d3 = self.d3(torch.cat([d4, e1], dim=1)) # 64→32, H
        d2 = self.d2(torch.cat([d3, x],  dim=1)) # 35→32, H
        return self.out(d2)


# ============================================================
#  SCI 完整模型
# ============================================================
class SCI(nn.Module):
    """自校准光照增强网络
    
    同一 IlluminationNet 迭代 stages 次.
    每次: 估计当前输入的光照 L, 增强 = 输入 / L, 作为下一阶段输入.
    
    最终输出取所有阶段的加权平均, 早期阶段负责粗调, 后期负责精调.
    """
    def __init__(self, stages=3, ch=32):
        super().__init__()
        self.stages = stages
        self.illum_net = IlluminationNet(ch)

    def forward(self, x):
        """
        returns: final_enhanced, enhanced_list, illum_list
        """
        enhanced_list = []
        illum_list = []
        cur = x
        for _ in range(self.stages):
            L = self.illum_net(cur.clamp(0, 1))
            L = L.clamp(0.01, 1.0)
            illum_list.append(L)
            enhanced = cur / L
            enhanced_list.append(enhanced)
            cur = enhanced
        return enhanced_list[-1], enhanced_list, illum_list
