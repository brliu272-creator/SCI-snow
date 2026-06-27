"""Q3 评价指标 + 结果可视化"""

import torch
import torch.nn.functional as F
import numpy as np
from math import log10
from PIL import Image
import os


# ============================================================
#  无参考指标 (不需要 GT)
# ============================================================
def compute_niqe(img_tensor):
    """
    简化版 NIQE: 基于局部归一化亮度的统计特征偏离度
    用于无参考图像质量评估, 值越小质量越好
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    gray = 0.299 * img_tensor[:, 0] + 0.587 * img_tensor[:, 1] + 0.114 * img_tensor[:, 2]
    
    scores = []
    for b in range(gray.size(0)):
        g = gray[b]
        # 局部均值 / 局部标准差
        kernel = torch.ones(7, 7).to(g.device) / 49.0
        mu = F.conv2d(g.view(1, 1, *g.shape), kernel.view(1, 1, 7, 7), padding=3)
        sigma = torch.sqrt(F.conv2d(g.view(1, 1, *g.shape).pow(2),
                                    kernel.view(1, 1, 7, 7), padding=3) - mu.pow(2) + 1e-10)
        # 归一化
        g_norm = (g - mu.squeeze()) / (sigma.squeeze() + 1e-10)
        # 统计偏离度: 用峰度+偏度 偏离正态的程度
        skew = torch.mean(g_norm.pow(3))
        kurt = torch.mean(g_norm.pow(4)) - 3
        scores.append(abs(skew.item()) + abs(kurt.item()))
    
    return np.mean(scores)


def compute_brisque(img_tensor):
    """
    简化版 BRISQUE: 局部 MSCN 系数的统计特征
    值越小质量越好
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    gray = 0.299 * img_tensor[:, 0] + 0.587 * img_tensor[:, 1] + 0.114 * img_tensor[:, 2]
    
    scores = []
    for b in range(gray.size(0)):
        g = gray[b]
        # MSCN 系数
        kernel = torch.ones(7, 7).to(g.device) / 49.0
        mu = F.conv2d(g.view(1, 1, *g.shape), kernel.view(1, 1, 7, 7), padding=3).squeeze()
        sigma = torch.sqrt(F.conv2d(g.view(1, 1, *g.shape).pow(2),
                                    kernel.view(1, 1, 7, 7), padding=3).squeeze() - mu.pow(2) + 1e-10)
        mscn = (g - mu) / (sigma + 1e-10)
        # 用标准差衡量——值越大说明结构越丰富 (不是严格 BRISQUE, 但正相关)
        scores.append(mscn.std().item())
    
    return np.mean(scores)


# ============================================================
#  A 题特有指标
# ============================================================
def edge_preservation_index(enhanced, original):
    """边缘保持度 EPI: 增强后边缘能量 / 原始边缘能量, 越接近 1 越好"""
    def edge_energy(x):
        dx = x[:, :, :, :-1] - x[:, :, :, 1:]
        dy = x[:, :, :-1, :] - x[:, :, 1:, :]
        return (dx.abs().sum() + dy.abs().sum()) / (x.size(0) * x.size(2) * x.size(3))
    
    ee_enh = edge_energy(enhanced)
    ee_orig = edge_energy(original)
    return (ee_enh / (ee_orig + 1e-10)).item()


def texture_similarity(enhanced, original):
    """基于局部方差的纹理相似度"""
    kernel = torch.ones(7, 7).to(enhanced.device) / 49.0
    def local_var(x):
        x_g = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # (B,H,W)
        x_g = x_g.unsqueeze(1)  # (B,1,H,W)
        mu = F.conv2d(x_g, kernel.view(1, 1, 7, 7), padding=3)
        sq = F.conv2d(x_g.pow(2), kernel.view(1, 1, 7, 7), padding=3)
        return (sq - mu.pow(2)).clamp(min=0).sqrt()
    
    v_enh = local_var(enhanced)
    v_orig = local_var(original)
    # 余弦相似度
    cos = F.cosine_similarity(v_enh.view(-1), v_orig.view(-1), dim=0)
    return cos.item()


# ============================================================
#  全参考指标 (需要配对数据, 此处保留接口)
# ============================================================
def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100.0
    return 20 * log10(1.0) - 10 * log10(mse.item())


def ssim(pred, target):
    """简化 SSIM (仅亮度通道)"""
    pred_g = 0.299 * pred[:, 0] + 0.587 * pred[:, 1] + 0.114 * pred[:, 2]
    targ_g = 0.299 * target[:, 0] + 0.587 * target[:, 1] + 0.114 * target[:, 2]
    mu_p = pred_g.mean()
    mu_t = targ_g.mean()
    sigma_p = pred_g.std()
    sigma_t = targ_g.std()
    sigma_pt = ((pred_g - mu_p) * (targ_g - mu_t)).mean()
    C1, C2 = 0.01, 0.03
    return ((2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2) /
            ((mu_p**2 + mu_t**2 + C1) * (sigma_p**2 + sigma_t**2 + C2))).item()


# ============================================================
#  批量评价
# ============================================================
def evaluate_model(model, loader, device="cuda", tag=""):
    """在一个 DataLoader 上跑全部指标"""
    model.eval()
    metrics = {
        'niqe': [], 'brisque': [], 'epi': [], 'tex_sim': [],
        'brightness': [], 'edge_energy': []
    }
    with torch.no_grad():
        for batch in loader:
            imgs = batch.to(device) if isinstance(batch, torch.Tensor) else batch[0].to(device)
            enhanced, _, _ = model(imgs)
            for b in range(imgs.size(0)):
                inp = imgs[b:b+1]
                out = enhanced[b:b+1]
                metrics['niqe'].append(compute_niqe(out))
                metrics['brisque'].append(compute_brisque(out))
                metrics['epi'].append(edge_preservation_index(out, inp))
                metrics['tex_sim'].append(texture_similarity(out, inp))
                metrics['brightness'].append(out.mean().item())
    
    result = {k: (np.nanmean(v) if len(v) > 0 else 0.0) for k, v in metrics.items()}
    print(f"\n[{tag}] n={len(metrics['niqe'])}")
    print(f"  NIQE↓:      {result['niqe']:.4f}")
    print(f"  BRISQUE↓:   {result['brisque']:.4f}")
    print(f"  EPI→1:      {result['epi']:.4f}")
    print(f"  TexSim→1:   {result['tex_sim']:.4f}")
    print(f"  Brightness: {result['brightness']:.4f}")
    return result
