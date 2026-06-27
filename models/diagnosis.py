"""
退化因素诊断模块 — 分析低光照 / 雾霾 / 反光的存在与严重程度
"""

import torch
import torch.nn.functional as F


def diagnose_degradation(img_tensor):
    """
    img_tensor: (B, 3, H, W) 或 (3, H, W), 值域 [0, 1]
    returns dict with:
      'low_light':   bool/float  是否为低光照
      'haze':        bool/float  是否有雾霾
      'glare':       bool/float  是否有反光/过曝
      'brightness':  float       平均亮度
      'dark_channel': float      暗通道均值
      'highlight_ratio': float   过曝像素占比
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    
    B, C, H, W = img_tensor.shape
    results = []
    
    for b in range(B):
        img = img_tensor[b]  # (3, H, W)
        
        # 1. 平均亮度 → 判断低光照
        brightness = img.mean().item()
        low_light = brightness < 0.30
        
        # 2. 暗通道先验 → 判断雾霾
        # 暗通道 = 每个像素在 RGB 中的最小值
        dark_channel = img.min(dim=0)[0]  # (H, W)
        dark_mean = dark_channel.mean().item()
        # 有雾时暗通道偏高 (雾的白色使暗通道变亮)
        haze = dark_mean > 0.45
        
        # 3. 高光检测 → 判断反光/过曝
        gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        highlight_mask = gray > 0.85
        highlight_ratio = highlight_mask.float().mean().item()
        glare = highlight_ratio > 0.05  # 超过5%像素过曝
        
        results.append({
            'low_light': low_light,
            'haze': haze,
            'glare': glare,
            'brightness': brightness,
            'dark_channel': dark_mean,
            'highlight_ratio': highlight_ratio,
        })
    
    return results[0] if len(results) == 1 else results


def diagnose_loader(loader, max_batches=20):
    """对整个数据集的退化因素做统计分析"""
    stats = {'brightness': [], 'dark_channel': [], 'highlight_ratio': []}
    low_light_count = haze_count = glare_count = total = 0
    
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        imgs = batch if isinstance(batch, torch.Tensor) else batch[0]
        for r in diagnose_degradation(imgs):
            stats['brightness'].append(r['brightness'])
            stats['dark_channel'].append(r['dark_channel'])
            stats['highlight_ratio'].append(r['highlight_ratio'])
            low_light_count += r['low_light']
            haze_count += r['haze']
            glare_count += r['glare']
            total += 1
    
    return {
        'avg_brightness': sum(stats['brightness']) / len(stats['brightness']),
        'avg_dark_channel': sum(stats['dark_channel']) / len(stats['dark_channel']),
        'avg_highlight': sum(stats['highlight_ratio']) / len(stats['highlight_ratio']),
        'low_light_pct': low_light_count / total * 100,
        'haze_pct': haze_count / total * 100,
        'glare_pct': glare_count / total * 100,
        'total_samples': total,
    }


if __name__ == "__main__":
    from data.dataset import make_loader
    
    for scene in ["clear", "light", "heavy"]:
        loader = make_loader("train", scene, batch_size=8, shuffle=True)
        stats = diagnose_loader(loader, max_batches=30)
        print(f"\n=== {scene} ===")
        for k, v in stats.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
