"""Q2: 递进式冰雪增强 — 轻度去雪 + 重度恢复"""

import sys, os, time
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import *
from data.dataset import make_loader
from models.sci import SCI
from models.losses import SCILoss


# ---- 冰雪程度判别 (基于高频能量, 用于论文分析) ----
def snow_severity(img_batch):
    """Sobel边缘能量高→轻度(有纹理), 低→重度(纹理湮没)"""
    gray = 0.299 * img_batch[:, 0] + 0.587 * img_batch[:, 1] + 0.114 * img_batch[:, 2]
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
    sx = sx.view(1, 1, 3, 3).to(img_batch.device)
    sy = sy.view(1, 1, 3, 3).to(img_batch.device)
    energy = torch.zeros(img_batch.size(0), device=img_batch.device)
    for b in range(img_batch.size(0)):
        g = gray[b:b+1].unsqueeze(0)
        energy[b] = (F.conv2d(g, sx, padding=1).pow(2) +
                     F.conv2d(g, sy, padding=1).pow(2)).mean()
    return energy > energy.median()


# ---- 轻量去雪模块 ----
class LightDeSnow(nn.Module):
    """残差去雪: 3层conv, ~10K参数"""
    def __init__(self, mid=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, mid, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 3, 3, 1, 1),
        )

    def forward(self, x):
        return x + self.net(x)


# ---- 重度增强 ----
class HeavyEnhancer(nn.Module):
    """SCI + 2个残差块, 增强后处理"""
    def __init__(self, sci_model):
        super().__init__()
        self.sci = sci_model
        self.post = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, 1, 1),
        )

    def forward(self, x):
        enhanced, _, _ = self.sci(x)
        return enhanced + self.post(enhanced)


# ---- 纹理保持损失 ----
def texture_loss(enhanced, original):
    """保持边缘梯度, 防过度平滑"""
    def grad(x):
        dx = (x[:, :, :, :-1] - x[:, :, :, 1:]).abs().mean()
        dy = (x[:, :, :-1, :] - x[:, :, 1:, :]).abs().mean()
        return dx + dy
    return F.l1_loss(grad(enhanced), grad(original))


# ---- Q2 训练 ----
def train_q2():
    device = torch.device(DEVICE)
    print(f"[Q2] device={device}")

    sci = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
    ckpt = OUT_DIR / "checkpoints" / "sci_q1_best.pth"
    if ckpt.exists():
        sci.load_state_dict(torch.load(ckpt, map_location=device))
        print("[Q2] loaded Q1 checkpoint")
    else:
        print("[Q2] WARNING: no Q1 checkpoint, using random weights")

    light_loader = make_loader("train", "light", BATCH_SIZE, shuffle=True)
    heavy_loader = make_loader("train", "heavy", BATCH_SIZE, shuffle=True)
    print(f"[Q2] light={len(light_loader.dataset)} heavy={len(heavy_loader.dataset)}")

    criterion = SCILoss(L_SPATIAL, L_EXPOSURE, L_COLOR, L_TV).to(device)
    t0 = time.time()

    # -------- 轻度分支: 冻结SCI, 训练去雪 --------
    sci.eval()
    for p in sci.parameters():
        p.requires_grad = False
    light_model = LightDeSnow().to(device)
    opt = optim.Adam(light_model.parameters(), lr=LR)

    print("\n[Q2-Light]")
    for epoch in range(1, EPOCHS_Q2 + 1):
        light_model.train()
        total = 0.0
        for i, batch in enumerate(light_loader):
            imgs = batch.to(device)
            with torch.no_grad():
                base, _, _ = sci(imgs)
            out = light_model(base)
            L = criterion([out], [imgs / out.clamp(0.01)], imgs) + 2.0 * texture_loss(out, imgs)
            opt.zero_grad()
            L.backward()
            opt.step()
            total += L.item()
            if (i + 1) % 50 == 0:
                print(f"  E{epoch:02d} [{i+1}/{len(light_loader)}] loss={L.item():.4f}")
        print(f"[Light E{epoch:02d}] avg={total/len(light_loader):.4f}")

    torch.save(light_model.state_dict(), OUT_DIR / "checkpoints" / "light_desnow.pth")

    # -------- 重度分支: 微调SCI + 后处理 --------
    heavy_model = HeavyEnhancer(sci).to(device)
    opt = optim.Adam(heavy_model.parameters(), lr=LR * 0.5)

    print("\n[Q2-Heavy]")
    for epoch in range(1, EPOCHS_Q2 + 1):
        heavy_model.train()
        total = 0.0
        for i, batch in enumerate(heavy_loader):
            imgs = batch.to(device)
            out = heavy_model(imgs)
            L = criterion([out], [imgs / out.clamp(0.01)], imgs) + 3.0 * texture_loss(out, imgs)
            opt.zero_grad()
            L.backward()
            opt.step()
            total += L.item()
            if (i + 1) % 50 == 0:
                print(f"  E{epoch:02d} [{i+1}/{len(heavy_loader)}] loss={L.item():.4f}")
        print(f"[Heavy E{epoch:02d}] avg={total/len(heavy_loader):.4f}")

    torch.save(heavy_model.state_dict(), OUT_DIR / "checkpoints" / "heavy_enhancer.pth")
    print(f"[Q2] done ({ (time.time()-t0)/60:.1f}m )")
    return light_model, heavy_model


if __name__ == "__main__":
    train_q2()
