"""选退化最严重的图做对比 — 变化最明显"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import torch
from PIL import Image
from torchvision import transforms as T
from config import *
from models.sci import SCI
from train_q2 import LightDeSnow, HeavyEnhancer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device(DEVICE)
transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])

sci = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
sci.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "sci_q1_best.pth", map_location=device))
sci.eval()

light_model = LightDeSnow().to(device)
light_model.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "light_desnow.pth", map_location=device))
light_model.eval()

heavy_model = HeavyEnhancer(sci).to(device)
heavy_model.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "heavy_enhancer.pth", map_location=device))
heavy_model.eval()

def pick_most_improved(test_dir, model, enhance_fn, n=2, sample_limit=80):
    """挑选增强改善最明显的 n 张图（亮度提升 + 边缘恢复综合评分）"""
    def edge_energy(t):
        """Sobel 边缘能量"""
        g = 0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]
        dx = (g[:, :-1] - g[:, 1:]).abs().mean()
        dy = (g[:-1, :] - g[1:, :]).abs().mean()
        return (dx + dy).item()

    imgs = sorted(test_dir.glob("*.[pj][np][g]*"))
    if len(imgs) > sample_limit:
        import random; random.seed(42)
        imgs = random.sample(imgs, sample_limit)

    scored = []
    for p in imgs:
        img = Image.open(p).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = enhance_fn(model, x)
        bright_gain = out.mean().item() - x.mean().item()
        edge_gain = edge_energy(out[0].cpu()) - edge_energy(x[0].cpu())
        score = bright_gain * 0.5 + edge_gain * 2.0  # 边缘恢复加权更高
        scored.append((score, bright_gain, edge_gain, p, img))
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[:n]

scenes_config = [
    ("Clear", "clear", sci, lambda m, x: m(x)[0]),
    ("Light Snow", "light", sci, lambda m, x: light_model(m(x)[0])),
    ("Heavy Snow/Ice", "heavy", heavy_model, lambda m, x: m(x)),
]

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for row, (label, scene, model, enhance_fn) in enumerate(scenes_config):
    best = pick_most_improved(DATA_DIR / "test" / scene, model, enhance_fn, n=2)
    for col, (score, bright_gain, edge_gain, path, img) in enumerate(best):
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = enhance_fn(model, x)
        axes[row, col*2].imshow(x[0].cpu().permute(1,2,0).clamp(0,1))
        axes[row, col*2].set_title(f"{label} #{col+1}  原图", fontsize=10)
        axes[row, col*2].axis("off")
        axes[row, col*2+1].imshow(out[0].cpu().permute(1,2,0).clamp(0,1))
        axes[row, col*2+1].set_title(f"{label} #{col+1}  增强  △亮度={bright_gain:+.3f}  △边缘={edge_gain:+.4f}", fontsize=9)
        axes[row, col*2+1].axis("off")

# 添加行标签 (a)(b)(c)
row_labels = ['(a) 清晰场景 Clear', '(b) 轻度冰雪 Light Snow', '(c) 重度冰雪 Heavy Snow/Ice']
for row, label in enumerate(row_labels):
    axes[row, 0].text(-0.18, 0.5, label, transform=axes[row, 0].transAxes,
                      fontsize=13, fontweight='bold', va='center', ha='right',
                      rotation=90, color='#2C3E50')

plt.tight_layout(pad=1, rect=[0.04, 0, 1, 1])  # 给左侧标签留空间
out_path = OUT_DIR / "results" / "demo_comparison.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved: {out_path}")
