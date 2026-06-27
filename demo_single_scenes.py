"""生成三张独立大图 — 每场景一张，适合论文/PPT"""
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
import matplotlib.patches as mpatches

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device(DEVICE)
transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])

# 加载模型
sci = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
sci.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "sci_q1_best.pth", map_location=device))
sci.eval()

light_model = LightDeSnow().to(device)
light_model.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "light_desnow.pth", map_location=device))
light_model.eval()

heavy_model = HeavyEnhancer(sci).to(device)
heavy_model.load_state_dict(torch.load(OUT_DIR / "checkpoints" / "heavy_enhancer.pth", map_location=device))
heavy_model.eval()


def edge_energy(t):
    g = 0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]
    dx = (g[:, :-1] - g[:, 1:]).abs().mean()
    dy = (g[:-1, :] - g[1:, :]).abs().mean()
    return (dx + dy).item()


def pick_most_improved(test_dir, model, enhance_fn, n=3, sample_limit=80):
    scored = []
    imgs = sorted(test_dir.glob("*.[pj][np][g]*"))
    if len(imgs) > sample_limit:
        import random; random.seed(42)
        imgs = random.sample(imgs, sample_limit)
    for p in imgs:
        img = Image.open(p).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = enhance_fn(model, x)
        bright_gain = out.mean().item() - x.mean().item()
        edge_gain = edge_energy(out[0].cpu()) - edge_energy(x[0].cpu())
        score = bright_gain * 0.5 + edge_gain * 2.0
        scored.append((score, bright_gain, edge_gain, p, img))
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[:n]


scenes = [
    ("Clear",       "clear",  sci,                         lambda m, x: m(x)[0],           '清晰场景',            '#0072B2'),
    ("Light Snow",  "light",  sci,                         lambda m, x: light_model(m(x)[0]), '轻度冰雪',         '#E69F00'),
    ("Heavy Ice",   "heavy",  heavy_model,                 lambda m, x: m(x),              '重度冰雪/黑冰',       '#D9534F'),
]

for (label, scene, model, enhance_fn, cn_name, color) in scenes:
    best = pick_most_improved(DATA_DIR / "test" / scene, model, enhance_fn, n=3)
    
    fig, axes = plt.subplots(1, 6, figsize=(20, 4.5))
    fig.patch.set_facecolor('#FAFAFA')
    
    for col, (score, bright_gain, edge_gain, path, img) in enumerate(best):
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = enhance_fn(model, x)
        
        orig_np = x[0].cpu().permute(1,2,0).clamp(0,1)
        enh_np  = out[0].cpu().permute(1,2,0).clamp(0,1)
        
        # 原图
        axes[col*2].imshow(orig_np)
        axes[col*2].set_title(f"原图 #{col+1}", fontsize=11, color='#555')
        axes[col*2].axis("off")
        
        # 增强图
        axes[col*2+1].imshow(enh_np)
        axes[col*2+1].set_title(f"增强 #{col+1}\nΔ亮度={bright_gain:+.3f}  Δ边缘={edge_gain:+.4f}",
                                fontsize=10, color=color, fontweight='bold')
        axes[col*2+1].axis("off")
    
    # 左侧标签
    fig.text(0.01, 0.5, f'{cn_name}\n{label}', ha='center', va='center',
             fontsize=16, fontweight='bold', color=color, rotation=90)
    
    plt.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.05, wspace=0.15)
    
    out_path = OUT_DIR / "results" / f"demo_{scene}.png"
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='#FAFAFA')
    plt.close(fig)
    print(f"Saved: {out_path}")

print("\nDone! 3 independent figures generated.")
