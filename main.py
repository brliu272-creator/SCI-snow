"""
主入口 — 一键运行全部流程:
  1. 退化因素诊断
  2. Q1 训练 (清晰场景增强)
  3. Q2 训练 (递进式冰雪增强)
  4. Q3 评价 (三场景对比)
  5. 结果可视化
"""

import os, sys, time, argparse
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from config import *

# ---------- CLI ----------
parser = argparse.ArgumentParser()
parser.add_argument("--step", type=str, default="all",
                    choices=["all", "diagnosis", "q1", "q2", "eval", "demo"])
parser.add_argument("--epochs_q1", type=int, default=EPOCHS_Q1)
parser.add_argument("--epochs_q2", type=int, default=EPOCHS_Q2)
parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
parser.add_argument("--device", type=str, default=DEVICE)
args = parser.parse_args()

device = torch.device(args.device if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ============================================================
#  Step 1: 退化诊断
# ============================================================
def step_diagnosis():
    from data.dataset import make_loader
    from models.diagnosis import diagnose_loader
    print("\n" + "=" * 50)
    print("Step 1: 退化因素诊断")
    print("=" * 50)
    for scene in SCENES:
        loader = make_loader("train", scene, args.batch_size, shuffle=True)
        stats = diagnose_loader(loader, max_batches=50)
        print(f"\n--- {scene} ---")
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.3f}")
            else:
                print(f"  {k}: {v}")


# ============================================================
#  Step 2: Q1 训练
# ============================================================
def step_q1():
    from train_q1 import train_q1
    train_q1()


# ============================================================
#  Step 3: Q2 训练
# ============================================================
def step_q2():
    from train_q2 import train_q2
    train_q2()


# ============================================================
#  Step 4: 评价
# ============================================================
def step_eval():
    from data.dataset import make_loader
    from models.sci import SCI
    from train_q2 import LightDeSnow, HeavyEnhancer
    from evaluation.metrics import evaluate_model

    print("\n" + "=" * 50)
    print("Step 4: 三场景综合评价")
    print("=" * 50)

    # 加载 Q1 模型
    sci = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
    ckpt = OUT_DIR / "checkpoints" / "sci_q1_best.pth"
    if ckpt.exists():
        sci.load_state_dict(torch.load(ckpt, map_location=device))

    # 加载 Q2 模块
    light_model = LightDeSnow().to(device)
    l_ckpt = OUT_DIR / "checkpoints" / "light_desnow.pth"
    if l_ckpt.exists():
        light_model.load_state_dict(torch.load(l_ckpt, map_location=device))
    heavy_model = HeavyEnhancer(sci).to(device)
    h_ckpt = OUT_DIR / "checkpoints" / "heavy_enhancer.pth"
    if h_ckpt.exists():
        heavy_model.load_state_dict(torch.load(h_ckpt, map_location=device))

    results = {}
    for scene in SCENES:
        loader = make_loader("test", scene, args.batch_size, shuffle=False)
        print(f"\n>>> {scene} <<<")
        if scene == "clear":
            results[scene] = evaluate_model(sci, loader, device, tag=f"Q1-SCI-{scene}")
        elif scene == "light":
            # 轻度: SCI + 去雪
            class LightWrapper(torch.nn.Module):
                def __init__(self, sci, desnow):
                    super().__init__()
                    self.sci = sci
                    self.desnow = desnow
                def forward(self, x):
                    e, el, il = self.sci(x)
                    return self.desnow(e), el, il
            wrapper = LightWrapper(sci, light_model).to(device)
            results[scene] = evaluate_model(wrapper, loader, device, tag=f"Q2-Light-{scene}")
        else:
            class HeavyWrapper(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, x):
                    o = self.m(x)
                    return o, [o], [x / o.clamp(0.01)]
            hw = HeavyWrapper(heavy_model).to(device)
            results[scene] = evaluate_model(hw, loader, device, tag=f"Q2-Heavy-{scene}")

    # 汇总表
    print("\n" + "=" * 50)
    print("三场景对比汇总")
    print("=" * 50)
    header = f"{'指标':<16} {'清晰':>10} {'轻度':>10} {'重度':>10}"
    print(header)
    print("-" * len(header))
    for metric in ['niqe', 'brisque', 'epi', 'tex_sim', 'brightness']:
        vals = [f"{results[s][metric]:.4f}" for s in SCENES]
        print(f"{metric:<16} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}")

    return results


# ============================================================
#  Step 5: Demo (单张图推理)
# ============================================================
def step_demo():
    from PIL import Image
    from torchvision import transforms as T
    from models.sci import SCI
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 找一张测试图
    test_dir = DATA_DIR / "test" / "clear"
    img_files = sorted(test_dir.glob("*.[pj][np][g]*"))
    if not img_files:
        test_dir = DATA_DIR / "test" / "light"
        img_files = sorted(test_dir.glob("*.[pj][np][g]*"))
    if not img_files:
        print("No test images found")
        return

    img_path = img_files[0]
    img = Image.open(img_path).convert("RGB")
    transform = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])
    x = transform(img).unsqueeze(0).to(device)

    # 加载模型
    sci = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
    ckpt = OUT_DIR / "checkpoints" / "sci_q1_best.pth"
    if ckpt.exists():
        sci.load_state_dict(torch.load(ckpt, map_location=device))
    sci.eval()

    with torch.no_grad():
        enhanced, inter, _ = sci(x)

    # 保存对比图
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(x[0].cpu().permute(1, 2, 0).clamp(0, 1))
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(enhanced[0].cpu().permute(1, 2, 0).clamp(0, 1))
    axes[1].set_title("Enhanced (SCI)")
    axes[1].axis("off")
    out_path = OUT_DIR / "results" / "demo_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Demo saved to {out_path}")


# ============================================================
#  Main
# ============================================================
if __name__ == "__main__":
    t0 = time.time()

    if args.step in ("all", "diagnosis"):
        step_diagnosis()

    if args.step in ("all", "q1"):
        step_q1()

    if args.step in ("all", "q2"):
        step_q2()

    if args.step in ("all", "eval"):
        step_eval()

    if args.step == "demo":
        step_demo()

    print(f"\nTotal time: {(time.time() - t0) / 60:.1f} min")
