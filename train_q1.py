"""Q1: 清晰场景基础增强"""

import sys, os, time
import torch, torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import *
from data.dataset import make_loader
from models.sci import SCI
from models.losses import SCILoss


def train_q1():
    device = torch.device(DEVICE)
    print(f"[Q1] device={device}")

    train_loader = make_loader("train", "clear", BATCH_SIZE, shuffle=True)
    val_loader = make_loader("val", "clear", BATCH_SIZE, shuffle=False)
    print(f"[Q1] train={len(train_loader.dataset)} val={len(val_loader.dataset)}")

    model = SCI(stages=SCI_STAGES, ch=SCI_CH).to(device)
    criterion = SCILoss(L_SPATIAL, L_EXPOSURE, L_COLOR, L_TV).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS_Q1)

    best_loss = float("inf")
    t0 = time.time()

    for epoch in range(1, EPOCHS_Q1 + 1):
        model.train()
        train_loss = 0.0
        for i, batch in enumerate(train_loader):
            imgs = batch.to(device)
            enhanced, enhanced_list, illum_list = model(imgs)
            loss = criterion(enhanced_list, illum_list, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            if (i + 1) % 50 == 0:
                print(f"  E{epoch:02d} [{i+1}/{len(train_loader)}] loss={loss.item():.4f}")

        train_loss /= len(train_loader)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                imgs = batch.to(device)
                enhanced, enhanced_list, illum_list = model(imgs)
                val_loss += criterion(enhanced_list, illum_list, imgs).item()
        val_loss /= len(val_loader)

        elapsed = (time.time() - t0) / 60
        print(f"[E{epoch:02d}] train={train_loss:.4f}  val={val_loss:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}  time={elapsed:.1f}m")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), OUT_DIR / "checkpoints" / "sci_q1_best.pth")
            print(f"  -> saved (best val={best_loss:.4f})")

    print(f"[Q1] done. best_val={best_loss:.4f}")
    return model


if __name__ == "__main__":
    train_q1()
