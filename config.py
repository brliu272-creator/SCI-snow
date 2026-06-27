import os, torch
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = Path(os.environ.get("SCI_DATA_DIR", str(ROOT / "data" / "dataset")))

OUT_DIR = ROOT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "checkpoints").mkdir(exist_ok=True)
(OUT_DIR / "results").mkdir(exist_ok=True)

IMG_SIZE = 384
BATCH_SIZE = 8
LR = 1e-4
EPOCHS_Q1 = 20
EPOCHS_Q2 = 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SCI_STAGES = 3
SCI_CH = 32

L_SPATIAL = 1.0
L_EXPOSURE = 10.0
L_COLOR = 0.5
L_TV = 200.0

SCENES = ["clear", "light", "heavy"]