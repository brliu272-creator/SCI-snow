"""冰雪道路图像数据集 —— 支持 clear / light / heavy"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from config import DATA_DIR, IMG_SIZE


class RoadDataset(Dataset):
    """读取指定 split + scene 下的所有图像, resize 到统一尺寸"""
    
    def __init__(self, split="train", scene="clear"):
        self.split = split
        self.scene = scene
        folder = DATA_DIR / split / scene
        self.paths = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        self.transform = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


def make_loader(split="train", scene="clear", batch_size=8, shuffle=True):
    ds = RoadDataset(split, scene)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, pin_memory=True)
