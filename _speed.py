import torch, time, sys
sys.path.insert(0, r'C:/Users/13066/Desktop/2026辽宁省大学生数模竞赛A题/A题方案')
from data.dataset import make_loader
from models.sci import SCI

device = torch.device('cpu')
model = SCI(stages=3).to(device)
loader = make_loader('train', 'clear', 4, True)
print(f"batches: {len(loader)}")

model.train()
t0 = time.time()
for i, batch in enumerate(loader):
    e, el, il = model(batch.to(device))
    if i == 0:  print(f'iter1: {time.time()-t0:.1f}s')
    if i == 9:
        t = time.time() - t0;  per = t/10
        ep = per * len(loader) / 60
        print(f'iter10: {t:.0f}s  per:{per:.1f}s  epoch:{ep:.0f}min  50epoch:{ep*50/60:.0f}h')
        break
