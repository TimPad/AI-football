import time

import cv2
import numpy as np
import timm
import torch
from data18 import E, crop, local, path

start = time.time()
torch.set_num_threads(3)
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
dtype = torch.float16 if device == 'mps' else torch.float32
net = (
    timm.create_model('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=140)
    .eval()
    .to(device, dtype)
)
mean = torch.tensor(net.pretrained_cfg['mean'], device=device, dtype=dtype)[None, :, None, None]
std = torch.tensor(net.pretrained_cfg['std'], device=device, dtype=dtype)[None, :, None, None]
print('device', device, 'detections', sum(len(f['boxes']) for e in E for f in e['frames']))


@torch.inference_mode()
def encode(images):
    x = torch.tensor(np.stack(images), device=device).permute(0, 3, 1, 2).flip(1).to(dtype) / 255
    with torch.no_grad():
        y = net((x - mean) / std)
    y = torch.nn.functional.normalize(y.float(), dim=1).cpu().numpy()
    assert np.isfinite(y).all()
    return y


total = 0
for n, e in enumerate(E, 1):
    if local(n).exists():
        continue
    idx = []
    images = []
    for k, a in enumerate(e['frames']):
        im = cv2.imread(path(n, k))
        for b in a['boxes']:
            idx.append((k, b[0]))
            images.append(cv2.resize(crop(im, b), (140, 140)))
    feat = np.vstack([encode(images[j : j + 64]) for j in range(0, len(idx), 64)])
    np.savez(local(n), index=np.array(idx), features=feat.astype(np.float16))
    total += len(idx)
    if n < 6 or n % 5 == 0 or n == 151:
        print(n, total, round(time.time() - start, 1), flush=True)
