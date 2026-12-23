"""Encode anonymous JPEG crops once per source. Off-line GPU pass for the association model."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from aifootball.perception.sports_appearance import MODEL_SHA256, _load_model


@torch.inference_mode()
def encode(model, prefix, device, batch=256):
    offsets = np.load(prefix.with_name(prefix.name + '-offset.npy'))
    raw = np.memmap(prefix.with_suffix('.jpgs'), dtype=np.uint8, mode='r')
    if offsets[0] != 0 or offsets[-1] != len(raw) or np.any(np.diff(offsets) <= 0):
        raise ValueError('Broken crop index')
    means = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    stds = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    output = []
    for start in range(0, len(offsets) - 1, batch):
        ids = offsets[start : start + batch + 1]
        images = np.stack([cv2.imdecode(raw[a:b], cv2.IMREAD_COLOR) for a, b in zip(ids[:-1], ids[1:], strict=True)])
        if images.shape[1:] != (96, 48, 3):
            raise ValueError('Expected 48x96 BGR crops')
        x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).flip(1).float() / 255
        norm = (x - means) / stds
        color = F.adaptive_avg_pool2d(norm[:, :, 3:93, 9:39], (10, 2))
        color = torch.cat([color, F.adaptive_avg_pool2d(norm[:, :, 3:93, 9:39].square(), (10, 2))], dim=1)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            v = model(F.interpolate(norm, size=(160, 80), mode='bilinear', align_corners=False))
        output.append(torch.cat([F.normalize(v.float(), dim=1), color.flatten(1)], dim=1).half().cpu().numpy())
    return np.concatenate(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    with args.checkpoint.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != MODEL_SHA256:
            raise ValueError('Unexpected checkpoint')
    device = torch.device('cuda')
    model = _load_model(args.checkpoint).to(device).to(memory_format=torch.channels_last)
    arr = encode(model, args.input, device)
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite embeddings')
    with args.out.open('xb') as f:
        np.save(f, arr)
    print(torch.cuda.get_device_name(), args.input, arr.shape, 'peak MB', torch.cuda.max_memory_allocated() // 1000000)


if __name__ == '__main__':
    main()
