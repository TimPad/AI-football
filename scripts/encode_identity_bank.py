"""Extract aligned, anonymous appearance features for offline identity experiments."""

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from scripts.encode_crossings import encode

from aifootball.perception.appearance import ENCODERS, color_feature
from aifootball.perception.sports_appearance import MODEL_NAME, MODEL_SHA256, _load_model

CHECKSUM = {
    'dino': 'dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d',
    'siglip': '9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494',
}


def checked(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Unexpected checkpoint {path.name}')
    return path


@torch.inference_mode()
def extract(folder, inputs, out, batch=192):
    device = torch.device('cuda')
    cv2.setNumThreads(1)
    sports = _load_model(checked(folder / MODEL_NAME, MODEL_SHA256)).to(device).eval()
    models = {}
    for kind, name in ENCODERS.items():
        path = checked(folder / (kind + '.safetensors'), CHECKSUM[kind])
        model = (
            timm.create_model(
                name,
                pretrained=True,
                pretrained_cfg_overlay={'file': str(path), 'hf_hub_id': None},
                num_classes=0,
                dynamic_img_size=True,
            )
            .to(device)
            .eval()
        )
        stats = [torch.tensor(model.pretrained_cfg[key], device=device).view(1, 3, 1, 1) for key in ('mean', 'std')]
        models[kind] = (model, *stats)
    print(torch.cuda.get_device_name(), flush=True)
    for prefix in inputs:
        osnet = encode(sports, prefix, device, batch)[:, :512]
        offsets = np.load(prefix.with_name(prefix.name + '-offset.npy'))
        raw = np.memmap(prefix.with_suffix('.jpgs'), dtype=np.uint8, mode='r')
        bank = {kind: [] for kind in (*models, 'hsv')}
        for start in range(0, len(osnet), batch):
            ids = offsets[start : start + batch + 1]
            crops = np.stack([cv2.imdecode(raw[a:b], cv2.IMREAD_COLOR) for a, b in zip(ids[:-1], ids[1:], strict=True)])
            bank['hsv'].append(np.stack([color_feature(x) for x in crops]).astype('f2'))
            x = torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).flip(1).float() / 255
            x = F.interpolate(x, size=(224, 112), mode='bilinear', align_corners=False)
            for kind, (model, mean, std) in models.items():
                with torch.autocast('cuda'):
                    result = model((x - mean) / std)
                bank[kind].append(F.normalize(result.float(), dim=-1).half().cpu().numpy())
            if start % (batch * 30) == 0:
                print(prefix, start, len(osnet), flush=True)
        arrays = {k: np.concatenate(v) for k, v in bank.items()}
        arrays['osnet'] = osnet
        if not all(len(a) == len(osnet) and np.isfinite(a).all() for a in arrays.values()):
            raise ValueError('Invalid feature bank')
        with (out / (prefix.name + '.npz')).open('xb') as stream:
            np.savez(stream, **arrays)
        print(prefix, {k: v.shape for k, v in arrays.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('inputs', type=Path, nargs='+')
    args = parser.parse_args()
    extract(args.folder, args.inputs, args.out)


if __name__ == '__main__':
    main()
