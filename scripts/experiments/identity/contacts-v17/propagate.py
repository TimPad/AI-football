"""Private, read-only contact association benchmark. Runner has no roster or adjudications."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from aifootball.perception.sports_appearance import MODEL_SHA256, _load_model

cv2.setNumThreads(1)
torch.set_num_threads(3)
os.environ['TQDM_DISABLE'] = '1'


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def box(a, i):
    return next((b for b in a['boxes'] if b[0] == i), None)


def iou(a, b):
    x, y, r, d = a[1:5]
    u, v, w, h = b[1:5]
    z = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return z / max(1, (r - x) * (d - y) + (w - u) * (h - v) - z)


def purity(a, b):
    return 1 - max((iou(c, b) for c in a['boxes'] if c[0] != b[0]), default=0)


def anchor(frames, i, reverse=False, choices=None):
    items = []
    for k, a in enumerate(frames):
        t = a['t']
        if (t >= 0) != reverse or (choices is not None and k not in choices):
            continue
        b = box(a, i)
        if b:
            weight = 0.4 * b[-1] + 0.5 * purity(a, b) - 0.32 * abs(abs(t) - 0.68) - 0.35 * (abs(t) < 0.18)
            items.append((weight, k))
    return max(items)[1] if items else None


def measure(mask, frame):
    size = int(mask.sum())
    if size < 32:
        return {}
    yy, xx = np.nonzero(mask)
    envelope = [-1, int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)]
    out = {}
    for b in frame['boxes']:
        x, y, r, d = map(round, b[1:5])
        mass = int(mask[y:d, x:r].sum())
        if not mass:
            continue
        coverage = mass / size
        fit = mass / max(1, (d - y) * (r - x))
        score = 0.45 * iou(b, envelope) + 0.35 * coverage + 0.20 * min(1, fit / 0.55)
        out[b[0]] = round(score, 5)
    return out


def predict(state, seq, seed, tid, reverse, end):
    predictor.reset_state(state)
    predictor.add_new_points_or_box(
        inference_state=state, frame_idx=seed, obj_id=1, box=np.array(box(seq[seed], tid)[1:5], np.float32)
    )
    out = {}
    masks = {}
    for k, _, logits in predictor.propagate_in_video(
        state, start_frame_idx=seed, max_frame_num_to_track=abs(end - seed), reverse=reverse
    ):
        mask = (logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
        out[k] = measure(mask, seq[k])
        masks[k] = mask
    return out, masks


def dominant(rows, seq, back=False):
    keys = [k for k in rows if (seq[k]['t'] < 0) == back and abs(seq[k]['t']) >= 0.1]
    ids = {i for k in keys for i in rows[k]}
    vals = {}
    for i in ids:
        q = np.array([rows[k].get(i, 0.0) for k in keys])
        strongest = np.sort(q)[-5:]
        vals[i] = round(float(q.mean() * 0.35 + strongest.mean() * 0.65), 5)
    return sorted(vals.items(), key=lambda z: (-z[1], z[0]))


def encode(seq, folder, masks, seed, tid, winner):
    data = []
    keys = []
    for k, m in masks.items():
        a = seq[k]
        if k != seed and abs(a['t']) < 0.12:
            continue
        img = cv2.imread(str(folder / f'{k:04}.jpg'))
        for b in a['boxes']:
            i = b[0]
            if i not in (tid, winner):
                continue
            x, y, r, d = map(round, b[1:5])
            crop = img[y:d, x:r].copy()
            if crop.size == 0:
                continue
            data.append(cv2.resize(crop, (80, 160)))
            keys.append((k, i, 'full'))
            part = m[y:d, x:r]
            if part.mean() > 0.08:
                crop[part == 0] = (104, 116, 124)
                data.append(cv2.resize(crop, (80, 160)))
                keys.append((k, i, 'mask'))
    x = torch.from_numpy(np.stack(data)).to('cuda').permute(0, 3, 1, 2).flip(1).float() / 255
    feats = torch.nn.functional.normalize(reid((x - mean) / std).float(), dim=1).cpu().numpy()
    out = {}
    for kind in ('full', 'mask'):
        src = [z for (k, i, q), z in zip(keys, feats, strict=True) if q == kind and i == tid and seq[k]['t'] < 0]
        for j in sorted({winner, tid}):
            dst = [z for (k, i, q), z in zip(keys, feats, strict=True) if q == kind and i == j and seq[k]['t'] >= 0]
            if src and dst:
                out[f'{kind}_{j}'] = round(float(np.median(np.array(src) @ np.array(dst).T)), 5)
    return out


def run(e):
    seq = e['frames']
    tid = e['target']
    folder = Path('kit') / e['id']
    assert all(sha(folder / f'{k:04}.jpg') == a['sha'] for k, a in enumerate(seq))
    seed = anchor(seq, tid)
    assert seed is not None
    end = max(k for k, a in enumerate(seq) if a['t'] <= 1.05)
    state = predictor.init_state(video_path=str(folder))
    assert state['num_frames'] == len(seq)
    # Reuse image features (never the object memory) in both directions.
    cache = state['cached_features']
    for k in range(seed, end + 1, 4):
        images = state['images'][k : min(k + 4, end + 1)].cuda().float()
        features = predictor.forward_image(images)
        for n in range(len(images)):
            cache[k + n] = (
                images[n : n + 1],
                {key: [v[n : n + 1] for v in features[key]] for key in ('backbone_fpn', 'vision_pos_enc')},
            )
    forward, mask = predict(state, seq, seed, tid, False, end)
    rank = dominant(forward, seq)
    best = rank[0][0] if rank else tid
    opts = {k for k in forward if forward[k].get(best, 0) >= 0.42}
    bseed = anchor(seq, best, True, opts)
    if bseed is None:
        bseed = anchor(seq, best, True)
    back = {}
    rev = []
    if bseed is not None:
        back, _ = predict(state, seq, bseed, best, True, seed)
        rev = dominant(back, seq, True)
    embeddings = encode(seq, folder, mask, seed, tid, best)
    canvas = []
    ix = []
    for k, m in sorted(mask.items()):
        canvas.append(cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST) * 255)
        ix.append(k)
    assert cv2.imwrite(f'results/{e["id"]}.png', np.vstack(canvas))
    return dict(
        id=e['id'],
        seed=seed,
        end=end,
        reverse=bseed,
        source=tid,
        forward=forward,
        back=back,
        rank=rank,
        rev=rev,
        embeddings=embeddings,
        ix=ix,
    )


if __name__ == '__main__':
    start = time.monotonic()
    assert torch.cuda.is_available()
    print('CUDA', torch.cuda.get_device_name(), torch.__version__, flush=True)
    assert sha('tiny.pt') == '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69'
    weight = Path('kit/program/sports_model.pth.tar-60')
    assert sha(weight) == MODEL_SHA256
    reid = _load_model(weight).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)
    predictor = build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml', 'tiny.pt', apply_postprocessing=False)
    items = json.load(open('kit/updated.json'))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled='--fp32' not in sys.argv):
        for no, e in enumerate(items):
            file = Path('results') / (e['id'] + '.json')
            if file.exists():
                continue
            now = time.monotonic()
            z = run(e)
            temp = file.with_suffix('.tmp')
            temp.write_text(json.dumps(z, allow_nan=False))
            temp.replace(file)
            print(
                no + 1,
                e['id'],
                z['source'],
                z['rank'][:2],
                z['rev'][:1],
                round(time.monotonic() - now, 2),
                's',
                round(time.monotonic() - start, 1),
                'elapsed',
                torch.cuda.max_memory_allocated() // 1000000,
                flush=True,
            )
    print('completed', len(items), flush=True)
