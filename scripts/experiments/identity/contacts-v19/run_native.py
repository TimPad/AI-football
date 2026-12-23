"""Evaluate the upstream association classes with fixed public detections."""

import hashlib
import json
import logging
import os
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment

B = Path.cwd()
mode = sys.argv[1]
games = json.loads((B / 'kit/updated.json').read_text())
torch.set_num_threads(2)
torch.manual_seed(19)
torch.serialization.add_safe_globals(
    [
        (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
        np.dtype,
        type(np.dtype(np.float64)),
        type(np.dtype(np.float32)),
        type(np.dtype(np.int64)),
    ]
)
np.random.seed(19)
cv2.setNumThreads(1)
log = logging.getLogger('run')
logging.basicConfig(level=logging.INFO)
if mode == 'sri':
    os.chdir(B / 'code/SRITrack')
    sys.path.insert(0, os.getcwd())
    from reid.reid_extractor import FeatureExtractor
    from tracker.sri_track.Kfree_tracker_main import Tracker

    args = SimpleNamespace(**yaml.safe_load(Path('setting.yaml').read_text()))
    args.public_tracking = True
    assert (B / 'sri.pt').stat().st_size > 100_000_000
    reid = FeatureExtractor(log, model_name=args.reid_backbone, weight_path=str(B / 'sri.pt'))
    raw = torch.load(B / 'sri.pt', map_location='cpu', weights_only=True)
    ref = {k.removeprefix('module.'): v for k, v in raw.get('state_dict', raw).items()}
    assert all(
        k in ref and v.shape == ref[k].shape and torch.equal(v.cpu(), ref[k])
        for k, v in reid.model.state_dict().items()
        if not k.startswith('classifier.')
    )
    del raw, ref
    print('ReID backbone matched')
else:
    os.chdir(B / 'code/McBytePlusPlus')
    sys.path[:0] = [os.getcwd(), os.path.abspath('deep-person-reid'), os.path.abspath('mask_propagation/EdgeTAM')]
    from mask_propagation import mask_manager__edgetam as mm
    from torchreid.utils import FeatureExtractor
    from yolox.tracker import mcbyteplusplus_tracker__with_reid as mc

    mm.build_sam2_video_predictor = lru_cache(1)(mm.build_sam2_video_predictor)
    mc.FeatureExtractor = lru_cache(1)(FeatureExtractor)
    args = SimpleNamespace(
        track_thresh=0.6,
        track_buffer=30,
        cmc_method='orb',
        cmc_interval=1,
        cmc_downscale=4,
        with_mask_removal=False,
        with_mask_update=False,
        mask_update_every_k_frames=1,
        reid_model_path=str(B / 'os.pt'),
        reid_device='cuda',
        reid_sim_thresh=0.8,
    )
    mm.checkpoint = str(B / 'edge.pt')


def match(frame, tracks, attr):
    if not tracks:
        return {}
    b = np.array([b[1:5] for b in frame['boxes']]).reshape(-1, 4)
    rect = np.array([getattr(t, attr) for t in tracks], float)
    rect[:, 2:] += rect[:, :2]
    dist = np.abs(rect[:, None] - b[None]).max(-1)
    r, c = linear_sum_assignment(dist)
    assert len(r) == len(tracks) and dist[r, c].max() < 0.05, (rect, b)
    return {frame['boxes'][v][0]: int(tracks[u].track_id) for u, v in zip(r, c, strict=True)}


@torch.inference_mode()
def run(e):
    seq = e['frames']
    root = B / 'kit' / e['id']
    wh = [e['h'], e['w']]
    if mode == 'sri':
        tracker = Tracker(args, wh, frame_rate=10)
    else:
        tracker = mc.McBytePlusPlusTracker(args, save_folder=None, frame_rate=10, enable_logging=False)
        assert tracker.reid_manager.enabled
        mask = mm.MaskManager(str(root), args)
        mask.tracklet_mask_dict = {}
        prediction = mapping = None
    ims = []
    dets = []
    states = []
    named = {}
    xy, ids, new, removed = [], [], [], []
    used = 0
    for i, f in enumerate(seq):
        p = root / f'{i:04d}.jpg'
        assert hashlib.sha256(p.read_bytes()).hexdigest() == f['sha']
        img = cv2.imread(str(p))
        assert list(img.shape[:2]) == wh
        ims.append(img)
        dets.append(np.array([b[1:6] for b in f['boxes']], float).reshape(-1, 5))
    if mode == 'sri':
        crops = [
            im[max(0, int(y)) : int(b), max(0, int(x)) : int(a)]
            for im, d in zip(ims, dets, strict=True)
            for x, y, a, b, _ in d
        ]
        vec = torch.cat([reid(crops[j : j + 48]) for j in range(0, len(crops), 48)]).cpu().numpy()
        assert np.isfinite(vec).all()
        pos = 0
    for i, (img, det, frame) in enumerate(zip(ims, dets, seq, strict=True)):
        if mode == 'sri':
            feats = vec[pos : pos + len(det)]
            pos += len(det)
            tr, _, _ = tracker.update(det, feats, img, reid)
            state = match(frame, tr, 'last_tlwh')
        else:
            if i:
                prediction, mapping = mask.get_updated_masks(i + 1, xy, ids, new, removed)
                used += int(prediction is not None)
            tr, removed, new, _, _ = tracker.update(det, wh, wh, prediction, mapping, img, 'basic', dets_from_file=True)
            xy = [t.last_det_tlwh for t in tr]
            ids = [t.track_id for t in tr]
            for t in tr:
                named[t.track_id] = int(t.export_id)
            state = match(frame, tr, 'last_det_tlwh')
        states.append(state)
    if mode == 'mc':
        states = [{k: named[v] for k, v in s.items()} for s in states]
    assert all(len(s) == len(set(s.values())) for s in states)
    return dict(id=e['id'], states=states, masks=used)


start = time.time()
for n in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
    out = B / 'results' / f'{mode}{n}.json'
    if out.exists():
        continue
    try:
        row = run(games[n - 1])
        out.write_text(json.dumps(row))
        print('DONE', n, round(time.time() - start, 1), row['masks'], sum(map(len, row['states'])), flush=True)
    except Exception:
        print('FAIL', n, flush=True)
        traceback.print_exc()
        if n == int(sys.argv[2]):
            raise
