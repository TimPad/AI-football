"""Sports OSNet appearance features from the original detection crops."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np
import polars as pl

from aifootball.perception.camera_motion import BOX, registered_people
from aifootball.perception.frames import FrameReader

EMBEDDING_DIM = 512
MODEL_NAME = 'sports_model.pth.tar-60'
MODEL_SHA256 = '8d5b2fd8763db34c2aad69810466adf413f0426d9f8119d322227e0e639c5fbd'
ARC_BATCH_SIZE = 64


def normalized(vectors: np.ndarray, dtype=np.float32) -> np.ndarray:
    vectors = vectors.astype(dtype)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


@contextmanager
def appearance_features(video: Path, checkpoint: Path, rows: pl.DataFrame, row_count: int, work_dir: Path):
    # A full match can contain millions of crops. Keep only one inference batch in memory and
    # index the temporary fp16 file by the original detection row throughout association and GTA-Link.
    with TemporaryFile(dir=work_dir) as stream:
        vectors = np.memmap(stream, mode='w+', dtype=np.float16, shape=(row_count, EMBEDDING_DIM))
        try:
            _encode(video, checkpoint, rows, vectors)
            yield vectors
        finally:
            del vectors


def _load_model(checkpoint: Path):
    import torch

    from aifootball.perception._osnet import OSBlock, OSNet

    # The published checkpoint includes NumPy scalars in training metadata.
    allowed = [
        (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
        np.dtype,
        type(np.dtype('float32')),
        type(np.dtype('float64')),
        type(np.dtype('int64')),
    ]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model = OSNet(
        state['classifier.weight'].shape[0],
        blocks=[OSBlock, OSBlock, OSBlock],
        layers=[2, 2, 2],
        channels=[64, 256, 384, 512],
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


def _encode(video: Path, checkpoint: Path, rows: pl.DataFrame, vectors: np.ndarray) -> None:
    import torch
    from PIL import Image

    from aifootball.perception.detect import pick_device

    device = pick_device()
    threads = torch.get_num_threads()
    if device == 'cpu' and threads > 4:
        torch.set_num_threads(4)
    try:
        model = _load_model(checkpoint).to(device)
        means = torch.tensor([0.485, 0.456, 0.406], device=device).reshape(1, 3, 1, 1)
        stds = torch.tensor([0.229, 0.224, 0.225], device=device).reshape(1, 3, 1, 1)
        crops, indices = [], []

        def flush() -> None:
            if not crops:
                return
            batch = torch.from_numpy(np.stack(crops)).to(device).permute(0, 3, 1, 2).float() / 255.0
            with torch.inference_mode():
                features = torch.nn.functional.normalize(model((batch - means) / stds), dim=1).cpu().numpy()
            vectors[indices] = features
            crops.clear()
            indices.clear()

        with FrameReader(video) as reader:
            previous_frame = None
            for row, frame_id, ts, *box in rows.select('row', 'frame_id', 'ts', *BOX).iter_rows():
                if frame_id != previous_frame:
                    frame = reader.read(ts)
                    if frame is None:
                        raise ValueError(f'{video}: нет исходного кадра {frame_id} ({ts:.3f} с) для ARC-SORT')
                    rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    previous_frame = frame_id
                x1, y1, x2, y2 = (round(max(0, min(limit, coord))) for coord, limit in zip(box, rgb.size * 2))
                if x2 > x1 and y2 > y1:
                    crops.append(np.asarray(rgb.crop((x1, y1, x2, y2)).resize((128, 256), Image.Resampling.BILINEAR)))
                    indices.append(row)
                    if len(crops) == ARC_BATCH_SIZE:
                        flush()
            flush()
    finally:
        if device == 'cpu' and threads > 4:
            torch.set_num_threads(threads)


# Independent observations for the versioned identity pipeline.
BATCH_SIZE = 128
DIM = EMBEDDING_DIM


def checked_model(models: Path) -> Path:
    path = models / MODEL_NAME
    if not path.is_file():
        raise ValueError(f'Для ReID нужна модель {path} или готовый банк --reid-features')
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != MODEL_SHA256:
            raise ValueError(f'Неверная контрольная сумма модели ReID {path}')
    return path


def _independent(people, clock):
    """Thin only unambiguous consecutive boxes, as in the validated bank.

    Skipped detections have no vector. A contact, missing frame or 200 ms
    since the last independent crop forces a fresh sample.
    """
    boxes = np.ascontiguousarray(people.select(BOX).to_numpy(), dtype=np.float32)
    ts = people['ts'].to_numpy()
    starts = np.r_[np.searchsorted(people['frame_id'].to_numpy(), clock['frame_id'].to_numpy()), len(people)]
    refs = np.arange(len(people))
    counts = np.diff(starts)
    for f in np.flatnonzero((counts[1:] > 0) & (counts[:-1] > 0)):
        lo, mid, hi = starts[f : f + 3]
        if ts[mid] - ts[lo] > 0.065:
            continue
        a, b = boxes[lo:mid], boxes[mid:hi]
        wh = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]))
        inter = wh.prod(axis=2)
        areas = (boxes[lo:hi, 2:] - boxes[lo:hi, :2]).prod(axis=1)
        overlap = inter / np.maximum(areas[: mid - lo, None] + areas[None, mid - lo :] - inter, 1)
        i, j = np.nonzero(overlap >= 0.58)
        unique = ((overlap > 0.12).sum(axis=1)[i] == 1) & ((overlap > 0.12).sum(axis=0)[j] == 1)
        fresh = ts[mid] - ts[refs[lo + i]] <= 0.200001
        keep = unique & fresh
        refs[mid + j[keep]] = refs[lo + i[keep]]
    return refs == np.arange(len(refs))


def independent_samples(detections, raw, venue, registration):
    """Decide on all detections before matching to confirmed observations."""
    people = detections.filter(pl.col('cls') == 'person').sort('frame_id', maintain_order=True)
    if registration is None:
        clock = detections.select('frame_id', 'ts').unique().sort('frame_id')
    else:
        people, clock, _ = registered_people(
            people, registration, overlay=venue.overlay, frame_size=(venue.frame_width, venue.frame_height)
        )
    keys = ['frame_id', *BOX]
    selected = people.filter(_independent(people, clock)).select(keys).unique()
    return (
        raw.select(keys)
        .join(selected.with_columns(sample=pl.lit(True)), on=keys, how='left', validate='1:1', maintain_order='left')[
            'sample'
        ]
        .fill_null(False)
        .to_numpy()
    )


class SportsEncoder:
    """Stream crops in bounded batches. Never propagate a vector between frames."""

    def __init__(self, checkpoint, mask):
        import torch

        from aifootball.perception.detect import pick_device

        self.device = pick_device()
        self.dtype = torch.float16 if self.device == 'mps' else torch.float32
        self.model = _load_model(checkpoint).to(self.device, dtype=self.dtype, memory_format=torch.channels_last)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)
        self.mask = mask
        self.vectors = np.empty((int(mask.sum()), DIM), dtype=np.float16)
        self.index = np.full(len(mask), -1, dtype=np.int64)
        self.crops = np.empty((BATCH_SIZE, 96, 48, 3), dtype=np.uint8)
        self.start = self.count = 0

    def add(self, pixels, rows, boxes):
        height, width = pixels.shape[:2]
        rects = np.rint(boxes).astype(np.int32)
        rects[:, ::2] = rects[:, ::2].clip(0, width)
        rects[:, 1::2] = rects[:, 1::2].clip(0, height)
        for row, (x, y, r, b) in zip(rows, rects, strict=True):
            if r <= x or b <= y:
                raise ValueError('Пустая область ReID за пределами кадра')
            self.crops[self.count] = cv2.resize(pixels[y:b, x:r], (48, 96), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
            self.index[row] = self.start + self.count
            self.count += 1
            if self.count == BATCH_SIZE:
                self._flush()

    def _flush(self):
        import torch

        if not self.count:
            return
        batch = self.crops[: self.count]
        if self.device == 'mps' and self.count < BATCH_SIZE:
            self.crops[self.count :] = batch[-1]
            batch = self.crops
        with torch.inference_mode():
            z = torch.from_numpy(batch).to(self.device)
            z = ((z.float() / 255 - self.mean) / self.std).to(self.dtype).permute(0, 3, 1, 2)
            v = self.model(z)[: self.count].float().cpu().numpy()
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 1e-6).any():
            raise ValueError('Некорректный вектор Sports ReID')
        self.vectors[self.start : self.start + self.count] = v / norms
        self.start += self.count
        self.count = 0

    def finish(self):
        from aifootball.perception.association import Features

        self._flush()
        if self.start != len(self.vectors) or not np.array_equal(self.index >= 0, self.mask):
            raise ValueError('Пропущены наблюдения ReID')
        return Features(self.vectors, self.index)


def video_features(video, checkpoint, detections, raw, venue, registration):
    """Use the same FFmpeg BGR conversion as the reference Sports OSNet bank."""
    from aifootball.perception.association import Features

    mask = independent_samples(detections, raw, venue, registration)
    take = np.flatnonzero(mask)
    if not len(take):
        return Features(np.empty((0, DIM), np.float16), np.full(len(raw), -1, np.int64))
    encoder = SportsEncoder(checkpoint, mask)
    ids = raw['frame_id'].to_numpy()
    take = take[np.argsort(ids[take], kind='stable')]
    frames, starts = np.unique(ids[take], return_index=True)
    times = raw['ts'].to_numpy()[take]
    boxes = raw.select(BOX).to_numpy()[take]
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.isOpened():
            raise ValueError(f'Не удалось открыть видео для ReID {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        by_index = fps > 0 and np.allclose(times, ids[take] / fps, atol=1e-7, rtol=0)
        current = -1
        for frame, lo, hi in zip(frames, starts, np.r_[starts[1:], len(take)], strict=True):
            while current < frame:
                if not cap.grab():
                    raise ValueError(f'В видео отсутствует кадр ReID {frame}')
                current += 1
            ok, pixels = cap.retrieve()
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or current != frame or (not by_index and not np.all(np.abs(times[lo:hi] - pts) <= 0.00016)):
                raise ValueError(f'Кадр ReID {frame} не совпадает с детекциями')
            encoder.add(pixels, take[lo:hi], boxes[lo:hi])
    finally:
        cap.release()
    return encoder.finish()
