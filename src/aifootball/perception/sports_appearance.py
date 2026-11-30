"""Sports OSNet appearance features from the original detection crops."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np
import polars as pl

from aifootball.perception.frames import FrameReader

BOX = ('x1', 'y1', 'x2', 'y2')
EMBEDDING_DIM = 512
MODEL_NAME = 'sports_model.pth.tar-60'
MODEL_SHA256 = '8d5b2fd8763db34c2aad69810466adf413f0426d9f8119d322227e0e639c5fbd'
BATCH_SIZE = 64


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
                    if len(crops) == BATCH_SIZE:
                        flush()
            flush()
    finally:
        if device == 'cpu' and threads > 4:
            torch.set_num_threads(threads)
