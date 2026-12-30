"""Frame-local clothing samples for verifying proposed changes to player paths."""

from pathlib import Path

import numpy as np
import polars as pl

from aifootball.perception.camera_motion import BOX

# Quantiles of Y, U, V in two independent regions. No accumulated identity state.
SHAPE = (2, 3, 3)
KEYS = ['frame_id', 'ts', *BOX]


def describe_kit(grid):
    """Reduce a sparse 12 x 8 YUV grid to robust shirt and shorts descriptors."""

    def quantiles(region):
        samples = np.sort(region.reshape(len(region), -1, 3), axis=1)
        indices = (np.array([0.2, 0.5, 0.8]) * samples.shape[1]).astype(int)
        return samples[:, indices] * [0.6, 1, 1]

    return np.stack([quantiles(grid[:, 1:6, 1:7]), quantiles(grid[:, 6:9, 1:7])], axis=1).astype(np.float32)


def sample_video(path: Path, rows: pl.DataFrame, *, detector_fps=None) -> np.ndarray:
    """Sample original boxes at detector times or exact video PTS, preserving input order."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError('Для чтения видео нужен PyAV') from exc
    result = np.empty((len(rows), *SHAPE), dtype=np.float32)
    if not len(rows):
        return result
    times = rows['ts'].to_numpy()
    order = np.argsort(times, kind='stable')
    boxes = rows.select(BOX).to_numpy()[order]
    if not np.isfinite(times).all() or not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('Invalid kit sample coordinates or clock')
    ts = times[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(ts) > 0) + 1, len(rows)]
    with av.open(str(path)) as stream:
        video = stream.streams.video[0]
        video.thread_type = 'AUTO'
        video.thread_count = 3
        start = float((video.start_time or 0) * video.time_base)
        left, top, right, bottom = boxes.T
        x = np.clip(
            (left[:, None] + (right - left)[:, None] * np.linspace(0.18, 0.82, 8)).astype(int), 0, video.width - 1
        )
        y = np.clip(
            (top[:, None] + (bottom - top)[:, None] * np.linspace(0.12, 0.89, 12)).astype(int), 0, video.height - 1
        )
        # The local detector timestamps frames by index / source fps. External
        # detections (including PTZ) may instead use exact presentation times.
        ids = rows['frame_id'].to_numpy()[order]
        by_index = detector_fps and np.allclose(ts, ids / detector_fps, atol=1e-7, rtol=0)
        k = 0
        for number, frame in enumerate(stream.decode(video)):
            lo, hi = bounds[k : k + 2]
            if by_index:
                if number < ids[lo]:
                    continue
                if number != ids[lo]:
                    raise ValueError('Missing detector frame')
            else:
                if frame.time is None:
                    raise ValueError('Missing video PTS')
                sec = frame.time - start
                if sec < ts[lo] - 0.00016:
                    continue
                if abs(sec - ts[lo]) > 0.00016:
                    raise ValueError(f'No video frame for observation at {ts[lo]} s')
            if (frame.width, frame.height) != (video.width, video.height):
                raise ValueError('Changing video resolution')
            if frame.format.name != 'yuv420p':
                frame = frame.reformat(format='yuv420p')
            xx, yy = x[lo:hi, None, :], y[lo:hi, :, None]
            grid = np.empty((hi - lo, 12, 8, 3), np.uint8)
            for j, plane in enumerate(frame.planes):
                pixels = np.ndarray((plane.height, plane.line_size), np.uint8, buffer=plane)
                grid[:, :, :, j] = pixels[yy, xx] if j == 0 else pixels[yy >> 1, xx >> 1]
            result[order[lo:hi]] = describe_kit(grid)
            if hi == len(rows):
                return result
            k += 1
    raise ValueError('Video ended before the last observation')


def read_kit(path: Path, rows: pl.DataFrame) -> np.ndarray:
    """A bank can contain all detections. Every tracked observation must match exactly once."""
    with np.load(path, allow_pickle=False) as bank:
        samples = bank['samples']
        keys = pl.DataFrame({k: bank[k] for k in KEYS})
    if samples.shape != (len(keys), *SHAPE) or samples.dtype != np.float32 or not np.isfinite(samples).all():
        raise ValueError('Invalid kit sample bank')
    if keys.schema != rows.select(KEYS).schema or keys.is_duplicated().any():
        raise ValueError('Invalid or ambiguous kit sample keys')
    index = rows.select(KEYS).join(
        keys.with_row_index('_kit'), on=KEYS, how='left', validate='1:1', maintain_order='left'
    )['_kit']
    if index.null_count():
        raise ValueError('Missing kit observations')
    return samples[index.to_numpy()]
