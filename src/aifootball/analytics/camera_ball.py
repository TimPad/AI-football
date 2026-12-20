"""Ball candidates in court coordinates for a moving camera."""

import numpy as np
import polars as pl

from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points


def _project(matrix, x, y):
    norm = matrix[:, 6] * x + matrix[:, 7] * y + matrix[:, 8]
    norm = np.where(np.abs(norm) > 1e-8, norm, np.nan)
    return (matrix[:, 0] * x + matrix[:, 1] * y + matrix[:, 2]) / norm, (
        matrix[:, 3] * x + matrix[:, 4] * y + matrix[:, 5]
    ) / norm


def candidates(detections, registration, venue, overlay, size, tracks):
    """Project all four corners before computing the lower midpoint, as in the PTZ processor."""
    width, height = size
    columns = [f'h{i}' for i in range(9)]
    camera = registration.filter(pl.col('status') == 'ok').sort('frame_id')

    def ground(u, v):
        pixels = np.column_stack([u, v])
        valid = np.isfinite(pixels).all(axis=1)
        result = np.full(pixels.shape, np.nan)
        result[valid] = apply_homography(venue.H, undistort_points(pixels[valid], venue.calib))
        return result

    centre = ground(*_project(camera.select(columns).to_numpy(), width / 2, height / 2))
    camera = camera.with_columns(view_x=pl.Series(centre[:, 0]), view_y=pl.Series(centre[:, 1]))
    raw = detections.filter(pl.col('cls') == 'ball')
    cx = (pl.col('x1') + pl.col('x2')) / (2 * width)
    cy = (pl.col('y1') + pl.col('y2')) / (2 * height)
    for x1, y1, x2, y2 in overlay:
        raw = raw.filter(~(cx.is_between(x1, x2) & cy.is_between(y1, y2)))
    frames = raw.join(camera.select('frame_id', *columns), on='frame_id', how='left', validate='m:1')
    matrix = frames.select(columns).to_numpy()
    xs, ys = zip(
        *(_project(matrix, frames[x].to_numpy(), frames[y].to_numpy()) for x in ('x1', 'x2') for y in ('y1', 'y2'))
    )
    floor = ground((np.min(xs, axis=0) + np.max(xs, axis=0)) / 2, np.max(ys, axis=0))
    points = (
        frames.select('frame_id', 'ts', 'conf', u=cx * 1920, v=pl.col('y2') * (1080 / height))
        .with_columns(x_m=pl.Series(floor[:, 0]), y_m=pl.Series(floor[:, 1]))
        .sort('ts')
        .with_row_index('idx')
    )
    feet = tracks.filter((pl.col('cls') == 'person') & pl.col('team').is_in(['A', 'B'])).select(
        'frame_id',
        'team',
        'track_id',
        px=(pl.col('x1') + pl.col('x2')) * (960 / width),
        py=pl.col('y2') * (1080 / height),
        h=(pl.col('y2') - pl.col('y1')) * (1080 / height),
    )
    neighbours = (
        points.select('frame_id', 'idx', 'u', 'v')
        .join(feet, on='frame_id')
        .with_columns(
            dist=(((pl.col('px') - pl.col('u')) ** 2 + (pl.col('py') - pl.col('v')) ** 2) ** 0.5)
            / pl.col('h').clip(75, 320)
        )
        .sort('dist', 'track_id')
        .unique(subset=['idx', 'team'], keep='first')
        .sort('dist', 'track_id')
    )
    nearest = neighbours.group_by('idx').agg(
        pl.col('team').first(),
        pl.col('track_id').first(),
        pl.col('dist').first(),
        pl.col('dist').get(1, null_on_oob=True).alias('rival'),
    )
    return points.join(nearest, on='idx', how='left').sort('ts'), camera.select('frame_id', 'ts', 'view_x', 'view_y')
