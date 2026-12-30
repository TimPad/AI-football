"""Audit projected positions independently of bounded downstream velocity estimates."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from aifootball.state.smooth import MAX_GAP_S

POSITION_TOLERANCE_M = 0.65


@dataclass(frozen=True)
class StepAudit:
    peak: float
    invalid: bool
    jumps: list[dict]


def audit_steps(state: pl.DataFrame, speed: float) -> StepAudit:
    rows = state.filter(~pl.col('interpolated')).sort('track_id', 'ts')
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    frames = rows['frame_id'].to_numpy()
    xy = rows.select('x_m', 'y_m').to_numpy()
    dt = np.diff(ts)
    same = ids[1:] == ids[:-1]
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    valid = same & (dt > 0) & (dt <= MAX_GAP_S)
    invalid = not np.isfinite(xy).all() or not np.isfinite(ts).all() or bool((same & (dt <= 0)).any())
    peak = float(np.max(distance[valid] / dt[valid], initial=0)) if not invalid else 0.0
    jumps = [
        dict(
            track_id=int(ids[i]),
            frame_id=int(frames[i + 1]),
            end_s=float(ts[i]),
            start_s=float(ts[i + 1]),
            distance_m=float(distance[i]),
            gap_s=float(dt[i]),
            limit_m=float(dt[i] * speed + POSITION_TOLERANCE_M),
        )
        for i in np.flatnonzero(valid & (distance > speed * dt + POSITION_TOLERANCE_M))
    ]
    return StepAudit(peak, invalid, jumps)
