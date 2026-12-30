"""L2: tracks.parquet -> state.parquet (позиции на поле в метрах)."""

import polars as pl

from aifootball import schemas
from aifootball.geometry.homography import apply_homography
from aifootball.geometry.undistort import undistort_points
from aifootball.state.smooth import smooth_tracks
from aifootball.venue import Venue


def exclude_duplicates(tracks: pl.DataFrame, observations: list) -> pl.DataFrame:
    """Keep nested duplicate boxes in the audit trail without inventing motion.

    Only complete, explicitly isolated unknown paths can be excluded. Reject a
    stale manifest instead of silently cutting a player's trajectory.
    """
    keys = ['track_id', 'frame_id']
    ignored = pl.DataFrame(observations, schema=tracks.select(keys).schema, orient='row')
    candidates = tracks.filter(pl.col('track_id').is_in(ignored['track_id'].unique().implode()))
    if (
        len(candidates) != len(ignored)
        or ignored.is_duplicated().any()
        or candidates.filter(pl.col('role').ne_missing('unknown') | pl.col('team').is_not_null()).height
        or ignored.join(candidates, on=keys, how='anti').height
    ):
        raise ValueError('Stale or invalid duplicate observations')
    return tracks.join(ignored, on=keys, how='anti', maintain_order='left')


def project_identity_tracks(tracks: pl.DataFrame, venue: Venue, *, exclusive_keepers: bool = False) -> pl.DataFrame:
    """The identity gates were validated with a fixed five-sample window, also on PTZ footage."""
    return project_tracks(tracks, venue, exclusive_keepers=exclusive_keepers, window=5)


def project_tracks(
    tracks: pl.DataFrame, venue: Venue, *, exclusive_keepers: bool = False, window: int | None = None
) -> pl.DataFrame:
    """Берёт только точки на поле, переводит пиксели в метры и сглаживает."""
    H = venue.require_homography()
    on_pitch = tracks.filter(pl.col('in_pitch'))
    if on_pitch.is_empty():
        return schemas.empty('state')

    pixels = on_pitch.select('foot_x', 'foot_y').to_numpy()
    meters = apply_homography(H, undistort_points(pixels, venue.calib))
    positions = on_pitch.select('frame_id', 'ts', 'track_id', 'role', 'team').with_columns(
        x_m=pl.Series(meters[:, 0]),
        y_m=pl.Series(meters[:, 1]),
    )
    return smooth_tracks(positions, exclusive_keepers=exclusive_keepers, window=window)
