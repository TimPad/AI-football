"""Recompute movement of manually cut fragments from the original pitch-coordinate observations."""

import logging
from functools import lru_cache

from aifootball.service.analysis.review_frames import review_folder

logger = logging.getLogger(__name__)


def recovered_fragments(run, job, attachment_root, period, ids):
    if attachment_root is None or not ids:
        return {}
    pieces = tuple(
        (item['track_id'], item['split_from'], item['team'], item['role'], tuple(map(tuple, item['intervals'])))
        for item in run.tracks['tracks']
        if item['track_id'] in ids and item.get('split_from') is not None and item['team'] in ('A', 'B')
    )
    if not pieces:
        return {}
    path = review_folder(attachment_root, run.storage_key) / 'state.parquet'
    try:
        stat = path.stat()
    except FileNotFoundError:
        return {}
    import yaml

    from aifootball.venue import Venue

    config = yaml.safe_load(job.cv_files.get('venue.yaml', '{}')) or {}
    cap = float(config.get('processing', {}).get('max_physical_speed', Venue.max_physical_speed))
    pitch = run.report['pitch']
    return _read_fragments(
        path,
        (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns),
        pieces,
        tuple(map(tuple, period['spans'])),
        pitch['length_m'],
        pitch['width_m'],
        cap,
    )


@lru_cache(maxsize=16)
def _read_fragments(path, version, pieces, spans, length_m, width_m, cap):
    import polars as pl

    from aifootball.analytics.periods import in_period
    from aifootball.analytics.report_data import fragments_table

    source_ids = sorted({origin for _, origin, *_ in pieces})
    try:
        source = (
            pl.scan_parquet(path)
            .filter(pl.col('track_id').is_in(source_ids))
            .select('track_id', 'frame_id', 'ts', 'x_m', 'y_m', 'speed')
            .collect()
        )
    except (OSError, pl.exceptions.PolarsError):
        logger.exception('Cannot read the original movement observations from %s', path)
        return {}
    source = in_period(source, spans)
    fragments = [
        in_period(source.filter(pl.col('track_id') == origin), intervals).with_columns(
            pl.lit(tid).alias('track_id'), pl.lit(team).alias('team'), pl.lit(role).alias('role')
        )
        for tid, origin, team, role, intervals in pieces
    ]
    rows = fragments_table(pl.concat(fragments), set(), length_m, width_m, cap)
    return {row['track_id']: row for row in rows if row['observed_s'] > 0}
