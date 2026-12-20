"""Prepare raw image-plane measurements. Estimates are for review only."""

from bisect import bisect_left, bisect_right
from pathlib import Path

import polars as pl
import yaml
from scripts.tactical_review import read, write_csv

from aifootball.analytics.camera_ball import candidates
from aifootball.analytics.camera_play import image_distance, line
from aifootball.geometry.camera_drift import apply_alignment
from aifootball.venue import load_venue

FIELDS = 'match side id method frame_id ts u v estimated conf control_frame'.split()


def inputs(data, name, artifacts):
    info = read(artifacts / 'meta.json')
    venue_dir = Path(read(data / 'defense-v52/manifest.json')[name]['work']) / 'venue'
    venue = apply_alignment(load_venue(venue_dir), info['camera_alignment'])
    overlay = yaml.safe_load((venue_dir / 'venue.yaml').read_text())['camera'].get('overlay', [])
    raw, cam = candidates(
        pl.read_parquet(artifacts / 'detections.parquet'),
        pl.read_parquet(artifacts / 'registration.parquet'),
        venue,
        overlay,
        (info['frame_width'], info['frame_height']),
        pl.read_parquet(artifacts / 'tracks.parquet'),
    )
    return raw, cam, []


def trajectory(chain, times, frames):
    """Fill short image gaps only between actual observations, on the recorded frame clock."""
    for i, x in enumerate(chain):
        if i:
            prev = chain[i - 1]
            dt = x['ts'] - prev['ts']
            if 0 < round(dt, 6) <= 0.28 and image_distance(prev, x) <= 2300 * dt + 5:
                for j in range(bisect_right(times, prev['ts']), bisect_left(times, x['ts'])):
                    if prev['frame_id'] < frames[j] < x['frame_id']:
                        u, v = line(prev, x, times[j] - prev['ts'])
                        yield dict(frame_id=frames[j], ts=times[j], u=u, v=v, estimated=1, conf=None)
        yield dict(frame_id=x['frame_id'], ts=x['ts'], u=x['u'], v=x['v'], estimated=0, conf=x['conf'])


def write_flights(name, dest, flights, artifacts, source):
    clock = pl.read_parquet(artifacts / 'registration.parquet', columns=['ts', 'frame_id']).sort('ts')
    timestamps, frames = clock['ts'].to_list(), clock['frame_id'].to_list()
    observed = set(
        pl.read_parquet(source / 'control.parquet', columns=['frame_id', 'interpolated']).filter(
            ~pl.col('interpolated')
        )['frame_id']
    )
    rows = []
    for row, chain in flights:
        for x in trajectory(chain, timestamps, frames):
            rows.append(
                dict(
                    match=name,
                    side=row['side'],
                    id=row['id'],
                    method=row['v9'],
                    **x,
                    control_frame=int(x['frame_id'] in observed),
                )
            )
    write_csv(dest / 'flights.csv', rows, fields=FIELDS)
