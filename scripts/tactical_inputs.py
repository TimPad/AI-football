"""Project the retained detections once, using the processor that produced them (PTZ support required)."""

import argparse
import json
from pathlib import Path

import polars as pl

from aifootball.analytics.events import stoppages
from aifootball.analytics.periods import in_period
from aifootball.analytics.report_data import assign_goalkeeper_teams
from aifootball.geometry.camera_drift import apply_alignment
from aifootball.perception.ball import ball_owners, process_ball_trajectory
from aifootball.venue import load_venue


def prepare(artifacts, venue_dir, spans, output, video=None):
    from aifootball.cli import read_registration
    from aifootball.geometry.registration import detections_to_reference
    from aifootball.perception.pressure import pressure_owners
    from aifootball.processor.job import ball_settings, file_hash

    meta = json.loads((artifacts / 'meta.json').read_text())
    venue = apply_alignment(load_venue(venue_dir), meta.get('camera_alignment'))
    if video and file_hash(video) != meta['source_sha256']:
        raise ValueError('Видео не соответствует трекам')
    reg = read_registration(artifacts, venue)
    state = pl.read_parquet(artifacts / 'state.parquet')
    raw = pl.read_parquet(artifacts / 'detections.parquet').with_columns(
        image_x=(pl.col('x1') + pl.col('x2')) / 2, image_y=pl.col('y2')
    )
    tracks = pl.read_parquet(artifacts / 'tracks.parquet') if video else None
    size = (venue.frame_width or meta['frame_width'], venue.frame_height or meta['frame_height'])
    det = detections_to_reference(raw, reg, venue.overlay, size) if reg is not None else raw
    if meta.get('ball_model'):
        venue = ball_settings(venue, size[0])
    det = det.filter((pl.col('cls') != 'ball') | (pl.col('conf') >= venue.conf_ball))
    ball = process_ball_trajectory(det, venue, retain_pixels=True)
    replays = (meta.get('camera_registration') or {}).get('replays', [])
    periods = []
    samples = []
    for number, span in enumerate(spans, 1):
        part = assign_goalkeeper_teams(state, [span], venue.length_m)
        trajectory = in_period(ball, [span])
        frames = in_period(det.select('frame_id', 'ts').unique('frame_id'), [span]).height
        share = trajectory.filter(~pl.col('interpolated')).height / max(frames, 1)
        if share < 0.30 or min(meta['target_fps'], meta['src_fps']) < 15:
            raise ValueError(f'Недостаточно данных мяча в периоде {number}')
        stops = stoppages(part, venue.length_m, venue.width_m, trajectory)
        owners = ball_owners(trajectory, part)
        changes = []
        if video:
            owners, changes = pressure_owners(
                video, trajectory, part, owners, tracks, raw, reg, venue, [*stops, *replays]
            )
        samples.append(
            trajectory.select('frame_id', 'ts', 'x_m', 'y_m', 'interpolated')
            .join(owners.select('frame_id', 'team', 'track_id'), on='frame_id', how='left')
            .with_columns(period=pl.lit(number))
            .sort('ts')
        )
        periods.append(dict(span=span, stops=stops, share=share, corrections=len(changes)))
    output.mkdir(parents=True, exist_ok=True)
    pl.concat(samples).write_parquet(output / 'control.parquet')
    info = dict(
        fps=min(meta['target_fps'], meta['src_fps']),
        source_sha256=meta['source_sha256'],
        length=venue.length_m,
        width=venue.width_m,
        periods=periods,
        replays=replays,
        video_refinement=bool(video),
    )
    (output / 'input.json').write_text(json.dumps(info, indent=2, default=lambda v: v.item()))
    print(output, [(round(p['share'], 3), len(p['stops']), p['corrections']) for p in periods], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('venue', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--spans', required=True, type=json.loads)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    prepare(args.artifacts, args.venue, args.spans, args.output, args.video)
