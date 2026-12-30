"""Paired image-space forecast test with timed masks on the archived detections."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ball_flight import RADIUS, norm, project
from ball_modes import court, forecast
from kit_motion import read


def evidence(local, archive, k):
    src = local / 'shadow57'
    data = json.loads((src / f'data/{k}.js').read_bytes()[15:-2])
    cam = np.array(
        [
            np.array(m['K']).reshape(3, 3) @ np.column_stack([np.array(m['R']).reshape(3, 3), m['T']])
            for m in data['meta']
        ]
    )[:, :, [0, 2, 1, 3]]
    raw = read(archive / f'flight-impacts/raw/{k}.json')['frames']
    uv = np.array([r.get('det') or [np.nan, np.nan] for r in raw], float)
    flags = np.array([r['st'] for r in data['frames']])
    uv[flags != 2] = np.nan
    return data, cam, uv


def samples(cam, uv, fps):
    xy = court(cam, uv)
    valid = np.isfinite(xy).all(1)
    for i in range(3, len(uv)):
        if not valid[i - 3 : i + 1].all():
            continue
        past = xy[i - 3 : i + 1]
        v = np.array([-0.3, -0.1, 0.1, 0.3]) @ past
        # The full missing interval is outside the predictor's addressable buffer.
        paths = forecast(cam[: i + 1].copy(), uv[: i + 1].copy(), fps, round(0.8 * fps))
        assert paths
        for ms in (200, 400, 600, 800):
            h = round(fps * ms / 1000)
            end = i + h
            if end >= len(uv) or not valid[end]:
                continue
            base = np.r_[past[-1] + v * h, RADIUS]
            targets = np.stack([base] + [p.x[h - 1] for p in paths])
            err = norm(project(cam[end], targets) - uv[end])
            yield dict(
                frame=i,
                target=end,
                ms=ms,
                four=err[0],
                forecast=err[1],
                mode=paths[0].kind,
                alternatives=len(paths) - 1,
                **{f'px_{j}': v for j, v in enumerate(project(cam[end], targets[:2]).ravel())},
            )


def run(local, archive, out):
    records = []
    for k, (_, fps, _) in read(local / 'shadow57/index.json').items():
        _, cam, uv = evidence(local, archive, k)
        records.extend(dict(scene=k, **row) for row in samples(cam, uv, fps))
    with out.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for ms in (200, 400, 600, 800):
        r = [row for row in records if row['ms'] == ms]
        print(
            ms,
            len(r),
            len({row['scene'] for row in r}),
            np.percentile([[row['four'], row['forecast']] for row in r], [50, 90], axis=0).round(2).tolist(),
            sum(row['mode'] in ('flight', 'bounce') for row in r),
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'archive', 'out'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
