"""Offline bridge test on non-overlapping blocks for each mask length."""

import argparse
import csv
from pathlib import Path

import numpy as np
from ball_bridge import bridge
from ball_flight import RADIUS, norm, project
from ball_modes import court
from ball_modes_eval import evidence
from kit_motion import read


def masked(cam, uv, fps, ms):
    n = len(uv)
    visible = np.isfinite(uv).all(1)
    count = round(ms * fps / 1000)
    a = 1
    while a + count + 1 < n:
        b = a + count
        hidden = np.flatnonzero(visible[a:b]) + a
        if (
            visible[a - 1]
            and visible[b]
            and len(hidden) >= max(2, count // 2)
            and visible[max(0, a - 9) : a].sum() >= 3
            and visible[b : b + 9].sum() >= 3
        ):
            result = bridge(cam[:a].copy(), uv[:a].copy(), cam[b:].copy(), uv[b:].copy(), fps, count)
            if result is not None:
                proposal, kind, support = result
                end = court(cam[[a - 1, b]], uv[[a - 1, b]])
                base = np.linspace(end[0], end[1], count + 2)[1:-1]
                base = np.c_[base, np.full(count, RADIUS)]
                for pos in hidden:
                    ref = uv[pos]
                    err = [norm(project(cam[pos], q[pos - a]) - ref) for q in (base, proposal)]
                    yield dict(ms=ms, a=a, b=b, frame=pos, model=kind, confidence=support, line=err[0], bridge=err[1])
                a = b + 1
                continue
        a += 1


def run(local, archive, out):
    records = []
    for k, (_, fps, _) in read(local / 'shadow57/index.json').items():
        _, cam, uv = evidence(local, archive, k)
        for ms in (200, 400, 600, 800):
            records.extend(dict(scene=k, **row) for row in masked(cam, uv, fps, ms))
    with out.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    for ms in (200, 400, 600, 800):
        r = [row for row in records if row['ms'] == ms]
        print(
            ms,
            len(r),
            len({(row['scene'], row['a']) for row in r}),
            np.percentile([[row['line'], row['bridge']] for row in r], [50, 90], axis=0).round(2).tolist(),
            sum(row['model'] != 'line' for row in r),
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'archive', 'out'):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
