"""Decode only source images whose timestamps match the fitted clip."""

import json
from fractions import Fraction

from replay_clock import matched


def raw_path(root, key):
    if key == '209':
        return root / 'sixth10/alternate/window.mp4'
    tag = {'20': 'jwh', 'aa': '19200', 'd6': 'from480', 'f7': 'shaurlyandia', 'd7': 'markhur'}[key[:2]]
    (path,) = (root.parents[1] / 'data/raw').glob('hse*' + tag + '.mp4')
    return path


def source_frames(root, key, data, first, last):
    times = [f['t'] for f in json.loads((root / 'flight-impacts/raw' / f'{key}.json').read_bytes())['frames']]
    target = times[first : last + 1]
    if len(target) != last - first + 1:
        raise ValueError(f'Truncated clip {key}')
    for i, (start, base, _, frame) in enumerate(matched(raw_path(root, key), target), first):
        if frame.pts != data['meta'][i]['pts'] or base != Fraction(*data['base']) or start != data['origin']:
            raise ValueError(f'Clock changed at {key} {i}')
        yield i, frame
