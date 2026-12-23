"""V17 read-only replay on private mask observations, without any organizer access."""

import json
from pathlib import Path

from policy import decide
from separation import bget, separation, strict


def supported_before(z, seq):
    i = str(z['source'])
    return any(
        seq[int(k)]['t'] <= -0.50
        and row.get(i, 0) >= 0.55
        and row[i] > max((s for j, s in row.items() if j != i), default=0) + 0.10
        for k, row in z['back'].items()
    )


def association(e, z, *, locked):
    seq = e['frames']
    q = decide(z, seq)
    i = q['target']
    j = q['continuation']
    cycle = q['proposed'] and not locked
    separated = cycle and strict(z, seq)
    known = supported_before(z, seq)
    accept = separated and known
    stamps = separation(z, seq) if separated else []
    # Trigger on a pair of successive separated boxes. Never return to the
    # source after the handoff. Withhold the sample if the mask loses support.
    start = next((x for x, y in zip(stamps, stamps[1:]) if 0.06 <= y - x <= 0.21), None)
    assert (start is not None) == separated
    use = [
        k
        for k, a in enumerate(seq)
        if start is not None and start <= a['t'] <= 1.05 and z['forward'].get(str(k), {}).get(str(j), 0) >= 0.55
    ]
    trace = []
    for k, a in enumerate(seq):
        old = i if bget(a, i) else None
        if a['t'] > 1.05:
            continue
        new = old if start is None or a['t'] < start else (j if k in use else None)
        b = bget(a, new)
        xy = [round(v + d, 2) for v, d in zip(b[1:5], [e['x'], e['y']] * 2, strict=True)] if b else None
        trace.append(
            dict(
                time=a['t'],
                original=old,
                provisional=new,
                selected=new if accept else old,
                selected_box=xy if accept else None,
            )
        )
    if accept:
        assert i != j and len(use) >= 2
    return dict(
        id=e['id'],
        source=i,
        candidate=j,
        forward=q['forward'] and not locked,
        cycle=cycle,
        separated=separated,
        known=known,
        start=start,
        accept=accept,
        frames=trace,
        changed_samples=len(use) if accept else 0,
    )


if __name__ == '__main__':
    events = json.loads(Path('kit/updated.json').read_text())
    locks = json.loads(Path('locks.json').read_text())
    results = Path('downloaded/results')
    decisions = []
    for event in events:
        k = event['id']
        if not isinstance(locks.get(k), bool):
            raise ValueError('Missing protection flag')
        obs = json.loads((results / f'{k}.json').read_text())
        if obs['source'] != event['target']:
            raise ValueError('Wrong source')
        decisions.append(association(event, obs, locked=locks[k]))
    with Path('preview.json').open('x') as out:
        json.dump(decisions, out)
    print(len(decisions), sum(d['accept'] for d in decisions))
