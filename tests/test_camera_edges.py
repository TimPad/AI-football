import json

import pytest
from scripts.camera_edges import report
from scripts.possession_diagnosis import read_csv
from scripts.tactical_review import TEAMS, WINDOWS, write_csv


@pytest.fixture
def paths(tmp_path):
    baseline, cache, dest = (tmp_path / d for d in ('v8', 'review', 'v9'))
    cache.mkdir()
    edges, audit = [], []
    for i, (match, periods) in enumerate(WINDOWS.items()):
        t = periods[0][0]
        refs, gaps = [], []
        for n in range(22 if i == 3 else 23):
            start = t + 6 * n
            refs.append(dict(start=start, end=start + 3, side='home', quality='ok', result='', press='', keeper=''))
            ref = dict(match=match, reference=n + 2, side='home', ref_start=start, ref_end=start + 3)
            audit.append(dict(ref, kind='possession', status='TP' if n == 1 else 'FN'))
            kick = n < (5 if i == 0 else 4)
            complete = len(edges) < 81
            live = dict(live_start=start, live_end=start + 2 if complete else '')
            row = dict(
                ref,
                **live,
                kind='kick_in' if kick else 'open',
                note='video',
                team=TEAMS[match][0],
                cause='boundary',
                complete=int(complete),
                fixed=int(n == 5),
                v8_id='',
                v8_start='',
                v8_end='',
                v8_iou='',
            )
            if n == 5:
                row.update(v8_id='old', v8_start=start, v8_end=start + 2, v8_iou=1.0)
            edges.append(row)
            if kick:
                gaps.append(
                    dict(
                        match=match, reference=n + 2, side='home', **live, pan=1, occluded=1, offscreen=0, note='camera'
                    )
                )

        write_csv(cache / f'{match}.csv', refs)
        old = [dict(id='old', side='home', start=t + 30, end=t + 32)]
        new = [
            dict(id='new', side='home', start=t, end=t + 5),
            dict(id='wrong', side='away', start=t + 6, end=t + 8),
            dict(id='shift', side='home', start=t + 30, end=t + 32.5),
        ]
        for source, episodes in [(baseline, old), (dest, new)]:
            (source / match).mkdir(parents=True)
            (source / match / 'episodes.json').write_text(json.dumps(episodes))
        write_csv(dest / f'{match}-gaps.csv', gaps)
    write_csv(baseline / 'edges.csv', edges)
    write_csv(dest / 'audit.csv', audit)
    return baseline, cache, dest


def test_reproduction_and_camera_subset(paths):
    summary = report(*paths)[0]
    assert (summary['n'], summary['complete'], summary['common']) == (91, 81, 4)
    assert (summary['v8_matched'], summary['v9_matched']) == (4, 8)
    assert summary['v9_end_mae'] == 0.5 and summary['v8_end_mae'] == 0
    assert summary['fixed'] == summary['lost'] == 4
    gaps = read_csv(paths[2] / 'gaps.csv')
    assert len(gaps) == 17 and sum(int(r['recovered']) for r in gaps) == 4
    # Original audit and timed video windows can disagree. IoU 0.40 is included.
    assert gaps[0]['v9_iou'] == '0.4' and gaps[0]['v9_tp'] == '0'
    assert gaps[1]['v9_id'] == '' and gaps[1]['fixed'] == '1'
    assert gaps[0]['pan'] == gaps[0]['occluded'] == '1'
    assert gaps[0]['note'] == 'video' and gaps[0]['gap_note'] == 'camera'


@pytest.mark.parametrize('which', ['edges.csv', 'audit.csv', 'jwh-gaps.csv'])
@pytest.mark.parametrize('duplicate', [True, False])
def test_rejects_bad_coverage(paths, which, duplicate):
    path = (paths[0] if which == 'edges.csv' else paths[2]) / which
    rows = read_csv(path)
    write_csv(path, [rows[1], *rows[1:]] if duplicate else rows[1:])
    with pytest.raises(ValueError):
        report(*paths)


@pytest.mark.parametrize(
    ('field', 'value'), [('side', 'away'), ('live_start', '42'), ('occluded', '2'), ('note', '  ')]
)
def test_rejects_camera_drift(paths, field, value):
    path = paths[2] / 'rehab-gaps.csv'
    rows = read_csv(path)
    rows[0][field] = value
    write_csv(path, rows)
    with pytest.raises(ValueError):
        report(*paths)


def test_checks_old_assignments(paths):
    path = paths[0] / 'edges.csv'
    rows = read_csv(path)
    rows[5]['v8_id'] = 'moved'
    write_csv(path, rows)
    with pytest.raises(ValueError, match='reproduce'):
        report(*paths)
