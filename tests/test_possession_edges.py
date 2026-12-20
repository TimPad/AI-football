import json

import pytest
from scripts.possession_diagnosis import read_csv
from scripts.possession_edges import report
from scripts.tactical_review import TEAMS, WINDOWS, write_csv


@pytest.fixture
def paths(tmp_path):
    baseline, cache, dest = (tmp_path / d for d in ['v7', 'review', 'v8'])
    cache.mkdir()
    cases, audit = [], []
    for i, (match, periods) in enumerate(WINDOWS.items()):
        refs, edges = [], []
        for n in range(22 if i == 3 else 23):
            start = periods[0][0] + 5 * n
            ref = dict(match=match, reference=n + 2, side='home', ref_start=start, ref_end=start + 3)
            cases.append(dict(ref, team=TEAMS[match][0], cause='boundary', status='FN'))
            audit.append(dict(ref, kind='possession', status='TP' if n == 0 else 'FN'))
            refs.append(dict(start=start, end=start + 3, side='home', quality='ok', result='', press='', keeper=''))
            edges.append(
                dict(
                    ref,
                    live_start=start + 0.1,
                    live_end='' if n == 2 else start + 2.1,
                    kind='unclear' if n == 2 else 'open',
                    note='synthetic',
                )
            )
        write_csv(cache / f'{match}.csv', refs)
        t = periods[0][0]
        for path, end in [(baseline, 5.1), (dest, 2.6)]:
            (path / match).mkdir(parents=True)
            episodes = [
                dict(id='partial', side='home', start=t + 10.1, end=t + 12.1),
                dict(id='other', side='away', start=t + 5.1, end=t + 7.1),
                dict(id='one', side='home', start=t + 0.1, end=t + end),
            ]
            if path == dest:
                episodes.append(dict(id='two', side='home', start=t + 4.1, end=t + 7.1))
            (path / match / 'episodes.json').write_text(json.dumps(episodes))
        write_csv(dest / f'{match}-edges.csv', edges)
    write_csv(baseline / 'diagnosis.csv', cases)
    write_csv(dest / 'audit.csv', audit)
    return baseline, cache, dest


def test_coverage_and_paired_errors(paths):
    summary = report(*paths)
    total = summary[0]
    assert (total['n'], total['complete'], total['common'], total['fixed']) == (91, 87, 4, 4)
    assert total['v7_matched'] == 4  # exact IoU 0.4, wrong side ignored
    assert total['v8_matched'] == 8
    assert total['v8_coverage'] == pytest.approx(8 / 87, abs=1e-6)
    assert total['v7_within_1'] == 0
    assert total['v8_within_1'] == 8 and total['v8_within_05'] == 4
    assert total['v7_end_mae'] == 3 and total['v8_end_mae'] == 0.5
    assert total['v8_start_mae'] == 0
    assert summary[-1]['kind'] == 'unclear' and summary[-1]['v8_coverage'] is None
    results = read_csv(paths[2] / 'edges.csv')
    assert len(results) == 91 and results[0]['fixed'] == '1'
    assert results[1]['fixed'] == '0' and results[1]['v8_id'] == 'two'
    assert results[2]['v8_start'] == results[2]['v7_iou'] == ''


def test_one_prediction_can_only_match_one_window(paths):
    path = paths[2] / 'rehab-edges.csv'
    rows = read_csv(path)
    rows[1].update(live_start=rows[0]['live_start'], live_end=rows[0]['live_end'])
    write_csv(path, rows)
    assert report(*paths)[0]['v8_matched'] == 7


@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('side', 'away'),
        ('match', 'jwh'),
        ('reference', '3'),
        ('ref_end', '48.0001'),
        ('live_start', 'nan'),
        ('live_start', '48.9'),
        ('kind', 'other'),
        ('note', '  '),
    ],
)
def test_rejects_bad_video_rows(paths, field, value):
    path = paths[2] / 'rehab-edges.csv'
    rows = read_csv(path)
    rows[0][field] = value
    write_csv(path, rows)
    with pytest.raises(ValueError):
        report(*paths)


@pytest.mark.parametrize('which', ['diagnosis', 'audit', 'edges'])
def test_rejects_missing_case(paths, which):
    path = {
        'diagnosis': paths[0] / 'diagnosis.csv',
        'audit': paths[2] / 'audit.csv',
        'edges': paths[2] / 'rehab-edges.csv',
    }[which]
    write_csv(path, read_csv(path)[1:])
    with pytest.raises(ValueError):
        report(*paths)
