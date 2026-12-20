import json

import pytest
from scripts.camera_edges import report as camera_report
from scripts.contest_edges import report
from scripts.possession_diagnosis import read_csv
from scripts.tactical_review import WINDOWS, write_csv

from test_camera_edges import paths  # noqa: F401


@pytest.fixture
def comparison(paths, tmp_path):
    _, cache, baseline = paths
    camera_report(*paths)
    rows = read_csv(baseline / 'edges.csv')
    # The camera fixture has only the 17 missed kick-ins. Add eight other complete windows.
    for row in [r for r in rows if r['complete'] == '1' and r['kind'] == 'open'][:8]:
        row['kind'] = 'kick_in'
    write_csv(baseline / 'edges.csv', rows)

    dest = tmp_path / 'v10'
    for match in WINDOWS:
        episodes = json.loads((baseline / match / 'episodes.json').read_text())
        episodes[0]['end'] = episodes[0]['start'] + 2.5
        (dest / match).mkdir(parents=True)
        (dest / match / 'episodes.json').write_text(json.dumps(episodes))
    audit = read_csv(baseline / 'audit.csv')
    audit[1]['status'] = 'FN'
    audit[2]['status'] = 'TP'
    write_csv(dest / 'audit.csv', audit)
    return baseline, cache, dest


def test_score_frozen_windows_without_reusing_previous_deltas(comparison):
    scores = {r['kind']: r for r in report(*comparison)}
    total = scores['all']
    assert (total['n'], total['complete'], scores['kick_in']['complete']) == (91, 81, 25)
    assert total['v9_matched'] == total['v10_matched'] == total['common'] == 8
    assert total['v9_within_05'] == 4 and total['v10_within_05'] == 8
    assert total['fixed'] == total['lost'] == 1
    rows = read_csv(comparison[2] / 'edges.csv')
    assert rows[0]['v9_iou'] == '0.4' and rows[0]['v10_iou'] == '0.8'
    assert rows[1]['v9_tp'] == rows[1]['lost'] == '1'
    assert rows[2]['v10_tp'] == rows[2]['fixed'] == '1' and rows[2]['v10_id'] == ''
    assert rows[5]['v9_tp'] == rows[5]['v10_tp'] == rows[5]['lost'] == '0'
    assert read_csv(comparison[2] / 'edge_summary.csv')[0]['v10_within_05'] == '8'


@pytest.mark.parametrize(
    ('field', 'value', 'error'),
    [('v9_id', 'changed', 'v9 assignment'), ('v9_tp', '1', 'v9 audit'), ('kind', 'open', '25 complete')],
)
def test_rejects_v9_drift(comparison, field, value, error):
    path = comparison[0] / 'edges.csv'
    rows = read_csv(path)
    rows[0][field] = value
    write_csv(path, rows)
    with pytest.raises(ValueError, match=error):
        report(*comparison)
    assert not (comparison[2] / 'edges.csv').exists()


def test_v11_scores_split_episode_and_recomputes_frozen_deltas(comparison, tmp_path):
    report(*comparison)
    _, cache, baseline = comparison
    dest = tmp_path / 'v11'
    for match in WINDOWS:
        episodes = json.loads((baseline / match / 'episodes.json').read_text())
        if match == 'rehab':
            start = episodes[0]['start'] + 12
            episodes.append(dict(id='split', side='home', start=start, end=start + 2, split_from='new'))
        (dest / match).mkdir(parents=True)
        (dest / match / 'episodes.json').write_text(json.dumps(episodes))
    audit = read_csv(baseline / 'audit.csv')
    audit[1]['status'] = 'TP'
    write_csv(dest / 'audit.csv', audit)
    scores = report(baseline, cache, dest, v11=True)[0]
    assert (scores['n'], scores['complete'], scores['common']) == (91, 81, 8)
    assert (scores['v10_matched'], scores['v11_matched']) == (8, 9)
    assert (scores['fixed'], scores['lost']) == (1, 0)
    rows = read_csv(dest / 'edges.csv')
    assert rows[1]['v10_tp'] == '0' and rows[1]['v11_tp'] == rows[1]['fixed'] == '1'
    assert rows[2]['v10_id'] == '' and rows[2]['v11_id'] == 'split' and rows[2]['fixed'] == '0'
    assert 'v9_id' not in rows[0] and 'v9_matched' not in scores
    assert read_csv(dest / 'edge_summary.csv')[0]['v11_within_05'] == '9'
