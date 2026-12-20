"""One-to-one rescoring of previously unmatched references on synthetic video windows."""

import json

import pytest
from scripts import possession_viewer
from scripts.miss_audit import CAUSES, OUTCOMES, counts, diagnose, reproduce, validate
from scripts.tactical_review import evaluate


def original(n='1'):
    return dict(match='reservoir', reference=n, side='home', ref_start='20', ref_end='25')


def answer(n='1', **edits):
    return dict(
        dict(
            original(n),
            label_issue='',
            verdict='real',
            cause='restart',
            live_start='18',
            live_end='22',
            note='Ввод </script> с линии',
        ),
        **edits,
    )


def event(k, a, b, side='home'):
    return dict(id=k, start=a, end=b, side=side, result='', route='')


@pytest.mark.parametrize(
    'bad',
    [
        [],
        [answer(), answer()],
        [answer('2')],
        [answer(side='away')],
        [answer(ref_end='26')],
        [answer(verdict='false')],
        [answer(cause='label', verdict='false')],
        [answer(cause='new')],
        [answer(note='  ')],
        [answer(label_issue='dead')],
        [answer(live_start='', live_end='', verdict='false', cause='label', label_issue='invalid')],
        [answer(live_start='NaN')],
        [answer(live_end='inf')],
        [answer(live_start='23')],
        [answer(live_end='1900')],
        [answer(spurious='x')],
    ],
)
def test_reject_stale_queue_and_bad_video_evidence(bad):
    with pytest.raises(ValueError):
        validate([original()], bad)


def test_partial_or_disputed_video_is_never_an_extra_match():
    rows = validate(
        [original(i) for i in '123'],
        [
            answer('1', live_end=''),
            answer('2', live_start='', live_end='', verdict='false', cause='label', label_issue='split'),
            answer('3', live_start='', live_end='', verdict='unsure', cause='uncertain'),
        ],
    )
    diagnose(rows, [event('x', 18, 22)], {'x': 'FP'}, [])
    assert [r['status'] for r in rows] == ['untimed', 'label', 'uncertain']
    assert all(r['v11_id'] is None for r in rows)
    assert counts(rows)['matched'] == counts(rows)['unmatched'] == 0


def test_v11_pairs_are_reserved_and_new_pairs_are_unique():
    rows = validate(
        [original(i) for i in '123'],
        [answer('1'), answer('2', live_start='22', live_end='26'), answer('3', live_start='26', live_end='30')],
    )
    diagnose(rows, [event('prior', 18, 22), event('one', 22, 30)], {'prior': 'TP', 'one': 'review'}, [])
    assert rows[0]['status'] == 'occupied' and rows[0]['best_status'] == 'TP'
    assert sorted(r['status'] for r in rows[1:]) == ['occupied', 'offset']
    assert counts(rows)['from_review'] == 1
    assert counts(rows)['from_fp'] == 0
    assert sum(bool(r['v11_id']) for r in rows) == 1


@pytest.mark.parametrize(
    ('a', 'b', 'side', 'status', 'sensitive'),
    [
        (17.5, 22.5, 'home', 'accurate', 0),
        (18.0, 19.6, 'home', 'offset', 1),
        (18.0, 19.59, 'home', 'partial', 1),
        (18.0, 18.5, 'home', 'partial', 0),
        (18, 22, 'away', 'absent', ''),
        (22, 25, 'home', 'absent', ''),
    ],
)
def test_iou_boundaries_and_same_side_only(a, b, side, status, sensitive):
    rows = validate([original()], [answer()])
    diagnose(rows, [event('x', a, b, side)], {'x': 'FP'}, [(18, 19.5), (19, 20)])
    assert rows[0]['status'] == status and rows[0]['sensitive'] == sensitive
    assert rows[0]['live_pause'] == 0.5
    assert rows[0]['focus_start'] == 18 and rows[0]['focus_end'] == 25
    assert counts(rows)['from_fp'] == int(status in ('accurate', 'offset'))


def test_reproduce_original_predicted_and_uncertain_ids():
    refs = [
        dict(id='1', start=18, end=22, result='', side='home', quality='ok'),
        dict(id='2', start=30, end=32, result='', side='home', quality='unsure'),
    ]
    events = [event('a', 18, 22), event('b', 24, 28), event('c', 30, 32)]
    details = [dict(row, match='reservoir') for row in evaluate(refs, events, 'home', 'possession')[1]]
    assert reproduce(details, refs, events, 'reservoir') == {'a': 'TP', 'b': 'FP', 'c': 'review'}
    events[1]['start'] = 23
    with pytest.raises(ValueError, match='reproduce'):
        reproduce(details, refs, events, 'reservoir')


def test_miss_viewer_shows_new_outcomes_safely(monkeypatch, tmp_path):
    monkeypatch.setattr(possession_viewer, '_videos', lambda *_: {'reservoir': dict(name='Игра', video='../a.mp4')})
    rows = validate([original()], [answer()])
    diagnose(rows, [event('a', 18.1, 22.2)], {'a': 'FP'}, [])
    possession_viewer.write_miss_viewer(tmp_path, tmp_path, rows, CAUSES, outcomes=OUTCOMES)
    html = (tmp_path / 'misses.html').read_text(encoding='utf-8')
    data = json.loads(html.split(' id="data">', 1)[1].split('</script>', 1)[0])
    assert 'Ввод </script>' not in html and 'Проверка пропусков v11' in html
    assert 'Седьмая версия<select' not in html and 'timed_matches.csv' in html
    assert data['outcomes'] == OUTCOMES and data['rows'][0]['status'] == 'accurate'


def test_same_video_span_cannot_be_counted_as_two_possessions():
    rows = validate([original('1'), original('2')], [answer('1'), answer('2')])
    with pytest.raises(ValueError, match='Overlapping'):
        diagnose(rows, [], {}, [])
