"""Synthetic audit rows for the paired local video viewers."""

import json

import polars as pl
import pytest
from scripts import possession_viewer
from scripts.tactical_review import write_csv


def _page(path):
    html = path.read_text(encoding='utf-8')
    return html, json.loads(html.split(' id="data">', 1)[1].split('</script>', 1)[0])


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        possession_viewer, '_videos', lambda rows, dest: {'game': dict(name='Игра', video='../sample.mp4')}
    )
    return tmp_path / 'cache'


def test_changes_show_both_times_and_keep_focus_separate(tmp_path, cache):
    row = dict(
        match='game',
        team='Белые',
        category='boundary',
        start='1.02',
        end='7.05',
        before_start='1.02',
        before_end='4.23',
        focus_start='4.23',
        focus_end='7.05',
        note='Пас </script> с линии',
    )
    write_csv(tmp_path / 'verified.csv', [row])
    possession_viewer.write_viewer(tmp_path, cache, previous=tmp_path / 'old', v7=True, v8=True, v9=True)
    html, data = _page(tmp_path / 'index.html')
    assert data['versions'] == ['v8', 'v9'] and data['rows'] == [row]
    assert 'восьмой версии' in html and 'Пас </script>' not in html
    assert 'href="edges.html"' in html and 'href="audit.csv"' in html
    assert 'row.before_start, row.before_end' in html and 'seek(0, false, time)' in html


@pytest.mark.parametrize(
    'v9,v10,v11,versions',
    [
        (False, False, False, ['v7', 'v8']),
        (True, False, False, ['v8', 'v9']),
        (True, True, False, ['v9', 'v10']),
        (True, True, True, ['v10', 'v11']),
    ],
)
def test_edge_status_uses_current_audit_independently_of_video_and_new_matches(tmp_path, cache, v9, v10, v11, versions):
    row = dict(
        match='game',
        team='Белые',
        kind='kick_in',
        ref_start='2',
        ref_end='5',
        live_start='',
        live_end='4',
        complete='0',
        fixed='0',
    )
    if v9:
        row.update({versions[0] + '_tp': '0', versions[1] + '_tp': '1'})
    complete = dict(row, live_start='1.2', complete='1', **{versions[0] + '_id': 'old', versions[1] + '_id': 'new'})
    if v9:
        complete.update({versions[0] + '_tp': '1', versions[1] + '_tp': '0'})
    possession_viewer.write_edge_viewer(tmp_path, cache, [row, complete], v9=v9, v10=v10, v11=v11)
    html, data = _page(tmp_path / 'edges.html')
    assert data['versions'] == versions and ' и '.join(versions) in html
    hidden, visible = data['rows']
    assert hidden['status'] == ('TP' if v9 else 'FN')
    assert hidden['verdict'] == 'unsure' and hidden['focus_start'] == '2'
    assert visible['status'] == 'FN' and visible['focus_start'] == '1.2'
    if v9:
        assert 'href="index.html"' in html
    assert ('href="gaps.csv"' in html) == (v9 and not v10)


def test_v10_merged_intervals_have_individual_times_and_optional_overlay(tmp_path, cache, monkeypatch):
    monkeypatch.setitem(possession_viewer.TEAMS, 'game', ('Белые', 'Синие'))
    (cache / 'game').mkdir(parents=True)
    (cache / 'game' / 'input.json').write_text(json.dumps(dict(length=40, width=20)))
    pl.DataFrame(
        dict(ts=[1.0, 7.0, 20.0], x_m=[3.0] * 3, y_m=[5.0] * 3, interpolated=[False, True, False])
    ).write_parquet(cache / 'game' / 'control.parquet')
    (tmp_path / 'game').mkdir()
    write_csv(tmp_path / 'game' / 'flights.csv', [dict(id='new', ts=29, u=14, v=27, estimated=0)])
    row = dict(
        match='game',
        case_id='game-1',
        side='home',
        team='Белые',
        category='boundary',
        start=1,
        end=21,
        before_start=1,
        before_end=8,
        focus_start=8,
        focus_end=9,
        old_ids='1 2 3',
        method='protected_ball',
    )
    write_csv(
        tmp_path / 'verified.csv',
        [
            row,
            dict(
                row,
                case_id='game-new',
                start=29,
                end=30,
                focus_start=29,
                focus_end=30,
                before_start='',
                before_end='',
                old_ids='',
            ),
        ],
    )
    write_csv(
        tmp_path / 'lineage.csv',
        [
            dict(match='game', new_id='1', old_start=a, old_end=b, old_side=side)
            for a, b, side in [(9, 21, 'home'), (8, 9, 'away'), (1, 8, 'home')]
        ],
    )
    possession_viewer.write_viewer(
        tmp_path, cache, live=True, duels=True, previous=tmp_path / 'old', v7=True, v8=True, v9=True, v10=True
    )
    html, data = _page(tmp_path / 'index.html')
    assert data['versions'] == ['v9', 'v10']
    assert 'девятой версии' in html and 'v9 и v10' in html
    assert all(link not in html for link in ['trajectories.csv', 'gaps.csv', 'camera_validation.csv'])
    assert 'id="pitch"' in html and "el('flightTools').hidden = !row.flight?.length" in html
    merged, new = data['rows']
    assert merged['flight'] == [] and new['flight'] == [[29, 14, 27, 0]]
    assert [point[0] for point in merged['points']] == [1, 20]
    assert (merged['start'], merged['end']) == ('1', '21')
    assert [(s['team'], s['start'], s['end']) for s in merged['originals']] == [
        ('Белые', 1, 8),
        ('Синие', 8, 9),
        ('Белые', 9, 21),
    ]
    assert "protected_ball:'Продолжение борьбы'" in html and "early_tackle:'Отбор до смены трека'" in html


@pytest.mark.parametrize('with_lineage', [True, False])
def test_v11_shows_split_context_without_assigning_parent_twice(tmp_path, cache, monkeypatch, with_lineage):
    monkeypatch.setitem(possession_viewer.TEAMS, 'game', ('Белые', 'Синие'))
    previous = tmp_path / 'old'
    row = dict(
        match='game',
        case_id='game-split',
        category='new',
        team='Синие',
        method='touchline_restart',
        start=7,
        end=12,
        before_start='',
        before_end='',
        old_ids='',
        focus_start=7,
        focus_end=7.8,
    )
    write_csv(tmp_path / 'verified.csv', [row, dict(row, case_id='game-new', method='kick_in')])
    (tmp_path / 'game').mkdir()
    (tmp_path / 'game/episodes.json').write_text(json.dumps([dict(id='split', split_from='parent'), dict(id='new')]))
    if with_lineage:
        write_csv(
            tmp_path / 'lineage.csv',
            [dict(match='game', new_id='first', old_id='parent', old_start=2, old_end=14, old_side='home')],
        )
    else:
        (previous / 'game').mkdir(parents=True)
        (previous / 'game/contacts.json').write_text(json.dumps([dict(id='parent', start=2, end=14, side='home')]))
    possession_viewer.write_viewer(tmp_path, cache, previous=previous, v10=True, v11=True)
    html, data = _page(tmp_path / 'index.html')
    assert data['versions'] == ['v10', 'v11'] and 'v10 и v11' in html and 'десятой версии' in html
    split, new = data['rows']
    assert split['split_from'] == 'parent' and split['old_ids'] == split['before_start'] == ''
    assert split['originals'] == [dict(team='Белые', start=2, end=14)]
    assert (split['windowStart'], split['windowEnd']) == (2, 14)
    assert 'originals' not in new and (new['windowStart'], new['windowEnd']) == (7, 12)
    assert 'До разделения' in html and 'href="edges.html"' in html and "shot_replay:'Повтор удара'" in html
    for method in (
        'keeper_release high_catch touchline_exit touchline_return touchline_restart shot_exit shot_save '
        'shot_block shot_rebound shot_flight kick_in'
    ).split():
        assert f"{method}:'" in html
