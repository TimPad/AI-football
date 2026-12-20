"""Synthetic paired audits and local playback data for the v6 miss cohort."""

import json
import re

import polars as pl
import pytest
from scripts import missed_review, possession_viewer
from scripts.missed_review import diagnose, read_csv, report, write_csv


def _sample():
    queue = [
        dict(
            match='reservoir',
            reference='1',
            side='home',
            ref_start='5.0',
            ref_end='7.0',
            team='ВШЭ Ю',
            v6='',
            stop='0.5',
            replay='0',
            direct='20',
            max_gap='0.4',
            contacts='',
        ),
        dict(
            match='rehab',
            reference='1',
            side='away',
            ref_start='3',
            ref_end='4',
            team='ВШЭ Ю',
            v6='a3.1-3.4',
            stop='0',
            replay='0',
            direct='10',
            max_gap='0.2',
            contacts='',
        ),
    ]
    baseline = [
        dict(r, kind='possession', status='FN', change='', predicted='', pred_start='', pred_end='', score='')
        for r in queue
    ]
    current = [
        dict(baseline[0], status='TP', change='fixed', predicted='1-005', pred_start='5', pred_end='7', score='1'),
        baseline[1].copy(),
    ]
    checks = [
        dict(queue[0], verdict='real', cause='restart', note='Ввод </script> с линии'),
        dict(queue[1], verdict='false', cause='label', note='Уже был аут'),
    ]
    return queue, checks, baseline, current


def _page(path):
    html = path.read_text(encoding='utf-8')
    ids = re.findall(' id="([^"]+)"', html)
    assert len(set(ids)) == len(ids)
    data = json.loads(html.split(' id="data">', 1)[1].split('</script>', 1)[0])
    return html, data


def test_paired_report_uses_original_references_and_relative_media(monkeypatch, tmp_path):
    queue, checks, baseline, current = _sample()
    old, cache = tmp_path / 'old', tmp_path / 'cache'
    old.mkdir()
    cache.mkdir()
    write_csv(old / 'audit.csv', baseline)
    write_csv(tmp_path / 'audit.csv', current + [dict(current[0], kind='keeper'), dict(current[0], status='review')])
    write_csv(tmp_path / 'queue.csv', queue)
    for check in checks:
        write_csv(tmp_path / f'{check["match"]}-fn.csv', [check])
    monkeypatch.setattr(
        possession_viewer,
        '_videos',
        lambda rows, dest: {r['match']: dict(name='Игра', video='../game.mp4') for r in rows},
    )
    report(old, cache, tmp_path)
    rows = read_csv(tmp_path / 'diagnosis.csv')
    assert [(r['match'], r['status'], r['verdict']) for r in rows] == [
        ('reservoir', 'TP', 'real'),
        ('rehab', 'FN', 'false'),
    ]
    totals = read_csv(tmp_path / 'causes.csv')
    assert {r['cause']: (r['fixed'], r['remaining']) for r in totals} == {'restart': ('1', '0'), 'label': ('0', '1')}
    page, data = _page(tmp_path / 'misses.html')
    assert data['rows'] == rows and data['matches']['rehab']['video'] == '../game.mp4'
    assert '<select id="status"' in page and '<select id="cause"' in page
    assert data['missCauses'] == missed_review.CAUSES
    assert 'Ввод </script>' not in page


@pytest.mark.parametrize('which', [0, 1, 2, 3])
def test_rejects_repeated_or_missing_rows(which):
    args = _sample()
    args[which].append(args[which][0])
    with pytest.raises(ValueError, match='repeated'):
        diagnose(*args)
    args[which].clear()
    with pytest.raises(ValueError):
        diagnose(*args)


@pytest.mark.parametrize(
    ('which', 'edits'),
    [
        (1, dict(side='away')),
        (1, dict(ref_end='7.1')),
        (1, dict(cause='label')),
        (1, dict(note='  ')),
        (1, dict(verdict='false')),
        (1, dict(cause='unknown')),
        (3, dict(change='')),
        (3, dict(predicted='')),
        (3, dict(ref_start='5.5')),
        (0, dict(team='Wrong')),
    ],
)
def test_rejects_stale_or_contradictory_evidence(which, edits):
    args = _sample()
    args[which][0].update(edits)
    with pytest.raises(ValueError):
        diagnose(*args)


def test_changes_viewer_needs_no_v6_trajectory(monkeypatch, tmp_path):
    cache = tmp_path / 'cache'
    folder = cache / 'reservoir'
    folder.mkdir(parents=True)
    (folder / 'input.json').write_text('{"length":40,"width":20}')
    pl.DataFrame(dict(ts=[5.0, 5.1], x_m=[1.0, 2.0], y_m=[3.0, 4.0], interpolated=[False, True])).write_parquet(
        folder / 'control.parquet'
    )
    write_csv(tmp_path / 'verified.csv', [dict(match='reservoir', start=5, end=7, focus_start=5, focus_end=6)])
    monkeypatch.setattr(
        possession_viewer, '_videos', lambda rows, dest: {'reservoir': dict(name='Игра', video='../game.mp4')}
    )
    possession_viewer.write_viewer(tmp_path, cache, live=True, duels=True, previous=tmp_path / 'old', v7=True)
    page, data = _page(tmp_path / 'index.html')
    assert data['rows'][0]['points'] == [[5, 1, 3, 0]]
    assert 'misses.html' in page and 'шестой версии' in page and 'function plot()' in page


def test_rejects_reuse_of_same_prediction_for_two_video_intervals():
    queue, checks, baseline, current = _sample()
    baseline.append(dict(baseline[0], reference='2', status='TP', predicted='1-005', pred_start='5', pred_end='7'))
    current.append(baseline[-1])
    with pytest.raises(ValueError, match='repeated prediction'):
        diagnose(queue, checks, baseline, current)


def test_initial_and_second_video_reviews_have_distinct_fields():
    rows = diagnose(*_sample())
    case = dict(
        match='reservoir',
        case_id='reservoir-1-005',
        change='fixed',
        side='home',
        start=5,
        end=7,
        method='incoming_pass',
        verdict='real',
        extent='partial',
        note='Начало на секунду позже ввода.',
    )
    missed_review.attach_changes(rows, [case])
    assert rows[0]['note'] != rows[0]['change_note'] == case['note']
    assert rows[0]['extent'] == 'partial' and not rows[1]['extent']
    for stale in (
        [],
        [case, case],
        [dict(case, side='away')],
        [dict(case, start=4)],
        [dict(case, case_id='rehab-1-005')],
    ):
        with pytest.raises(ValueError):
            missed_review.attach_changes(rows, stale)
