"""Synthetic events.json packages. No video, models or service dependencies."""

import json

import pytest

from aifootball.analytics.exchange import ExchangeError, Limits, validate_events, validate_result
from test_analysis_exchange import events_doc, result_v3, result_zip

INDEX = {
    1: dict(team='A', intervals=[[0, 20], [30, 60]]),
    2: dict(team='A', intervals=[[5, 60]]),
    3: dict(team='B', intervals=[[0, 60]]),
}


def validate(doc, limits=None):
    return validate_events(doc, INDEX, dict(length_m=40, width_m=20), 60, limits or Limits())


@pytest.fixture
def doc():
    save = dict(
        kind='save',
        period=1,
        team='A',
        start_ms=10000,
        end_ms=10000,
        track_id=None,
        evidence='lineblock',
        excluded=False,
        direction='right',
        sequence=None,
        start_xy=None,
        end_xy=None,
        recipient_track_id=None,
        opponent_track_id=None,
        opponent_ms=None,
        success=None,
        on_target=None,
        confidence=None,
    )
    recovery = dict(
        model_sha256=None,
        zones=[dict(period=1, team='A', track_id=1, frames=50, near=44)],
        saves=[dict(period=1, team='A', track_id=1, at_ms=10000)],
        goals=[
            dict(
                period=1,
                team='A',
                plate='left',
                board_ms=55000,
                track_id=2,
                at_ms=50000,
                evidence='flight',
                assist_track_id=1,
                assist_ms=47000,
            ),
        ],
    )
    return json.loads(events_doc()) | dict(ledger=[save], recovery=recovery)


def test_recovery_is_optional_and_requires_ledger(doc):
    doc['recovery']['saves'] = []
    doc['ledger'] = []
    assert validate(doc) == doc
    with pytest.raises(ExchangeError):
        validate({k: v for k, v in doc.items() if k != 'ledger'})
    doc.pop('recovery')
    assert validate(doc) == doc
    doc.pop('ledger')
    assert validate(doc) == doc


def test_recovery_fields_are_exact(doc):
    original = doc['recovery']
    for bad in (None, {}, dict(original, extra=0), {k: v for k, v in original.items() if k != 'model_sha256'}):
        with pytest.raises(ExchangeError):
            validate(dict(doc, recovery=bad))


def test_recovery_duplicate_keys_exclude_measurements_and_candidate_tracks(doc):
    recovery = doc['recovery']
    for section, change in (
        ('zones', dict(near=0)),
        ('saves', dict(track_id=2)),
        ('goals', dict(track_id=1, at_ms=51000, assist_track_id=None, assist_ms=None)),
    ):
        rows = recovery[section]
        rows.append(dict(rows[0], **change))
        with pytest.raises(ExchangeError):
            validate(doc)
        rows.pop()


def test_archive_accepts_two_teams_for_one_scoreboard_marker(doc):
    recovery = doc['recovery']
    recovery['model_sha256'] = '09af' * 16
    goal = recovery['goals'][0]
    goal.update(period=2, at_ms=175000, board_ms=180000, assist_track_id=None, assist_ms=None)
    recovery['goals'].append(dict(goal, track_id=3, team='B', evidence='redirect'))
    with pytest.raises(ExchangeError, match='на табло'):
        validate_result(result_v3(json.dumps(doc).encode()))

    def attach_board(manifest, report, tracks, checks):
        manifest['contract_version'] = '3'
        report['scoreboard'] = dict(
            source='broadcast',
            overlay='test',
            final=dict(left=1, right=0),
            goals=[dict(side='left', period=2, t_s=180.0, elapsed_s=20.0)],
        )

    package = result_zip(mutate=attach_board, extras={'events.json': json.dumps(doc).encode()})
    assert validate_result(package).events == doc


@pytest.mark.parametrize('method', ['flight', 'shot', 'keeper', 'redirect'])
def test_goal_methods_and_absent_assist(doc, method):
    doc['recovery']['goals'][0].update(evidence=method, assist_ms=None, assist_track_id=None)
    assert validate(doc) == doc


@pytest.mark.parametrize('bad', [False, 'ab', 'g' * 64, 'A' * 64, 0])
def test_recovery_model_hash(doc, bad):
    doc['recovery']['model_sha256'] = bad
    with pytest.raises(ExchangeError):
        validate(doc)


@pytest.mark.parametrize('section', ['zones', 'saves', 'goals'])
def test_recovery_sections_are_required_lists_with_unique_records(doc, section):
    recovery = doc['recovery']
    row = recovery.pop(section)[0]
    with pytest.raises(ExchangeError):
        validate(doc)
    for bad in (None, {}, [None], [row, row], [dict(row, extra=None)]):
        recovery[section] = bad
        with pytest.raises(ExchangeError):
            validate(doc)
    recovery[section] = [row, dict(row, period=2)]
    doc['events'] = []
    with pytest.raises(ExchangeError, match='список recovery'):
        validate(doc, Limits(events=1))


@pytest.mark.parametrize(
    'bad',
    [
        dict(period=False),
        dict(period=0),
        dict(period=101),
        dict(period=1.0),
        dict(team='B'),
        dict(team='unknown'),
        dict(track_id=True),
        dict(track_id=1.0),
        dict(track_id=9),
        dict(frames=True),
        dict(near=False),
        dict(near=1.5),
        dict(near=-1),
        dict(near=51),
        dict(frames=-1),
    ],
)
def test_invalid_zone(doc, bad):
    doc['recovery']['zones'][0].update(bad)
    with pytest.raises(ExchangeError):
        validate(doc)


@pytest.mark.parametrize(
    'bad',
    [
        dict(track_id=True),
        dict(track_id=3),
        dict(track_id=99),
        dict(assist_track_id=2),
        dict(assist_track_id=3),
        dict(assist_track_id=True),
        dict(assist_ms=True),
        dict(assist_track_id=None),
        dict(assist_ms=None),
        dict(assist_ms=50000),
        dict(assist_ms=51000),
        dict(assist_ms=25000),
        dict(assist_ms=-1),
        dict(at_ms=25000, track_id=1, assist_track_id=None, assist_ms=None),
        dict(at_ms=-1),
        dict(at_ms=True),
        dict(at_ms=None),
        dict(at_ms=61000),
        dict(board_ms=60002),
        dict(board_ms=-1),
        dict(board_ms=False),
        dict(period=True),
        dict(period=0),
        dict(plate='home'),
        dict(team='B'),
        dict(evidence='guess'),
    ],
)
def test_invalid_goal(doc, bad):
    doc['recovery']['goals'][0].update(bad)
    with pytest.raises(ExchangeError):
        validate(doc)


@pytest.mark.parametrize(
    'ledger_change,save_change',
    [
        (dict(track_id=1), {}),
        (dict(excluded=True), {}),
        (dict(team='B'), {}),
        (dict(period=2), {}),
        (dict(kind='shot', evidence='held'), {}),
        ({}, dict(at_ms=9999)),
        ({}, dict(track_id=3)),
        ({}, dict(track_id=True)),
        ({}, dict(at_ms=10000.0)),
        ({}, dict(period=True)),
        (dict(start_ms=25000, end_ms=25000), dict(at_ms=25000)),
    ],
)
def test_save_can_only_identify_an_existing_unassigned_save(doc, ledger_change, save_change):
    doc['ledger'][0].update(ledger_change)
    doc['recovery']['saves'][0].update(save_change)
    with pytest.raises(ExchangeError):
        validate(doc)
