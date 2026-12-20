"""Synthetic release observations, known and competing shirt vectors, no participant files."""

import json
from uuid import uuid4

import numpy as np
import polars as pl
import pytest

from aifootball.analytics import pass_author_kit as kit
from aifootball.analytics.pass_author_flight import Observation, fit, measure
from aifootball.analytics.pass_author_lineup import _joint, _scores, bridge
from aifootball.analytics.pass_author_proposals import propose_pass_authors
from aifootball.analytics.pass_author_ranking import N_FEATURES, Ranking, _consensus, _select

PASS = dict(
    id='pass',
    kind='pass',
    period=1,
    side='away',
    success=False,
    player_id=None,
    track_id=0,
    recipient_track_id=2,
    recipient_id=None,
    start_ms=5000,
    end_ms=5700,
    start_xy=[20, 10],
    end_xy=[25, 10],
    direction='right',
)


def _training(tmp_path, *, reviewed=None, replay_check=True, rows=None, collect=False):
    match_id = str(uuid4())
    other = str(uuid4())
    if rows is None:
        rows = [dict(match_id=other, correct=i, features=[float(i)] * N_FEATURES) for i in [0, 1] * 12]
        rows.append(dict(match_id=match_id.upper(), correct=1, features=[5] * N_FEATURES))
    path = tmp_path / 'training.json'
    path.write_text(json.dumps(dict(schema='pass-ranking-v2', rows=rows, collect=collect)))
    return Ranking.load(path, match_id, reviewed=reviewed, replay_check=replay_check)


def test_hold_out_whole_match_and_protect_reviewed_events(tmp_path):
    automatic = _training(tmp_path)
    assert automatic.x.shape == (24, 36) and automatic.y.sum() == 12
    assert not automatic.pending('one', 'core')
    assert automatic.pending('one', 'skip')
    assert _training(tmp_path, replay_check=False).pending('one', 'core')
    reviewed = _training(
        tmp_path, reviewed=[dict(id='first', remove=['false'], merge_duplicate='duplicate'), dict(id='second')]
    )
    assert reviewed.pending('one', 'core')
    for key in ['first', 'second', 'false', 'duplicate']:
        assert not reviewed.pending(key, 'review')


@pytest.mark.parametrize(
    'bad', [dict(player_id='leak'), dict(features=[0] * 35), dict(features=[True] * 36), dict(correct=None)]
)
def test_bad_training_rows_fail_closed(tmp_path, bad):
    row = dict(match_id=str(uuid4()), correct=1, features=[1] * N_FEATURES)
    with pytest.raises(ValueError, match='training row'):
        _training(tmp_path, rows=[row | bad])
    with pytest.raises(ValueError, match='both classes'):
        _training(tmp_path, rows=[row])


def test_extrapolate_through_occlusion_but_not_stationary_ball():
    def observations(times, speed=0.003):
        return {dt: [Observation(0, abs(dt * speed), dt * speed, 0, 0, 0.1)] for dt in times}

    clear = observations(range(-300, 700, 50))
    trace = measure(PASS, 0, clear)
    line = fit(PASS, 0, clear)
    assert trace['alone'] >= 2 and trace['after'] >= 2 and abs(line['t'] - trace['t']) <= 300
    hidden = observations(range(200, 700, 50))
    assert measure(PASS, 0, hidden) is None
    assert abs(fit(PASS, 0, hidden)['t']) <= 1
    still = observations(range(-300, 700, 50), speed=0)
    assert measure(PASS, 0, still) is None and fit(PASS, 0, still) is None


def test_bridge_needs_continuous_track_and_no_simultaneous_identity():
    tracks = pl.DataFrame([dict(ts=4.5 + i / 20, track_id=0, x1=10, y1=0, x2=30, y2=100) for i in range(12)])
    bound = {0: [(2000, 4800, 'one')]}
    assert bridge(tracks, PASS, bound, ['one']) == 'one'
    assert bridge(tracks.head(5), PASS, bound, ['one']) is None
    assert bridge(tracks, PASS, bound | {3: [(4000, 6000, 'one')]}, ['one']) is None


def test_whole_track_is_excluded_and_joint_assignment_is_unique():
    labels = ['one', 'two']
    samples = [kit.Sample(i / 10, 0, labels[i % 2], (0, 0, 20, 90), 1) for i in range(40)]
    x = np.array([[i % 2, 1 - i % 2] for i in range(len(samples))], dtype=np.float32)
    *_, valid = _scores(samples, x, (samples, x), labels)
    assert not valid.any()
    mat = np.array([[0.9, 0.2], [0.8, 0.65]])
    scores = np.array([0, 2]), np.array([5000, 5000]), mat, mat, np.ones(2, bool)
    result = _joint([PASS], {}, labels, scores, np.ones(2), extended=True)['pass']
    assert result[0]['best'] == result[2]['best'] == 'one'
    assert result[0]['joint'] == 'one' and result[2]['joint'] == 'two'


def test_ranker_requires_distinct_player_margin_and_consensus_same_track():
    first = dict(
        player_id='one',
        tid=1,
        side='home',
        linear=0.9,
        tree=0.9,
        score=0.9,
        evidence=dict(flight=dict(t=0, alone=2), line=dict(t=300, near=1), kit=[True] * 4, conflict=False, score=0.8),
    )
    other_track = first | dict(tid=2, score=0.89)
    items = [first, other_track]
    ranked = _select(items, PASS)
    assert ranked['stage'] == 'high'
    assert _consensus(first, ranked, items)
    assert not _consensus(other_track, ranked, items)
    assert _select([first, other_track | dict(player_id='two')], PASS)['stage'] == 'abstain'
    assert _select([], PASS)['player_id'] is None
    edge = [first | dict(score=0.6), other_track | dict(player_id='two', score=0.5)]
    assert _select(edge, PASS)['stage'] == 'check'


def test_second_pass_uses_other_track_without_overwriting_ledger(tmp_path, monkeypatch):
    tracks = []
    balls = []
    for i in range(201):
        ts = i / 20
        # The unlabelled neighbouring track 3, not 0, releases the ball.
        for tid, x in enumerate([500, 800, 300, 100, 900]):
            tracks.append(dict(ts=ts, track_id=tid, x1=x - 12, x2=x + 12, y1=0, y2=100, conf=0.9))
        x = 100 + 200 * min(1, max(0, (i - 100) / 14))
        balls.append(dict(ts=ts, cls='ball', x1=x - 5, x2=x + 5, y1=95, y2=105, conf=0.8))
    pl.DataFrame(tracks).write_parquet(tmp_path / 'tracks.parquet')
    pl.DataFrame(balls).write_parquet(tmp_path / 'detections.parquet')
    video = tmp_path / 'video'
    video.touch()

    def extract(_video, samples, _models):
        return np.array([[1, 0] if s.track in (1, 3) else [0, 1] for s in samples], dtype=np.float32)

    monkeypatch.setattr(kit, '_extract', extract)
    options = dict(
        frozen=dict(
            tracks=[dict(track_id=i, intervals=[[0, 11]]) for i in (1, 2, 4)],
            assigned={'1': 'one', '2': 'two', '4': 'two'},
        ),
        roster=[dict(player_id='one', side='home'), dict(player_id='two', side='away')],
        periods=[dict(key='h1', spans=[[0, 11]])],
        pitch=dict(length_m=40, width_m=20),
        video=video,
        artifacts=tmp_path,
        cache=tmp_path / 'vectors.npz',
    )
    known = [PASS | dict(id=f'known{i}', track_id=1, start_ms=500 * i, player_id='one') for i in range(1, 20)]
    rows = [PASS, *known]
    base = propose_pass_authors(rows, **options)
    collect = _training(tmp_path, rows=[], collect=True)
    out = propose_pass_authors(rows, ranking=collect, **options)
    diagnostic = out[0].pop('ranking')
    assert out == base and PASS['player_id'] is None
    assert diagnostic['model']['stage'] == 'abstain' and not diagnostic['consensus']
    candidates = diagnostic['candidates']
    assert all(len(item['features']) == 36 for item in candidates)
    assert any(item['tid'] == 3 and item['player_id'] == 'one' for item in candidates)
    assert all((tmp_path / name).exists() for name in ('vectors.dense.npz', 'vectors.additional.npz'))
    monkeypatch.setattr(kit, '_extract', lambda *_: pytest.fail('Unexpected cache miss'))
    match = str(uuid4())
    train = [
        dict(match_id=match, correct=int(item['player_id'] == 'one'), features=item['features']) for item in candidates
    ] * 10
    ranked = propose_pass_authors(rows, ranking=_training(tmp_path, rows=train), **options)
    choice = ranked[0].pop('ranking')
    assert ranked == base
    assert choice['model']['tid'] == 3 and choice['model']['side'] == 'home'
    assert choice['evidence']['flight']['alone'] >= 2
    assert 'candidates' not in choice
    reviewed = _training(tmp_path, reviewed=[dict(id='pass', action='reject')])
    assert propose_pass_authors(rows, ranking=reviewed, **options) == base


def test_conflicting_track_downgrades_confidence_without_changing_training_features():
    from aifootball.analytics.pass_author_ranking import _candidates

    def candidate(bound, anchors):
        votes = dict(
            best='one',
            local='one',
            joint='one',
            nn='one',
            snap=0,
            samples=6,
            strength=0.9,
            margin=0.7,
            agree=1.0,
            anchors=anchors,
        )
        [item] = list(_candidates(PASS, {0: votes}, {}, {'one': dict(side='home')}, kit.Kit(), bound))
        item.update(score=0.9, linear=0.9, tree=0.9)
        item['evidence']['flight'] = dict(alone=3)
        return item

    clear = candidate({}, [])
    simultaneous = candidate({7: [(1000, 9000, 'one')]}, [])
    mixed = candidate({}, [(0, 'one', 0, 1), (0, 'two', 0, 1)])
    assert clear['features'] == simultaneous['features']
    assert _select([clear], PASS)['stage'] == 'high'
    assert _select([clear], PASS | dict(recipient_track_id=0))['stage'] == 'check'
    for item in (simultaneous, mixed):
        assert item['evidence']['conflict']
        assert _select([item], PASS)['stage'] == 'check'
