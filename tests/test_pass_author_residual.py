"""Private residual search with synthetic tracks, visual features and ledger rows."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics import pass_author_references as refs
from aifootball.analytics import pass_author_residual as residual

PASS = dict(
    id='pass',
    side='away',
    track_id=1,
    player_id=None,
    recipient_id='receiver',
    recipient_track_id=2,
    start_ms=5000,
    end_ms=5700,
    start_xy=[2, 1],
    end_xy=[5, 1],
    success=True,
)


def test_reference_track_must_be_continuous_and_exclude_the_sender(monkeypatch):
    tracks = pl.DataFrame(
        [dict(ts=t, track_id=1, x1=1, y1=0, x2=30, y2=110, conf=0.9) for t in (2.0, 2.2, 2.4, 5.0, 5.2, 5.4)]
    )
    samples, features = [], []
    for track in range(1, 8):
        player = 'sender' if track < 5 else 'other'
        for t in range(3):
            samples.append(refs.Sample(t, track, player, (1, 0, 30, 110), 0.9))
            features.append([1.0, 0.0] if player == 'sender' else [0.0, 1.0])

    def embed(video, batch, models, cache):
        assert [s.ts for s in batch] == [2.0, 2.2, 2.4, 5.0, 5.2, 5.4]
        return np.array([[1.0, 0.0] if s.ts >= 5 else [0.0, 1.0] for s in batch])

    monkeypatch.setattr(refs, '_features', embed)
    result = refs.compare_tracks(
        [PASS, dict(PASS, id='earlier', start_ms=2000), dict(PASS, id='hidden', start_ms=3000)],
        tracks,
        (samples, np.asarray(features)),
        dict.fromkeys(range(1, 5), 'sender'),
        None,
        None,
        None,
    )
    assert result['pass']['top'][0] == (1.0, 'sender') and result['pass']['samples'] == 3
    assert {r['track_id'] for r in result['pass']['prior']} == {2, 3, 4}
    assert result['earlier']['top'][0] == (1.0, 'other')
    assert 'hidden' not in result


def test_replay_precedes_stoppage_and_incomplete_endpoints_require_motion():
    events = [dict(PASS, id=k, end_xy=None) for k in ('corner', 'replay', 'off')] + [PASS]
    result = residual.residual_proposals(
        events,
        passes=[PASS],
        tracks=None,
        bound={},
        roster={},
        gallery=None,
        training=None,
        artifacts=None,
        video=None,
        models=None,
        cache=None,
        reviewed_tracks={},
        restarts=dict.fromkeys(('corner', 'replay'), dict(flag='corner_setup')),
        repeats={'replay'},
    )
    assert result['corner']['state'] == 'false'
    assert [result[k]['reason'] for k in ('off', 'replay', 'pass')] == [
        'missing_endpoint',
        'replay',
        'missing_reference',
    ]
    assert all(not r['player_id'] for r in result.values())


def record():
    model = dict(player_id='sender', agreement=True, score=0.72, margin=0.36)
    hit = dict(
        player_id='sender',
        tid=1,
        side='away',
        evidence=dict(
            conflict=False,
            flight=dict(t=-100, alone=3),
            line=dict(t=0, near=4, others=0),
            anchor=True,
            kit=[True, True, False, False],
        ),
    )
    visual = dict(
        top=[(0.73, 'other'), (0.7, 'sender')],
        samples=12,
        prior=[dict(player_id='sender', track_id=t, score=0.62) for t in range(3, 6)],
    )
    lineup = {2: dict(best='receiver', joint='receiver', local='receiver', nn='other')}
    return dict(model=model, hit=hit, lineup=lineup, visual=visual, bound={}, restart=None, original=model)


def test_three_distinct_reviewed_references_can_disambiguate_similar_kits():
    result = residual._decide(PASS, **record())
    assert result['state'] == 'suggest' and result['player_id'] == 'sender'
    assert result['reason'] == 'reviewed_tracks' and result['contact_ms'] == 4950
    assert result['score'] == 0.72 and 'features' not in json.dumps(result)


@pytest.mark.parametrize(
    'bad',
    [
        'reception',
        'self',
        'side',
        'competition',
        'conflict',
        'unobserved',
        'agreement',
        'few',
        'opposing',
        'weak',
        'short',
    ],
)
def test_hold_when_an_independent_signal_disagrees(bad):
    candidate = record()
    row = PASS.copy()
    if bad == 'reception':
        candidate['lineup'][2]['local'] = 'other'
    elif bad == 'self':
        row['recipient_id'] = 'sender'
    elif bad == 'side':
        row['side'] = 'home'
    elif bad == 'competition':
        candidate['hit']['evidence']['line']['others'] = 2
    elif bad == 'conflict':
        candidate['bound'][8] = [(4500, 5100, 'sender')]
    elif bad == 'unobserved':
        candidate['hit']['evidence']['flight'] = None
    elif bad == 'agreement':
        candidate['model']['agreement'] = False
    elif bad == 'few':
        candidate['visual']['prior'].pop()
    elif bad == 'opposing':
        candidate['visual']['prior'][0]['player_id'] = 'other'
    elif bad == 'weak':
        candidate['visual']['prior'][0]['score'] = 0.59
    elif bad == 'short':
        candidate['visual']['samples'] = 11
    result = residual._decide(row, **candidate)
    assert result['state'] == 'hold' and result['player_id'] is None


def test_kick_in_retimes_and_bridges_tracks_only_with_support(monkeypatch):
    row = dict(PASS, start_xy=None, end_ms=7700)
    candidate = record()
    receiver = candidate['lineup'][2]
    sender = dict(best='sender', nn='sender', strength=0.72, margin=0.43, agree=0.82, samples=6, snap=40)

    def lineups(tracks, windows, *args):
        return {}, {r['id']: {2: receiver, 3: sender} for r in windows}

    def score(query, training):
        values = {}
        for key in query:
            ev = dict(candidate['hit']['evidence'], kit=[True] * 4, score=0.7)
            values[key] = [
                dict(candidate['hit'], tid=3 if key[1] else 1, evidence=ev, score=0.86, linear=0.88, tree=0.84)
            ]
        return values

    monkeypatch.setattr(residual, 'lineups', lineups)
    monkeypatch.setattr(residual, 'observe', lambda *args: {})
    monkeypatch.setattr(residual, '_kits', lambda *args: {})
    monkeypatch.setattr(residual.rank, '_candidates', lambda r, *args: [r['id']])
    monkeypatch.setattr(residual.rank, '_score', score)
    monkeypatch.setattr(residual, 'compare_tracks', lambda *args: {'pass': dict(top=[(0.67, 'sender')], samples=8)})

    def run():
        return residual.residual_proposals(
            [row],
            passes=[],
            tracks=None,
            bound={},
            roster={'sender': {}, 'receiver': {}},
            gallery=([1], []),
            training=SimpleNamespace(y=np.array([0, 1])),
            artifacts=None,
            video=None,
            models=None,
            cache=None,
            reviewed_tracks={},
            restarts={'pass': dict(flag='kick_in', release_ms=6910)},
            repeats=set(),
        )['pass']

    result = run()
    assert result['state'] == 'suggest' and result['track_id'] == 3 and result['contact_ms'] == 6910
    assert row['start_ms'] == 5000 and row['start_xy'] is None and row['player_id'] is None
    candidate['hit']['evidence']['anchor'] = False
    assert run()['reason'] == 'broken_track'


def test_unmapped_query_adds_no_labels_or_duplicate_crops(monkeypatch, tmp_path):
    query = dict(PASS, start_xy=None)
    crop = refs.Sample(5.0, 1, None, (1, 0, 30, 110), 0.9)
    new = refs.Sample(5.2, 1, None, (1, 0, 30, 110), 0.9)
    known = refs.Sample(5.2, 2, 'receiver', (1, 0, 30, 110), 0.9)
    labels = {'sender': {}, 'receiver': {}}
    gallery = ([crop], np.array([[1.0, 0.0]]))
    monkeypatch.setattr(residual.kit, '_samples', lambda *_: [crop, new, known])

    def embed(video, batch, models, cache):
        assert batch == [new] and cache == tmp_path / 'match.residual.off.npz'
        return np.array([[0.0, 1.0]])

    def classify(samples, vectors, players, windows):
        assert samples == [crop, new] and players == list(labels)
        np.testing.assert_array_equal(vectors, np.eye(2))
        return {}

    monkeypatch.setattr(residual.kit, '_features', embed)
    monkeypatch.setattr(residual.kit, '_classify', classify)
    residual._kits([query], [query], [], None, {}, labels, gallery, None, None, tmp_path / 'match.residual.npz')
    assert gallery[0] == [crop]
