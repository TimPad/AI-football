"""Private processor only: synthetic tracks, ball paths and shirt vectors."""

import os
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics import pass_author_kit as kit
from aifootball.analytics.pass_author_evidence import Evidence, _kickoffs, replays
from aifootball.analytics.pass_author_proposals import _decision, propose_pass_authors

PASS = dict(
    id='pass',
    kind='pass',
    period=1,
    side='away',
    success=True,
    player_id=None,
    track_id=0,
    recipient_track_id=2,
    start_ms=5000,
    end_ms=5600,
    start_xy=[20, 10],
    end_xy=[25, 10],
    direction='right',
)
PITCH = dict(length_m=40, width_m=20)
OBS = Evidence(contacts=5, unopposed=True, reached=True, joint=True, ball_gap_ms=100, track_gap_ms=100)


def test_proposals_use_split_intervals_and_temporary_ids_without_modifying_ledger(tmp_path, monkeypatch):
    tracks = []
    balls = []
    for decisecond in range(101):
        ts = decisecond / 10
        for tid, x in enumerate([100, 500, 300]):
            if tid == 1 and ts >= 4.7:
                continue
            tracks.append(dict(ts=ts, track_id=tid, x1=x - 12, x2=x + 12, y1=0, y2=100, conf=0.9))
        x = 100 + 200 * min(1, max(0, (decisecond - 50) / 6))
        balls.append(dict(ts=ts, cls='ball', x1=x - 5, x2=x + 5, y1=95, y2=105, conf=0.7))
    pl.DataFrame(tracks).write_parquet(tmp_path / 'tracks.parquet')
    pl.DataFrame(balls).write_parquet(tmp_path / 'detections.parquet')
    video = tmp_path / 'video'
    video.touch()
    cache = tmp_path / 'vectors.npz'

    def extract(_video, samples, _models):
        return np.array([[1, 0] if s.track in (0, 1) else [0, 1] for s in samples], dtype=np.float32)

    monkeypatch.setattr(kit, '_extract', extract)
    options = dict(
        frozen=dict(tracks=[dict(track_id=42, split_from=2, intervals=[[0, 11]])], assigned={'42': 'home'}),
        opponents=dict(evidence=dict(bindings=[dict(track_id=1, start_ms=0, end_ms=4700, player_id='temporary')])),
        roster=[dict(player_id='temporary', side='away'), dict(player_id='home', side='home')],
        periods=[dict(key='h1', spans=[[0, 11]])],
        pitch=PITCH,
        video=video,
        artifacts=tmp_path,
        cache=cache,
    )
    ignored = [PASS | dict(kind='shot'), PASS | dict(skip='excluded'), PASS | dict(end_xy=None)]
    known = PASS | dict(id='known', track_id=1, start_ms=2500, player_id='temporary')
    out = propose_pass_authors([*ignored, known, PASS], **options)
    assert len(out) == 1
    assert (out[0]['id'], out[0]['stage'], out[0]['player_id'], out[0]['side'], out[0]['replay']) == (
        'pass',
        'core',
        'temporary',
        'away',
        False,
    )
    assert PASS['player_id'] is None
    with np.load(cache, allow_pickle=False) as data:
        assert set(data.files) == {'features', 'key'}
    # New labels must take effect even if all bounding boxes and vectors are unchanged.
    monkeypatch.setattr(kit, '_extract', lambda *_: pytest.fail('Unexpected video read'))
    options['opponents']['evidence']['bindings'][0]['player_id'] = 'replacement'
    options['roster'][0]['player_id'] = 'replacement'
    assert propose_pass_authors([known, PASS], **options)[0]['player_id'] == 'replacement'
    assert propose_pass_authors([known, *ignored], **options) == []
    with pytest.raises(ValueError, match='идентификаторы'):
        propose_pass_authors([PASS, PASS], **options)


def test_a_track_cannot_train_its_own_classifier():
    samples = [
        kit.Sample(i / 10, tid, player, (0, 0, 20, 90), 1)
        for i in range(60)
        for tid, player in [(0, 'one'), (1, 'two')]
    ]
    features = np.array([[s.track, 1 - s.track] for s in samples], dtype=np.float32)
    result = kit._classify(samples, features, ['one', 'two'], [PASS])
    assert not result['pass'].confident


def stage(*, row=PASS, evidence=OBS, assigned=None, inside=True, kickoff=False, replay=False, player='field'):
    roster = {'field': dict(side='away'), 'other': dict(side='home'), 'goalie': dict(side='home', goalkeeper=True)}
    return _decision(
        row,
        kit.Kit(player, True, True),
        evidence,
        assigned=assigned or {},
        roster=roster,
        length=40,
        inside=inside,
        kickoff=kickoff,
        replay=replay,
    )[0]


def test_another_track_self_pass_and_incomplete_contacts_do_not_assign():
    assert stage(assigned={3: [(4000, 6000, 'field')]}) == 'skip'
    assert stage(assigned={0: [(5100, 6000, 'other')]}) == 'skip'
    assert stage(row=PASS | dict(recipient_id='field')) == 'skip'
    assert stage(row=PASS | dict(recipient_track_id=0)) == 'skip'
    assert stage(row=PASS | dict(success=False)) == 'skip'
    assert stage(replay=True) == 'skip'
    assert stage(evidence=replace(OBS, contacts=1)) == 'skip'
    for change in (
        dict(unopposed=False),
        dict(reached=False),
        dict(joint=False),
        dict(ball_gap_ms=401),
        dict(track_gap_ms=401),
    ):
        assert stage(evidence=replace(OBS, **change)) == 'review'


def test_side_change_only_for_outgoing_goalkeeper_balls_without_known_receiver():
    outlet = PASS | dict(start_xy=[38, 10], end_xy=[33, 10], success=False)
    assert stage(row=outlet, player='goalie') == 'keeper'
    assert stage(row=outlet | dict(direction='left', start_xy=[1, 10], end_xy=[8, 10]), player='goalie') == 'keeper'
    assert stage(row=outlet, player='other') == 'skip'
    assert stage(row=outlet | dict(recipient_id='field'), player='goalie') == 'skip'
    assert stage(row=outlet | dict(end_xy=[39, 10]), player='goalie') == 'skip'
    assert stage(row=outlet, player='goalie', evidence=replace(OBS, unopposed=False)) == 'skip'


def test_only_continuous_centre_sequences_with_a_unique_anchor_reach_boundary_review():
    periods = [dict(key='h1', spans=[[7, 90]])]
    times = np.arange(5000, 7101, 100)
    second = PASS | dict(id='second', track_id=2, start_ms=5900, end_ms=6300, start_xy=PASS['end_xy'])
    assert _kickoffs([PASS, second], periods, PITCH, {0: times, 2: times}) == {'pass', 'second'}
    assert _kickoffs([PASS, second], periods, PITCH, {0: times, 2: times[::2]}) == {'pass'}
    assert not _kickoffs([PASS | dict(start_xy=[12, 10])], periods, PITCH, {0: times})
    anchor = {0: [(7000, 10000, 'field')]}
    assert stage(inside=False, kickoff=True, assigned=anchor) == 'boundary'
    assert stage(inside=False, assigned=anchor) == 'skip'
    assert stage(inside=False, kickoff=True, assigned={0: anchor[0] + [(9000, 12000, 'other')]}) == 'skip'
    assert stage(inside=False, kickoff=True, assigned=anchor, replay=True) == 'skip'


def test_replay_needs_two_distinct_frames_even_with_multiple_templates(tmp_path, monkeypatch):
    from aifootball.perception import frames

    badge = np.random.default_rng(42).integers(0, 255, (12, 18), dtype=np.uint8)
    venue = SimpleNamespace(replay_badge=badge, replay_badge_xy=(10, 10))
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    image[50:62, 50:68] = badge[:, :, None]
    monkeypatch.setattr(frames, 'FrameReader', lambda _: nullcontext(SimpleNamespace(read=lambda t: image)))
    for ticks, expected in [([5.0], set()), ([5.0, 5.4], {'pass'})]:
        pl.DataFrame(dict(ts=ticks)).write_parquet(tmp_path / 'registration.parquet')
        assert replays([PASS], tmp_path / 'video', tmp_path, [venue, venue]) == expected


def test_cache_is_specific_to_the_local_video_and_sample_plan(tmp_path, monkeypatch):
    video = tmp_path / 'video'
    video.touch()
    cache = tmp_path / 'private' / 'vectors.npz'
    sample = kit.Sample(1, 0, None, (10, 0, 20, 90), 1)
    calls = []

    def extract(path, samples, models):
        calls.append(samples)
        return np.ones((len(samples), 3))

    monkeypatch.setattr(kit, '_extract', extract)
    for s in [sample, replace(sample, player='different'), replace(sample, ts=2), sample]:
        kit._features(video, [s], None, cache)
    assert len(calls) == 3
    video.write_bytes(b'changed')
    kit._features(video, [sample], None, cache)
    assert len(calls) == 4


def test_model_loading_is_local_and_restores_process_environment(tmp_path, monkeypatch):
    from aifootball.perception import appearance

    monkeypatch.setenv('HF_HUB_CACHE', 'previous')
    monkeypatch.delenv('HF_HUB_OFFLINE', raising=False)
    hub = tmp_path / 'hf'
    (hub / f'models--timm--{appearance.ENCODERS["siglip"]}').mkdir(parents=True)

    def create(kind, cache):
        assert kind == 'siglip' and cache == hub
        assert os.environ['HF_HUB_CACHE'] == str(hub.resolve()) and os.environ['HF_HUB_OFFLINE'] == '1'
        raise ValueError('incomplete model')

    monkeypatch.setattr(appearance, 'TimmEmbedder', create)
    for path in (hub, tmp_path):
        with pytest.raises(ValueError, match='incomplete model'):
            kit._embedder(path)
        assert os.environ['HF_HUB_CACHE'] == 'previous'
        assert 'HF_HUB_OFFLINE' not in os.environ
