"""Atomic switches and bidirectional evidence, using synthetic observations only."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from aifootball.perception import switch_repair
from aifootball.perception.association import Features, associate_people
from aifootball.perception.identity_track import switch_witnesses, track_people
from test_association import observations
from test_camera_motion import _registration
from test_stitch import _track
from test_track import _det


def scene(venue, *, birth=False, reverse=False, case=None):
    tracks = []
    for tid in (1, 2):
        seq = _track(tid, 0, 3, foot_x=100 + tid * 3)
        for k, r in enumerate(seq):
            if birth and tid == 2 and k < 15:
                continue
            r['frame_id'] = k
            first = (tid == 1) == (k < 15)
            r['torso_a'] = 100.0 if first and case != 'identical' else 150.0
            r['x1'] += tid * 30
            r['x2'] += tid * 30
            tracks.append(r)
    rows = observations(tracks)
    if reverse:
        rows = rows.reverse()
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    truth = np.where(ts < 1.5, ids, 3 - ids)
    fragment = np.where((ts >= 1.5) & (case == 'stitched'), ids + 2, ids)
    rows = rows.with_columns(
        fragment_id=pl.Series(fragment),
        raw_track_id=pl.lit(1) if case == 'source' else pl.col('track_id'),
        visibility=pl.lit('overlap' if case == 'dirty' else 'clean'),
        split_reason=pl.lit(None, dtype=pl.String),
    ).with_row_index('_sample')
    vectors = np.eye(2)[truth - 1]
    if case == 'identical':
        vectors[:] = 1.0
    xy = rows.select('foot_x', 'foot_y').to_numpy() / 10.0
    if case == 'speed':
        xy[ids == 2, 0] += 10
    if case == 'bench':
        xy[:, 1] = 0.0
    bank = Features(vectors, np.arange(len(rows)))
    witnesses = {name: truth for name in ['off', 'rev_local', 'rev_ref', 'ref']}
    out, log = switch_repair.repair_switches(rows, venue, xy, bank, witnesses)
    assert np.array_equal(rows.sort('_sample')['raw_track_id'], out.sort('_sample')['raw_track_id'])
    assert out.height == rows.height and out['track_id'].n_unique() == 2
    assert not out.select('frame_id', 'track_id').is_duplicated().any()
    assert out.select('fragment_id', 'track_id').unique().height == out['fragment_id'].n_unique()
    return out, log


@pytest.mark.parametrize('birth', [False, True])
def test_atomic_repair_and_order_independence(venue, birth):
    rows, log = scene(venue, birth=birth)
    again, journal = scene(venue, reverse=True, birth=birth)
    assert journal == log and rows.drop('_sample').equals(again.drop('_sample'))
    accepted = [e for e in log if e['reason'] == 'accepted']
    assert len(accepted) == 1
    assert accepted[0]['kind'] == ('emergence' if birth else 'exchange')
    assert accepted[0]['lab_gain'] > 0
    assert rows.select('track_id', 'torso_a').unique().height == 2
    assert rows['split_reason'].drop_nulls().to_list() == ['switch_repair'] * (1 if birth else 2)


@pytest.mark.parametrize(
    ('case', 'reason'),
    [
        ('source', 'chain_split'),
        ('dirty', 'insufficient_evidence'),
        ('identical', 'insufficient_evidence'),
        ('speed', 'speed'),
        ('bench', 'substitution'),
        ('stitched', 'protected_link'),
    ],
)
def test_unanimous_trackers_cannot_override_constraints(venue, case, reason):
    out, log = scene(venue, case=case)
    assert reason in {e['reason'] for e in log}
    assert (out['track_id'] == out['raw_track_id']).all() if case != 'source' else out['fragment_id'].n_unique() == 2
    assert not any(e['reason'] == 'accepted' for e in log)


def test_failed_projection_rolls_back_both_players(venue, monkeypatch):
    monkeypatch.setattr(switch_repair, 'audit_steps', lambda *_: SimpleNamespace(invalid=False, jumps=[{}]))
    out, log = scene(venue)
    assert any(e['reason'] == 'path_rejected' for e in log)
    assert (out['track_id'] == out['raw_track_id']).all() and out['split_reason'].drop_nulls().is_empty()


def test_preserve_trusted_labels_and_old_versions(venue):
    raw = observations(_track(1, 0, 2), _track(2, 0, 2, foot_x=130)).reverse()
    bank = np.ones((len(raw), 2))
    old = associate_people(raw, venue, identity_version='v34', embeddings=bank)
    new = associate_people(
        raw, venue, identity_version='v35', embeddings=bank, witnesses={'ref': raw['track_id'].to_numpy()}
    )
    assert new.rows.equals(old.rows) and not new.switch_repairs
    with pytest.raises(ValueError, match='auxiliary'):
        associate_people(raw, venue, identity_version='v35', embeddings=bank, witnesses={'off': np.ones(3)})


@pytest.mark.parametrize('mode', ['local', 'reference'])
def test_reverse_pass_keeps_detection_keys_and_missing_frames(venue, mode):
    d = pl.DataFrame([_det(f, x + f, 20) for f in range(18) if f != 8 for x in (100, 210)], schema=schemas.DETECTIONS)
    reg = _registration(18)
    raw = track_people(d, venue, reg, camera_motion=mode)
    a = switch_witnesses(d, raw, venue, reg, mode)
    b = switch_witnesses(d, raw.reverse(), venue, reg, mode)
    assert set(a) == {'rev_local', 'rev_ref', 'off', 'ref' if mode == 'local' else 'local'}
    for name, w in a.items():
        assert np.array_equal(w, b[name][::-1])
        valid = w >= 0
        assert np.unique(w[valid]).size == 2
        assert all(len(set(w[valid & (raw['frame_id'].to_numpy() == f)])) == 2 for f in [5, 10])
