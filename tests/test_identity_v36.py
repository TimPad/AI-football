"""Two independent clothing regions and atomic interval changes on synthetic tracks."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception import interval_repair as intervals
from aifootball.perception.association import Features, associate_people
from aifootball.perception.kit_samples import KEYS, SHAPE, describe_kit, read_kit, sample_video
from aifootball.perception.switch_repair import _Cut, _Paths
from test_association import observations
from test_stitch import _track


def scene(*, reverse=False, dirty=False, bounded=False):
    items = []
    for tid in (1, 2):
        for k, r in enumerate(_track(tid, 0, 4, foot_x=100 + tid * 3)):
            if bounded and tid == 2 and k < 15:
                continue
            r['frame_id'] = k
            r['x1'] += tid * 30
            r['x2'] += tid * 30
            items.append(r)
    tr = observations(items)
    if reverse:
        tr = tr.reverse()
    ids = tr['track_id'].to_numpy()
    frames = tr['frame_id'].to_numpy()
    post = frames >= 15
    raw = np.where(post, 3 - ids, ids) if bounded else ids
    frag = np.where(post, ids + 2, ids) if bounded else ids
    actual = np.where(post & ((frames < 23) if bounded else True), 3 - ids, ids)
    tr = tr.with_columns(
        raw_track_id=pl.Series(raw),
        fragment_id=pl.Series(frag),
        visibility=pl.lit('overlap' if dirty else 'clean'),
        split_reason=pl.lit(None, dtype=pl.String),
    ).with_row_index('_sample')
    xy = tr.select('foot_x', 'foot_y').to_numpy() / 10
    kit = np.zeros((len(tr), *SHAPE), np.float32)
    kit[:, 1, :, 0] = actual[:, None] * (60 if bounded else 38)
    features = Features(np.eye(2)[actual - 1], np.arange(len(tr)))
    witnesses = {name: actual for name in ['off', 'rev_local', 'rev_ref', 'ref']}
    return tr, xy, features, witnesses, kit


def run(venue, **kw):
    tr, xy, f, w, kit = scene(**kw)
    out, log = intervals.repair_intervals(tr, venue, xy, f, w, kit, [])
    assert out.sort('_sample')['raw_track_id'].equals(tr['raw_track_id'])
    assert out.select('fragment_id', 'track_id').unique().height == out['fragment_id'].n_unique()
    assert not out.select('frame_id', 'track_id').is_duplicated().any()
    assert out.height == tr.height and out['track_id'].n_unique() == 2
    return out, log


@pytest.mark.parametrize('bounded', [False, True])
def test_repair_uses_clean_shorts_and_restores_both_tails(venue, bounded):
    out, log = run(venue, bounded=bounded)
    again, journal = run(venue, reverse=True, bounded=bounded)
    assert log == journal and out.drop('_sample').equals(again.drop('_sample'))
    accepted = [e for e in log if e['reason'] == 'accepted']
    assert len(accepted) == 1
    e = accepted[0]
    assert e['proof'] == ('bounded' if bounded else 'mutual_kit')
    before, _, _, w, _ = scene(bounded=bounded)
    assert np.array_equal(out.sort('_sample')['track_id'], w['ref'])
    if bounded:
        assert e['exit']['frames'] == [22, 22, 23, 23]
        assert (
            out.filter(pl.col('frame_id') >= 23)
            .sort('_sample')['track_id']
            .equals(before.filter(pl.col('frame_id') >= 23)['track_id'])
        )
    else:
        assert e['kit'][0] == [0, 38] and e['kit'][2] == [0, 0]


def test_visual_freeze_and_previous_repair(venue):
    out, log = run(venue, dirty=True)
    assert not log
    tr, xy, f, w, kit = scene()
    protected, log = intervals.repair_intervals(
        tr, venue, xy, f, w, kit, [dict(reason='accepted', result_ids=[1, 3], at=1.5)]
    )
    assert log and {r['reason'] for r in log} == {'prior_repair'}
    assert out.sort('_sample')['track_id'].equals(tr['track_id'])
    assert protected.sort('_sample').equals(tr)


@pytest.mark.parametrize('cause', ['bench', 'speed', 'clock', 'missing'])
def test_impossible_second_edge_rejects_pair(venue, cause):
    tr, xy, f, w, kit = scene()
    view = _Paths(tr, xy, f)
    cut = _Cut(1, 2, 15, 15)
    a, b, h, d = view.parts(cut)
    if cause == 'speed':
        xy[h[0], 0] += 10
    if cause == 'bench':
        xy[[b[0], h[0]], 1] = 0
    if cause == 'missing':
        xy[b[0], 0] = np.nan
    if cause == 'clock':
        view.frame = view.frame.copy()
        view.frame[h[0]] = view.frame[b[0]]
    assert intervals._evidence(view, kit, cut, venue, w) is None


def test_rejected_return_keeps_original_paths(venue, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(intervals, 'audit_steps', lambda *_: SimpleNamespace(invalid=False, jumps=[1]))
    tr, *_ = scene(bounded=True)
    out, log = run(venue, bounded=True)
    assert any(e['proof'] == 'bounded' and e['reason'] == 'path_rejected' for e in log)
    assert out.sort('_sample').equals(tr)


def test_samples_in_detector_order_and_bad_keys(tmp_path, tiny_video):
    grid = np.full((2, 12, 8, 3), 100, dtype=np.uint8)
    grid[1, 6:9, :, 0] = 200
    kit = describe_kit(grid)
    assert np.array_equal(kit[0, 0], kit[1, 0]) and kit[1, 1, 1, 0] == 120
    tr = observations(_track(1, 0, 0.3)).filter(pl.col('frame_id') != 1)
    bank = tmp_path / 'colors.npz'

    def save(rows, arr):
        np.savez(bank, samples=arr, **{k: rows[k].to_numpy() for k in KEYS})

    save(tr, kit)
    assert np.array_equal(read_kit(bank, tr.reverse()), kit[::-1])
    with pytest.raises(ValueError, match='Missing'):
        read_kit(bank, tr.with_columns(ts=pl.col('ts') + 0.01))
    save(pl.concat([tr, tr]), np.tile(kit, (2, 1, 1, 1)))
    with pytest.raises(ValueError, match='ambiguous'):
        read_kit(bank, tr)
    frames = sample_video(tiny_video, tr.reverse())
    assert frames[0, 0, 0, 0] > frames[1, 0, 0, 0]
    with pytest.raises(ValueError, match='No video frame'):
        sample_video(tiny_video, tr.with_columns(ts=pl.col('ts') + 0.01))


def test_v36_requires_independent_kit_bank(venue):
    tr = observations(_track(1, 0))
    with pytest.raises(ValueError, match='kit samples'):
        associate_people(tr, venue, identity_version='v36')
    with pytest.raises(ValueError, match='Invalid kit'):
        associate_people(tr, venue, identity_version='v36', embeddings=np.ones((len(tr), 2)), kit=np.zeros((1, *SHAPE)))


def test_color_cannot_undo_previous_fragment_link(venue):
    tr, xy, f, w, kit = scene()
    view = _Paths(tr, xy, f)
    event = intervals._evidence(view, kit, _Cut(1, 2, 15, 15), venue, w)
    assert intervals._proof(event) == 'mutual_kit'
    event['frag'][2] += 10
    assert intervals._proof(event) is None


def test_long_gap_requires_both_incoming_paths(venue):
    tr, xy, f, w, kit = scene()
    view = _Paths(tr, xy, f)
    # The second path is born after the same dropout as the first one.
    view.seq[2] = view.seq[2][20:]
    event = intervals._evidence(view, kit, _Cut(1, 2, 15, 0), venue, w)
    assert event['steps'][0][0] > 0.5
    assert intervals._proof(event) is None
