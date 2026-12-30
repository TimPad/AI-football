"""Physical continuity on synthetic detections, independent of review data."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception import motion_repair as motion
from aifootball.perception.association import associate_people
from aifootball.perception.boundary_repair import with_visual_ids
from aifootball.perception.camera_motion import MATRIX
from aifootball.perception.kit_samples import SHAPE
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_association import observations
from test_identity_v38 import frame, segment


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def reg(weak=(), shift=0, pan=False):
    f = np.arange(80)
    matrix = np.tile(np.eye(3), (len(f), 1, 1))
    matrix[:, 0, 2] = np.clip(f - 9, 0, 9) * 2 if pan else shift * (f >= 10)
    return pl.DataFrame(
        dict(
            frame_id=f,
            ts=f * 0.04,
            status=np.where(np.isin(f, weak), 'weak', 'ok'),
            **dict(zip(MATRIX, matrix.reshape(-1, 9).T, strict=True)),
        )
    )


def event(child=2, evidence='cropped_feet', **kw):
    return dict(
        identity_link=[1, child], reason='accepted', motion_break=True, scene_support=7, evidence=evidence, **kw
    )


def crop(part):
    for row in part:
        row.update(foot_y=80.0, y2=80.0)


def test_crop_recovers_measured_motion_without_changing_boxes_or_visual_identity(court):
    a, b = segment(1, 0, 10), segment(2, 11, 30)
    crop(b[:5])
    rows = frame(a, b, segment(3, 0, 30))
    journal = [event()]
    before = json.dumps(journal)
    out, log = motion.repair_motion(rows, court, journal, reg())
    again, second = motion.repair_motion(rows.reverse(), court, journal, reg().reverse())
    assert out.equals(again) and log == second and before == json.dumps(journal)
    json.dumps(log, allow_nan=False)
    assert log[0]['reason'] == 'accepted' and log[0]['method'] == 'height'
    assert [r['frame'] for r in log[0]['feet']] == list(range(11, 16))
    assert out.drop('track_id', 'foot_y').equals(rows.drop('track_id', 'foot_y'))
    assert out['foot_y'].min() == out['foot_y'].max() == 100
    assert set(out['track_id']) == {1, 3}
    ids = with_visual_ids(rows, {'visual_ids': {'2': 1}})
    assert ids['visual_id'].equals(out['track_id'])
    assert not motion.remaining_aliases({2: 1}, log)
    assert not audit_steps(project_tracks(out, court), 10).jumps


@pytest.mark.parametrize(
    'bad',
    [
        'overlap',
        'reverse',
        'team',
        'role',
        'speed',
        'time',
        'bench',
        'unknown',
        'replay',
        'jump',
        'outside',
        'clock',
        'turnover',
        'weak',
    ],
)
def test_impossible_edges_remain_separate(court, bad):
    a = segment(1, 0, 10)
    start = {'overlap': 9, 'time': 36}.get(bad, 11)
    b = segment(2, start, start + 12)
    if bad == 'reverse':
        a, b = segment(2, 0, 10), segment(1, 11, 20)
    if bad == 'bench':
        court = replace(court, bench=(8, 12, 0))
        for row in a + b:
            row['foot_y'] = 5.0
    for row in b:
        row.update(
            {
                'role': dict(role='goalkeeper'),
                'team': dict(team='B'),
                'unknown': dict(team=None, role='unknown'),
                'outside': dict(in_pitch=False),
                'speed': dict(foot_x=350.0),
            }.get(bad, {})
        )
    camera = reg(weak=[10] if bad == 'weak' else [], shift=90 if bad == 'jump' else 0)
    if bad == 'replay':
        camera = camera.with_columns(
            status=pl.when(pl.col('frame_id') == 10).then(pl.lit('replay')).otherwise(pl.col('status'))
        )
    if bad == 'clock':
        camera = camera.with_columns(ts=pl.col('ts') + 0.04)
    link = event()
    if bad == 'turnover':
        link.update(scene_support=1)
    rows = frame(a, b)
    out, (entry,) = motion.repair_motion(rows, court, [link], camera)
    assert rows.equals(out) and entry['reason'] != 'accepted'
    assert motion.remaining_aliases({2: 1}, [entry]) == {2: 1}


@pytest.mark.parametrize('reason', ['edit_gallery', 'shot_change', 'scene_change', 'other'])
def test_similar_appearance_and_nearby_position_are_insufficient_after_edit(court, reason):
    rows = frame(segment(1, 0, 10), segment(2, 11, 30))
    out, (decision,) = motion.repair_motion(rows, court, [event(evidence=reason)], reg())
    assert out.equals(rows) and decision['reason'] in ('registration', 'unsupported', 'edit')


def test_pan_with_intermediate_camera_motion(court):
    rows = frame(segment(1, 0, 10), segment(2, 18, 30))
    link = event(evidence='scene_change')
    out, (decision,) = motion.repair_motion(rows, court, [link], reg(weak=range(10, 18), pan=True))
    assert decision['reason'] == 'accepted' and decision['method'] == 'measured' and out['track_id'].n_unique() == 1
    assert decision['edges'][0]['weak'] == 8 and not decision['feet']
    reject, _ = motion.repair_motion(rows, court, [link], reg(weak=range(10, 18), shift=19))
    assert reject.equals(rows)


def test_short_unknown_requires_confirmed_automatic_context(court):
    a = segment(1, 0, 10)
    for row in a:
        row.update(role='unknown', team=None)
    rows = frame(a, segment(2, 11, 30))
    good = event(evidence='covered_head', team='A', role='player')
    out, (entry,) = motion.repair_motion(rows, court, [good], reg())
    assert entry['reason'] == 'accepted'
    assert set(out['team']) == {'A'} and set(out['role']) == {'player'}
    for other in (dict(good, team='B'), dict(good, role='goalkeeper'), dict(good, reason='geometry')):
        result, _ = motion.repair_motion(rows, court, [other], reg())
        assert result.equals(rows)


def test_three_fragments_commit_together(court):
    mid = segment(2, 11, 19)
    crop(mid)
    rows = frame(segment(1, 0, 10), mid, segment(3, 20, 30))
    links = [event(k, 'hidden_interval') for k in (3, 2)]
    out, (entry,) = motion.repair_motion(rows, court, links, reg())
    assert entry['method'] == 'hidden_interval' and entry['tracks'] == [1, 2, 3]
    assert out['track_id'].n_unique() == 1 and len(entry['feet']) == 8
    assert all(e['after_m'] == 0 for e in entry['edges'])
    links[0].update(evidence='edit_gallery')
    assert motion.repair_motion(rows, court, links, reg())[0].equals(rows)
    moved = rows.with_columns(foot_x=pl.when(pl.col('track_id') == 3).then(300.0).otherwise(pl.col('foot_x')))
    multi = dict(reason='accepted', evidence='stationary_exchange', identity_links=[[1, 2], [1, 3]])
    assert motion.repair_motion(moved, court, [multi], reg())[0].equals(moved)


def test_interpolated_observations_in_state_and_stale_sources(court):
    a, b = segment(1, 0, 10), segment(2, 11, 28)
    b[0].update(y2=128.0, foot_y=128.0)
    rows = frame(a, b)
    out, (entry,) = motion.repair_motion(rows, court, [event()], reg())
    assert entry['method'] == 'bracket' and entry['reason'] == 'accepted'
    filled = [[entry['root'], r['frame'], *r['after']] for r in entry['feet']]
    state = project_tracks(out, court)
    marked = motion.mark_interpolated(state, out, filled)
    assert marked.filter(pl.col('interpolated'))['frame_id'].to_list() == [10, 11]
    assert marked.drop('interpolated').equals(state.drop('interpolated'))
    with pytest.raises(ValueError):
        motion.mark_interpolated(state, out, filled * 2)
    with pytest.raises(ValueError):
        motion.mark_interpolated(state, out, [[1, 11, 10.0, 12.0]])
    with pytest.raises(ValueError):
        motion.mark_interpolated(state.filter(pl.col('frame_id') != 11), out, filled)


def test_no_alternate_identity_can_enter_the_group(court):
    rows = frame(segment(1, 0, 10), segment(2, 11, 25), segment(3, 11, 25))
    assert motion.repair_motion(rows, court, [], reg())[0].equals(rows)
    assert motion.repair_motion(rows, court, [event()], None)[0].equals(rows)
    for other in (event(), dict(event(), identity_link=[3, 2])):
        with pytest.raises(ValueError):
            motion.repair_motion(rows, court, [event(), other], reg())
    with pytest.raises(ValueError):
        motion.remaining_aliases({2: 3}, [dict(reason='accepted', root=1, tracks=[1, 2])])


def test_skip_external_labels_and_require_features(venue, monkeypatch):
    data = observations(segment(1, 0, 20))
    with pytest.raises(ValueError, match='V43'):
        associate_people(data, venue, identity_version='v43')
    monkeypatch.setattr(motion, 'repair_motion', lambda *args: pytest.fail('external labels'))
    out = associate_people(
        data, venue, identity_version='v43', embeddings=np.ones((len(data), 2)), kit=np.zeros((len(data), *SHAPE))
    )
    assert not out.motion_repairs and out.rows.height == data.height
