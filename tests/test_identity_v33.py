"""Recovery may add a well-supported continuation, never reassign an existing one."""

from dataclasses import replace

import numpy as np
import pytest

from aifootball.perception.association import associate_people
from test_association import observations
from test_stitch import _track


def pause():
    a = _track(5, 0)
    b = _track(9, 2.4, foot_x=112)
    for r in b[:10]:
        r['conf'] = 0.3
    return a, b


def replay(venue, *parts, reverse=False, embeddings=True):
    rows = observations(*parts)
    if reverse:
        rows = rows.reverse()
    vec = np.tile([0.6, 0.8], (len(rows), 1)) if embeddings else None
    return associate_people(rows, venue, identity_version='v33', embeddings=vec)


def test_recover_past_an_occlusion_and_preserve_sources(venue):
    a, b = pause()
    old = associate_people(observations(a, b), venue, identity_version='v32', embeddings=np.ones((40, 2)))
    assert old.decisions[0]['reason'] == 'no_clean_sample'
    res = replay(venue, a, b)
    assert res.rows['track_id'].unique().to_list() == [5]
    assert res.rows.drop('track_id').equals(old.rows.drop('track_id'))
    assert res.decisions[0]['reason'] == 'no_clean_sample'
    assert res.recovery[0]['reason'] == 'accepted'
    assert res.recovery[0]['clean'][1] == 8
    again = replay(venue, a, b, reverse=True)
    assert again.rows.equals(res.rows) and again.recovery == res.recovery


@pytest.mark.parametrize(
    'bad',
    ['team', 'goalkeeper', 'unknown', 'bench', 'speed', 'dirty', 'time', 'unavailable', 'overlap', 'negative_reid'],
)
def test_recovery_cannot_override_gates(venue, bad):
    a, b = pause()
    if bad == 'team':
        for r in b:
            r['team'] = 'B'
    if bad in ('goalkeeper', 'unknown'):
        for r in b:
            r['role'] = bad
    if bad == 'bench':
        venue = replace(venue, bench=(8, 15, 0))
        for r in a + b:
            r['foot_y'] = 9
    if bad == 'speed':
        for r in b:
            r['foot_x'] += 150
    if bad == 'dirty':
        for r in b:
            r['conf'] = 0.2
    if bad == 'time':
        venue = replace(venue, max_gap_s=0.25)
    if bad == 'overlap':
        for r in b:
            r['ts'] -= 0.6
            r['frame_id'] -= 6
    if bad == 'negative_reid':
        vec = np.ones((40, 2))
        vec[20:] *= -1
        res = associate_people(observations(a, b), venue, identity_version='v33', embeddings=vec)
    else:
        res = replay(venue, a, b, embeddings=bad != 'unavailable')
    assert res.rows['track_id'].n_unique() == 2
    assert not any(e['reason'] == 'accepted' for e in res.recovery)


def test_competing_visible_teammate_blocks_recovery(venue):
    a, b = pause()
    player = _track(7, 0, 4.4, foot_x=143)
    res = replay(venue, a, b, player)
    assert res.rows['track_id'].n_unique() == 3
    assert res.recovery[0]['reason'] == 'distractor'


def test_recovery_keeps_an_existing_link_intact(venue):
    a, b = pause()
    c = _track(11, 4.5, foot_x=124)
    old = associate_people(observations(a, b, c), venue, identity_version='v32')
    assert old.rows['track_id'].n_unique() == 2
    new = replay(venue, a, b, c)
    assert new.rows['track_id'].n_unique() == 1
    assert new.rows['fragment_id'].unique().sort().to_list() == [5, 9, 11]


def test_terminal_fragment_is_not_the_path_id(venue):
    a = _track(1, 0)
    b = _track(5, 2.1, foot_x=111)
    c = _track(9, 4.5, foot_x=124)
    for r in c[:10]:
        r['conf'] = 0.3
    res = replay(venue, a, b, c)
    assert res.rows['track_id'].unique().to_list() == [1]
    (edge,) = res.recovery
    assert (edge['left_id'], edge['from'], edge['to'], edge['right_id']) == (1, 5, 9, 9)


def test_disappearing_neighbours_indicate_a_scene_reset(venue):
    a, b = pause()
    before = [_track(k, 0, foot_x=pos) for k, pos in [(2, 200), (3, 300)]]
    after = [_track(k, 2.4, foot_x=pos) for k, pos in [(6, 200), (7, 300)]]
    res = replay(venue, a, b, *before, *after)
    edge = next(e for e in res.recovery if e['left_id'] == 5 and e['right_id'] == 9)
    assert edge['reason'] == 'scene_reset'
    assert res.rows.filter(res.rows['fragment_id'].is_in([5, 9]))['track_id'].n_unique() == 2


def test_cropped_corner_needs_independent_evidence(venue):
    a, b = pause()
    for r in a + b:
        r.update(x1=0, y2=100)
    res = replay(replace(venue, frame_width=640, frame_height=100), a, b)
    assert res.recovery[0]['reason'] == 'cropped'
    assert res.rows['track_id'].n_unique() == 2


def test_default_without_bank_exactly_preserves_v32(venue):
    raw = observations(*pause())
    old = associate_people(raw, venue, identity_version='v32')
    new = associate_people(raw, venue, identity_version='v35')
    assert new.rows.equals(old.rows)
    assert new.decisions == old.decisions
    assert not new.recovery


def test_recovery_must_not_undo_a_cut_through_another_player(venue):
    # A and C share a raw ID. They were separated by a long tracker loss.
    a, b = pause()
    c = _track(5, 5.0, foot_x=125)
    for r in c[:10]:
        r['conf'] = 0.3
    res = replay(venue, a, b, c)
    assert [e['reason'] for e in res.recovery] == ['accepted', 'chain_split']
    assert res.rows['track_id'].n_unique() == 2


def test_two_clean_embeddings_are_required_on_each_side(venue):
    a, b = pause()
    vectors = np.ones((40, 2))
    vectors[20:-1] = 0
    res = associate_people(observations(a, b), venue, identity_version='v35', embeddings=vectors)
    assert res.rows['track_id'].n_unique() == 2
    assert res.recovery[0]['reason'] == 'no_reid'
    assert res.recovery[0]['descriptors'] == [12, 1]


def test_reject_only_new_links_on_projected_jump(venue, monkeypatch):
    from types import SimpleNamespace

    from aifootball.perception import gap_recovery

    a, b = pause()
    c = _track(11, 4.5, foot_x=124)
    baseline = associate_people(observations(a, b, c), venue, identity_version='v32', embeddings=np.ones((60, 2)))

    def fail_projection(state, speed):
        assert state['track_id'].unique().to_list() == [5]
        return SimpleNamespace(invalid=False, jumps=[{'track_id': 5}])

    monkeypatch.setattr(gap_recovery, 'audit_steps', fail_projection)
    result = replay(venue, a, b, c)
    assert result.rows.equals(baseline.rows)
    assert result.recovery[0]['reason'] == 'path_rejected'


def test_two_stationary_teammates_cannot_teleport_during_a_pause(venue):
    a, b = pause()
    for r in a:
        r['foot_x'] = 100
    for r in b:
        r['foot_x'] = 122
    res = replay(venue, a, b)
    assert res.rows['track_id'].n_unique() == 2
    assert res.recovery[0]['reason'] == 'stationary_jump'
