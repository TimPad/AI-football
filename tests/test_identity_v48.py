"""V48 only changes automatic keeper labels at supported observation boundaries."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_edges import recover_keeper_edges
from aifootball.state.project import project_identity_tracks as project_tracks


def _scene(*, other=True, second=False, defect=''):
    observations, samples, intervals = [], [], []

    def add(tid, frame, role, team, *, front=False, clean=False, clipped=False, field=False):
        changed = frame == 10 and tid == 2
        y1 = 50 if front else 10
        x2 = 80 if changed and defect == 'wide' else 35
        foot_x = -16 if clipped else 10
        if changed and defect == 'far':
            foot_x = 130
        observations.append(
            dict(
                track_id=tid,
                frame_id=frame,
                ts=frame / 20,
                role=role,
                team=team,
                x1=5,
                x2=x2,
                y1=y1,
                y2=70 if clipped else 100,
                raw_track_id=tid + (100 if changed and defect == 'raw' else 0),
                foot_x=foot_x,
                foot_y=100,
                in_pitch=not clipped,
                visibility='clean' if clean else 'occluded',
            )
        )
        samples.append(np.full((2, 3, 3), 120 if field else 50, dtype=np.float32))

    if other:
        for i in range(14 + int(defect == 'return')):
            add(
                1,
                i,
                'goalkeeper',
                'A',
                front=10 <= i < 14 and defect != 'nested',
                field=10 <= i < 14 and defect != 'same_kit',
                clean=(i < 9 and defect != 'weak_owner') or defect == 'clean_owner',
            )
    for candidate in [2, 3] if second else [2]:
        first = 11 if candidate == 3 and defect == 'partial' else 9
        for i in range(first, 24):
            known = i >= 14
            add(
                candidate,
                i,
                'goalkeeper' if known else 'unknown',
                'A' if known else None,
                clean=known and defect != 'hidden',
                clipped=i == 10 and defect in ('clipped', 'bad_color'),
                field=defect == 'bad_color' and i == 10,
            )
        intervals.append(
            dict(
                track_id=candidate,
                proposal='A',
                reason='free_interval',
                changed=True,
                intervals=[dict(track_id=candidate, first=first, last=13, action='abstain')],
                evidence=dict(field_margin=40, rival_margin=50, samples=6),
            )
        )
    rows = pl.DataFrame(observations).with_row_index('_sample')
    reg = pl.DataFrame(
        dict(frame_id=range(24), status=['weak' if i == 10 and defect == 'weak' else 'ok' for i in range(24)])
    )
    return rows, np.stack(samples), reg, intervals


def test_foreground_transfer_keeps_duplicate_and_motion(venue):
    t, k, r, e = _scene()
    out, log = recover_keeper_edges(t, venue, k, r, e)
    assert out.drop('role', 'team').equals(t.drop('role', 'team'))
    assert [a['reason'] for a in log] == ['occupied'] + ['transfer'] * 4
    assert out.filter(pl.col('frame_id') == 9).select('track_id', 'role').rows() == [(1, 'goalkeeper'), (2, 'unknown')]
    assert out.filter(pl.col('frame_id') == 10).select('track_id', 'role', 'team').rows() == [
        (1, 'unknown', None),
        (2, 'goalkeeper', 'A'),
    ]
    slots = out.filter(pl.col('role') == 'goalkeeper').select('frame_id', 'team')
    assert slots.height == 24 and not slots.is_duplicated().any()
    assert (
        project_tracks(t, venue, exclusive_keepers=True)
        .drop('team', 'role')
        .equals(project_tracks(out, venue, exclusive_keepers=True).drop('team', 'role'))
    )
    repeat, again = recover_keeper_edges(t.reverse(), venue, k, r.reverse(), e)
    assert repeat.reverse().equals(out) and again == log
    json.dumps(log, allow_nan=False)
    assert recover_keeper_edges(out, venue, k, r, e)[0].equals(out)


@pytest.mark.parametrize('defect', ['nested', 'same_kit', 'return', 'hidden', 'weak_owner', 'clean_owner'])
def test_protected_incumbent(venue, defect):
    t, k, r, e = _scene(defect=defect)
    out, log = recover_keeper_edges(t, venue, k, r, e)
    assert out.equals(t) and not any(a['changed'] for a in log)


@pytest.mark.parametrize('defect', ['raw', 'wide', 'weak', 'far', 'bad_color', 'clipped', ''])
def test_free_edge_obeys_camera_box_and_path(venue, defect):
    t, k, r, e = _scene(other=False, defect=defect)
    out, log = recover_keeper_edges(t, venue, k, r, e)
    row = out.filter(pl.col('frame_id') == 10)
    assert row['role'][0] == ('goalkeeper' if defect in ('clipped', '') else 'unknown')
    if defect == 'clipped':
        assert not row['in_pitch'][0] and not log[1]['on_pitch']
        assert (
            project_tracks(t, venue, exclusive_keepers=True)
            .drop('team', 'role')
            .equals(project_tracks(out, venue, exclusive_keepers=True).drop('team', 'role'))
        )


@pytest.mark.parametrize('other,defect', [(True, ''), (True, 'partial'), (False, '')])
def test_competing_claims_are_order_independent_and_atomic(venue, other, defect):
    t, k, r, e = _scene(other=other, second=True, defect=defect)
    out, log = recover_keeper_edges(t, venue, k, r, e)
    assert out.equals(t) and not any(a['changed'] for a in log)
    assert recover_keeper_edges(t, venue, k, r, e[::-1])[1] == log


def test_only_verified_automatic_intervals(venue):
    t, k, r, e = _scene(other=False)
    for args in [(venue, None, r, e), (venue, k, None, e), (replace(venue, H=None), k, r, e), (venue, k, r, [])]:
        out, log = recover_keeper_edges(t, *args)
        assert out.equals(t) and not log
    e[0]['evidence']['samples'] = 0
    assert recover_keeper_edges(t, venue, k, r, e)[1] == []
