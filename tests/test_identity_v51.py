"""Synthetic motion, visibility and appearance evidence for keeper crossings."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_crossings import repair_keeper_crossings
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part

fid = pl.col('frame_id')
tid = pl.col('track_id')


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def _scene(rows, *, edges=(), context=(), intervals=()):
    # Each synthetic person stays at a fixed location. The tracker changes
    # their ID, while the feature bank stays indexed by the original detection.
    _, person = np.unique(rows['foot_x'].to_numpy(), return_inverse=True)
    features, kit = appearance(rows, person)
    return dict(
        rows=rows,
        features=features,
        kit=kit,
        registration=reg(),
        motion=[],
        contacts=[],
        edges=edges,
        context=context,
        intervals=intervals,
    )


def _set(scene, mask, **changes):
    rows = scene['rows']
    scene['rows'] = rows.with_columns(
        **{
            key: pl.when(mask).then(pl.lit(value, dtype=rows.schema[key])).otherwise(key)
            for key, value in changes.items()
        }
    )


def _accepted(court, scene):
    rows = scene['rows']
    out, journal = repair_keeper_crossings(venue=court, **scene)
    assert_intact(rows, out)
    (event,) = journal
    assert event['reason'] == 'accepted'
    assert json.loads(json.dumps(journal, allow_nan=False)) == journal
    reverse = dict(scene, rows=rows.reverse(), registration=scene['registration'].reverse(), edges=scene['edges'][::-1])
    other, log = repair_keeper_crossings(venue=court, **reverse)
    assert other.reverse().equals(out) and log == journal
    repeated, _ = repair_keeper_crossings(venue=court, **dict(scene, rows=out))
    assert repeated.equals(out)
    live = exclude_duplicates(out, event['ignored']) if event['ignored'] else out
    state = project_tracks(live, court, exclusive_keepers=True)
    audit = audit_steps(state, court.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    assert not state.filter(pl.col('role') == 'goalkeeper').select('team', 'frame_id').is_duplicated().any()
    return out, event, state


def _rejected(court, scene):
    out, journal = repair_keeper_crossings(venue=court, **scene)
    assert out.equals(scene['rows'])
    assert all(e['reason'] != 'accepted' and not e['ignored'] for e in journal)
    json.dumps(journal, allow_nan=False)
    return journal


def _duplicate_exit():
    # A fallen keeper disappears. The tracker follows an opponent who is
    # already observed under a different, split raw path with a taller box.
    rows = frame(
        part(1, 0, 18, 40), part(1, 20, 23, 82), part(2, 0, 22, 82, 'B'), part(4, 22, 30, 82, 'B'), part(3, 22, 45, 40)
    )
    context = [
        dict(
            track_id=1,
            team='A',
            changed=True,
            reason='distinct_kit',
            observations=18,
            evidence={'anchors': {'after': {'track': 3}}},
        )
    ]
    scene = _scene(rows, context=context)
    _set(scene, (tid == 1) & (fid >= 20), role='player', visibility='occluded', y2=90.0, foot_y=90.0)
    _set(scene, tid == 3, role='goalkeeper')
    _set(scene, tid == 4, raw_track_id=2, team=None, role='unknown')
    return scene


def test_nested_duplicates_are_isolated_without_losing_either_person(court):
    scene = _duplicate_exit()
    out, event, state = _accepted(court, scene)
    assert event['mode'] == 'duplicate_exit'
    assert event['witnesses'] == [2, 4]
    assert event['ignored'] == [[5, i] for i in range(20, 23)]
    assert [a['frames'] for a in event['edges']] == [[17, 22]]
    assert out.filter(tid == 5).select('role', 'team').unique().rows() == [('unknown', None)]
    assert out.filter(tid.is_in([2, 4])).equals(scene['rows'].filter(tid.is_in([2, 4])))
    assert state.filter(tid == 1)['frame_id'].sort().to_list() == list(range(45))
    assert state.filter(pl.col('interpolated'))['frame_id'].sort().to_list() == list(range(18, 22))
    assert 5 not in state['track_id']


@pytest.mark.parametrize(
    'bad',
    [
        'no_anchor',
        'dirty_return',
        'clean_tail',
        'different_top',
        'different_witness',
        'witness_clock',
        'duplicate_clock',
        'unconfirmed_team',
        'mixed_raw',
        'own_raw',
        'same_team',
        'third_box',
        'kit',
        'camera',
        'bench',
        'arrival',
        'occupied',
        'protected_move',
    ],
)
def test_duplicate_isolation_requires_unique_evidence_at_every_frame(court, bad):
    scene = _duplicate_exit()
    if bad == 'no_anchor':
        scene['context'][0]['evidence'] = {}
    elif bad == 'dirty_return':
        _set(scene, tid == 3, visibility='occluded')
    elif bad == 'clean_tail':
        _set(scene, (tid == 1) & (fid == 21), visibility='clean')
    elif bad == 'different_top':
        _set(scene, (tid == 2) & (fid == 21), y1=60.0)
    elif bad == 'different_witness':
        _set(scene, tid == 4, raw_track_id=4)
    elif bad == 'witness_clock':
        _set(scene, (tid == 2) & (fid == 21), ts=0.85)
    elif bad == 'duplicate_clock':
        _set(scene, (tid == 1) & (fid == 22), ts=0.89)
    elif bad == 'unconfirmed_team':
        _set(scene, tid == 2, team=None)
    elif bad == 'mixed_raw':
        _set(scene, (tid == 1) & (fid == 22), raw_track_id=10)
    elif bad == 'own_raw':
        _set(scene, tid.is_in([2, 4]), raw_track_id=1)
    elif bad == 'same_team':
        _set(scene, tid == 2, team='A')
    elif bad == 'third_box':
        rows = scene['rows']
        extra = rows.filter((tid == 2) & (fid == 20)).with_columns(track_id=pl.lit(8, dtype=pl.Int32))
        scene['rows'] = pl.concat([rows, extra])
    elif bad == 'kit':
        scene['kit'][scene['rows'].filter(tid == 3)['_sample'].to_numpy()] += 50
    elif bad == 'camera':
        scene['registration'] = reg(weak=[19])
    elif bad == 'bench':
        court = replace(court, bench=(3, 5, 10))
    elif bad == 'arrival':
        _set(scene, tid == 3, foot_x=200.0)
    elif bad == 'occupied':
        _set(scene, (tid == 2) & (fid == 19), role='goalkeeper', team='A')
    elif bad == 'protected_move':
        scene['contacts'] = [dict(reason='accepted', moves=[dict(owner=3, source=8)])]
    _rejected(court, scene)


def _transfer():
    # A known field player continues on both sides of a short unknown
    # segment. The two raw tracker IDs are exchanged at the occlusion.
    rows = frame(
        part(1, 0, 20, 40), part(1, 20, 24, 70), part(2, 0, 20, 70, 'B'), part(2, 24, 48, 70, 'B'), part(3, 20, 48, 40)
    )
    edges = [dict(other_id=1, track_id=3, frame=i, changed=True, reason='transfer') for i in range(20, 24)]
    scene = _scene(rows, edges=edges)
    _set(scene, (tid == 1) & (fid >= 20), role='unknown', team=None, visibility='occluded')
    _set(scene, (tid == 2) & (fid >= 24), raw_track_id=1, fragment_id=4)
    _set(scene, tid == 3, raw_track_id=2, role='goalkeeper')
    return scene


def test_transfer_recovers_both_ends_of_a_short_insertion(court):
    scene = _transfer()
    # Invalid features on the occluded interval must never enter a profile.
    q = scene['rows'].filter(pl.col('visibility') == 'occluded')['_sample'].to_numpy()
    scene['features'].index[q] = -1
    scene['kit'][q] = np.nan
    out, event, state = _accepted(court, scene)
    assert event['mode'] == 'transfer'
    assert not event['ignored'] and not event['feet']
    assert [(e['owner'], e['frames']) for e in event['edges']] == [(1, [19, 20]), (2, [19, 20]), (2, [23, 24])]
    assert out.select('track_id', 'team', 'role').unique().sort('track_id').rows() == [
        (1, 'A', 'goalkeeper'),
        (2, 'B', 'player'),
    ]
    assert out.filter(tid == 2)['frame_id'].to_list() == list(range(48))
    assert len(state) == len(out) and not state['interpolated'].any()


@pytest.mark.parametrize(
    'bad',
    [
        'partial',
        'raw',
        'end_raw',
        'clean',
        'entry_speed',
        'exit_speed',
        'exit_camera',
        'field_kit',
        'missing_vectors',
        'motion',
        'contact',
        'occupied',
    ],
)
def test_failed_insertion_is_atomic(court, bad):
    scene = _transfer()
    if bad == 'partial':
        scene['edges'][1]['changed'] = False
    elif bad == 'raw':
        _set(scene, tid == 3, raw_track_id=8)
    elif bad == 'end_raw':
        _set(scene, (tid == 2) & (fid >= 24), raw_track_id=8)
    elif bad == 'clean':
        _set(scene, (tid == 1) & (fid == 21), visibility='clean')
    elif bad in ('entry_speed', 'exit_speed'):
        frame_id = 20 if bad == 'entry_speed' else 23
        _set(scene, (tid == 1) & (fid == frame_id), foot_x=150.0)
    elif bad == 'exit_camera':
        scene['registration'] = reg(weak=[24])
    elif bad == 'field_kit':
        scene['kit'][scene['rows'].filter((tid == 2) & (fid >= 24))['_sample'].to_numpy()] += 80
    elif bad == 'missing_vectors':
        scene['features'].index[:] = -1
    elif bad == 'motion':
        scene['motion'] = [dict(root=8, edges=[dict(target=2)])]
    elif bad == 'contact':
        scene['contacts'] = [dict(reason='accepted', tracks=[1])]
    elif bad == 'occupied':
        rows = scene['rows']
        other = rows.filter((tid == 3) & (fid == 26)).with_columns(track_id=pl.lit(8, dtype=pl.Int32))
        scene['rows'] = pl.concat([rows, other])
    _rejected(court, scene)


def _exchange(*, earlier=False):
    # The role change is five frames late. Two impossible simultaneous steps
    # are explained by a swap, with clean evidence on all four sides.
    parts = [part(2, 0, 44, 54), part(2, 44, 74, 42), part(3, 20, 44, 42), part(3, 44, 74, 54)]
    if earlier:
        # The same keeper also collided with an opponent before returning
        # to goal. Shared boxes through frame 15 do not participate in ReID.
        parts += [
            part(4, 0, 14, 44, 'B'),
            part(4, 16, 20, 42, 'B'),
            part(5, 0, 16, 42, 'B'),
            part(5, 16, 38, 44, 'B'),
        ]
    intervals = [dict(track_id=2, changed=True, reason='separated_roles', proposal='A')]
    scene = _scene(frame(*parts), intervals=intervals)
    _set(scene, (tid == 2) & (fid >= 49), role='goalkeeper')
    _set(scene, fid.is_between(42, 45), visibility='occluded')
    if earlier:
        _set(scene, tid == 3, raw_track_id=4)
        _set(scene, ((tid == 4) & (fid >= 16)) | ((tid == 5) & fid.is_between(14, 15)), visibility='occluded')
    return scene


@pytest.mark.parametrize('earlier', [False, True])
def test_exchange_uses_physical_cut_and_follows_the_keeper_through_a_previous_fall(court, earlier):
    scene = _exchange(earlier=earlier)
    out, event, _ = _accepted(court, scene)
    assert (event['mode'], event['cut'], event['role_frame']) == ('exchange', 44, 49)
    keeper = 5 if earlier else 3
    assert out.filter(tid == keeper).select('role', 'team').unique().rows() == [('goalkeeper', 'A')]
    assert out.filter(tid == keeper)['frame_id'].to_list() == list(range(0 if earlier else 20, 74))
    assert out.filter(tid == 2)['frame_id'].to_list() == list(range(74))
    assert out.filter(tid == 2)['role'].unique().to_list() == ['player']
    assert out.filter(tid == keeper)['foot_x'].unique().to_list() == [42.0]
    assert out.filter(tid == 2)['foot_x'].unique().to_list() == [54.0]
    assert not event['ignored']
    if earlier:
        assert event['earlier_cut'] == 16 and len(event['edges']) == 5
        assert out.filter(tid == 4).select('role', 'team', 'foot_x').unique().rows() == [('player', 'B', 44.0)]
        assert out.filter(tid == 4)['frame_id'].to_list() == [*range(14), *range(16, 38)]
    else:
        assert 'earlier_cut' not in event and len(event['edges']) == 2


@pytest.mark.parametrize(
    'bad',
    [
        'role_only',
        'single_jump',
        'too_late',
        'foreign',
        'no_contact',
        'camera',
        'invalid_entry',
        'speed',
        'dirty',
        'chroma',
        'weak_margin',
        'two_candidates',
        'two_claims',
        'protected',
        'projection',
    ],
)
def test_delay_in_role_assignment_alone_cannot_authorize_an_exchange(court, bad):
    scene = _exchange()
    if bad == 'role_only':
        _set(scene, tid == 2, foot_x=54.0)
        _set(scene, tid == 3, foot_x=42.0)
    elif bad == 'single_jump':
        _set(scene, tid == 3, foot_x=42.0)
    elif bad == 'too_late':
        _set(scene, (tid == 2) & (fid < 62), role='player')
    elif bad == 'foreign':
        _set(scene, tid == 3, team='B')
    elif bad == 'no_contact':
        _set(scene, tid == 3, x1=90.0, x2=110.0)
    elif bad == 'camera':
        scene['registration'] = reg(weak=[43])
    elif bad == 'invalid_entry':
        _set(scene, (tid == 3) & (fid == 44), in_pitch=False)
    elif bad == 'speed':
        _set(scene, (tid == 3) & (fid >= 44), foot_x=200.0)
    elif bad == 'dirty':
        _set(scene, (tid == 3) & (fid >= 44), visibility='occluded')
    elif bad == 'chroma':
        q = scene['rows'].filter((tid == 2) & (fid >= 44))['_sample'].to_numpy()
        scene['kit'][q, 0, :, 1] += 20
    elif bad == 'weak_margin':
        scene['features'].index[:] = 0
    elif bad == 'two_candidates':
        rows = scene['rows']
        other = rows.filter(tid == 3).with_columns(track_id=pl.lit(7, dtype=pl.Int32))
        scene['rows'] = pl.concat([rows, other])
    elif bad == 'two_claims':
        scene['intervals'] *= 2
    elif bad == 'protected':
        scene['contacts'] = [dict(reason='accepted', ignored=[[3, 43]])]
    elif bad == 'projection':
        _set(scene, (tid == 2) & (fid >= 62), foot_x=300.0)
    log = _rejected(court, scene)
    if bad == 'two_claims':
        assert [e['reason'] for e in log] == ['ambiguous', 'ambiguous']
    if bad == 'projection':
        assert log[0]['reason'] == 'projection'


def test_protected_earlier_path_prevents_partial_reassignment(court):
    scene = _exchange(earlier=True)
    scene['motion'] = [dict(root=4, edges=[])]
    (event,) = _rejected(court, scene)
    assert event['reason'] == 'protected'


@pytest.mark.parametrize('bad', ['clean_tail', 'before_fall_kit'])
def test_unconfirmed_previous_contact_stays_untouched(court, bad):
    scene = _exchange(earlier=True)
    if bad == 'clean_tail':
        _set(scene, (tid == 4) & (fid == 18), visibility='clean')
    else:
        # A rejected extension must not leak its scores into the accepted exchange.
        q = scene['rows'].filter((tid == 5) & (fid < 14))['_sample'].to_numpy()
        scene['kit'][q] += 60
    out, journal = repair_keeper_crossings(venue=court, **scene)
    assert journal[0]['reason'] == 'accepted' and 'earlier_cut' not in journal[0]
    assert set(journal[0]['appearance']) == {'keeper', 'field'}
    assert out.filter(tid.is_in([4, 5])).equals(scene['rows'].filter(tid.is_in([4, 5])))
    assert out.filter(tid == 3)['frame_id'].to_list() == list(range(20, 74))


@pytest.mark.parametrize('missing', ['features', 'kit', 'registration'])
def test_unavailable_evidence_leaves_original_rows(court, missing):
    scene = _duplicate_exit()
    scene[missing] = None
    assert _rejected(court, scene) == []
