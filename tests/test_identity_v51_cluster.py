"""Synthetic nested detections during a four-person collision."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_crossings import repair_keeper_crossings
from aifootball.perception.motion_repair import mark_interpolated
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, part


def _cluster():
    # Physical paths. One keeper, two field players and an opponent.
    # The field player behind the contact loses the bottom of their box.
    rows = frame(
        part(1, 0, 20, 45),
        part(1, 22, 44, 74),
        part(2, 0, 20, 74),
        part(3, 19, 60, 45),
        part(4, 0, 32, 106, 'B'),
        part(4, 32, 60, 74, 'B'),
        part(5, 0, 27, 105),
        part(6, 27, 29, 74),
        part(7, 30, 35, 106),
        part(7, 36, 60, 105),
        part(8, 31, 35, 105, 'B'),
        part(8, 35, 60, 106, 'B'),
    )
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    x = rows['foot_x'].to_numpy()
    _, person = np.unique(x, return_inverse=True)
    features, kit = appearance(rows, person)
    short = ((k == 1) & (t >= 16)) | (k == 6)
    tall = (k == 4) & (t >= 32) & (t < 38)
    wide = (k == 8) & (t >= 35)
    keeper = ((k == 1) & (t < 20)) | ((k == 3) & (t > 19))
    unknown = ((k == 1) & (t >= 22)) | ((k == 3) & (t == 19)) | (k == 6)
    crowded = short | tall | unknown | (np.isin(k, [4, 7, 8]) & (t >= 30) & (t < 38))
    bottom = np.where(short, 87.0, np.where(tall, 115.0, 100.0)).astype(np.float32)
    rows = rows.with_columns(
        raw_track_id=pl.Series(np.select([k == 3, np.isin(k, [6, 7])], [2, 5], default=k).astype(np.int32)),
        role=pl.Series(np.select([keeper, unknown], ['goalkeeper', 'unknown'], default='player')),
        team=pl.when(pl.Series(unknown)).then(None).otherwise('team'),
        visibility=pl.Series(np.where(crowded, 'occluded', 'clean')),
        in_pitch=pl.Series(~((k == 1) & (t >= 16) & (t < 20))),
        foot_y=pl.Series(bottom),
        y2=pl.Series(bottom),
        x1=pl.Series((x - np.where(wide, 16, 10)).astype(np.float32)),
        x2=pl.Series((x + np.where(wide, 16, 10)).astype(np.float32)),
    )
    edges = [dict(track_id=3, other_id=1, reason='transfer', changed=True, frame=i) for i in range(22, 44)]
    return dict(
        rows=rows,
        features=features,
        kit=kit,
        registration=reg(),
        motion=[],
        contacts=[],
        edges=edges,
        context=[],
        intervals=[],
    )


def test_four_routes_preserve_measurements_and_mark_estimated_positions(venue):
    court = replace(venue, frame_width=400, frame_height=200)
    data = _cluster()
    src = data['rows']
    out, journal = repair_keeper_crossings(venue=court, **data)
    (event,) = journal
    assert event['reason'] == 'accepted', event
    assert event['mode'] == 'cluster'
    assert len(event['ignored']) == 17
    assert len(event['feet']) == 19
    assert len(out) == len(src)
    frozen = ['frame_id', 'ts', 'raw_track_id', '_sample', 'x1', 'y1', 'x2', 'y2', 'conf']
    assert src.select(frozen).equals(out.select(frozen))
    assert out.select('fragment_id', 'raw_track_id', 'track_id').unique().height == out['fragment_id'].n_unique()
    live = exclude_duplicates(out, event['ignored'])
    assert not live.select('track_id', 'frame_id').is_duplicated().any()
    assert live['in_pitch'].all()
    for owner, x in [(1, 45), (2, 74), (4, 106), (5, 105)]:
        path = live.filter(pl.col('track_id') == owner)
        assert set(path['foot_x']) == {x}
        assert set(path['foot_y']) == {100.0}
        assert set(path['team']) == ({'B'} if owner == 4 else {'A'})
        assert set(path['role']) == ({'goalkeeper'} if owner == 1 else {'player'})
    state = project_tracks(live, court, exclusive_keepers=True)
    positions = [[e['owner'], e['frame'], *e['after']] for e in event['feet']]
    state = mark_interpolated(state, live, positions)
    assert state.filter(pl.col('interpolated')).height >= len(positions)
    assert not audit_steps(state, 10).jumps
    data.update(rows=src.reverse(), edges=data['edges'][::-1])
    other, log = repair_keeper_crossings(venue=court, **data)
    assert other.reverse().equals(out) and log == journal


@pytest.mark.parametrize(
    'bad', ['camera', 'kit', 'duplicate', 'crop', 'support', 'time', 'occluded', 'late_step', 'occupied', 'protected']
)
def test_cluster_is_atomic(venue, bad):
    data = _cluster()
    t, k = pl.col('frame_id'), pl.col('track_id')

    def alter(mask, key, value):
        rows = data['rows']
        data['rows'] = rows.with_columns(
            **{key: pl.when(mask).then(pl.lit(value, dtype=rows.schema[key])).otherwise(key)}
        )

    if bad == 'camera':
        data['registration'] = reg(weak=[34])
    elif bad == 'kit':
        data['kit'][(data['rows']['track_id'] == 4).to_numpy()] = 200
    elif bad == 'duplicate':
        alter(k == 6, 'x1', 20)
    elif bad == 'crop':
        alter((k == 1) & (t == 17), 'y1', 40)
    elif bad == 'support':
        alter((k == 2) & (t >= 12), 'in_pitch', False)
    elif bad == 'time':
        alter((k == 6) & (t == 28), 'ts', 1.125)
    elif bad == 'occluded':
        alter(k == 4, 'visibility', 'occluded')
    elif bad == 'late_step':
        alter((k == 8) & (t == 35), 'foot_x', 180)
    elif bad == 'occupied':
        alter(k == 5, 'role', 'goalkeeper')
    else:
        data['contacts'] = [dict(reason='accepted', tracks=[8])]
    result, events = repair_keeper_crossings(venue=replace(venue, frame_width=400, frame_height=200), **data)
    assert result.equals(data['rows'])
    assert events[0]['reason'] != 'accepted'
