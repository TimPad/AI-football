"""Only tiny generated clips. No match footage, participant data or network requests."""

import json
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from kit_clock import infer_ticks, validate_clock
from kit_release import assemble


def test_boundaries_handle_stoppage_and_resume():
    crops = np.zeros((90, 3, 4), dtype=np.uint8)
    crops[8:66] = 180
    assert infer_ticks(crops, 25, 599, 601) == [(0, 599), (8, 600), (66, 601)]
    assert infer_ticks(crops[9:65], 25, 600, 600) == [(0, 600)]


def test_unreadable_clock_does_not_invent_transitions():
    with pytest.raises(ValueError):
        infer_ticks(np.zeros((90, 4, 4)), 30, 20, 22)


@pytest.mark.parametrize(
    'bad',
    [
        [],
        [[1, 1, 1, 0, 45]],
        [[0, 0, 1, 0, 50]],
        [[0, 2, True, 0, 102]],
        [[0, 2, 1, -1, 50]],
        [[0, 1, 1, 2, 0], [0, 2, 1, 2, 0]],
        [[0, 1, 1, 2, 0], [2, 1, 1, 2, 1]],
    ],
)
def test_bad_timeline(bad):
    with pytest.raises(ValueError):
        validate_clock(bad, 2)


def test_separate_release_with_reviewed_clock(tmp_path, monkeypatch):
    manifest, source, details, ticks, mesh, logo, credits, out = [
        tmp_path / p for p in ('manifest', 'scenes', 'info', 'times', 'mesh', 'logo.png', 'credits', 'out')
    ]
    mid = str(UUID(int=4))
    key = mid + '/1.json'
    for folder in (source / mid, details, mesh):
        folder.mkdir(parents=True)
    (source / key).write_text('{"frames":[{"b":null},{"b":[1,2,0.12]}],"fps":25,"motion":"test"}')
    before = (source / key).read_bytes()
    manifest.write_text(json.dumps({'name': 'test', 'matches': {mid: {'starts': [0], 'protocol': 'finished'}}}))
    (details / (mid + '.json')).write_text(
        json.dumps(
            dict(
                id=mid,
                public_protocol_id='finished',
                status='ended',
                scheduled_at='2026-07-01T10:00:00Z',
                tournament=dict(timezone='UTC', season='2026', id='league'),
                home_name='Red',
                away_name='Blue',
            )
        )
    )
    logo.write_bytes(b'placeholder')
    credits.write_text('fixture')
    ticks.write_text('{}')

    def bundle(args, *, env, cwd, check):
        assert check and env['KIT_HALL'] == '1' and Path(env['KIT_TOURNAMENT_LOGO']) == logo
        (cwd / 'pack' / 'engine.js').write_text('fixture')
        (cwd / 'pack' / 'credits.txt').write_text('fixture')

    monkeypatch.setattr('kit_release.subprocess.run', bundle)
    args = (manifest, source, details, ticks, mesh, logo, credits, out)
    with pytest.raises(ValueError):
        assemble(*args)
    assert not out.exists()
    events = [[0, 1, 0, 0, 123], [1, 1, 1, 0, 123]]
    ticks.write_text(json.dumps({key: events}))
    result = assemble(*args)
    assert result == json.loads((out / 'replay-pack.json').read_bytes())
    assert result['name'].startswith('replays-')
    clip = json.loads((out / 'pack' / key).read_bytes())
    assert clip.pop('scoreboard') == events
    assert clip.pop('matchBoard')['away'] == 'Blue'
    assert clip == json.loads(before)
    assert (source / key).read_bytes() == before
    with pytest.raises(ValueError):
        assemble(*args)
