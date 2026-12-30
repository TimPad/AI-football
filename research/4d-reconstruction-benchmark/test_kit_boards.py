"""Only generated metadata and miniature synthetic clips are needed for these tests."""

import json
from uuid import UUID

import pytest
from kit_boards import fixture, prepare

MATCH = str(UUID(int=4))
PROTOCOL = str(UUID(int=6))


def scheduled():
    return dict(
        id=MATCH,
        public_protocol_id=PROTOCOL,
        tournament=dict(id='cup', timezone='Europe/Moscow', season='2026/27'),
        scheduled_at='2026-12-31T22:15:00Z',
        status='ended',
        home_name='Север',
        away_name='ФК «Запад»',
        internal='must not appear',
    )


def test_local_match_day_and_correct_club_order():
    assert fixture(scheduled(), MATCH, PROTOCOL) == dict(
        home='Север', away='ФК «Запад»', date='1 ЯНВАРЯ 2027', time='01:15 МСК', season='2026/27'
    )


@pytest.mark.parametrize(
    'bad',
    [
        dict(id='other'),
        dict(status='scheduled'),
        dict(public_protocol_id='old'),
        dict(scheduled_at='2026-01-01T10:00:00'),
        dict(away_name='  '),
        dict(home_name='test\nclub'),
    ],
)
def test_bad_public_information_fails_closed(bad):
    with pytest.raises(ValueError):
        fixture(scheduled() | bad, MATCH, PROTOCOL)


def test_poster_is_the_only_change_across_multi_scene_pack(tmp_path):
    source, details, manifest, out = [tmp_path / p for p in ['source', 'info', 'manifest', 'pack']]
    (source / MATCH).mkdir(parents=True)
    details.mkdir()
    manifest.write_text(json.dumps({'matches': {MATCH: {'protocol': PROTOCOL, 'starts': [1, 3]}}}))
    (details / f'{MATCH}.json').write_text(json.dumps(scheduled()))
    for i in [1, 2]:
        (source / MATCH / f'{i}.json').write_text(
            json.dumps(dict(frames=[dict(b=[0.1, 0.2, 0.3])], motion=f'joint-{i}'))
        )
    with pytest.raises(ValueError):
        prepare(manifest, source, details, source)
    prepare(manifest, source, details, out)
    for i in [1, 2]:
        scene = json.loads((out / MATCH / f'{i}.json').read_text())
        assert scene.pop('matchBoard') == fixture(scheduled(), MATCH, PROTOCOL)
        assert scene == json.loads((source / MATCH / f'{i}.json').read_text())
