"""Новое задание с другой плашкой повтора: детекция и привязка прежние, повторы перечитываются."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from aifootball.analytics.exchange import ExchangeError
from aifootball.processor.reuse import check_badge_only


def job(badge=None, rosters=(), overlay=((0.0, 0.0, 1.0, 0.16),), files=None, version=1, fps=30):
    camera = {'id': f'cam-{version}', 'version': version, 'motion': 'ptz', 'overlay': [list(r) for r in overlay]}
    venue = {
        'camera': {'motion': 'ptz', 'overlay': camera['overlay']},
        'processing': {'camera_profile_id': camera['id']},
    }
    venue['processing']['target_fps'] = fps
    if badge is not None:
        camera['replay_badge'] = {'sha256': badge, 'xy': [1600, 900], 'size': [260, 100]}
        venue['camera']['replay_badge_xy'] = [1600, 900 if badge == 'old' else 880]
    context = {'match_id': 'm', 'camera': camera, 'rosters': list(rosters), 'pitch': {'length_m': 40, 'width_m': 20}}
    source = {
        'match_id': 'm',
        'hall': {'id': 'h'},
        'camera_profile_id': camera['id'],
        'camera_profile_version': version,
    }
    base = {
        'job.json': b'{}',
        'venue.yaml': yaml.safe_dump(venue).encode(),
        'source.json': json.dumps(source).encode(),
        'homography.json': b'h',
        'reference.jpg': b'r',
    }
    if badge is not None:
        base['replay_badge.png'] = badge.encode()
    return SimpleNamespace(contract={'context': context}, files={**base, **(files or {})})


def test_a_new_badge_and_roster_reuse_the_prior_processing():
    # Новая версия профиля той же камеры: другой номер версии, другая плашка, другое место плашки.
    check_badge_only(job(badge='new', rosters=[{'player_id': 'p'}], version=2), job(badge='old'))
    check_badge_only(job(badge='new', version=2), job())  # плашку задали после обработки


@pytest.mark.parametrize(
    ('new', 'message'),
    [
        (job(badge='new', overlay=((0.0, 0.0, 1.0, 0.2),)), 'не только плашкой'),
        (job(badge='new', files={'reference.jpg': b'other'}), 'не только плашкой'),
        (job(badge='new', fps=25), 'не только плашкой'),
        (job(badge='new', files={'source.json': b'{"hall": {"id": "other"}}'}), 'не только плашкой'),
        (job(), 'нет плашки'),
        (job(badge='old'), 'не изменилась'),
    ],
)
def test_other_changes_need_a_full_processing(new, message):
    with pytest.raises(ExchangeError, match=message):
        check_badge_only(new, job(badge='old'))


def test_cli_seeds_a_work_dir_from_the_prior_one():
    from aifootball.cli import build_parser

    args = build_parser().parse_args(
        ['reuse-cv', '--job', 'new.zip', '--prior-job', 'old.zip', '--prior-work-dir', 'w1']
        + ['--video', 'a.mp4', '--work-dir', 'w2']
    )
    assert (args.command, args.prior_work_dir, args.work_dir) == ('reuse-cv', Path('w1'), Path('w2'))
