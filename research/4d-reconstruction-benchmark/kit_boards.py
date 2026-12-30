"""Add public fixture captions to an existing replay pack without touching the camera or motion."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

MONTHS = 'ЯНВАРЯ ФЕВРАЛЯ МАРТА АПРЕЛЯ МАЯ ИЮНЯ ИЮЛЯ АВГУСТА СЕНТЯБРЯ ОКТЯБРЯ НОЯБРЯ ДЕКАБРЯ'.split()


def read(path):
    return json.loads(path.read_bytes())


def fixture(detail, mid, protocol):
    if detail['id'] != mid or detail['public_protocol_id'] != protocol or detail['status'] != 'ended':
        raise ValueError(f'Fixture mismatch for {mid}')
    tournament = detail['tournament']
    start = datetime.fromisoformat(detail['scheduled_at'])
    if start.tzinfo is None:
        raise ValueError('Missing kick-off timezone')
    local = start.astimezone(ZoneInfo(tournament['timezone']))
    teams = [detail[key].strip() for key in ('home_name', 'away_name')]
    if not all(name and name.isprintable() for name in teams):
        raise ValueError('Invalid club name')
    return {
        'home': teams[0],
        'away': teams[1],
        'date': f'{local.day} {MONTHS[local.month - 1]} {local.year}',
        'time': local.strftime('%H:%M') + (' МСК' if tournament['timezone'] == 'Europe/Moscow' else ''),
        'season': tournament['season'],
    }


def prepare(manifest, source, details, out):
    if out.resolve() == source.resolve():
        raise ValueError('Use a separate release directory')
    matches = read(manifest)['matches']
    board = {}
    tournaments = set()
    for mid, entry in matches.items():
        if mid != str(UUID(mid)):
            raise ValueError('Invalid match identifier')
        detail = read(details / f'{mid}.json')
        tournaments.add(detail['tournament']['id'])
        board[mid] = fixture(detail, mid, entry['protocol'])
    if len(tournaments) != 1:
        raise ValueError('The tournament artwork must match the entire pack')
    for mid, entry in matches.items():
        dest = out / mid
        dest.mkdir(exist_ok=True, parents=True)
        for n in range(1, len(entry['starts']) + 1):
            scene = read(source / mid / f'{n}.json')
            data = dict(scene, matchBoard=board[mid])
            (dest / f'{n}.json').write_text(
                json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            )
        print(mid, board[mid], len(entry['starts']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'source', 'details', 'out'):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
