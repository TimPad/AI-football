"""Сверка цепочек «Сетки» в исходных пакетах с доступными UUID на кадрах. Данные не меняются."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import polars as pl

# Разметка clean-final получена на этих исходных треках. Номера не переносятся между версиями.
SOURCES = {
    'jwh': 'hse-jwh-2026-11-22/result-ball.zip',
    'markhur': 'hse-markhur-2026-11-29/result-v2.zip',
    'rehab': 'hse-2026-11-15/result.zip',
    'reservoir': 'hse-reservoir-2026-12-06/result-light.zip',
}


def assess(index: dict, labels: pl.DataFrame, team: str) -> dict[str, int]:
    tracks = {
        t['track_id']: t['intervals']
        for t in index['tracks']
        if t['team'] == team and t['role'] in ('player', 'goalkeeper')
    }
    players = defaultdict(set)
    for key, ts, player in labels.select('key', 'ts', 'player').iter_rows():
        origin = int(key.split('_')[0])
        if player and any(start <= ts <= end for start, end in tracks.get(origin, [])):
            players[origin].add(player)
    links = same = different = mixed = 0
    for group in index['groups']:
        ids = [tid for tid in group['track_ids'] if tid in tracks]
        for left, right in pairwise(ids):
            links += 1
            a, b = players[left], players[right]
            if len(a) > 1 or len(b) > 1:
                # Известная смена игрока внутри трека не доказывает ошибку на самом стыке.
                mixed += 1
            elif a and b:
                if a == b:
                    same += 1
                else:
                    different += 1
    return {
        'tracks': len(tracks),
        'cards': len(tracks) - links,
        'same': same,
        'different': different,
        'mixed': mixed,
        'unknown': links - same - different - mixed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    args = parser.parse_args()
    for match, source in SOURCES.items():
        with ZipFile(args.data / 'processing' / source) as z:
            index = json.loads(z.read('track-index.json'))
        labels = (
            pl.read_parquet(args.data / 'people-reid' / 'clean-final' / f'{match}.parquet')
            if match != 'reservoir'
            else pl.DataFrame(schema={'key': pl.String, 'ts': pl.Float64, 'player': pl.String})
        )
        for team in ('A', 'B'):
            print(match, team, assess(index, labels, team))


if __name__ == '__main__':
    main()
