"""Replay a private automatic ledger on the same saved detections and identity snapshot.

No database access. Never use a track number to transfer labels between different tracker runs.
The caller must reuse the original detection/tracking artifacts when repackaging.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from aifootball.analytics.exchange import validate_result
from aifootball.service.analysis.splits import split_track
from aifootball.service.ratings.ledger import auto_ledger
from aifootball.service.ratings.schemas import ActionLedgerView


def verified_tracks(source, snapshot):
    """Reproduce the cuts on the original package before reusing any recorded identity."""
    if (
        source.manifest['match_id'] != snapshot['match_id']
        or source.manifest['source_video']['sha256'] != snapshot['video']['sha256']
    ):
        raise ValueError('Different match or source video')
    original = SimpleNamespace(tracks=source.tracks, understanding=None, report={'periods': []}, checks={}, events=None)
    for cut in snapshot['splits']:
        split_track(original, **cut)

    def signature(tracks):
        return {t['track_id']: (t.get('split_from'), t['intervals']) for t in tracks}

    tracks = signature(snapshot['tracks'])
    if len(tracks) != len(snapshot['tracks']) or signature(original.tracks['tracks']) != tracks:
        raise ValueError('Stale identity snapshot or splits')
    return original.tracks


def replay(source, result, snapshot, players_on_pitch):
    verified_tracks(source, snapshot)
    if (
        result.manifest['match_id'] != snapshot['match_id']
        or result.manifest['source_video']['sha256'] != snapshot['video']['sha256']
    ):
        raise ValueError('Different match or source video')
    current = {t['track_id']: t for t in result.tracks['tracks']}
    # A wider processing window can extend a track, never extend the saved identity with it.
    for t in source.tracks['tracks']:
        if not all(
            any(c - 0.001 <= a and b <= d + 0.001 for c, d in current.get(t['track_id'], {}).get('intervals', []))
            for a, b in t['intervals']
        ):
            raise ValueError('Incompatible track intervals')
    view = auto_ledger(
        run_id=result.manifest['run_id'],
        ledger=result.events['ledger'],
        recovery=result.events.get('recovery'),
        scoreboard=result.report.get('scoreboard'),
        tracks=snapshot['tracks'],
        assigned={int(t): pid for t, pid in snapshot['assigned'].items()},
        side_map=snapshot['side_map'],
        lineup=snapshot['lineup'],
        protocol=snapshot['protocol'],
        pitch=result.report['pitch'],
        duration_ms=round(result.manifest['source_video']['duration_s'] * 1000),
        players_on_pitch=players_on_pitch,
    )
    return ActionLedgerView.model_validate(view)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'result', 'snapshot', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--players-on-pitch', type=int, required=True)
    args = parser.parse_args()
    view = replay(
        validate_result(args.source),
        validate_result(args.result),
        json.loads(args.snapshot.read_bytes()),
        args.players_on_pitch,
    )
    args.out.write_text(view.model_dump_json(indent=2), encoding='utf-8')
    print(args.out.name, len(view.rows), 'events,', len(view.rating.items), 'ratings')


if __name__ == '__main__':
    main()
