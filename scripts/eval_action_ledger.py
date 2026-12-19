"""Replay a private automatic ledger on the same saved detections and identity snapshot.

No database access. Never use a track number to transfer labels between different tracker runs.
The caller must reuse the original detection/tracking artifacts when repackaging.
"""

import argparse
import json
from pathlib import Path

from aifootball.analytics.exchange import validate_result
from aifootball.processor.ledger_replay import replay, verified_tracks

__all__ = ['replay', 'verified_tracks']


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
