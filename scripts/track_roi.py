"""Generate independent player motion evidence from a contact list or a single crossing."""

import argparse
import json
from pathlib import Path

import cv2
import polars as pl

from aifootball.perception.roi_review import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--tracks', type=Path, required=True, help='Existing tracks.parquet')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--contacts', type=Path, help='Contact JSON used by refine_contacts_v21.py')
    selection.add_argument('--crossing', type=int, nargs=2, metavar=('FRAME', 'SOURCE'))
    parser.add_argument('--interval', type=int, default=8, help='Native frames between periodic checks')
    parser.add_argument('--output', type=Path, required=True, help='New review JSON file')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    protected = ()
    if args.contacts:
        contacts = json.loads(args.contacts.read_text(encoding='utf-8'))
        protected = tuple(
            (c['frame'], track)
            for c in contacts
            if c['status'] != 'review' or c['previous'] is not None
            for track in (c['source'], c['previous'])
            if track is not None
        )
        requests = [
            (c['frame'], c['source'])
            for c in contacts
            if c['status'] == 'review' and c['previous'] is None and c['role'] != 'referee'
        ]
    else:
        requests = [tuple(args.crossing)]
    cv2.setNumThreads(1)
    tracks = pl.read_parquet(args.tracks, columns=['ts', 'frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2'])
    rows = review(args.video, tracks, requests, interval=args.interval, protected=protected)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(dict(interval=args.interval, tracks=rows), out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
