"""Generate review suggestions for one match without editing tracking data or assignments."""

import argparse
import json
from pathlib import Path

import cv2
import polars as pl

from aifootball.perception.contacts_v20 import Contact
from aifootball.perception.contacts_v21 import refine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--tracks', type=Path, required=True, help='Original tracking Parquet')
    parser.add_argument(
        '--contacts', type=Path, required=True, help='Contact JSON, including manual and linked windows'
    )
    parser.add_argument('--output', type=Path, required=True, help='New JSON file')
    parser.add_argument('--fragments', type=Path, required=True, help='Organizer intervals per raw track ID')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    contacts = [Contact(**row) for row in json.loads(args.contacts.read_text(encoding='utf-8'))]
    tracks = pl.read_parquet(
        args.tracks,
        columns=['track_id', 'frame_id', 'ts', 'x1', 'y1', 'x2', 'y2', 'conf', 'torso_l', 'torso_a', 'torso_b', 'role'],
    )
    cv2.setNumThreads(1)
    parts = {int(k): v for k, v in json.loads(args.fragments.read_text(encoding='utf-8')).items()}
    results = refine(args.video, tracks, contacts, parts)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(results, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
