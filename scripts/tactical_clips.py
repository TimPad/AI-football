"""Build local JPEG contact sheets from match,case_id,start,end CSV rows (video seconds)."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/evals/defense-v52/manifest.json'


def samples(start, end, fps, duration):
    """Reserve up to nine distinct frames for the event and split the rest across its margins."""
    if not 0 <= start <= end <= duration:
        raise ValueError(f'Invalid interval {start}..{end} for {duration:.2f}s video')
    left, right = min(1.5, start), min(1.5, duration - end)
    inside = min(9, max(1, int((end - start) * fps))) if left + right else 15
    before = round((15 - inside) * left / (left + right)) if left + right else 0
    after = 15 - inside - before
    return [
        *np.linspace(start - left, start, before, endpoint=False),
        *np.linspace(start, max(start, end - 1 / fps), inside),
        *np.linspace(end, end + right, after + 1)[1:],
    ]


def sheet(video, start, end):
    if not video.is_file():
        raise FileNotFoundError(video)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps:
            raise ValueError(f'Cannot open {video}')
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        canvas = np.zeros((5 * 202, 3 * 320, 3), dtype=np.uint8)
        ts = None
        count = 0
        for target in samples(start, end, fps, duration):
            target = min(target, duration - 1 / fps)
            if ts is None or target - ts > 5:
                if not cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000):
                    raise ValueError(f'Cannot seek to {target:.2f}s')
            while cap.grab():
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if ts >= target - 0.0001:
                    break
            else:
                break
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f'Cannot decode {ts:.2f}s')
            row, col = divmod(count, 3)
            x, y = col * 320, row * 202
            canvas[y : y + 180, x : x + 320] = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            color = (0, 230, 255) if start <= ts <= end else (235, 235, 235)
            cv2.putText(canvas, f'{ts:.3f} s', (x + 5, y + 196), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            count += 1
        if not count:
            raise ValueError(f'No frames for {video} at {start:.2f}s')
        return canvas
    finally:
        cap.release()


def build(cases, output):
    matches = json.loads(MANIFEST.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    with cases.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not {'match', 'case_id', 'start', 'end'}.issubset(reader.fieldnames or []):
            raise ValueError('Expected CSV columns match,case_id,start,end')
        for row in reader:
            match, case = row['match'], row['case_id']
            if match not in matches or not case or not case.replace('-', '').isalnum():
                raise ValueError(f'Invalid match or case_id on line {reader.line_num}')
            dest = output / f'{case}.jpg'
            if dest.exists():
                print('skip', dest)
                continue
            video = ROOT / matches[match]['video']
            image = sheet(video, float(row['start']), float(row['end']))
            ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 93])
            if not ok:
                raise ValueError(f'Cannot encode {dest}')
            with dest.open('xb') as file_out:
                file_out.write(jpeg)
            print(dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.cases, args.output)
