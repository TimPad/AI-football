"""Private, optional outputs from the separate defence and keeper processors.

Evidence belongs to one camera, tracking run and set of periods. It contains no
roster, annotation decisions or player UUIDs.
"""

from hashlib import file_digest
from pathlib import Path

from aifootball.analytics.exchange import Limits, ensure, load_json

FILE = 'action-evidence.json'
KINDS = ('tackle', 'interception', 'pickup', 'save')


def fingerprint(artifacts, video, spans):
    def digest(path):
        with path.open('rb') as f:
            return file_digest(f, 'sha256').hexdigest()

    names = ('tracks.parquet', 'state.parquet', 'detections.parquet', 'registration.parquet', 'meta.json')
    return dict(
        video=digest(Path(video)),
        periods=[list(s) for s in spans],
        inputs={name: digest(Path(artifacts) / name) for name in names if (Path(artifacts) / name).is_file()},
    )


def specialist_evidence(artifacts, video, spans):
    path = Path(artifacts) / FILE
    if not path.exists():
        return None
    ensure(path.stat().st_size <= Limits().events_json, 'Слишком большой файл свидетельств')
    data = load_json(path.read_bytes(), FILE)
    ensure(
        isinstance(data, dict)
        and set(data) == {'source', 'periods', 'version'}
        and data['version'] == 'defense-lineblock-1',
        'Неверный формат свидетельств',
    )
    ensure(data['source'] == fingerprint(artifacts, video, spans), 'Свидетельства от другой обработки')
    periods = data['periods']
    ensure(isinstance(periods, list) and len(periods) == len(spans), 'Неверное число периодов')
    seen = set()
    for i, (events, (a, b)) in enumerate(zip(periods, spans, strict=True)):
        ensure(isinstance(events, list) and len(events) <= Limits().events, 'Неверные события периода')
        for event in events:
            ensure(
                isinstance(event, dict) and set(event) == {'team', 'kind', 'ms', 'control_ms', 'track'},
                'Неверные поля свидетельства',
            )
            team, kind, t, u, tid = (event[k] for k in ('team', 'kind', 'ms', 'control_ms', 'track'))
            ensure(
                kind in KINDS
                and team in ('A', 'B')
                and type(t) is int
                and type(u) is int
                and round(a * 1000) <= t <= u < round(b * 1000)
                and u - t <= 2180
                and (kind == 'tackle' or u == t)
                and (tid is None or type(tid) is int and tid > 0 and kind == 'tackle'),
                'Неверное действие детектора',
            )
            key = i, team, t
            ensure(key not in seen, 'Повтор свидетельства')
            seen.add(key)
    return [sorted(p, key=lambda e: e['ms']) for p in periods]
