"""Versioned, bounded exchange contract. No CV/model/service imports."""

import json
import math
import re
import stat
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import UUID
from zipfile import BadZipFile, ZipFile

UNITS = {'distance': 'm', 'speed': 'm/s', 'time': 's', 'heatmap': 's'}
RESULT_JSON = {'manifest.json', 'report.json', 'track-index.json', 'checks.json'}
# Версии пакета: 1 — метрики; 2 — метрики и понимание эпизодов; 3 — метрики и события по мячу (понимание по желанию).
RESULT_VERSIONS = ('1', '2', '3')
# Виды событий, которые обработчик выпускает: точность каждого замерена по ручной разметке (scripts/eval_events.py).
EVENT_KINDS = ('pass',)
PASS_FIELDS = {
    'kind',
    'track_id',
    'team',
    'start_s',
    'end_s',
    'start_xy',
    'end_xy',
    'recipient_track_id',
    'success',
    'confidence',
}
EVENT_PITCH_MARGIN_M = 3.0
# Удары-кандидаты: приблизительные наблюдения, без утверждения о голе
# (найдено 9 из 26 ударов, верных 9 из 14 — docs/2026-10-25-shots-stoppages-new-hall.md).
CANDIDATE_FIELDS = {'kind', 'team', 'start_s', 'on_target', 'confidence'}
INTERCEPTION_FIELDS = {'team', 'track_id', 'opponent_track_id', 'start_s', 'opponent_s'}
JOB_FILES = {
    'job.json',
    'venue.yaml',
    'homography.json',
    'pitch_polygon.json',
    'calib.json',
    'source.json',
    'reference.jpg',
    'replay_badge.png',
}


class ExchangeError(ValueError):
    pass


# Байт в признаке цвета фрагмента: perception.appearance.APPEARANCE_DIMS.
APPEARANCE_BYTES = 156
# Байт в признаке SigLIP 2 фрагмента: perception.appearance.EMBEDDING_DIMS.
EMBEDDING_BYTES = 768


@dataclass(frozen=True)
class Limits:
    compressed: int = 100 * 1024 * 1024
    unpacked: int = 300 * 1024 * 1024
    files: int = 2048
    json: int = 64 * 1024 * 1024
    thumb: int = 2 * 1024 * 1024
    evidence: int = 512 * 1024
    understanding_json: int = 8 * 1024 * 1024
    events_json: int = 8 * 1024 * 1024
    events: int = 50000


@dataclass(frozen=True)
class ValidatedResult:
    manifest: dict
    report: dict
    tracks: dict
    checks: dict
    files: dict[str, bytes]
    content_hash: str
    understanding: dict | None = None
    events: dict | None = None


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def ensure(condition, message):
    if not condition:
        raise ExchangeError(message)


def numeric(value, label, *, maximum=1e9, minimum=0):
    ensure(
        type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum,
        f'Недопустимое числовое значение: {label}',
    )
    return value


def uuid(value, label):
    try:
        ensure(isinstance(value, str) and str(UUID(value)) == value, f'Неверный UUID: {label}')
    except (ValueError, TypeError, AttributeError):
        raise ExchangeError(f'Неверный UUID: {label}') from None


def hash_value(value, label):
    ensure(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), f'Неверный SHA256: {label}')


def load_json(raw, label):
    def pairs(items):
        out = {}
        for key, value in items:
            ensure(key not in out, f'Повторяющийся ключ JSON: {label}')
            out[key] = value
        return out

    try:
        value = json.loads(
            raw,
            object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ExchangeError(f'NaN/Infinity: {label}')),
        )

        def finite(item, depth=0):
            ensure(depth <= 32, 'Слишком глубокая структура JSON')
            if isinstance(item, dict):
                for key, v in item.items():
                    ensure(len(key) <= 500, 'Слишком длинный ключ JSON')
                    finite(v, depth + 1)
            elif isinstance(item, list):
                for v in item:
                    finite(v, depth + 1)
            elif type(item) in (float, int):
                ensure(math.isfinite(item), f'NaN/Infinity: {label}')
            elif isinstance(item, str):
                ensure(len(item) <= 10000, 'Слишком длинное текстовое поле JSON')

        finite(value)
        ensure(isinstance(value, dict), f'Ожидается объект JSON: {label}')
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as exc:
        raise ExchangeError(f'Не читается JSON: {label}') from exc


def read_archive(source, limits=Limits(), *, job=False):
    if isinstance(source, (str, Path)):
        ensure(Path(source).stat().st_size <= limits.compressed, 'Превышен размер ZIP')
        source = Path(source).read_bytes()
    ensure(isinstance(source, bytes) and len(source) <= limits.compressed, 'Превышен размер ZIP')
    files = {}
    total = 0
    evidence_count = 0
    try:
        with ZipFile(BytesIO(source)) as archive:
            ensure(len(archive.infolist()) <= limits.files, 'Превышено число файлов ZIP')
            for info in archive.infolist():
                name = info.filename
                allowed = (
                    name in JOB_FILES
                    if job
                    else name in RESULT_JSON
                    or name in ('understanding.json', 'events.json')
                    or bool(re.fullmatch(r'(thumbs|evidence)/[A-Za-z0-9_-]{1,100}\.jpg', name))
                )
                ensure(allowed and name not in files and not info.is_dir(), f'Недопустимый файл ZIP: {name[:100]}')
                ensure(
                    not stat.S_ISLNK(info.external_attr >> 16) and not (info.flag_bits & 1),
                    'Ссылки/зашифрованные файлы запрещены',
                )
                if name.startswith('evidence/'):
                    evidence_count += 1
                    ensure(evidence_count <= 500, 'Превышено число доказательств')
                cap = (
                    min(limits.evidence, 512 * 1024)
                    if name.startswith('evidence/')
                    else limits.thumb
                    if name.endswith('.jpg')
                    else min(limits.json, limits.understanding_json, 8 * 1024 * 1024)
                    if name == 'understanding.json'
                    else min(limits.json, limits.events_json)
                    if name == 'events.json'
                    else limits.json
                )
                ensure(
                    info.file_size <= cap and total + info.file_size <= limits.unpacked,
                    'Превышен распакованный размер ZIP',
                )
                with archive.open(info) as stream:
                    raw = stream.read(min(cap, limits.unpacked - total) + 1)
                ensure(len(raw) <= cap and total + len(raw) <= limits.unpacked, 'Превышен распакованный размер ZIP')
                ensure(len(raw) == info.file_size, 'Размер файла ZIP не совпадает')
                total += len(raw)
                files[name] = raw
    except (BadZipFile, RuntimeError, OSError, EOFError, NotImplementedError) as exc:
        raise ExchangeError('Не читается ZIP или нарушена его целостность') from exc
    if not job and 'manifest.json' in files:
        version = load_json(files['manifest.json'], 'manifest.json').get('contract_version')
        ensure(version in RESULT_VERSIONS, 'Неподдерживаемая версия контракта')
        if version == '1':
            ensure(
                'understanding.json' not in files and not any(name.startswith('evidence/') for name in files),
                'Версия контракта 1 не содержит понимание',
            )
        elif version == '2':
            ensure('understanding.json' in files, 'Версия контракта 2 требует understanding.json')
        else:
            ensure('events.json' in files, 'Версия контракта 3 требует events.json')
            ensure(
                'understanding.json' in files or not any(name.startswith('evidence/') for name in files),
                'Доказательства требуют понимание',
            )
        ensure(version == '3' or 'events.json' not in files, 'События по мячу — только в версии контракта 3')
    return files


def appearance_ok(value) -> bool:
    """Признак цвета фрагмента (perception.appearance): APPEARANCE_BYTES байт в base64; поле необязательное."""
    if value is None:
        return True
    import base64
    import binascii

    try:
        return isinstance(value, str) and len(base64.b64decode(value, validate=True)) == APPEARANCE_BYTES
    except (binascii.Error, ValueError):
        return False


def embedding_ok(value) -> bool:
    """Признак SigLIP 2 фрагмента (perception.appearance): EMBEDDING_BYTES байт в base64; поле необязательное."""
    if value is None:
        return True
    import base64
    import binascii

    try:
        return isinstance(value, str) and len(base64.b64decode(value, validate=True)) == EMBEDDING_BYTES
    except (binascii.Error, ValueError):
        return False


def validate_flow(value, span_s):
    """Ход матча по минутам (report_data.flow): необязательный, доли — от 0 до 1."""
    if value is None:
        return
    ensure(
        isinstance(value, dict) and value.get('bin_s') == 60 and isinstance(value.get('bins'), list),
        'Неверный ход матча',
    )
    ensure(len(value['bins']) <= 1000, 'Слишком длинный ход матча')
    for b in value['bins']:
        ensure(
            isinstance(b, dict)
            and type(b.get('half')) is int
            and 1 <= b['half'] <= 10
            and type(b.get('minute')) is int
            and 0 <= b['minute'] <= 1000,
            'Неверная минута хода матча',
        )
        numeric(b['start_s'], 'начало минуты')
        for side in ('A', 'B'):
            team = b[side]
            numeric(team['observed_s'], 'время команды в минуте', maximum=60 * 50)
            ensure(
                team['attack_share'] is None or 0 <= numeric(team['attack_share'], 'доля в чужой трети') <= 1,
                'Неверная доля в чужой трети',
            )


def validate_scoreboard(value, duration):
    """Голы с табло трансляции (perception.scoreboard): необязательный блок, итог равен числу голов плашки."""
    if value is None:
        return
    ensure(
        isinstance(value, dict)
        and value.get('source') == 'broadcast'
        and isinstance(value.get('overlay'), str)
        and 0 < len(value['overlay']) <= 100
        and isinstance(value.get('goals'), list)
        and len(value['goals']) <= 200,
        'Неверный блок табло',
    )
    previous = -1.0
    for g in value['goals']:
        ensure(
            isinstance(g, dict)
            and g.get('side') in ('left', 'right')
            and type(g.get('period')) is int
            and 1 <= g['period'] <= 10,
            'Неверный гол табло',
        )
        t = numeric(g['t_s'], 'время гола табло', maximum=duration + 0.1)
        numeric(g['elapsed_s'], 'время гола от начала тайма', maximum=duration + 0.1)
        ensure(t >= previous, 'Голы табло не по порядку')
        previous = t
    final = value.get('final')
    ensure(
        isinstance(final, dict)
        and set(final) == {'left', 'right'}
        and all(final[s] == sum(g['side'] == s for g in value['goals']) for s in ('left', 'right')),
        'Итог табло не совпадает с голами',
    )


def validate_groups(groups, index):
    """Кандидаты-игроки из склейки треков: цепочки одной команды без одновременной видимости."""
    from aifootball.analytics.track_groups import OVERLAP_S

    ensure(isinstance(groups, list) and len(groups) <= 5000, 'Неверный список групп треков')
    seen = set()
    for group in groups:
        ensure(
            isinstance(group, dict)
            and set(group) <= {'track_ids', 'links'}
            and isinstance(group.get('track_ids'), list)
            and 2 <= len(group['track_ids']) <= 1000,
            'Неверная группа треков',
        )
        ids = group['track_ids']
        ensure(
            all(type(t) is int and t in index for t in ids) and len(set(ids)) == len(ids) and not seen & set(ids),
            'Группа ссылается на неизвестный или повторный трек',
        )
        seen |= set(ids)
        ensure(
            len({index[t]['team'] for t in ids}) == 1
            and index[ids[0]]['team'] is not None
            and {index[t]['role'] for t in ids} <= {'player', 'goalkeeper'},
            'Группа смешивает команды или роли',
        )
        spans = [(index[t]['intervals'][0][0], index[t]['intervals'][-1][1]) for t in ids]
        ensure(
            all(b[0] >= a[0] and b[0] >= a[1] - OVERLAP_S for a, b in zip(spans, spans[1:])),
            'Треки группы видны одновременно',
        )
        links = group.get('links', [])
        ensure(
            isinstance(links, list)
            and all(
                isinstance(l, dict)
                and set(l) == {'from', 'to', 'cost'}
                and l['from'] in ids
                and l['to'] in ids
                and isinstance(l['cost'], (int, float))
                and 0 <= l['cost'] < 1000
                for l in links
            ),
            'Неверные связи группы',
        )


def intervals(values, duration, label):
    ensure(isinstance(values, list) and 0 < len(values) <= 100000, f'Нет интервалов: {label}')
    previous = -1
    for pair in values:
        ensure(isinstance(pair, list) and len(pair) == 2, f'Неверный интервал: {label}')
        start, end = pair
        numeric(start, label, maximum=duration + 0.001)
        numeric(end, label, maximum=duration + 0.001)
        ensure(start < end and start >= previous, f'Пересечение или порядок интервалов: {label}')
        previous = end
    return sum(end - start for start, end in values)


def heatmap(value, pitch, label):
    if value is None:
        return
    rows, cols = math.ceil(pitch['length_m'] / pitch['cell_m']), math.ceil(pitch['width_m'] / pitch['cell_m'])
    ensure(isinstance(value, list) and len(value) == rows, f'Размер тепловой карты: {label}')
    for row in value:
        ensure(isinstance(row, list) and len(row) == cols, f'Размер тепловой карты: {label}')
        for item in row:
            numeric(item, label)


def validate_result(source, limits=Limits()):
    files = read_archive(source, limits)
    ensure(
        RESULT_JSON <= set(files), 'Пакет должен содержать manifest.json, report.json, track-index.json и checks.json'
    )
    manifest = load_json(files['manifest.json'], 'manifest.json')
    report = load_json(files['report.json'], 'report.json')
    tracks = load_json(files['track-index.json'], 'track-index.json')
    checks = load_json(files['checks.json'], 'checks.json')
    try:
        ensure(
            manifest['contract_version'] in RESULT_VERSIONS and report['schema_version'] == '1',
            'Неподдерживаемая версия контракта',
        )
        for key in ['run_id', 'job_id', 'match_id', 'camera_profile_id']:
            uuid(manifest[key], key)
        hash_value(manifest['context_hash'], 'context_hash')
        ensure(manifest['units'] == UNITS, 'Несовместимые единицы измерения')
        source_video = manifest['source_video']
        duration = numeric(source_video['duration_s'], 'duration_s', minimum=0.001, maximum=86400)
        hash_value(source_video['sha256'], 'video SHA256')
        for dimension in ['width', 'height']:
            ensure(type(source_video[dimension]) is int, 'Разрешение должно быть целым')
            numeric(source_video[dimension], dimension, minimum=1, maximum=32768)
        ensure(
            isinstance(manifest['processor'], dict)
            and all(
                isinstance(manifest['processor'][k], str) and manifest['processor'][k]
                for k in ['name', 'version', 'model']
            ),
            'Нет версии обработчика/модели',
        )
        ensure(set(manifest['files']) == set(files) - {'manifest.json'}, 'Перечень файлов не совпадает с ZIP')
        for name, item in manifest['files'].items():
            ensure(
                item['size'] == len(files[name]) and item['sha256'] == sha256(files[name]).hexdigest(),
                f'Целостность файла: {name}',
            )
        for name, raw in files.items():
            if name.endswith('.jpg'):
                # Decode only the declared format. Ultralytics globally patches
                # Image.open to auto-install HEIF plugins on any decoding error.
                from PIL.JpegImagePlugin import JpegImageFile

                with JpegImageFile(BytesIO(raw)) as image:
                    ensure(image.format == 'JPEG' and image.width * image.height <= 4000000, 'Неверная миниатюра')
                    image.verify()
        pitch = report['pitch']
        for key in ['length_m', 'width_m']:
            numeric(pitch[key], key, minimum=0.01, maximum=300)
        ensure(pitch['cell_m'] == 1, 'Размер ячейки карты должен быть 1 метр')
        ensure(pitch.get('orientation', 'camera') == 'camera', 'Карты должны использовать координаты площадки')
        numeric(report['match']['processed_s'], 'processed_s', maximum=duration + 0.1)
        ensure(abs(report['match']['video_s'] - duration) <= 0.1, 'Длительность отчёта не совпадает с источником')
        validate_scoreboard(report.get('scoreboard'), duration)
        ensure(
            not {'manual_group_breaks', 'manual_group_joins', 'manual_splits', 'manual_roster'} & set(tracks),
            'Ручные исправления треков хранятся в проверке',
        )
        ensure(isinstance(tracks['tracks'], list) and len(tracks['tracks']) <= 50000, 'Неверный индекс треков')
        index = {}
        for track in tracks['tracks']:
            tid = track['track_id']
            ensure('split_from' not in track, 'Ручные разрезы треков хранятся в проверке')
            ensure(type(tid) is int and 0 <= tid <= 2147483647 and tid not in index, 'Повторяющийся/неверный track_id')
            ensure(
                track['team'] in ('A', 'B', None) and track['role'] in ('player', 'goalkeeper', 'referee', 'unknown'),
                'Неверная команда/роль трека',
            )
            intervals(track['intervals'], duration, f'трек {tid}')
            ensure(type(track['has_metrics']) is bool, 'Неверный признак метрик')
            thumb = track.get('thumb')
            ensure(
                thumb is None or (isinstance(thumb, str) and thumb in files and thumb.startswith('thumbs/')),
                'Нет миниатюры в пакете',
            )
            ensure(appearance_ok(track.get('appearance')), 'Неверный признак внешности фрагмента')
            ensure(embedding_ok(track.get('embedding')), 'Неверный признак SigLIP фрагмента')
            # Группа похожих фрагментов (analytics/track_clusters): номер и сходство — вместе и только у игроков команды.
            if 'cluster' in track or 'cluster_fit' in track:
                cluster = track.get('cluster')
                ensure(
                    type(cluster) is int
                    and 0 <= cluster <= 2147483647
                    and track.get('cluster_fit') is not None
                    and track['team'] in ('A', 'B')
                    and track['role'] in ('player', 'goalkeeper'),
                    'Неверная группа фрагмента',
                )
                numeric(track['cluster_fit'], 'Сходство фрагмента с группой', minimum=-1, maximum=1)
            if track.get('review_join_s') is not None:
                at = numeric(track['review_join_s'], 'Время стыка трека', maximum=duration)
                ensure(
                    at > track['intervals'][0][0] and any(start <= at < end for start, end in track['intervals']),
                    'Стык вне трека',
                )
            samples = track.get('review_frames')
            if samples is not None:
                ensure(
                    isinstance(samples, list) and 2 <= len(samples) <= 9 and f'thumbs/{tid}-review.jpg' in files,
                    'Неверная раскадровка трека',
                )
                times = [numeric(at, 'Время кадра трека', maximum=duration) for at in samples]
                ensure(
                    times == sorted(set(times))
                    and all(any(start - 0.001 <= at <= end for start, end in track['intervals']) for at in times),
                    'Кадры раскадровки вне трека или не по порядку',
                )
            index[tid] = track
        validate_groups(tracks.get('groups', []), index)
        ensure(isinstance(report['periods'], list) and 0 < len(report['periods']) <= 20, 'Неверное число периодов')
        keys = set()
        primary = None
        for period in report['periods']:
            key = period['key']
            ensure(isinstance(key, str) and key not in keys and len(key) <= 50, 'Повторяющийся период')
            keys.add(key)
            ensure(isinstance(period['name'], str) and 0 < len(period['name'].strip()) <= 200, 'Нет названия периода')
            span_s = intervals(period['spans'], duration, key)
            ensure(
                abs(numeric(period['duration_s'], 'period duration') - span_s) <= 0.11,
                'Длительность периода не совпадает с интервалами',
            )
            seen = set()
            for player in period['players']:
                ensure(
                    isinstance(player['label'], str) and 0 < len(player['label'].strip()) <= 200,
                    'Нет подписи фрагмента',
                )
                tid = player['track_id']
                ensure(tid in index and tid not in seen, 'Метрика ссылается на неизвестный/повторный трек')
                seen.add(tid)
                ensure(
                    player['team'] == index[tid]['team'] and player['role'] == index[tid]['role'],
                    'Команда/роль метрики не совпадает с треком',
                )
                for metric in ['observed_s', 'distance_m', 'm_per_min', 'hsr_m', 'sprints', 'vmax_ms']:
                    ensure(metric in player, f'Нет поля {metric}')
                    if player[metric] is not None:
                        numeric(player[metric], metric)
                    else:
                        ensure(
                            isinstance(player.get('metric_notes', {}).get(metric), str),
                            f'Нет причины отсутствия {metric}',
                        )
                if player['observed_s'] is not None:
                    ensure(player['observed_s'] <= span_s + 0.11, 'Время игрока превышает период')
                    visible = sum(
                        max(0, min(b, d) - max(a, c)) for a, b in index[tid]['intervals'] for c, d in period['spans']
                    )
                    ensure(
                        player['observed_s'] <= visible + 0.11 * len(index[tid]['intervals']),
                        'Время игрока превышает интервалы трека',
                    )
                if player['vmax_ms'] is not None:
                    ensure(player['vmax_ms'] <= 30, 'Скорость превышает допустимый диапазон')
                if player['distance_m'] is not None and player['observed_s'] is not None:
                    ensure(
                        player['distance_m'] <= player['observed_s'] * 30 + 1, 'Дистанция превышает допустимый диапазон'
                    )
                if player['hsr_m'] is not None and player['distance_m'] is not None:
                    ensure(player['hsr_m'] <= player['distance_m'] + 0.2, 'HSR превышает дистанцию')
                if player['sprints'] is not None:
                    ensure(type(player['sprints']) is int, 'Число спринтов должно быть целым')
                ensure('heatmap_s' in player, 'Нет тепловой карты')
                heatmap(player['heatmap_s'], pitch, f'трек {tid}')
            validate_flow(period.get('flow'), span_s)
            fragments = period.get('fragments', [])
            ensure(isinstance(fragments, list) and len(fragments) <= 50000, 'Неверный список фрагментов периода')
            for f in fragments:
                tid = f['track_id']
                ensure(tid in index and tid not in seen, 'Фрагмент ссылается на неизвестный/повторный трек')
                seen.add(tid)
                ensure(
                    index[tid]['team'] in ('A', 'B')
                    and index[tid]['role'] in ('player', 'goalkeeper')
                    and f['team'] == index[tid]['team'],
                    'Команда/роль фрагмента не совпадает с треком',
                )
                for metric in ['observed_s', 'distance_m', 'hsr_m', 'sprints']:
                    numeric(f[metric], metric)
                ensure(type(f['sprints']) is int, 'Число спринтов должно быть целым')
                ensure(f['vmax_ms'] is None or numeric(f['vmax_ms'], 'vmax_ms') <= 30, 'Скорость вне диапазона')
                ensure(f['observed_s'] <= span_s + 0.11, 'Время фрагмента превышает период')
                ensure(f['distance_m'] <= f['observed_s'] * 30 + 1, 'Дистанция превышает допустимый диапазон')
                ensure(f['hsr_m'] <= f['distance_m'] + 0.2, 'HSR превышает дистанцию')
                cells = f['heatmap_cells']
                ensure(
                    isinstance(cells, list)
                    and len(cells) <= math.ceil(pitch['length_m']) * math.ceil(pitch['width_m'])
                    and all(
                        isinstance(c, list)
                        and len(c) == 3
                        and type(c[0]) is int
                        and type(c[1]) is int
                        and 0 <= c[0] < math.ceil(pitch['length_m'])
                        and 0 <= c[1] < math.ceil(pitch['width_m'])
                        and numeric(c[2], 'секунды клетки') <= span_s + 0.11
                        for c in cells
                    ),
                    'Неверная тепловая карта фрагмента',
                )
            for side, team in period.get('teams', {}).items():
                ensure(side in ('A', 'B'), 'Неверная команда периода')
                for metric in [
                    'observed_s',
                    'distance_m',
                    'm_per_min',
                    'hsr_m',
                    'sprints',
                    'width_m',
                    'depth_m',
                    'compactness_m2',
                ]:
                    if team.get(metric) is not None:
                        numeric(team[metric], 'командная ' + metric)
                if 'heatmap_s' in team:
                    heatmap(team['heatmap_s'], pitch, 'команда')
            if key == manifest['primary_period_key']:
                primary = period
        ensure(primary is not None, 'Нет основного периода')
        primary_ids = {p['track_id'] for p in primary['players']}
        for tid, track in index.items():
            ensure(track['has_metrics'] == (tid in primary_ids), 'Индекс не совпадает с метриками основного периода')
        ensure(type(checks['passed']) is bool and type(checks['partial']) is bool, 'Нет признаков качества и полноты')
        ensure(
            checks['partial'] or report['match']['processed_s'] >= duration - 1,
            'Неполное покрытие должно быть помечено как частичное',
        )
        ensure(
            isinstance(checks['critical_errors'], list)
            and isinstance(checks['warnings'], list)
            and all(isinstance(x, str) for x in checks['critical_errors'] + checks['warnings']),
            'Неверные проверки качества',
        )
    except (KeyError, TypeError, AttributeError, ValueError, OSError, SyntaxError) as exc:
        if isinstance(exc, ExchangeError):
            raise
        raise ExchangeError('Структура или содержимое пакета не соответствует контракту') from exc
    events = (
        validate_events(load_json(files['events.json'], 'events.json'), index, pitch, duration, limits)
        if 'events.json' in files
        else None
    )
    if events and events.get('recovery'):
        markers = {
            (g['side'], g['period'], round(1000 * g['t_s'])) for g in (report.get('scoreboard') or {}).get('goals', ())
        }
        for g in events['recovery']['goals']:
            ensure((g['plate'], g['period'], g['board_ms']) in markers, 'Нет соответствующего гола на табло')
    understanding = None
    if 'understanding.json' in files:
        from aifootball.understanding.schema import validate_understanding

        try:
            understanding = validate_understanding(
                load_json(files['understanding.json'], 'understanding.json'),
                manifest=manifest,
                tracks=tracks,
                files=files,
            )
            ensure(
                {item['path'] for item in understanding['evidence']}
                == {name for name in files if name.startswith('evidence/')},
                'Перечень evidence не совпадает с пакетом',
            )
            for assertion in understanding['summary']:
                for ref in assertion['metric_refs']:
                    period = next((p for p in report['periods'] if p['key'] == ref['period_key']), None)
                    ensure(period is not None, 'Нет периода metric reference')
                    owner = (
                        period.get('teams', {}).get(ref['team'])
                        if 'team' in ref
                        else next((p for p in period['players'] if p['track_id'] == ref['track_id']), None)
                    )
                    ensure(
                        owner is not None and owner.get(ref['metric_name']) is not None,
                        'Нет измеренной metric reference',
                    )
        except ValueError as exc:
            if isinstance(exc, ExchangeError):
                raise
            raise ExchangeError(str(exc)) from None
    content_hash = sha256(
        canonical(
            {
                'manifest': manifest,
                'files': {
                    name: sha256(raw).hexdigest() for name, raw in sorted(files.items()) if name != 'manifest.json'
                },
            }
        )
    ).hexdigest()
    return ValidatedResult(manifest, report, tracks, checks, files, content_hash, understanding, events)


def _validate_ledger(rows, index, pitch, duration, limits):
    kinds = {
        'pass',
        'carry',
        'shot',
        'shot_block',
        'save',
        'turnover',
        'recovery',
        'interception',
        'duel',
        'tackle',
        'pickup',
    }
    fields = {
        'period',
        'kind',
        'team',
        'track_id',
        'start_ms',
        'end_ms',
        'start_xy',
        'end_xy',
        'direction',
        'sequence',
        'recipient_track_id',
        'opponent_track_id',
        'opponent_ms',
        'success',
        'on_target',
        'confidence',
        'excluded',
    }
    ensure(isinstance(rows, list) and len(rows) <= limits.events, 'Неверный журнал действий')
    previous = (0, 0)
    seen = set()
    for row in rows:
        ensure(
            isinstance(row, dict) and set(row) - {'evidence'} == fields and row['kind'] in kinds,
            'Неверные поля журнала действий',
        )
        period = row['period']
        sequence = row['sequence']
        ensure(
            type(period) is int
            and 1 <= period <= 100
            and (sequence is None or type(sequence) is int and 0 < sequence <= limits.events),
            'Неверный номер владения',
        )
        ensure(
            row['team'] in ('A', 'B') and row['direction'] in ('left', 'right', 'unknown'), 'Неверная сторона действия'
        )
        start, end = row['start_ms'], row['end_ms']
        ensure(
            type(start) is int
            and type(end) is int
            and 0 <= start <= end <= duration * 1000 + 1
            and (period, start) >= previous,
            'Неверное время действия',
        )
        previous = (period, start)
        for key in ('start_xy', 'end_xy'):
            point = row[key]
            if point is not None:
                ensure(isinstance(point, list) and len(point) == 2, 'Неверная позиция действия')
                numeric(point[0], 'x действия', maximum=pitch['length_m'] + 0.001)
                numeric(point[1], 'y действия', maximum=pitch['width_m'] + 0.001)
        tid = row['track_id']
        proof = row.get('evidence')
        allowed = {
            'tackle': ('defense', 'contest'),
            'pickup': ('defense', 'contest'),
            'interception': ('defense', 'contest'),
            'turnover': (
                'control',
                'relay',
                'no_control',
                'shot_release',
                'restart',
                'corner_exit',
                'cross_claim',
                'contest_turn',
                'aerial_receipt',
                'touchline_loss',
                'defense_loss',
                'keeper_flight',
            ),
            'recovery': ('restart', 'corner_exit', 'cross_claim', 'contest_turn', 'aerial_receipt', 'touchline_loss'),
            'pass': (
                'restart',
                'team_flight',
                'touchline',
                'cross_claim',
                'contest_turn',
                'pass_through',
                'pressing',
                'kickoff',
                'kick_in_return',
                'aerial_receipt',
            ),
            'shot': ('held', 'keeper_contact', 'release', 'restart_cross'),
            'save': ('lineblock', 'held', 'rebound'),
            'shot_block': ('keeper_response',),
        }
        ensure('evidence' not in row or proof in allowed.get(row['kind'], ()), 'Неверное свидетельство действия')
        ensure(
            row['kind'] not in ('tackle', 'pickup') or proof and (row['kind'] != 'tackle' or row['success'] is True),
            'Нет подтверждения действия защиты',
        )
        ensure(
            type(tid) is int and tid in index or tid is None and proof in ('lineblock', 'defense', 'held', 'release'),
            'Нет трека действия',
        )
        token = (period, row['kind'], tid, start)
        ensure(token not in seen, 'Повтор действия')
        seen.add(token)
        for key in ('recipient_track_id', 'opponent_track_id'):
            other = row[key]
            ensure(other is None or type(other) is int and other in index and other != tid, 'Нет трека участника')
        opponent = row['opponent_ms']
        ensure(
            (opponent is None) == (row['opponent_track_id'] is None)
            and (opponent is None or type(opponent) is int and 0 <= opponent <= duration * 1000 + 1),
            'Неверное время соперника',
        )
        ensure(
            type(row['excluded']) is bool
            and all(row[k] is None or type(row[k]) is bool for k in ('success', 'on_target')),
            'Неверный исход действия',
        )
        if proof == 'rebound':
            ensure(
                not row['excluded']
                and index[tid]['team'] == row['team']
                and any(round(a * 1000) <= start <= round(b * 1000) for a, b in index[tid]['intervals']),
                'Нет вратаря в момент отскока',
            )
        if proof == 'keeper_flight':
            from aifootball.analytics.interceptions import CONTROL_WINDOW_S
            from aifootball.perception.ball import MAX_PASS_FLIGHT_S

            ensure(
                not row['excluded']
                and tid is not None
                and row['start_xy'] is not None
                and row['end_xy'] is not None
                and opponent == end
                and CONTROL_WINDOW_S * 1000 < end - start <= MAX_PASS_FLIGHT_S * 1000,
                'Неверная связь потери с приёмом вратаря',
            )
        if proof == 'defense_loss':
            from aifootball.analytics.interceptions import CONTROL_WINDOW_S

            ensure(
                not row['excluded']
                and row['start_xy'] is not None
                and row['end_xy'] is not None
                and sequence is None
                and opponent == end
                and 0 < end - start <= CONTROL_WINDOW_S * 1000,
                'Неверная связь потери с защитным действием',
            )
        if proof in ('aerial_receipt', 'touchline_loss'):
            ensure(not row['excluded'] and row['start_xy'] is not None, 'Не подтверждена смена контроля')
            if row['kind'] == 'pass':
                ensure(opponent is None and row['end_xy'] is not None and sequence is None, 'Неверный приём мяча')
            elif row['kind'] == 'turnover':
                ensure(
                    opponent is not None
                    and row['end_xy'] is not None
                    and start < end
                    and (end == opponent if proof == 'aerial_receipt' else end < opponent),
                    'Неверное время потери',
                )
            else:
                ensure(opponent is not None and opponent < start == end, 'Неверное время возврата контроля')
        if proof in ('cross_claim', 'contest_turn'):
            if row['kind'] == 'pass':
                ensure(row['success'] is False and end > start, 'Неверный исход неточной передачи')
            elif row['kind'] == 'turnover':
                ensure(opponent is not None and start < end <= opponent, 'Нет подтверждения потери')
            else:
                ensure(opponent is not None and opponent < start, 'Нет подтверждения получения мяча')
        if proof in ('pass_through', 'pressing'):
            ensure(
                row['success'] is False and not row['excluded'] and start < end == opponent,
                'Неверное свидетельство ошибочной передачи',
            )
        if proof in ('kickoff', 'kick_in_return'):
            from aifootball.analytics.events import MIN_PASS_FLIGHT_S
            from aifootball.analytics.interceptions import CONTROL_WINDOW_S

            ensure(
                not row['excluded']
                and row['start_xy'] is not None
                and row['end_xy'] is not None
                and row['sequence'] is None
                and opponent is None
                and MIN_PASS_FLIGHT_S * 1000 <= end - start <= CONTROL_WINDOW_S * 1000,
                'Неверное свидетельство возобновления игры',
            )
        if row['kind'] == 'pass' and proof in (
            'team_flight',
            'touchline',
            'kickoff',
            'kick_in_return',
            'aerial_receipt',
        ):
            ensure(
                row['success'] is True and row['recipient_track_id'] is not None and row['end_ms'] > start,
                'Нет подтверждения приёма',
            )
        if row['kind'] in ('pass', 'duel'):
            ensure(type(row['success']) is bool, 'Нет исхода передачи или единоборства')
        ensure(
            row['recipient_track_id'] is None or row['kind'] == 'pass' and row['success'],
            'Неверный получатель действия',
        )
        if row['confidence'] is not None:
            numeric(row['confidence'], 'уверенность действия', maximum=1)


def _validate_recovery(value, ledger, index, duration, limits):
    """Private observations only. A scoreboard plate does not identify a team yet."""
    ensure(
        isinstance(value, dict) and set(value) == {'model_sha256', 'zones', 'saves', 'goals'},
        'Неверные поля recovery',
    )
    if value['model_sha256'] is not None:
        hash_value(value['model_sha256'], 'модель recovery')
    last_ms = round(duration * 1000)

    def time_ok(ms):
        return type(ms) is int and 0 <= ms <= last_ms

    def check_track(tid, team, ms=None):
        ensure(
            type(tid) is int and tid in index and index[tid]['team'] == team,
            'Трек recovery не принадлежит команде',
        )
        if ms is not None:
            # Times come from samples rounded to milliseconds, intervals remain in seconds.
            spans = index[tid]['intervals']
            pos = bisect_right(spans, ms, key=lambda span: round(span[0] * 1000))
            ensure(
                pos > 0 and ms <= round(spans[pos - 1][1] * 1000),
                'Время recovery вне трека',
            )

    def rows(section, extra):
        records = value[section]
        fields = {'team', 'period', 'track_id'} | extra
        ensure(isinstance(records, list) and len(records) <= limits.events, f'Неверный список recovery.{section}')
        for row in records:
            ensure(
                isinstance(row, dict)
                and set(row) == fields
                and type(row['period']) is int
                and 1 <= row['period'] <= 100
                and row['team'] in ('A', 'B'),
                f'Неверная запись recovery.{section}',
            )
            if 'at_ms' in fields:
                ensure(time_ok(row['at_ms']), 'Неверное время recovery')
            check_track(row['track_id'], row['team'], row.get('at_ms'))
            yield row

    zones = set()
    for row in rows('zones', {'frames', 'near'}):
        key = row['period'], row['team'], row['track_id']
        ensure(
            key not in zones
            and type(row['near']) is int
            and type(row['frames']) is int
            and 0 <= row['near'] <= row['frames']
            and row['frames'] > 0,
            'Неверные наблюдения у ворот',
        )
        zones.add(key)

    unassigned = {
        (r['period'], r['team'], r['start_ms'])
        for r in ledger
        if r['kind'] == 'save' and r['track_id'] is None and not r['excluded']
    }
    for row in rows('saves', {'at_ms'}):
        key = row['period'], row['team'], row['at_ms']
        ensure(key in unassigned, 'Нет свободного сейва в журнале действий')
        unassigned.remove(key)

    goals = set()
    for row in rows('goals', {'plate', 'board_ms', 'at_ms', 'evidence', 'assist_track_id', 'assist_ms'}):
        ensure(
            row['period'] <= 10
            and row['plate'] in ('left', 'right')
            and time_ok(row['board_ms'])
            and row['evidence'] in ('shot', 'keeper', 'flight', 'redirect'),
            'Неверные данные гола recovery',
        )
        key = row['period'], row['team'], row['plate'], row['board_ms']
        ensure(key not in goals, 'Повтор гола recovery')
        goals.add(key)
        giver, ms = row['assist_track_id'], row['assist_ms']
        if giver is not None or ms is not None:
            ensure(giver != row['track_id'] and time_ok(ms) and ms < row['at_ms'], 'Неверная голевая передача')
            check_track(giver, row['team'], ms)


def validate_events(value, index, pitch, duration, limits=Limits()):
    """events.json: события по мячу, привязанные к трекам пакета, внутри видео и площадки."""
    try:
        ensure(
            set(value) - {'candidates', 'interceptions', 'ledger', 'recovery'}
            == {'schema_version', 'ball', 'kinds', 'events'}
            and value['schema_version'] == '1',
            'Неверная структура events.json',
        )
        ball = value['ball']
        ensure(
            set(ball) == {'model', 'sha256', 'frames_with_ball'}
            and isinstance(ball['model'], str)
            and 0 < len(ball['model']) <= 200,
            'Нет модели мяча в events.json',
        )
        hash_value(ball['sha256'], 'модель мяча')
        numeric(ball['frames_with_ball'], 'доля кадров с мячом', maximum=1)
        kinds = value['kinds']
        ensure(
            isinstance(kinds, list) and len(set(kinds)) == len(kinds) and set(kinds) <= set(EVENT_KINDS),
            'Неизвестный вид событий',
        )
        events = value['events']
        ensure(isinstance(events, list) and len(events) <= limits.events, 'Слишком много событий')
        within = lambda xy: (
            isinstance(xy, list)
            and len(xy) == 2
            and -EVENT_PITCH_MARGIN_M
            <= numeric(xy[0], 'x события', minimum=-1e6)
            <= pitch['length_m'] + EVENT_PITCH_MARGIN_M
            and -EVENT_PITCH_MARGIN_M
            <= numeric(xy[1], 'y события', minimum=-1e6)
            <= pitch['width_m'] + EVENT_PITCH_MARGIN_M
        )
        previous = 0
        for event in events:
            ensure(isinstance(event, dict) and event.get('kind') in kinds, 'Вид события не объявлен')
            ensure(set(event) == PASS_FIELDS, 'Неверные поля передачи')
            ensure(event['track_id'] in index and event['team'] in ('A', 'B'), 'Событие ссылается на неизвестный трек')
            recipient = event['recipient_track_id']
            ensure(
                recipient is None or (recipient in index and recipient != event['track_id']),
                'Неверный получатель передачи',
            )
            ensure(
                type(event['success']) is bool and event['success'] == (recipient is not None),
                'Неверный исход передачи',
            )
            start = numeric(event['start_s'], 'начало события', maximum=duration + 0.001)
            ensure(
                start <= numeric(event['end_s'], 'конец события', maximum=duration + 0.001) and start >= previous,
                'Порядок или время события',
            )
            previous = start
            ensure(within(event['start_xy']) and within(event['end_xy']), 'Точка события вне площадки')
            numeric(event['confidence'], 'уверенность события', maximum=1)
        _validate_ledger(value.get('ledger', []), index, pitch, duration, limits)
        if 'recovery' in value:
            ensure('ledger' in value, 'Для recovery нужен журнал действий')
            _validate_recovery(value['recovery'], value['ledger'], index, duration, limits)
        candidates = value.get('candidates', [])
        ensure(isinstance(candidates, list) and len(candidates) <= limits.events, 'Неверные кандидаты ударов')
        previous = 0
        for c in candidates:
            ensure(
                isinstance(c, dict)
                and CANDIDATE_FIELDS <= set(c) <= CANDIDATE_FIELDS | {'track_id', 'start_xy'}
                and c['kind'] == 'shot'
                and c['team'] in ('A', 'B')
                and (type(c['on_target']) is bool or c['on_target'] is None)
                and ('track_id' not in c or (type(c['track_id']) is int and c['track_id'] in index))
                and ('start_xy' not in c or within(c['start_xy'])),
                'Неверный кандидат удара',
            )
            start = numeric(c['start_s'], 'время кандидата удара', maximum=duration + 0.001)
            ensure(start >= previous, 'Кандидаты ударов не по порядку')
            previous = start
            numeric(c['confidence'], 'уверенность кандидата удара', maximum=1)
        interceptions = value.get('interceptions', [])
        ensure(isinstance(interceptions, list) and len(interceptions) <= limits.events, 'Неверные перехваты')
        previous = -1
        for e in interceptions:
            ensure(isinstance(e, dict) and set(e) == INTERCEPTION_FIELDS, 'Неверные поля перехвата')
            track_id, opponent_id = e['track_id'], e['opponent_track_id']
            ensure(
                type(track_id) is int
                and type(opponent_id) is int
                and track_id in index
                and opponent_id in index
                and track_id != opponent_id
                and e['team'] in ('A', 'B'),
                'Неверные треки перехвата',
            )
            start = numeric(e['start_s'], 'время перехвата', maximum=duration + 0.001)
            release = numeric(e['opponent_s'], 'время передачи соперника', maximum=start)
            ensure(start > previous, 'Перехваты повторяются или идут не по порядку')
            previous = start
            for tid, time in ((track_id, start), (opponent_id, release)):
                ensure(
                    any(a - 0.001 <= time <= b + 0.001 for a, b in index[tid]['intervals']),
                    'Время перехвата вне трека',
                )
        return value
    except (KeyError, TypeError, AttributeError) as exc:
        raise ExchangeError('Неверная структура events.json') from exc
