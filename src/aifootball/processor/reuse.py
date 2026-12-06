"""Новая обработка по заданию с другой плашкой повтора без повторной детекции и привязки.

Плашка повтора — оформление трансляции, а не камера: трансляция «Мяч ТВ» сменила её между 22 и 29 ноября 2026,
и у матча ВШЭ Ю — «Мархур» 14 повторов голов прошли как игра. Новая версия профиля камеры с новой плашкой даёт
новое задание (геометрия, эталонный кадр и графика те же — меняются номер версии и плашка), а детекция и привязка
от плашки не зависят: часы их работы повторять не нужно.

reuse_cv заводит рабочий каталог нового задания из каталога прежнего: куски детекции копируются с проверкой сумм,
в привязке повторы перечитываются по новой плашке (geometry.registration.rescan_replays). Остальное —
треки, позиции, метрики и пакет — делает обычная обработка `process-job --resume` с этим каталогом: её отпечаток
зрения должен совпасть, иначе она откажется (другие веса, модель мяча или параметры).
"""

import json
import shutil
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import yaml

from aifootball import schemas
from aifootball.processor.job import ensure, file_hash, read_job, source_for_job
from aifootball.processor.workspace import Workspace
from aifootball.venue import load_venue

# Версия профиля камеры с той же геометрией, эталоном и графикой, но другой плашкой: отличаются только её номер и плашка.
CAMERA_VERSION_KEYS = {'id', 'version', 'replay_badge'}


def _without_badge(context):
    camera = {k: v for k, v in context['camera'].items() if k not in CAMERA_VERSION_KEYS}
    return {**{k: v for k, v in context.items() if k != 'rosters'}, 'camera': camera}


def _venue_without_badge(raw):
    cfg = yaml.safe_load(raw)
    cfg.get('processing', {}).pop('camera_profile_id', None)
    cfg.get('camera', {}).pop('replay_badge_xy', None)
    return cfg


def _source_without_version(raw):
    if raw is None:
        return None
    source = json.loads(raw)
    source.pop('camera_profile_id', None)
    source.pop('camera_profile_version', None)
    return source


def check_badge_only(job, prior):
    """Задания одного матча отличаются только плашкой повтора: новая версия профиля камеры с той же геометрией,
    эталонным кадром и графикой трансляции (и, как в artifacts_origin, составом)."""
    old, new = prior.contract['context'], job.contract['context']
    ignored = {'job.json', 'replay_badge.png', 'venue.yaml', 'source.json'}
    ensure(
        _without_badge(old) == _without_badge(new)
        and {n: raw for n, raw in prior.files.items() if n not in ignored}
        == {n: raw for n, raw in job.files.items() if n not in ignored}
        and _venue_without_badge(prior.files['venue.yaml']) == _venue_without_badge(job.files['venue.yaml'])
        and _source_without_version(prior.files.get('source.json'))
        == _source_without_version(job.files.get('source.json')),
        'Прежнее задание отличается не только плашкой повтора и составом',
    )
    ensure(
        new['camera'].get('motion') == 'ptz' and new['camera'].get('replay_badge') and 'replay_badge.png' in job.files,
        'В новом задании нет плашки повтора поворотной камеры',
    )
    ensure(new['camera'].get('replay_badge') != old['camera'].get('replay_badge'), 'Плашка повтора не изменилась')


def _venue_hashes(files):
    return {name: sha256(raw).hexdigest() for name, raw in files.items()}


def reuse_cv(job_path, prior_job_path, prior_work, video, work_dir) -> dict:
    from aifootball.geometry.registration import rescan_replays
    from aifootball.perception.frames import video_fps
    from aifootball.processor.cv import processing_fps

    job, prior = read_job(job_path), read_job(prior_job_path)
    check_badge_only(job, prior)
    source = source_for_job(job, video)
    prior_work, work_dir = Path(prior_work), Path(work_dir)
    ensure((prior_work / 'workspace.json').exists(), 'Нет рабочего каталога прежнего задания')
    ensure(not (work_dir / 'workspace.json').exists(), 'Рабочий каталог нового задания уже заведён')
    old = Workspace(prior_work, {'source': source['sha256'], 'context_hash': prior.contract['context_hash']})
    new = Workspace(work_dir, {'source': source['sha256'], 'context_hash': job.contract['context_hash']})
    with old.exclusive(), new.exclusive():
        complete = old.get_json('cv:complete')
        fingerprint = old.get_json('cv:fingerprint')
        ensure(complete is not None and fingerprint is not None, 'Прежняя обработка не завершена')
        ensure(
            fingerprint['context_hash'] == prior.contract['context_hash']
            and fingerprint['venue_files'] == _venue_hashes(prior.files)
            and fingerprint.get('camera_motion', {}).get('motion') == 'ptz',
            'Рабочий каталог получен не по прежнему заданию',
        )
        chunks = new.root / 'detections'
        chunks.mkdir(exist_ok=True)
        for index in range(complete['chunks']):
            item = old.get_json(f'cv:chunk:{index}')
            path = old.root / 'detections' / f'{index:06d}.parquet'
            ensure(item is not None and path.exists() and file_hash(path) == item['sha256'], 'Кусок детекции повреждён')
            shutil.copy2(path, chunks / path.name)
            new.put_json(f'cv:chunk:{index}', item)
        new.put_json(
            'cv:fingerprint',
            {**fingerprint, 'context_hash': job.contract['context_hash'], 'venue_files': _venue_hashes(job.files)},
        )
        tracker = old.get_json('cv:tracker')
        if tracker is not None:
            new.put_json('cv:tracker', tracker)

        saved = old.get_json('cv:registration')
        path = old.root / 'artifacts' / 'registration.parquet'
        ensure(saved is not None and path.exists() and file_hash(path) == saved['sha256'], 'Привязка повреждена')
        venue_root = new.root / 'venue'
        venue_root.mkdir(exist_ok=True)
        for name, raw in job.files.items():
            Workspace._atomic(venue_root / name, raw)
        venue = load_venue(venue_root)
        venue = replace(venue, target_fps=processing_fps(video_fps(video), venue.target_fps))
        frames, update = rescan_replays(Path(video), venue, schemas.read(path, 'registration'))
        artifacts = new.root / 'artifacts'
        artifacts.mkdir(exist_ok=True)
        target = artifacts / 'registration.parquet'
        schemas.write(frames, target, 'registration')
        summary = {**saved['summary'], **update}
        new.put_json('cv:registration', {'sha256': file_hash(target), 'summary': summary})
    return summary
