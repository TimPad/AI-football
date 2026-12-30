"""Versioned ByteTrack association and its reproducible decision journal."""

import json
from dataclasses import replace
from pathlib import Path

import polars as pl

from aifootball import schemas
from aifootball.perception import DEFAULT_IDENTITY_VERSION, IDENTITY_VERSIONS
from aifootball.perception.frames import video_fps
from aifootball.perception.identity_track import track_people


def tracking_inputs(args, venue):
    """Validate before detection. Never downgrade a requested tracker on missing inputs."""
    version = getattr(args, 'identity_version', DEFAULT_IDENTITY_VERSION)
    video = getattr(args, 'video', None)
    if version not in IDENTITY_VERSIONS:
        raise ValueError(f'Неизвестная версия сшивания {version}')
    generation = int(version[1:])
    if generation < 36:
        return video, None
    if venue.H is None:
        raise ValueError(f'Для {version.upper()} нужна гомография площадки')
    for name in ('reid_features', 'kit_features'):
        path = getattr(args, name, None)
        if path is not None and not Path(path).is_file():
            raise ValueError(f'Нет файла признаков {path}')
    needs_reid = getattr(args, 'reid_features', None) is None
    if needs_reid and generation < 43:
        raise ValueError(f'Для {version.upper()} нужен --reid-features')
    if needs_reid or getattr(args, 'kit_features', None) is None:
        meta = args.match / 'meta.json'
        if video is None and meta.is_file():
            source = json.loads(meta.read_text(encoding='utf-8')).get('video')
            if source:
                video = Path(source)
        if video is None or not video.is_file():
            raise ValueError(f'Укажите --video или оба банка --reid-features и --kit-features для {version.upper()}')
    if needs_reid:
        from aifootball.perception.sports_appearance import checked_model

        return video, checked_model(getattr(args, 'models', Path('models')))
    return video, None


def _with_frame_size(venue, video, match, version):
    """Legacy camera profiles can omit the dimensions needed by motion repair."""
    meta_path = match / 'meta.json'
    if video is not None:
        import cv2

        cap = cv2.VideoCapture(str(video))
        try:
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
    else:
        meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
        width, height = meta.get('frame_width'), meta.get('frame_height')
    if not width or not height:
        raise ValueError(f'Для {version.upper()} нужны размеры кадра в профиле камеры, meta.json или --video')
    return replace(venue, frame_width=width, frame_height=height)


def track_identities(args, venue) -> None:
    from collections import Counter

    from aifootball.perception.association import associate_people, read_features

    identity_version = getattr(args, 'identity_version', DEFAULT_IDENTITY_VERSION)
    video, checkpoint = tracking_inputs(args, venue)
    generation = int(identity_version[1:])
    detections = schemas.read(args.match / 'detections.parquet', 'detections')
    registration = None
    camera_motion = getattr(args, 'camera_motion', None)
    if not camera_motion and venue.is_ptz:
        camera_motion = 'local'
    if camera_motion:
        registration = pl.read_parquet(args.match / 'registration.parquet')
        raw_tracks = track_people(detections, venue, registration, camera_motion=camera_motion)
    else:
        raw_tracks = track_people(detections, venue)
    bank = getattr(args, 'reid_features', None)
    features = read_features(bank, raw_tracks, detections=detections) if bank else None
    kit = None
    kit_bank = getattr(args, 'kit_features', None)
    if generation >= 36 and len(raw_tracks):
        from aifootball.perception.kit_samples import read_kit, sample_video

        if checkpoint is not None:
            from aifootball.perception.sports_appearance import video_features

            features = video_features(video, checkpoint, detections, raw_tracks, venue, registration)
        if kit_bank is not None:
            kit = read_kit(kit_bank, raw_tracks)
        else:
            kit = sample_video(video, raw_tracks, detector_fps=video_fps(video) if not camera_motion else None)
    witnesses = {}
    if generation >= 35 and (camera_motion or generation >= 43) and features is not None and venue.H is not None:
        from aifootball.perception.identity_track import switch_witnesses

        witnesses = switch_witnesses(detections, raw_tracks, venue, registration, camera_motion)
    if generation >= 43 and len(raw_tracks):
        from aifootball.perception.camera_motion import static_registration

        if registration is None:
            registration = static_registration(detections)
        if not venue.frame_width or not venue.frame_height:
            venue = _with_frame_size(venue, video, args.match, identity_version)
    result = associate_people(
        raw_tracks,
        venue,
        detections=detections,
        embeddings=features,
        identity_version=identity_version,
        witnesses=witnesses,
        registration=registration if generation >= 38 else None,
        kit=kit,
    )
    sources = (
        result.rows.group_by('track_id', 'fragment_id', 'raw_track_id')
        .agg(
            first_frame=pl.min('frame_id'),
            last_frame=pl.max('frame_id'),
            observations=pl.len(),
            start_s=pl.min('ts'),
            end_s=pl.max('ts'),
            split_reason=pl.col('split_reason').drop_nulls().first(),
            clean=pl.col('visibility').eq('clean').sum(),
            on_entry=pl.col('in_pitch').first(),
            on_exit=pl.col('in_pitch').last(),
        )
        .sort('track_id', 'first_frame', 'fragment_id')
    )
    tracks = result.rows.select(list(schemas.TRACKS))
    schemas.write(tracks, args.match / 'tracks.parquet', 'tracks')
    provenance = {'version': 2, 'identity_version': identity_version, 'fragments': sources.to_dicts()}
    if generation >= 38:
        from aifootball.perception.boundary_repair import local_identities

        provenance['visual_ids'] = local_identities(
            result.boundary_repairs + result.continuity_repairs + result.label_continuity + result.scene_repairs
        )
        for event in result.stoppage_repairs:
            if event['reason'] == 'accepted':
                for owner, track in event['identity_links']:
                    provenance['visual_ids'][track] = owner
        if generation >= 43:
            from aifootball.perception.motion_repair import remaining_aliases

            provenance['visual_ids'] = remaining_aliases(provenance['visual_ids'], result.motion_repairs)
            provenance['interpolated_feet'] = [
                [e['root'], foot['frame'], *foot['after']]
                for e in result.motion_repairs
                if e['reason'] == 'accepted' and e['method'] == 'bracket'
                for foot in e['feet']
            ]
            if generation >= 45:
                for event in result.keeper_contacts:
                    if event['reason'] == 'accepted':
                        provenance['interpolated_feet'].extend(
                            [foot['owner'], foot['frame'], *foot['after']] for foot in event['feet']
                        )
                        if event['ignored']:
                            provenance.setdefault('duplicate_observations', []).extend(event['ignored'])
    if generation >= 50:
        for event in result.keeper_paths:
            if event['reason'] == 'accepted' and event.get('ignored'):
                provenance.setdefault('duplicate_observations', []).extend(event['ignored'])
    for introduced, event_key in (
        (51, 'keeper_crossings'),
        (52, 'keeper_sequences'),
        (53, 'field_exchanges'),
        (54, 'contact_recoveries'),
    ):
        if generation < introduced:
            continue
        for event in getattr(result, event_key):
            if event['reason'] != 'accepted':
                continue
            if event['ignored']:
                provenance.setdefault('duplicate_observations', []).extend(event['ignored'])
            provenance['interpolated_feet'].extend(
                [foot['owner'], foot['frame'], *foot['after']] for foot in event['feet']
            )
    # Keep the set and order of journal fields for each historical version.
    repair_journal = {}
    for introduced, event_key, count_key in (
        (36, 'interval_repairs', 'interval_reasons'),
        (37, 'contact_repairs', 'contact_reasons'),
        (38, 'boundary_repairs', 'boundary_reasons'),
        (39, 'continuity_repairs', 'continuity_reasons'),
        (40, 'label_continuity', 'label_continuity_reasons'),
        (41, 'scene_repairs', 'scene_reasons'),
        (42, 'stoppage_repairs', 'stoppage_reasons'),
        (43, 'motion_repairs', 'motion_reasons'),
        (44, 'keeper_repairs', 'keeper_reasons'),
        (45, 'keeper_contacts', 'keeper_contact_reasons'),
        (45, 'keeper_roles', 'keeper_role_reasons'),
        (46, 'keeper_recovery', 'keeper_recovery_reasons'),
        (47, 'keeper_intervals', 'keeper_interval_reasons'),
        (48, 'keeper_edges', 'keeper_edge_reasons'),
        (49, 'keeper_context', 'keeper_context_reasons'),
        (50, 'keeper_paths', 'keeper_path_reasons'),
        (51, 'keeper_crossings', 'keeper_crossing_reasons'),
        (52, 'keeper_sequences', 'keeper_sequence_reasons'),
        (53, 'field_exchanges', 'field_exchange_reasons'),
        (54, 'contact_recoveries', 'contact_recovery_reasons'),
    ):
        if generation >= introduced:
            events = getattr(result, event_key)
            repair_journal[event_key] = events
            repair_journal[count_key] = Counter(e['reason'] for e in events)
    schemas.write_json(provenance, args.match / 'track-sources.json')
    schemas.write_json(
        dict(
            version=1,
            identity_version=identity_version,
            contacts=result.contacts,
            recovery=result.recovery,
            recovery_reasons=Counter(e['reason'] for e in result.recovery),
            label_repairs=result.label_repairs,
            label_repair_reasons=Counter(e['reason'] for e in result.label_repairs),
            switch_repairs=result.switch_repairs,
            switch_repair_reasons=Counter(e['reason'] for e in result.switch_repairs),
            **repair_journal,
            inferred=result.inferred,
            camera_motion=camera_motion,
            reid=features is not None,
            reid_source='bank' if bank else ('sports_osnet' if features is not None else None),
            reid_observations=int((features.index >= 0).sum()) if features is not None else 0,
            kit_source='bank' if kit_bank and kit is not None else ('video' if kit is not None else None),
            witness_passes=sorted(witnesses),
            max_gap_s=venue.max_gap_s,
            max_speed_m_s=venue.max_physical_speed,
            bench=venue.bench,
            visibility=Counter(result.rows['visibility']),
            splits=Counter(result.rows['split_reason'].drop_nulls()),
            reasons=Counter(e['reason'] for e in result.decisions),
            pairs=result.decisions,
        ),
        args.match / 'track-decisions.json',
    )
    on_pitch = tracks.filter(tracks['in_pitch'])
    keeper_summary = ''
    if generation >= 44:
        accepted = repair_journal['keeper_reasons']['accepted']
        keeper_summary = f', принятые исправления ID вратаря {accepted}/{len(result.keeper_repairs)}'
    if generation >= 45:
        contacts = repair_journal['keeper_contact_reasons']['accepted']
        changes = sum(e['changed'] for e in result.keeper_roles)
        keeper_summary += f', исправлено контактов {contacts}, пересмотрено назначений {changes}'
    if generation >= 46:
        recovered = sum(e['changed'] for e in result.keeper_recovery)
        keeper_summary += f', дополнительно определено вратарских треков {recovered}'
    if generation >= 47:
        refined = sum(e['changed'] for e in result.keeper_intervals)
        keeper_summary += f', уточнена роль на участках {refined} треков'
    if generation >= 48:
        counts = repair_journal['keeper_edge_reasons']
        keeper_summary += f', вратарь на краях треков {counts["extend"]}, замен в контакте {counts["transfer"]}'
    if generation >= 49:
        assigned = sum(e['observations'] for e in result.keeper_context)
        keeper_summary += f', по контексту определено вратарских наблюдений {assigned}'
    if generation >= 50:
        accepted_paths = [e for e in result.keeper_paths if e['reason'] == 'accepted']
        changes = sum(e['mode'] == 'handoff' for e in accepted_paths)
        labels = sum(e.get('observations', 0) for e in accepted_paths)
        keeper_summary += f', исправлено переходов ID {changes}, уточнено вратарских наблюдений {labels}'
    if generation >= 51:
        count = repair_journal['keeper_crossing_reasons']['accepted']
        keeper_summary += f', исправлено контактов с вратарём {count}'
    if generation >= 52:
        count = repair_journal['keeper_sequence_reasons']['accepted']
        keeper_summary += f', исправлено участков вратарских треков {count}'
    if generation >= 53:
        count = repair_journal['field_exchange_reasons']['accepted']
        keeper_summary += f', исправлено контактов полевых игроков {count}'
    if generation >= 54:
        count = repair_journal['contact_recovery_reasons']['accepted']
        keeper_summary += f', исправлено контактов и пропусков {count}'
    print(
        f'track {identity_version.upper()}: исходно {raw_tracks["track_id"].n_unique()} -> {tracks["track_id"].n_unique()} треков после сшивки, '
        f'на поле {on_pitch["track_id"].n_unique()}, '
        f'роли {tracks.group_by("role").len().sort("role").rows()}, '
        f'команды {tracks.group_by("team").len().sort("team").rows()}{keeper_summary}'
    )
