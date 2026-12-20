"""Generate reviewable suggestions for missing pass authors without changing the source ledger."""

from pathlib import Path
from typing import NamedTuple


def _decision(row, kit, evidence, *, assigned, roster, length, inside, kickoff, replay):
    if replay:
        return 'skip', 'Повтор трансляции'
    if not inside and not kickoff:
        return 'skip', 'Вне игрового отрезка'
    if not kit.confident or kit.player_id not in roster:
        return 'skip', 'Недостаточно уверенное совпадение формы'

    tid, start = row['track_id'], row['start_ms']
    player = kit.player_id
    conflict = any(
        other != tid and lo + 140 < start < hi - 140 and pid == player
        for other, intervals in assigned.items()
        for lo, hi, pid in intervals
    )
    nearby = [(max(lo - start, start - hi, 0), pid) for lo, hi, pid in assigned.get(tid, ())]
    gap, anchor = min(nearby, default=(float('inf'), None))
    recipient = row.get('recipient_id')
    if conflict or player == recipient or tid == row.get('recipient_track_id') or (gap <= 2500 and anchor != player):
        return 'skip', 'Конфликт с другим треком или получателем'
    if not kit.visible or evidence.contacts < 2:
        return 'skip', 'Слабо виден игрок или контакт с мячом'

    candidate = roster[player]
    same = candidate['side'] == row['side']
    if not inside:
        if (
            same
            and anchor == player
            and gap <= 5000
            and not any(pid != player and dt <= 5000 for dt, pid in nearby)
            and evidence.unopposed
            and evidence.ball_gap_ms <= 400
            and evidence.reached
            and evidence.joint
        ):
            return 'boundary', 'Розыгрыш с центра перед размеченным началом тайма'
        return 'skip', 'Вне игрового отрезка'
    if not same:
        if not candidate.get('goalkeeper') or recipient or row.get('direction') not in ('left', 'right'):
            return 'skip', 'Другая команда, нужна проверка'
        # Direction refers to the original (opposite) side's attack.
        origin, end = row['start_xy'][0], row['end_xy'][0]
        if row['direction'] == 'right':
            origin, end = length - origin, length - end
        if origin > 6 or end <= origin or not evidence.unopposed or evidence.ball_gap_ms > 400:
            return 'skip', 'Недостаточно признаков ввода от ворот'
        return 'keeper', 'Проверить смену команды и ввод вратаря'
    if not row['success']:
        return 'skip', 'В журнале нет успешного приёма мяча'
    if not evidence.unopposed:
        return 'review', 'Мало контактов до паса или борьба за мяч'
    if evidence.ball_gap_ms > 400 or evidence.track_gap_ms > 400:
        return 'review', 'Разрыв наблюдений более 0,4 с'
    if not evidence.reached or not evidence.joint:
        return 'review', 'Не подтверждён приём или нет совместной видимости'
    return 'core', 'Совпали форма, контакт и трек принимающего'


class PassSamples(NamedTuple):
    passes: list
    events: list
    players: dict
    assigned: dict
    tracks: object
    kits: dict
    gallery: tuple | None


def prepare_pass_samples(rows, frozen, opponents, roster, video, artifacts, models, cache, ranking):
    """Use one pre-review gallery for all searches, including missing endpoints."""
    active = [r for r in rows if r['kind'] == 'pass' and not r.get('skip')]
    passes = [r for r in active if r.get('start_xy') and r.get('end_xy')]
    events = sorted((r for r in passes if not r.get('player_id')), key=lambda r: r['start_ms'])
    if not events and not ranking:
        return None
    if len({r['id'] for r in events}) != len(events):
        raise ValueError('Повторяются идентификаторы передач')

    import polars as pl

    from .pass_author_kit import bindings, kit_matches

    players = {p['player_id']: p for p in roster}
    assigned = bindings(frozen, opponents)
    if not events and (ranking.collect or all(r.get('player_id') for r in active)):
        return PassSamples(passes, events, players, assigned, None, {}, None)
    tracks = pl.read_parquet(artifacts / 'tracks.parquet', columns=['ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf'])
    inputs = (tracks, passes, assigned, players, events, video, models, cache)
    if ranking is None:
        kits, gallery = kit_matches(*inputs), None
    else:
        kits, gallery = kit_matches(*inputs, return_gallery=True)
    return PassSamples(passes, events, players, assigned, tracks, kits, gallery)


def propose_pass_authors(
    rows,
    *,
    frozen,
    roster,
    periods,
    pitch,
    video: Path,
    artifacts: Path,
    venues=(),
    opponents=None,
    cache: Path | None = None,
    models: Path | None = None,
    ranking=None,
    samples=None,
) -> list[dict]:
    """Score unidentified passes from both teams in one automatic ledger.

    Include already identified passes as reference times. Roster entries supply player_id,
    side and goalkeeper. Periods contain spans in video seconds. Pass every relevant Venue
    for replay detection. An optional private .npz cache stores no images or player labels.
    The returned id is the original ledger id, never a public or regenerated id.
    Optional second-pass diagnostics live under ranking and cannot change first-pass fields.
    """
    from .pass_author_evidence import collect_evidence, replays
    from .pass_author_kit import Kit

    samples = samples or prepare_pass_samples(rows, frozen, opponents, roster, video, artifacts, models, cache, ranking)
    if not samples or not samples.events:
        return []
    _, events, players, assigned, tracks, kits, gallery = samples
    pending = []
    evidence, kickoffs = collect_evidence(tracks, events, periods, pitch, artifacts)
    repeats = replays(events, video, artifacts, venues)
    spans = {p['key']: p['spans'] for p in periods}
    result = []
    for row in events:
        event_id = row['id']
        inside = any(lo <= row['start_ms'] / 1000 < hi for lo, hi in spans.get(f'h{row["period"]}', ()))
        kit = kits.get(event_id, Kit())
        stage, why = _decision(
            row,
            kit,
            evidence[event_id],
            assigned=assigned,
            roster=players,
            length=pitch['length_m'],
            inside=inside,
            kickoff=event_id in kickoffs,
            replay=event_id in repeats,
        )
        if ranking is not None and inside and event_id not in repeats and ranking.pending(event_id, stage):
            pending.append(row)
        player = kit.player_id if stage != 'skip' else None
        result.append(
            dict(
                id=event_id,
                stage=stage,
                why=why,
                player_id=player,
                side=players[player]['side'] if player else None,
                replay=event_id in repeats,
            )
        )
    if pending:
        from .pass_author_ranking import rank_events

        suggestions = rank_events(
            pending,
            training=ranking,
            roster=players,
            bound=assigned,
            tracks=tracks,
            kits=kits,
            evidence=evidence,
            gallery=gallery,
            pitch=pitch,
            artifacts=artifacts,
            video=video,
            models=models,
            cache=cache,
        )
        for proposal in result:
            if proposal['id'] in suggestions:
                proposal['ranking'] = suggestions[proposal['id']]
    return result
