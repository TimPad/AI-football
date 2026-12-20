"""Match-local proposal queue for the processor and saved-result replay.

The tracking ZIP is immutable. No publication, image export or protocol writes.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from aifootball.analytics.exchange import load_json, validate_result
from aifootball.analytics.ledger_pass_review import read_review, review_context
from aifootball.analytics.opponent_stats import opponent_stats
from aifootball.processor.ledger_replay import replay
from aifootball.processor.opponents import digest, private_location, private_path, write_private


def _cohort(result, snapshot, context, view, opponents):
    rating = view.get('video_rating_preview') or view['rating']
    roster = list(rating['items'])
    rows = view['rows']
    if opponents is not None:
        if any(
            opponents.get(k) != context[k]
            for k in ('match_id', 'run_id', 'content_hash', 'snapshot_sha256', 'players_on_pitch')
        ):
            raise ValueError('Different opponent report or identity snapshot')
        side = opponents['side']
        evidence = opponents['evidence']
        joint = opponent_stats(
            result,
            snapshot,
            evidence['bindings'],
            side=side,
            players_on_pitch=context['players_on_pitch'],
            aliases=evidence['aliases'],
        )
        if joint != opponents['view']:
            raise ValueError('Opponent report differs from replay')
        active = {p['player_id'] for p in evidence['aliases']} & joint['players'].keys()
        rows = [e for e in rows if e['side'] != side] + [e for e in joint['rows'] if e['side'] == side]
        roster.extend(p for p in joint['rating']['items'] if p['player_id'] in active)
    if len({r['player_id'] for r in roster}) != len(roster):
        raise ValueError('Duplicate player in pass author gallery')
    return rows, roster


def _read_references(path, context, samples):
    """Reviewed physical tracks are votes, never new assignments or roster entries."""
    doc = load_json(path.read_bytes(), 'pass track review')
    values = doc.pop('tracks', None)
    expected = {k: context[k] for k in ('match_id', 'snapshot_sha256', 'opponents_sha256')}
    if doc != dict(schema='pass-references-v1', **expected) or not isinstance(values, list):
        raise ValueError('Different match or identity snapshot for pass references')
    result = {}
    for row in values:
        if not isinstance(row, dict) or set(row) != {'track_id', 'player_id'}:
            raise ValueError('Invalid reviewed reference')
        tid, pid = row['track_id'], row['player_id']
        if (
            type(tid) is not int
            or tid < 0
            or tid in result
            or not isinstance(pid, str)
            or pid not in samples.players
            or not any(a < b and p == pid for a, b, p in samples.assigned.get(tid, ()))
        ):
            raise ValueError('Reference must match one existing track binding')
        result[tid] = pid
    return result


def _residual(rows, samples, ranking, references, *, result, job, venues, periods, video, artifacts, models, cache):
    """Use post-decision rows only as queries, with the original identity gallery."""
    from aifootball.analytics.pass_author_evidence import replays
    from aifootball.analytics.pass_author_residual import residual_proposals
    from aifootball.analytics.pass_author_restart import detect_restarts, review_pitch

    events = sorted(
        (r for r in rows if r['kind'] == 'pass' and not r['skip'] and not r['player_id']), key=lambda r: r['start_ms']
    )
    if len({r['id'] for r in events}) != len(events):
        raise ValueError('Duplicate unresolved pass')
    spans = {p['key']: p['spans'] for p in periods}
    check = any(v.replay_badge is not None and v.replay_badge_xy for v in venues)
    pending = []
    out = {}
    for r in events:
        inside = any(a <= r['start_ms'] / 1000 <= b for a, b in spans.get(f'h{r["period"]}', ()))
        if inside and check:
            pending.append(r)
        else:
            out[r['id']] = dict(
                state='hold',
                reason='no_replay_check' if inside else 'outside_period',
                player_id=None,
                track_id=None,
                contact_ms=None,
                score=None,
                margin=None,
                evidence=None,
            )
    if pending:
        venue = None
        if job and any(not r.get('start_xy') or not r.get('end_xy') for r in pending):
            camera = load_json(Path(job).read_bytes(), 'camera job')['context']['camera']
            if camera['motion'] == 'ptz' and camera['calibration'] is None:
                venue = review_pitch(result, Path(job))
        out.update(
            residual_proposals(
                pending,
                passes=samples.passes,
                tracks=samples.tracks,
                bound=samples.assigned,
                roster=samples.players,
                gallery=samples.gallery,
                training=ranking,
                artifacts=artifacts,
                video=video,
                models=models,
                cache=cache.with_suffix('.residual.npz') if cache else None,
                reviewed_tracks=references,
                restarts=detect_restarts(pending, artifacts, venue),
                repeats=replays(pending, video, artifacts, venues),
            )
        )
    return [dict(id=r['id'], **out[r['id']]) for r in events]


def propose(config, *, artifact_context_hash=None):
    from aifootball.analytics.pass_author_proposals import prepare_pass_samples, propose_pass_authors
    from aifootball.venue import load_venue

    result = validate_result(config['result'])
    if not result.events or 'ledger' not in result.events:
        raise ValueError('Pass recovery requires an action ledger')
    source = validate_result(config['source'])
    frozen = Path(config['snapshot']).read_bytes()
    snapshot = load_json(frozen, 'snapshot')
    artifacts = Path(config['artifacts'])
    meta = load_json((artifacts / 'meta.json').read_bytes(), 'meta.json')
    video = Path(config['video'])
    if (
        meta.get('context_hash') != (artifact_context_hash or result.manifest['context_hash'])
        or meta.get('source_sha256') != result.manifest['source_video']['sha256']
        or meta.get('camera_profile_id') != result.manifest['camera_profile_id']
        or digest(video) != meta['source_sha256']
    ):
        raise ValueError('Mismatched artifacts or raw video')
    players = config['players_on_pitch']
    view = replay(source, result, snapshot, players).model_dump(mode='json')
    raw = Path(config['opponents']).read_bytes() if config.get('opponents') else None
    opponents = load_json(raw, 'opponent report') if raw is not None else None
    context = review_context(result, frozen, raw, players)
    rows, roster = _cohort(result, snapshot, context, view, opponents)
    if not roster:
        raise ValueError('Pass recovery requires players with existing video identities')
    venues = [load_venue(Path(v)) for v in config.get('venues', [])]
    replay_check = any(v.replay_badge is not None and v.replay_badge_xy for v in venues)
    reviewed = config.get('review')
    decisions = None
    if reviewed:
        decisions = read_review(
            Path(reviewed),
            result,
            frozen,
            raw,
            players,
            artifacts=artifacts,
            job=Path(config['job']) if config.get('job') else None,
        )
    ranking = None
    if config.get('ranking'):
        from aifootball.analytics.pass_author_ranking import Ranking

        ranking = Ranking.load(
            Path(config['ranking']), context['match_id'], reviewed=decisions, replay_check=replay_check
        )
    models = Path(config['hf_cache']) if config.get('hf_cache') else None
    cache = Path(config['cache']) if config.get('cache') else None
    samples = None
    references = {}
    if ranking and not ranking.collect:
        samples = prepare_pass_samples(rows, snapshot, opponents, roster, video, artifacts, models, cache, ranking)
        if config.get('track_review'):
            references = _read_references(Path(config['track_review']), context, samples)
    proposals = propose_pass_authors(
        rows,
        frozen=snapshot,
        roster=roster,
        periods=source.report['periods'],
        pitch=result.report['pitch'],
        video=video,
        artifacts=artifacts,
        opponents=opponents,
        venues=venues,
        models=models,
        cache=cache,
        samples=samples,
        ranking=ranking,
    )
    # A replay can look identical to a strict pass in every other respect.
    if not replay_check:
        for q in proposals:
            if q['stage'] == 'core':
                q.update(stage='review', why='Нет образца плашки для проверки повтора')
    # Only the strict group is eligible for automatic assignment. The signed-off
    # list for publication remains a separate input, including any rejections.
    automatic = [
        dict(id=q['id'], action='assign', player_id=q['player_id'])
        for q in proposals
        if q['stage'] == 'core' and not q['replay']
    ]
    automatic.extend(dict(id=q['id'], action='reject') for q in proposals if q['replay'])
    # An explicit review replaces the entire automatic selection. In particular,
    # an unaccepted proposal must never find its way back into a reviewed replay.
    if decisions is None:
        decisions = [dict(d, automatic=True) for d in automatic]
    if opponents is not None:
        evidence = opponents['evidence']
        preview = opponent_stats(
            result,
            snapshot,
            evidence['bindings'],
            side=opponents['side'],
            players_on_pitch=players,
            aliases=evidence['aliases'],
            pass_decisions=decisions,
        )
    else:
        preview = replay(source, result, snapshot, players, pass_decisions=decisions).model_dump(mode='json')
    report = dict(
        context=context,
        proposals=proposals,
        automatic=automatic,
        replay_check=replay_check,
        counts=dict(Counter(q['stage'] for q in proposals)),
        mode='reviewed' if reviewed else 'automatic',
        preview=preview,
    )

    if samples:
        report['residual'] = _residual(
            preview['rows'],
            samples,
            ranking,
            references,
            result=result,
            job=config.get('job'),
            venues=venues,
            periods=source.report['periods'],
            video=video,
            artifacts=artifacts,
            models=models,
            cache=cache,
        )
    return report


@dataclass(frozen=True)
class PassAuthorRequest:
    config: dict
    output: Path
    artifact_context_hash: str | None = None

    @classmethod
    def load(cls, config_path, output, *, package=None, artifact_context_hash=None):
        output = private_path(output)
        config = load_json(Path(config_path).read_bytes(), 'pass-author-config')
        required = ['source', 'snapshot']
        if package is None:
            required += ['result', 'video', 'artifacts']
        elif 'review' in config:
            raise ValueError('Решения привязаны к готовому ZIP. Для повторной проверки используйте pass-authors.')
        elif 'opponents' in config:
            raise ValueError(
                'Для нового ZIP передайте --opponent-config. Готовые ID можно использовать с pass-authors.'
            )
        if any(not isinstance(config.get(k), str) or not config[k].strip() for k in required):
            raise ValueError('Проверьте конфигурацию авторов передач: ' + ', '.join(required))
        if type(config.get('players_on_pitch')) is not int or config['players_on_pitch'] < 1:
            raise ValueError('Проверьте число игроков на площадке')
        if not isinstance(config.get('venues', []), list) or not all(
            isinstance(s, str) and s for s in config.get('venues', [])
        ):
            raise ValueError('Нужны каталоги профилей с плашками повторов')
        reserved = {output, Path(config['source']).resolve(), Path(config['snapshot']).resolve()}
        for key in ('opponents', 'review', 'hf_cache', 'cache', 'ranking', 'job', 'track_review'):
            if key in config and (not isinstance(config[key], str) or not config[key].strip()):
                raise ValueError('Invalid private input path: ' + key)
        for key in ('opponents', 'review', 'ranking', 'job', 'track_review'):
            if config.get(key):
                reserved.add(Path(config[key]).resolve())
        if package is not None and Path(package).resolve() in reserved:
            raise ValueError('Use separate paths for ledger inputs, result and pass report')
        if config.get('ranking'):
            private_location(config['ranking'])
        if config.get('track_review'):
            private_location(config['track_review'])
            if not config.get('ranking'):
                raise ValueError('Track references require pass ranking')
        if config.get('cache'):
            cache = Path(config['cache'])
            paths = [cache]
            if config.get('ranking'):
                paths.extend(cache.with_suffix(suffix) for suffix in ('.dense.npz', '.additional.npz'))
                paths.extend(
                    cache.with_suffix('.residual.' + name + '.npz') for name in ('dense', 'additional', 'off', 'whole')
                )
            if package:
                reserved.add(Path(package).resolve())
            for key in ('result', 'video'):
                if config.get(key):
                    reserved.add(Path(config[key]).resolve())
            reserved.add(Path(config_path).resolve())
            for path in paths:
                if path.suffix != '.npz' or path.is_symlink() or path.resolve() in reserved:
                    raise ValueError('Invalid pass feature cache path')
                private_location(path)
        return cls(config, output, artifact_context_hash)

    def save(self, *, package=None, video=None, artifacts=None, opponents=None, job=None):
        config = self.config
        if package is not None:
            config = config | dict(result=package, video=video, artifacts=artifacts)
        if job is not None:
            config = config | dict(job=job)
        if opponents is not None:
            config = config | dict(opponents=opponents)
        write_private(self.output, propose(config, artifact_context_hash=self.artifact_context_hash))
