"""One contact per keeper response, with independent evidence for the shooter."""

from collections import defaultdict

import numpy as np
import polars as pl

from aifootball.analytics.events import SHOT_SPEED_MS, SHOT_WINDOW_S
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, _foot_distance
from aifootball.perception.ball import MAX_BALL_SPEED_MS
from aifootball.perception.pressure import MIN_SPAN


def held_arrival(samples):
    """Shot-contact check in keeper heights. Demand approach, then sustained deceleration.

    Ambiguous ball boxes and straight transits cannot prove a catch.
    """
    for k, (t, p) in enumerate(samples):
        if k < 3 or np.linalg.norm(p) > 0.45:
            continue
        lead = [(u, q) for u, q in samples[: k + 1] if u >= t - 0.36]
        tail = [(u, q) for u, q in samples[k:] if u <= t + 0.27]
        if len(lead) < 4 or len(tail) < 4 or t - lead[0][0] < 0.12 or tail[-1][0] - t < 0.12:
            continue
        if max(np.diff([u for u, _ in lead + tail])) > 0.14:
            continue
        times = np.array([u - t for u, _ in lead])
        points = np.array([q for _, q in lead])
        velocity, offset = np.polyfit(times, points, 1)
        if not 4 <= np.linalg.norm(velocity) <= 16 or np.linalg.norm(points[0]) - np.linalg.norm(p) < 0.5:
            continue
        if np.max(np.linalg.norm(points - offset - times[:, None] * velocity, axis=1)) > 0.22:
            continue
        follow = [q for u, q in tail if u - t <= 0.14]
        if (
            len(follow) >= 3
            and max(np.linalg.norm(q - p) for q in follow) <= 0.22
            and max(np.linalg.norm(q) for _, q in tail) <= 0.65
        ):
            return t
    return None


def _catch(obs, shot, boxes):
    start = shot['start_ms'] / 1000
    hits = []
    for run in obs.runs:
        if run['role'] != 'goalkeeper' or run['team'] == shot['team'] or not 0 < run['ts_start'] - start <= 1:
            continue
        if run['ts_end'] - run['ts_start'] < MIN_SPAN or obs.blocked(
            start, run['ts_start'] + MIN_SPAN, replay_only=True
        ):
            continue
        j = run['track_id']
        samples = []
        for i in obs.range(start, min(start + 1.2, run['ts_end'])):
            f = obs.frames[i]
            person = obs.people[f].get(j)
            if not person:
                continue
            x, y, r, b = person[3]
            size = max(r - x, b - y)
            if size < 35:
                continue
            points = [(ball - [(x + r) / 2, (y + b) / 2]) / size for ball in boxes.get(f, ())]
            near = [p for p in points if np.linalg.norm(p) <= 3]
            if len(near) == 1:
                samples.append((obs.times[i], near[0]))
        if (time := held_arrival(samples)) is not None:
            hits.append((round(time * 1000), j))
    return hits[0] if len(hits) == 1 else None


def _keeper(obs, t, team):
    seen = set()
    for i in obs.range(t - 0.27, t + 0.27):
        for j, (s, role, _, _) in obs.people[obs.frames[i]].items():
            if team == s and role == 'goalkeeper':
                seen.add(j)
    return next(iter(seen)) if len(seen) == 1 else None


def _release(obs, team, contact, gx, width):
    """Search backwards from a save for a unique attacking foot on a fast approach."""
    if gx is None:
        return None
    end = min(
        (i for i in obs.range(contact - 0.14, contact + 0.14) if obs.direct[i]),
        key=lambda i: abs(obs.times[i] - contact),
        default=None,
    )
    if end is None:
        return None
    x, y = obs.points[end]
    if abs(x - gx) > 4 or abs(y - width / 2) > 3:
        return None
    hits = {}
    for i in obs.range(contact - SHOT_WINDOW_S, contact - 0.12):
        if not obs.direct[i] or i >= end:
            continue
        t = obs.times[i]
        p = obs.points[i]
        v = (obs.points[end] - p) / (obs.times[end] - t)
        if not SHOT_SPEED_MS <= np.linalg.norm(v) <= MAX_BALL_SPEED_MS or abs(p[0] - gx) - abs(x - gx) < 2:
            continue
        if abs(p[1] + (gx - p[0]) * v[1] / v[0] - width / 2) > 2.25:
            continue
        if obs.blocked(t, contact, replay_only=True):
            continue
        # A later deviation invalidates an earlier possible release.
        if any(
            obs.direct[k] and np.linalg.norm(obs.points[k] - p - v * (obs.times[k] - t)) > 1.15
            for k in range(i + 1, end)
        ):
            continue
        for j, (s, role, _, box) in obs.people[obs.frames[i]].items():
            if s == team and role == 'player' and _foot_distance(obs.pixels[i], box) <= 0.40:
                if any(
                    r['track_id'] == j and r['team'] == s and r['ts_start'] <= t and r['ts_end'] >= t - SHOT_WINDOW_S
                    for r in obs.runs
                ):
                    hits[j] = round(t * 1000)
    return next(iter(hits.items())) if len(hits) == 1 else None


def _kick_in(obs, shot, width):
    t = shot['start_ms'] / 1000
    if not obs.blocked(t, t) or shot['on_target'] is not False:
        return False
    return any(
        obs.direct[i]
        and min(obs.points[i, 1], width - obs.points[i, 1]) <= 0.6
        and obs.contacts.get(obs.frames[i]) == shot['track_id']
        for i in obs.range(t - 0.30, t)
    )


def review_shots(rows, obs, raw, action, special, attack, width):
    boxes = defaultdict(list)
    for f, x, y, r, b in (
        raw.filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.25))
        .select('frame_id', 'x1', 'y1', 'x2', 'y2')
        .iter_rows()
    ):
        boxes[f].append(np.array([(x + r) / 2, (y + b) / 2]))
    kept = [r for r in rows if r['kind'] != 'save']
    shots = [r for r in kept if r['kind'] == 'shot' and not r['excluded']]
    contacts = []
    linked = set()

    def key(r):
        return r['team'], r['track_id'], r['start_ms']

    for e in special or ():
        if e['kind'] != 'save':
            continue
        ms, side = e['ms'], e['team']
        if obs.blocked(ms / 1000, ms / 1000, replay_only=True):
            continue
        team = 'B' if side == 'A' else 'A'
        prior = next((x for x in reversed(contacts) if x['team'] == side), None)
        if (
            prior
            and ms - prior['start_ms'] <= CONTROL_WINDOW_S * 1000
            and not any(r['team'] == team and prior['start_ms'] < r['start_ms'] <= ms for r in shots)
        ):
            continue
        options = [
            r
            for r in shots
            if r['team'] == team
            and -220 <= ms - r['start_ms'] <= 1300
            and key(r) not in linked
            and not obs.blocked(min(ms, r['start_ms']) / 1000, max(ms, r['start_ms']) / 1000, replay_only=True)
        ]
        if not options:
            release = _release(obs, team, ms / 1000, (attack or {}).get(team), width)
            if release:
                j, start = release
                s = action('shot', team, start, j, 'release')
                shots.append(s)
                kept.append(s)
                options = [s]
        if len(options) == 1:
            s = options[0]
            s.update(on_target=True, evidence='release' if s.get('evidence') == 'release' else 'keeper_contact')
            linked.add(key(s))
        contacts.append(action('save', side, ms, _keeper(obs, ms / 1000, side), 'lineblock'))

    for shot in shots:
        if key(shot) in linked:
            continue
        if _kick_in(obs, shot, width):
            shot['evidence'] = 'restart_cross'
            continue
        if shot['on_target'] is None:
            continue
        catch = _catch(obs, shot, boxes)
        if catch:
            ms, j = catch
            side = 'B' if shot['team'] == 'A' else 'A'
            if not any(r['team'] == side and abs(ms - r['start_ms']) <= CONTROL_WINDOW_S * 1000 for r in contacts):
                shot.update(on_target=True, evidence='held')
                contacts.append(action('save', side, ms, j, 'held'))
    # A field block and a keeper save cannot both be attributed to a single shot.
    for r in kept:
        if r['kind'] == 'shot_block' and any(
            s['team'] == r['team'] and abs(r['start_ms'] - s['start_ms']) <= 1000 for s in contacts
        ):
            r['evidence'] = 'keeper_response'
    return kept + contacts
