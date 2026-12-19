"""Refine a private action ledger without editing the original pass or owner stream."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from math import dist

import polars as pl

from aifootball.analytics.events import owner_runs
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, _foot_distance
from aifootball.analytics.pass_review import _sustained
from aifootball.perception.ball import TEAMS
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN, _contacts


class Observations:
    """One period. Frames with no owner stay on the time axis, breaking a control spell."""

    def __init__(self, ball, players, tracks, owners, stops, replays):
        self.times = ball['ts'].to_numpy()
        self.stops = stops
        self.replays = replays
        direct = ball.filter(~pl.col('interpolated'))
        active = players.filter(pl.col('team').is_in(TEAMS))
        self.contacts = _contacts(direct, active, tracks, {}) if len(direct) else {}
        self.owner = {f: (j, s) for f, j, s in owners.select('frame_id', 'track_id', 'team').iter_rows()}
        self.runs = owner_runs(owners, players)
        self.starts = {(r['track_id'], round(r['ts_start'] * 1000)): r for r in self.runs}
        self.ends = {(r['track_id'], round(r['ts_end'] * 1000)): r for r in self.runs}
        self.frames = ball['frame_id'].to_list()
        self.direct = ~ball['interpolated'].to_numpy()
        self.points = ball.select('x_m', 'y_m').to_numpy()
        self.pixels = ball.select('image_x', 'image_y').to_numpy()
        self.people = defaultdict(dict)
        # Keep only observed boxes, including on frames where the trajectory was interpolated.
        data = (
            active.filter(~pl.col('interpolated'))
            .select('frame_id', 'track_id', 'team', 'role', 'x_m', 'y_m')
            .join(tracks.select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2'), on=['frame_id', 'track_id'])
        )
        for frame, j, team, role, x, y, *box in data.iter_rows():
            self.people[frame][j] = (team, role, (x, y), box)

    def range(self, a, b):
        return range(bisect_left(self.times, a - 1e-6), bisect_right(self.times, b + 1e-6))

    def blocked(self, a, b, *, replay_only=False):
        return any(l <= b and h >= a for l, h in self.replays) or (
            not replay_only and any(l <= b and h >= a for l, h in self.stops)
        )

    def control(self, track, team, start, end):
        """v44 control proof. Stay in one live spell with measured support and a bounded gap."""
        indices = []
        for i in self.range(start, end):
            f = self.frames[i]
            if self.owner.get(f) != (track, team) or self.blocked(start, self.times[i]):
                break
            if not self.direct[i] or track not in self.people[f]:
                continue
            if indices and self.times[i] - self.times[indices[-1]] > MAX_GAP:
                return False
            indices.append(i)
            if _sustained(self.times, indices):
                return True
        return False

    def touches(self, track, a, b):
        return [
            i
            for i in self.range(a, b)
            if self.contacts.get(self.frames[i]) == track and track in self.people[self.frames[i]]
        ]

    def change(self, row):
        """A last touch and a stable opponent gain must bound the same live transfer."""
        a = self.ends.get((row['track_id'], row['start_ms']))
        b = self.starts.get((row['opponent_track_id'], row['opponent_ms']))
        if not a or not b or a['team'] == b['team'] or a['team'] != row['team']:
            return False
        t, u = a['ts_end'], b['ts_start']
        if not 0 < u - t <= CONTROL_WINDOW_S or self.blocked(t - MIN_SPAN, u + MIN_SPAN):
            return False
        # The base run proves duration. Demand a direct, unambiguous foot observation
        # at release and on arrival, independently of success/failure of a pass.
        sender = self.touches(a['track_id'], max(a['ts_start'], t - 0.27), t)
        receiver = self.touches(b['track_id'], u, min(b['ts_end'], u + 0.27))
        if (
            not sender
            or len(receiver) < 2
            or not self.control(b['track_id'], b['team'], u, min(b['ts_end'], u + CONTROL_WINDOW_S))
        ):
            return False
        # A short opposing touch before their teammate secures the ball is
        # still one team change. A touch by the sender's teammate changes attribution.
        return not any(
            self.direct[i]
            and (other := self.owner.get(self.frames[i]))
            and other[1] == a['team']
            and other[0] != a['track_id']
            for i in self.range(t, u)
        )

    def relay(self, row, events):
        # A specialist interception can precede a teammate taking possession.
        # An alternative proof is an observed control spell at both ends and
        # the new holder's completed pass. Never use a failed pass on its own.
        a = self.ends.get((row['track_id'], row['start_ms']))
        b = self.starts.get((row['opponent_track_id'], row['opponent_ms']))
        if not a or not b or a['team'] == b['team'] or a['team'] != row['team']:
            return False
        t, u = a['ts_end'], b['ts_start']
        if not 0 < u - t <= CONTROL_WINDOW_S or self.blocked(t - MIN_SPAN, u + MIN_SPAN):
            return False
        hit = [
            e
            for e in events
            if e['team'] == b['team']
            and e.get('evidence') == 'defense'
            and e['kind'] in ('interception', 'tackle')
            and t <= e['start_ms'] / 1000 <= u + 0.46
            and not e['excluded']
        ]
        onward = any(
            e['kind'] == 'pass'
            and e['success']
            and not e['excluded']
            and e['team'] == b['team']
            and e['track_id'] == b['track_id']
            and e['start_ms'] == round(b['ts_end'] * 1000)
            for e in events
        )
        if len(hit) > 1 or (not hit and not onward):
            return False
        left = self.touches(a['track_id'], max(t - CONTROL_WINDOW_S, a['ts_start']), t)
        right = self.touches(b['track_id'], u, min(u + CONTROL_WINDOW_S, b['ts_end']))
        if (
            len(left) < 2
            or not right
            or self.blocked(self.times[left[0]], self.times[right[-1]])
            or self.times[right[0]] - self.times[left[-1]] > CONTROL_WINDOW_S
        ):
            return False
        if not hit and not _sustained(self.times, left):
            return False
        if not self.control(b['track_id'], b['team'], u, min(u + CONTROL_WINDOW_S, b['ts_end'])):
            return False
        for i in self.range(self.times[left[-1]], u):
            f = self.frames[i]
            other = self.contacts.get(f)
            if (
                other is not None
                and other != a['track_id']
                and (person := self.people[f].get(other))
                and person[0] == a['team']
            ):
                return False
        return True

    def defender(self, event, touches):
        """Check contact on the actual winning track. Never give the helper a teammate's tackle."""
        t, u = event['ms'] / 1000, event['control_ms'] / 1000
        team = event['team']
        candidates = set()
        # The independent interception detector checks ball motion, body proximity and subsequent team control.
        if event['kind'] == 'interception':
            candidates.update(x['track_id'] for x in touches if x['team'] == team and abs(x['start_s'] - t) <= 0.05)
        for i in self.range(t - 0.17, t + 0.17):
            if not self.direct[i]:
                continue
            f = self.frames[i]
            for j, (s, role, xy, box) in self.people[f].items():
                if (
                    s != team
                    or role != 'player'
                    or dist(xy, self.points[i]) > 1.5
                    or _foot_distance(self.pixels[i], box) > 0.42
                ):
                    continue
                if event['track'] is not None:
                    if j == event['track'] and any(
                        j in self.people[self.frames[n]] and self.people[self.frames[n]][j][0] == team
                        for n in self.range(u, u + MAX_GAP)
                    ):
                        candidates.add(j)
                elif self.contacts.get(f) == j and self.touches(j, u, u + 0.46):
                    candidates.add(j)
        return next(iter(candidates)) if len(candidates) == 1 else None

    def contest(self, gain):
        """Live fallback for ordinary runs without the offline specialist scan."""
        t, u = gain['opponent_ms'] / 1000, gain['start_ms'] / 1000
        old, new = gain['opponent_track_id'], gain['track_id']
        if u - t > 1.05:
            return None
        pressure = []
        joint = []
        free = []
        for i in self.range(t - 0.30, u + 0.30):
            if not self.direct[i]:
                continue
            p = self.people[self.frames[i]]
            if old not in p or new not in p or any(p[j][1] != 'player' for j in (old, new)):
                continue
            a, b = p[old][2], p[new][2]
            if dist(a, b) <= 1.05:
                pressure.append(i)
                if abs(self.times[i] - u) <= 0.27 and all(
                    dist(p[j][2], self.points[i]) <= 1.5 and _foot_distance(self.pixels[i], p[j][3]) <= 0.42
                    for j in (old, new)
                ):
                    joint.append(i)
            if (
                t <= self.times[i] <= u
                and len(p) >= 4
                and all(
                    dist(xy, self.points[i]) > 1.65 and _foot_distance(self.pixels[i], box) > 0.42
                    for _, _, xy, box in p.values()
                )
            ):
                free.append(i)
        if len(pressure) >= MIN_OBS and _sustained(self.times, pressure) and len(joint) >= 2 and not free:
            return 'tackle'
        if len(free) >= MIN_OBS and _sustained(self.times, free) and not pressure and not joint:
            return 'pickup'
        return None


def _restart_losses(rows, obs, action, attack, width):
    """Missed pass near the byline. Require the ball out, a stop and the other keeper restarting."""
    if not attack:
        return
    used = set()
    for p in list(rows):
        if p['kind'] != 'pass' or not p['success'] or p['excluded'] or not p['end_xy']:
            continue
        gx = attack.get(p['team'])
        if gx is None or abs(p['end_xy'][0] - gx) > 2.5:
            continue
        a, b = p['start_ms'] / 1000, p['end_ms'] / 1000
        sender = obs.ends.get((p['track_id'], p['start_ms']))
        if not sender or len(obs.touches(p['track_id'], max(a - 0.46, sender['ts_start']), a)) < 2:
            continue
        pause = next(((l, h) for l, h in obs.stops if b <= l <= b + 1), None)
        if not pause or pause in used:
            continue
        l, h = pause
        # Reject a crossing through the goal mouth and a mere projection near the line.
        sign = 1 if gx else -1
        path = [i for i in obs.range(b - 0.05, l + 0.27) if obs.direct[i]]
        outside = [
            i for i in path if sign * (obs.points[i, 0] - gx) > 0.20 and abs(obs.points[i, 1] - width / 2) > 2.25
        ]
        if not outside or any(obs.contacts.get(obs.frames[i]) is not None for i in path if i <= outside[0]):
            continue
        boundary = [
            i
            for i in path
            if i < outside[0] and 0 <= sign * (gx - obs.points[i, 0]) <= 1.5 and 0 <= obs.points[i, 1] <= width
        ]
        if not boundary or obs.times[boundary[-1]] < a or obs.times[outside[0]] - obs.times[boundary[-1]] > 0.60:
            continue
        # No evidenced reception, intermediate live action or replay between the exit and restart.
        run = next((r for r in obs.runs if r['ts_start'] >= h and r['ts_start'] <= h + 3), None)
        if not run or run['role'] != 'goalkeeper' or run['team'] == p['team'] or run['track_id'] == p['track_id']:
            continue
        t, j = run['ts_start'], run['track_id']
        if (
            obs.blocked(a, t, replay_only=True)
            or obs.blocked(h + 0.001, t)
            or any(
                r is not p
                and r['kind'] in ('pass', 'turnover', 'shot', 'save', 'recovery')
                and a <= r['start_ms'] / 1000 <= t + 0.001
                for r in rows
            )
        ):
            continue
        hits = obs.touches(j, t, min(t + CONTROL_WINDOW_S, run['ts_end']))
        if not _sustained(obs.times, hits) or not obs.control(
            j, run['team'], t, min(t + CONTROL_WINDOW_S, run['ts_end'])
        ):
            continue
        ms = round(t * 1000)
        gain = action('recovery', run['team'], ms, j, 'restart')
        if gain['track_id'] is None or gain['excluded']:
            continue
        k = boundary[-1]
        loss = action('turnover', p['team'], p['start_ms'], p['track_id'], 'restart')
        loss.update(
            start_xy=p['start_xy'],
            end_xy=obs.points[k].round(3).tolist(),
            end_ms=round(obs.times[k] * 1000),
            opponent_track_id=j,
            opponent_ms=ms,
        )
        gain.update(opponent_track_id=p['track_id'], opponent_ms=p['start_ms'])
        p.update(success=False, recipient_track_id=None, sequence=None, evidence='restart')
        rows.extend([loss, gain])
        used.add(pause)


def review_actions(
    rows,
    period,
    ball,
    players,
    tracks,
    owners,
    attack,
    length,
    width,
    stops,
    replays,
    track_ids,
    raw,
    special,
    touches=(),
    *,
    registration=None,
    venue=None,
    measure_contest=None,
    measure_restart=None,
    measure_flight=None,
    pressure_changes=(),
):
    from aifootball.analytics.action_ledger import _point
    from aifootball.analytics.defense_loss import link_defense_losses
    from aifootball.analytics.failed_transfer import recover_contests, recover_crosses
    from aifootball.analytics.keeper_flight import keeper_losses
    from aifootball.analytics.loss_review import review_losses
    from aifootball.analytics.pass_attribution import review_pass_attribution
    from aifootball.analytics.shot_review import review_shots
    from aifootball.analytics.team_transfer import recover_transfers

    obs = Observations(ball, players, tracks, owners, stops, replays)

    def action(kind, team, ms, track, evidence):
        i = min(
            obs.range(ms / 1000 - 0.05, ms / 1000 + 0.05), key=lambda j: abs(obs.times[j] * 1000 - ms), default=None
        )
        xy = _point(obs.points[i].tolist(), length, width) if i is not None and obs.direct[i] else None
        return dict(
            period=period,
            kind=kind,
            team=team,
            track_id=track if track in track_ids else None,
            start_ms=ms,
            end_ms=ms,
            start_xy=xy,
            end_xy=None,
            direction=('left' if attack[team] == 0 else 'right') if attack and team in attack else 'unknown',
            sequence=None,
            recipient_track_id=None,
            opponent_track_id=None,
            opponent_ms=None,
            success=True if kind == 'tackle' else None,
            on_target=True if kind == 'shot' else None,
            confidence=None,
            excluded=obs.blocked(ms / 1000, ms / 1000, replay_only=kind in ('save', 'shot')),
            evidence=evidence,
        )

    live = review_shots(rows, obs, raw, action, special, attack, width)
    defenses = []
    if special is not None:
        for e in special:
            if e['kind'] != 'save':
                defense = action(e['kind'], e['team'], e['ms'], obs.defender(e, touches), 'defense')
                live.append(defense)
                if e['kind'] in ('tackle', 'interception'):
                    defenses.append((defense, e['control_ms']))
    shots = [r for r in live if r['kind'] == 'shot' and not r['excluded'] and r.get('evidence') != 'restart_cross']
    gains = {(r['track_id'], r['start_ms']): r['start_xy'] for r in live if r['kind'] == 'recovery'}
    verified = set()
    for r in live:
        if r['kind'] != 'turnover':
            continue
        overlap = any(
            s['team'] == r['team'] and r['start_ms'] - 270 <= s['start_ms'] <= (r['opponent_ms'] or r['start_ms']) + 270
            for s in shots
        )
        direct = not overlap and obs.change(r)
        if direct or (not overlap and obs.relay(r, live)):
            r['evidence'] = 'control' if direct else 'relay'
            r['end_ms'] = r['opponent_ms']
            r['end_xy'] = gains.get((r['opponent_track_id'], r['opponent_ms']))
            verified.add((r['opponent_track_id'], r['opponent_ms']))
        else:
            r['evidence'] = 'shot_release' if overlap else 'no_control'

    # Keep the original coarse hints in events.json. Only one detector gets to
    # classify a defensive action in this ledger.
    result = [r for r in live if r['kind'] not in ('duel', 'interception') or r.get('evidence') == 'defense']
    if special is None:
        interceptions = {(r['track_id'], r['start_ms']) for r in live if r['kind'] == 'interception'}
        for r in live:
            key = r['track_id'], r['start_ms']
            if r['kind'] == 'recovery' and key in verified:
                kind = obs.contest(r) or ('interception' if key in interceptions else None)
                if kind:
                    result.append(action(kind, r['team'], r['start_ms'], r['track_id'], 'contest'))
    _restart_losses(result, obs, action, attack, width)
    recover_transfers(result, obs, action, track_ids, attack, length, width, (tracks, raw, registration, venue))
    if venue is not None:
        recover_crosses(result, obs, action, raw, attack, width, track_ids, max(0.25, venue.conf_ball))
    recover_contests(result, obs, action, players, tracks, track_ids, measure_contest)
    if measure_restart is not None:
        from aifootball.analytics.restart_transfer import recover_restarts

        recover_restarts(result, obs, action, tracks, track_ids, length, width, measure_restart)
    review_pass_attribution(result, obs)
    review_losses(result, obs, action, track_ids, length, width)
    keeper_losses(result, obs, attack, measure_flight)
    if defenses:
        link_defense_losses(result, obs, action, track_ids, defenses, pressure_changes, length, width)
    return sorted(result, key=lambda r: (r['start_ms'], r['kind']))
