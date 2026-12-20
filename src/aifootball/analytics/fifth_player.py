"""Estimate the goalkeeper kit at the defended goal and track attacking support across midfield."""

from math import dist

import polars as pl

from aifootball.analytics.continuity import overlaps

LAB = ('torso_l', 'torso_a', 'torso_b')


def kit(rows):
    if rows.height < 100:
        return None
    return tuple(rows.select(pl.col(LAB).median()).row(0))


def color_distance(a, b):
    # Exposure changes more than chromaticity under the lights.
    return dist((0.45 * a[0], *a[1:]), (0.45 * b[0], *b[1:]))


def distance_to(c):
    return sum(
        ((pl.col(name) - value) * scale) ** 2 for name, value, scale in zip(LAB, c, (0.45, 1, 1), strict=True)
    ).sqrt()


def features(state, tracks, frame_size):
    w, h = frame_size
    return (
        tracks.filter(
            pl.col('in_pitch'),
            pl.col('conf') >= 0.45,
            pl.col('x1') > 3,
            pl.col('x2') < w - 3,
            pl.col('y1') > 3,
            pl.col('y2') < h - 3,
        )
        .select('track_id', 'frame_id', *LAB)
        .drop_nulls()
        .join(
            state.filter(~pl.col('interpolated'), pl.col('role').is_in(['player', 'goalkeeper'])),
            on=['track_id', 'frame_id'],
        )
        .sort('ts')
    )


def kit_runs(part, team, right, meta):
    length, width = meta['length'], meta['width']
    fps = meta['fps']
    part = part.with_columns(forward=pl.col('x_m') if right else length - pl.col('x_m'))
    defending = part.filter(
        pl.col('role') == 'goalkeeper', pl.col('forward').is_between(0, 3.5), (pl.col('y_m') - width / 2).abs() < 2
    )
    keeper = kit(defending)
    field = part.filter(pl.col('role') == 'player', pl.col('forward').is_between(7, length - 7))
    own = kit(field.filter(pl.col('team') == team))
    other = kit(field.filter(pl.col('team') != team))
    if not (keeper and own and other) or min(color_distance(keeper, c) for c in (own, other)) < 27:
        return []
    players = part.filter(pl.col('team') == team, pl.col('y_m').is_between(0.35, width - 0.35))
    area = (
        players.filter(pl.col('forward').is_between(length / 2 - 2, length - 2))
        .with_columns(
            d=distance_to(keeper), margin=pl.min_horizontal(distance_to(own), distance_to(other)) - distance_to(keeper)
        )
        .with_columns(similar=(pl.col('d') < 24) & (pl.col('margin') > 6))
        .with_columns(gap=(pl.col('ts').diff().over('track_id').fill_null(0) > 0.6))
        .with_columns(run=pl.col('gap').cast(pl.Int32).cum_sum().over('track_id'))
    )
    candidates = (
        area.group_by('track_id', 'run')
        .agg(
            pl.col('similar').sum().alias('n'),
            pl.col('similar').mean().alias('share'),
            pl.col('ts').min().alias('a'),
            pl.col('ts').max().alias('b'),
        )
        .filter(pl.col('n') >= fps * 0.5, pl.col('share') >= 0.55)
    )
    result = []
    for track, run, n, share, a, b in candidates.iter_rows():
        high = area.filter(pl.col('track_id') == track, pl.col('run') == run, pl.col('forward') > length / 2 + 0.3)
        if high.height < fps * 0.2:
            continue
        t = high['ts'][0]
        if overlaps(t, high['ts'][-1], meta['replays']):
            continue
        # Use a short context either side of the run. Camera pans can move
        # a teammate out of frame just as the runner crosses halfway.
        others = (
            players.filter(
                pl.col('ts').is_between(a - 0.6, b + 0.6),
                pl.col('track_id') != track,
                pl.col('forward') > length / 2 - 2,
                pl.col('forward') < length - 1,
                pl.col('role') == 'player',
            )
            .group_by('frame_id')
            .agg(pl.col('track_id').n_unique().alias('len'))
        )
        result.append(
            dict(
                track=track,
                start=t,
                end=high['ts'][-1],
                a=a,
                b=b,
                share=round(share, 3),
                four=others.filter(pl.col('len') >= 4).height,
                three=others.filter(pl.col('len') >= 3).height,
                depth=round(high['forward'].max() - length / 2, 2),
                kit=keeper,
            )
        )
    return sorted(result, key=lambda r: (r['start'], r['track']))


def duplicate(previous, nearby, run, touches, stops):
    """One support per attack. A restart can reuse a track within five seconds."""
    for e in previous:
        if any(e['linked'] == x['id'] for x in nearby):
            return True
        if e['track'] != run['track'] or not 0 <= run['start'] - e['end'] <= 5:
            continue
        restart = (
            nearby
            and e['linked']
            and touches >= 5
            and any(y - x >= 3 and x < run['start'] and y > e['end'] for x, y in stops)
        )
        if not restart:
            return True
    return False


def support_events(episodes, state, tracks, control, meta, side_map, rows, frame_size):
    """Report support separately so a formation can never manufacture team possession."""
    signals = [
        dict(e, method='role', linked=e['id'], track=e['keeper_track']) for e in episodes if e['keeper'] is not None
    ]
    frames = features(state, tracks, frame_size)
    for i, period in enumerate(meta['periods'], 1):
        part = frames.filter(pl.col('ts').is_between(*period['span']))
        for team, side in side_map.items():
            right = (
                next(
                    e['direction']
                    for e in rows
                    if e['period'] == i and e['team'] == team and not e.get('excluded') and not e.get('skip')
                )
                == 'right'
            )
            for run in kit_runs(part, team, right, meta):
                a, b = run['start'], run['end']
                # An inferred stoppage often hides a live pass. Only cut
                # the support window if the runner has no sustained contact.
                for x, y in sorted(period['stops']):
                    if (
                        y - x >= 3
                        and a + 0.3 <= x < b
                        and control.filter(
                            pl.col('ts').is_between(x, min(b, y)),
                            pl.col('track_id') == run['track'],
                            pl.col('team') == team,
                            pl.col('period') == i,
                            ~pl.col('interpolated'),
                        ).height
                        < 5
                    ):
                        b = x
                        break
                fps = meta['fps']
                nearby = [
                    e for e in episodes if e['side'] == side and e['period'] == i and e['end'] >= a and e['start'] <= b
                ]
                if any(e['keeper'] is not None for e in nearby):
                    continue
                observations = control.filter(
                    pl.col('ts').is_between(a - 1.5, b + 0.75), ~pl.col('interpolated'), pl.col('period') == i
                )
                own = observations.filter(pl.col('team') == team)
                touches = own.filter(pl.col('track_id') == run['track'])
                central = part.filter(pl.col('track_id') == run['track'], pl.col('ts').is_between(a, b))
                depth = abs(central['x_m'].median() - meta['length'] / 2)
                # Test entry near halfway, not the median of a run down the flank.
                entry = abs(central['x_m'].head(round(fps * 0.35)).median() - meta['length'] / 2)
                if entry > meta['length'] * 0.2 or run['three'] < fps * 0.6:
                    continue
                four = run['four'] >= fps * 0.35
                # With only three visible teammates require the same player to
                # control the ball during the run, between two same-side spells.
                between = (
                    touches.filter(pl.col('ts').is_between(a, b)).height >= 5
                    and any(e['side'] == side and e['period'] == i and 0 <= a - e['end'] <= 1.5 for e in episodes)
                    and any(e['side'] == side and e['period'] == i and 0 <= e['start'] - b <= 1.5 for e in episodes)
                    and not any(
                        e['side'] != side and e['period'] == i and e['start'] <= b and e['end'] >= a for e in episodes
                    )
                )
                if touches.height >= 5 and (four or nearby or between):
                    reason = 'kit_touch'
                elif four and nearby and own.height >= 5:
                    reason = 'kit_possession'
                elif (
                    four
                    and run['share'] >= 0.78
                    and depth < meta['length'] * 0.16
                    and all(e.get('v4') or (e.get('v9') and e.get('inferred')) for e in nearby)
                ):
                    # Restoring a possession in an inferred stop must not suppress a
                    # formation previously pending review if we still lack five own frames.
                    # Restarts can be hidden by inferred stoppages. Only offer this
                    # weaker, visibly five-player pattern for explicit video review.
                    if observations.height < 5 or b - a < 0.6:
                        continue
                    reason = 'formation_review'
                else:
                    continue

                previous = [e for e in signals if e['side'] == side and e['period'] == i]
                if duplicate(previous, nearby, run, touches.height, period['stops']):
                    continue
                linked = max(nearby, key=lambda e: min(e['end'], b) - max(e['start'], a), default=None)
                signals.append(
                    dict(
                        id=f'kit-{i}-{team}-{run["track"]}-{int(a * 1000)}',
                        side=side,
                        period=i,
                        start=a,
                        end=b,
                        keeper=a,
                        track=run['track'],
                        linked=linked['id'] if linked else None,
                        result=None,
                        route=None,
                        method=reason,
                        shirt_share=run['share'],
                        kit=run['kit'],
                        touches=touches.height,
                        four_frames=run['four'],
                        three_frames=run['three'],
                    )
                )
    return sorted(signals, key=lambda e: e['keeper'])
