"""Recheck contested control on source frames, without moving the base trajectory."""

import cv2
import numpy as np
import polars as pl

from aifootball.perception.ball import KEEP_RADIUS_M, MIN_RUN_S, TAKE_RADIUS_M, TEAMS
from aifootball.perception.ball_scale import R, bounded, geometry, ground, ring

MAX_GAP = 0.170001
MIN_SPAN = MIN_RUN_S - 1e-6
MIN_OBS = 5


def _local_motion(delta):
    """Require structure in the ball neighbourhood, not just small codec differences."""
    core = delta[24:72, 24:72]
    return delta.mean() >= 1 and core.mean() >= 1 and np.count_nonzero(core >= 12) >= 24


def _tiles(video, times, centers, local_motion=False):
    """Native luma by presentation time. Missing or misaligned frames give no evidence."""
    import av

    tiles = np.zeros((len(times), 96, 96), np.uint8)
    fresh = np.zeros(len(times), bool)
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        origin = stream.start_time or 0
        unit = float(stream.time_base)
        # One seek per neighbourhood, not one per frame.
        for group in np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) > 2) + 1):
            prior = previous_frame = None
            i, last = group[0], group[-1]
            src.seek(int(max(0, times[i] - 0.25) / unit) + origin, stream=stream)
            for frame in src.decode(stream):
                if frame.pts is None:
                    continue
                t = (frame.pts - origin) * unit
                while i <= last and times[i] < t - 0.001:
                    i += 1
                if i > last:
                    break
                if abs(t - times[i]) > 0.001:
                    continue
                x, y = np.rint(centers[i]).astype(int) - 48
                if (
                    (frame.width, frame.height) == (1920, 1080)
                    and frame.format.name == 'yuv420p'
                    and 0 <= x <= 1824
                    and 0 <= y <= 984
                ):
                    plane = frame.planes[0]
                    gray = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
                    overview = gray[::4, : frame.width : 4].astype(np.int16)
                    fresh[i] = prior is None or np.mean(abs(prior - overview)) >= 1
                    prior = overview
                    tiles[i] = gray[y : y + 96, x : x + 96]
                    if local_motion:
                        # Compare the same screen coordinates. Following the projected
                        # ball between crops would turn a frozen image into motion.
                        if not fresh[i] and previous_frame is not None:
                            before = previous_frame[y : y + 96, x : x + 96].astype(np.int16)
                            fresh[i] = _local_motion(np.abs(before - tiles[i]))
                        previous_frame = gray.copy()
                i += 1
                if i > last:
                    break
    return tiles, fresh


def _fit_rims(video, ts, uv, radius, ix, *, local_motion=False, fixed=False):
    """Refine the selected pixel centres in place, keeping the native and half-scale tests identical."""
    tiles, fresh = _tiles(video, ts[ix], uv[ix], local_motion)
    fit = np.zeros(len(ts))
    rim = np.zeros(len(ts), bool)
    polarity = np.zeros(len(ts), np.int8)
    for factor in (1, 2):
        crop = np.flatnonzero((radius[ix] > 11) == (factor == 2))
        for k in range(0, len(crop), 256):
            at = crop[k : k + 256]
            j = ix[at]
            if factor == 1:
                images = tiles[at, 24:72, 24:72]
                local = uv[j] - uv[j].round() + 24
            else:
                images = np.stack([cv2.resize(tile, (48, 48), interpolation=cv2.INTER_AREA) for tile in tiles[at]])
                local = (uv[j] - uv[j].round() + 47.5) / 2
            center, size, _, _, rim[j], polarity[j] = ring(
                images, local, radius[j] / factor, fixed=fixed, with_polarity=True
            )
            fit[j] = size * factor
            uv[j] += (center - local) * factor
    rim[ix[~fresh]] = False
    return fit, rim, fresh, polarity


def flight_evidence(video, sample, registration, venue, *, measured=None):
    """Look for the ball where a rolling trajectory projects into the source frame.

    An interpolated position proposes only a search centre. It has no detection box
    and cannot be counted without a distinct exposure and a measured rim.
    A positive sign denotes a lighter disk, a negative sign a darker disk.
    """
    columns = [f'h{i}' for i in range(9)]
    valid = registration.filter(pl.col('status') == 'ok').select('frame_id', pl.col('ts').alias('pts'), *columns)
    rows = sample.join(valid, on='frame_id').filter((pl.col('pts') - pl.col('ts')).abs() <= 0.001).sort('ts')
    if rows.is_empty():
        return set(), {}
    H = venue.H @ rows.select(columns).to_numpy().reshape(-1, 3, 3)
    xy = rows.select('x_m', 'y_m').to_numpy()
    if not np.isfinite(H).all() or np.any(np.linalg.matrix_rank(H) != 3):
        return set(), {}

    def project(matrix, points):
        q = (matrix @ np.column_stack((points, np.ones(len(points))))[:, :, None])[:, :, 0]
        return q[:, :2] / q[:, 2:]

    with np.errstate(divide='ignore', invalid='ignore'):
        uv = project(np.linalg.inv(H), xy)
        try:
            _, ok, _, ht, d = geometry(H, uv)
        except np.linalg.LinAlgError:
            return set(), {}
    radius = d / 2
    uv[:, 1] -= radius
    ix = np.flatnonzero(ok & (ht > R) & (radius >= 3) & (radius <= 22) & np.isfinite(uv).all(axis=1))
    if not len(ix):
        return set(), {}
    size, rim, fresh, polarity = _fit_rims(video, rows['pts'].to_numpy(), uv, radius, ix, local_motion=True)
    uv[:, 1] += size
    with np.errstate(divide='ignore', invalid='ignore'):
        fitted = project(H, uv)
        error = np.linalg.norm(fitted - xy, axis=1)
    ids = rows['frame_id']
    good = np.flatnonzero(rim & (error <= 2 * R))
    if measured is not None:
        measured.update({int(ids[int(i)]): (*fitted[i], *uv[i]) for i in good})
    return set(ids.gather(ix[fresh]).to_list()), dict(
        zip(ids.gather(good).to_list(), polarity[good].tolist(), strict=True)
    )


def _measure(video, sample, raw, registration, venue):
    """Only direct registered detections with a unique matching source box can contribute a rim."""
    boxes = raw.filter(pl.col('cls') == 'ball').select('frame_id', 'image_x', 'image_y', 'x1', 'y1', 'x2', 'y2')
    keys = ['frame_id', 'image_x', 'image_y']
    rows = (
        sample.join(boxes.filter(pl.len().over(keys) == 1), on=keys)
        .join(
            registration.filter(pl.col('status') == 'ok').select('frame_id', *[f'h{i}' for i in range(9)]),
            on='frame_id',
        )
        .sort('ts')
    )
    if len(rows) < MIN_OBS:
        return {}, set()
    H = venue.H @ rows.select([f'h{i}' for i in range(9)]).to_numpy().reshape(-1, 3, 3)
    box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
    uv = (box[:, :2] + box[:, 2:]) / 2
    wh = box[:, 2:] - box[:, :2]
    ts = rows['ts'].to_numpy()
    base = rows.select('x_m', 'y_m').to_numpy()
    if not np.isfinite(H).all() or np.any(np.linalg.matrix_rank(H) != 3):
        return {}, set()
    with np.errstate(divide='ignore', invalid='ignore'):
        _, ok, _, ht, d = geometry(H, uv)
        scale = wh.mean(axis=1) / d
    valid = (
        ok & (ht > R) & (wh.min(axis=1) > 0) & (box[:, :2] > 0).all(axis=1) & (box[:, 2:] < [1920, 1080]).all(axis=1)
    )
    scale[~valid] = np.nan
    radius = d / 2
    ix = np.flatnonzero(valid & (radius >= 3) & (radius <= 22) & (scale >= 0.5) & (scale <= 2.25))
    if len(ix) < 2:
        return {}, set()
    fit, rim, fresh, _ = _fit_rims(video, ts, uv, radius, ix)
    xy, ok, *_ = geometry(H, uv)
    ids = rows['frame_id'].to_list()
    # Do not let a repeated exposure confirm either a contact or a rolling ball.
    rejected = set(rows['frame_id'].gather(ix[~fresh]).to_list())
    valid_rim = ok & rim & np.isfinite(xy).all(axis=1)
    native = np.flatnonzero(~np.isin(ids, list(rejected)))
    rolling = np.zeros(len(rows), bool)
    if len(native) >= MIN_OBS:
        rolling[native] = ground(ts[native], xy[native], scale[native]) & (radius[native] <= 11)
    close = np.flatnonzero(valid_rim & (radius > 11) & (ht > 0.11))
    if len(close) >= MIN_OBS:
        rolling[close] = ground(ts[close], xy[close], scale[close]) & ground(ts[close], base[close], scale[close])
    use = bounded(ts, base, xy, rolling & valid_rim)
    return {ids[j]: (*xy[j], uv[j, 0], uv[j, 1] + fit[j]) for j in np.flatnonzero(use)}, rejected


def _pressure_times(people, owners):
    # Necessary conditions on the original positions. Narrow the video read only.
    old = people.join(owners.select('frame_id', 'track_id', 'team'), on=['frame_id', 'track_id', 'team']).select(
        'frame_id', pl.col('track_id').alias('owner'), pl.col('team').alias('side'), pl.col('dist').alias('held')
    )
    rivals = people.join(old, on='frame_id').filter(
        (pl.col('team') != pl.col('side')) & (pl.col('dist') < pl.col('held')) & (pl.col('dist') <= TAKE_RADIUS_M)
    )
    times = []
    for group in rivals.partition_by('owner', 'track_id'):
        t = group['ts'].sort().to_numpy()
        if len(t) < MIN_OBS:
            continue
        for g in np.split(t, np.flatnonzero(np.diff(t) > MAX_GAP) + 1):
            if len(g) >= MIN_OBS and g[-1] - g[0] >= MIN_SPAN:
                times.extend(g)
    return np.sort(times)


def _contacts(sample, people, tracks, rims):
    """Keep ambiguous neighbours in the distance ranking, even when they have no box."""
    points = []
    for f, x, y, u, v in sample.select('frame_id', 'x_m', 'y_m', 'image_x', 'image_y').iter_rows():
        points.append((f, *rims.get(f, (x, y, u, v))))
    pos = pl.DataFrame(points, schema=['frame_id', 'bx', 'by', 'px', 'py'], orient='row').cast({'frame_id': pl.Int32})
    allp = (
        people.join(pos, on='frame_id')
        .with_columns(dist=((pl.col('bx') - pl.col('x_m')) ** 2 + (pl.col('by') - pl.col('y_m')) ** 2).sqrt())
        .sort('frame_id', 'dist', 'track_id')
        .with_columns(gap=pl.col('dist').shift(-1).over('frame_id').fill_null(99) - pl.col('dist'))
        .unique('frame_id', keep='first')
        .filter((pl.col('dist') <= 1.15) & (pl.col('gap') >= 0.40))
        .join(tracks.select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2'), on=['frame_id', 'track_id'])
    )
    dx = ((pl.col('px') - (pl.col('x1') + pl.col('x2')) / 2).abs() - 0.43 * (pl.col('x2') - pl.col('x1'))).clip(
        lower_bound=0
    )
    feet = (dx**2 + (pl.col('py') - pl.col('y2')) ** 2).sqrt() / (pl.col('y2') - pl.col('y1')).clip(lower_bound=8)
    return dict(allp.filter(feet <= 0.42).select('frame_id', 'track_id').iter_rows())


def _windows(rows, players, contacts, excluded):
    # A missing contact can be bridged, another touch or a pause cannot.
    group = []
    for i, (frame, t, x, y, interp, owner, side) in enumerate(rows):
        who = contacts.get(frame)
        if group and (
            t - rows[group[-1]][1] > MAX_GAP
            or owner != rows[group[-1]][5]
            or side != rows[group[-1]][6]
            or (who is not None and who != contacts[rows[group[-1]][0]])
        ):
            yield group
            group = []
        if who is None or owner is None or who == owner or interp or any(a <= t <= b for a, b in excluded):
            continue
        old = players.get((frame, owner))
        new = players.get((frame, who))
        if (
            old
            and new
            and old[0] == side
            and new[0] != side
            and not old[2]
            and not new[2]
            and new[1] <= TAKE_RADIUS_M
            and new[1] < old[1] <= KEEP_RADIUS_M
        ):
            group.append(i)
    if group:
        yield group


def revise(ball, owners, players, contacts, rims, excluded):
    """Transfer only the supported interval. Never extend the change to a later recovery."""
    rows = (
        ball.select('frame_id', 'ts', 'x_m', 'y_m', 'interpolated')
        .join(owners.select('frame_id', 'track_id', 'team'), on='frame_id', how='left', maintain_order='left')
        .rows()
    )
    edits = {}
    changes = []
    direct_contacts = [(p[1], contacts[p[0]]) for p in rows if p[0] in contacts]
    for indices in _windows(rows, players, contacts, excluded):
        if len(indices) < MIN_OBS:
            continue
        first, last = indices[0], indices[-1]
        f, a, x, y, _, owner, side = rows[first]
        b = rows[last][1]
        if b - a < MIN_SPAN or any(lo <= b and hi >= a for lo, hi in excluded):
            continue
        block = rows[first : last + 1]
        n = sum(rows[i][0] in rims for i in indices)
        if n < 2 or len(indices) < 0.6 * len(block):
            continue
        if not any(not p[4] and p[1] - a <= MIN_RUN_S + 1e-6 and np.hypot(p[2] - x, p[3] - y) >= R for p in block):
            continue
        who = contacts[f]
        team = players[f, who][0]
        if not all(
            (candidate := players.get((p[0], who))) and candidate[0] == team and candidate[1] <= TAKE_RADIUS_M
            for p in block
        ):
            continue
        edits.update({p[0]: (who, team) for p in block})
        # Release an unsupported tail, never assign that time to the challenger.
        until = b
        for k in range(last + 1, len(rows)):
            frame, t, _, _, interpolated, prior, prior_team = rows[k]
            if (
                t - b > MAX_GAP
                or prior != owner
                or prior_team != side
                or any(lo <= t and hi >= b for lo, hi in excluded)
            ):
                break
            if (not interpolated and players.get((frame, owner), (None, 0))[1] <= TAKE_RADIUS_M) or frame in contacts:
                break
            edits[frame] = (None, None)
            until = t
        touches = [
            t for t, player in direct_contacts if player == owner and a - 2 * MAX_GAP <= t <= until + 2 * MAX_GAP
        ]
        changes.append(
            dict(
                start_s=a,
                end_s=b,
                until_s=until,
                old=owner,
                new=who,
                team=team,
                frames=len(block),
                direct=len(indices),
                rims=n,
                old_contacts=touches,
            )
        )
    if not edits:
        return owners, []
    return pl.DataFrame(
        [(f, t, *edits.get(f, (p, s))) for f, t, p, s in owners.iter_rows()], schema=owners.schema, orient='row'
    ).drop_nulls('track_id'), changes


def pressure_owners(video, ball, state, owners, tracks, raw, registration, venue, excluded):
    if (
        ball.is_empty()
        or owners.is_empty()
        or registration is None
        or venue.calib is not None
        or (venue.frame_width, venue.frame_height) != (1920, 1080)
    ):
        return owners, []
    people = (
        state.filter(pl.col('team').is_in(TEAMS))
        .select('frame_id', 'track_id', 'team', 'role', 'x_m', 'y_m', 'interpolated')
        .join(
            ball.select(
                'frame_id',
                'ts',
                pl.col('x_m').alias('bx'),
                pl.col('y_m').alias('by'),
                pl.col('interpolated').alias('synthetic'),
            ),
            on='frame_id',
        )
        .with_columns(dist=((pl.col('bx') - pl.col('x_m')) ** 2 + (pl.col('by') - pl.col('y_m')) ** 2).sqrt())
    )
    field = people.filter(pl.col('role') == 'player')
    times = _pressure_times(field.filter(~pl.col('interpolated') & ~pl.col('synthetic')), owners)
    if not len(times):
        return owners, []
    t = ball['ts'].to_numpy()
    nearby = np.searchsorted(times, t + 1.0, side='right') > np.searchsorted(times, t - 1.0)
    sample = ball.filter(pl.Series(nearby) & ~pl.col('interpolated'))
    rims, rejected = _measure(video, sample, raw, registration, venue)
    if not rims:
        return owners, []
    contacts = _contacts(sample.filter(~pl.col('frame_id').is_in(list(rejected))), people, tracks, rims)
    players = {
        (f, p): (team, d, interp)
        for f, p, team, d, interp in field.filter(pl.col('dist') <= KEEP_RADIUS_M)
        .select('frame_id', 'track_id', 'team', 'dist', 'interpolated')
        .iter_rows()
    }
    return revise(ball, owners, players, contacts, rims, excluded)
