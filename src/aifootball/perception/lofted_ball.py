"""Look for a continuous high arc, one bounce and a catch on the original video clock."""

from itertools import product

import numpy as np
import polars as pl

from aifootball.analytics.interceptions import TOUCH_BEFORE_S
from aifootball.analytics.pass_review import _path, _sustained
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_BALL_SPEED_MS, MAX_PASS_FLIGHT_S
from aifootball.perception.ball_scale import R, edge_speeds, geometry, ring
from aifootball.perception.kick_in import _crops, _project
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN, _tiles


def _intersect(H, pixels, source, normal):
    floor = geometry(H, pixels, 0)[0]
    slope = geometry(H, pixels, 1)[0] - floor
    z = ((source - floor) @ normal) / (slope @ normal)
    return np.column_stack((floor + z[:, None] * slope, z))


def _arc(t, H, raw, first, bounce, source, venue):
    """Intersect the viewing rays with the vertical plane from sender to bounce."""
    ids = np.array([i for i in sorted(raw) if first <= i <= bounce])
    if len(ids) < MIN_OBS or ids[0] != first or ids[-1] != bounce:
        return None
    uv = np.array([raw[i] for i in ids])
    A = H[ids]
    ground, ok, _, ht, _ = geometry(A, uv)
    dest = ground[-1]
    dx, dy = dest - source
    if not (ok.all() and 0 <= dest[0] <= venue.length_m and 0 <= dest[1] <= venue.width_m and abs(dx) > KEEP_RADIUS_M):
        return None
    normal = np.array([-dy, dx])
    xyz = _intersect(A, uv, source, normal)
    z = xyz[:, 2]
    elapsed = t[ids] - t[first]
    span = elapsed[-1]
    # A stray box on a spectator or a player must not bend the search path.
    expected = R + (z[0] - R) * (1 - elapsed / span) + 4.905 * elapsed * (span - elapsed)
    use = (z > 0) & (z < ht) & (abs(z - expected) <= 0.40)
    ids, uv, z, elapsed = ids[use], uv[use], z[use], elapsed[use]
    if len(ids) < MIN_OBS or ids[0] != first or ids[-1] != bounce or max(z) < KEEP_RADIUS_M:
        return None
    xyz = xyz[use]
    if (
        np.linalg.norm(xyz[0, :2] - source) > KEEP_RADIUS_M
        or not _path(xyz[:, :2], span)
        or np.any(edge_speeds(elapsed, xyz) > MAX_BALL_SPEED_MS)
    ):
        return None
    poly = np.polynomial.polynomial
    fit = poly.polyfit(elapsed, z - R, 2)
    if not -6 <= fit[2] <= -4 or fit[0] <= 0 or np.max(abs(poly.polyval(elapsed, fit) + R - z)) > 2 * R:
        return None
    takeoff, landing = np.sort(poly.polyroots(fit))
    if not -TOUCH_BEFORE_S <= takeoff < 0 or abs(landing - span) > MAX_GAP:
        return None
    # Fit in the reference image. Weak registrations may point to a crop,
    # but never contribute a 3D anchor or a ball observation.
    ref = _project(np.linalg.inv(venue.H) @ H[ids], uv)
    pred = poly.polyval(t - t[first], poly.polyfit(elapsed, ref, 3)).T
    centers = _project(np.linalg.inv(H) @ venue.H, pred)
    height = R + np.maximum(0, poly.polyval(t - t[first], fit))
    return ids, centers, height, t[first] + takeoff, normal


def _disks(video, t, centers, radii, air):
    """The search window alone gives zero support. Test a bright rim at physical scale."""
    images, fresh = _tiles(video, t, centers)
    scores = np.full(len(t), -np.inf)
    hits = {}
    for x, y in product((-1, 0, 1), repeat=2):
        seed = 48 + np.where(air, 1.0, 0.5)[:, None] * radii[:, None] * [x, y]
        pos, _, quality, _, good, sign = ring(images, seed, radii, with_polarity=True)
        offset = np.linalg.norm(pos - 48, axis=1) / radii
        rank = quality - 0.1 * offset
        for i in np.flatnonzero(fresh & good & (sign > 0) & (offset <= np.where(air, 2, 1)) & (rank > scores)):
            hits[i] = np.rint(centers[i]) + pos[i] - 48
            scores[i] = rank[i]
    return hits, fresh


def _catch(t, raw, boxes, bounce):
    # A ball crossing the goalmouth is insufficient. It must rise from the
    # bounce into the keeper's torso and move with this same track to control.
    inside = []
    for i, box in sorted(boxes.items()):
        if i <= bounce or i not in raw:
            continue
        x, y = raw[i]
        l, top, r, bottom = box
        if l <= x <= r and top <= y <= bottom:
            inside.append(i)
    if not inside or inside[-1] != len(t) - 1:
        return None
    catch = inside[0]
    l, top, r, bottom = boxes[catch]
    if bottom <= top or not (0.25 <= (raw[catch][1] - top) / (bottom - top) <= 0.75 and t[-1] - t[catch] >= MIN_SPAN):
        return None
    rising = [i for i in sorted(raw) if bounce <= i <= catch]
    if (
        not _sustained(t, rising)
        or np.any(np.diff([raw[i][1] for i in rising]) >= 0)
        or raw[bounce][1] - raw[catch][1] < 0.25 * (bottom - top)
    ):
        return None
    return rising, inside


def _rolling(video, t, H, centers, diam, venue):
    # A bright sole can mimic the outline. Require the same blue-red
    # contrast on the known ball and on the rolling ball by the foot.
    tiles = np.zeros((len(t), 96, 96), np.uint8)
    for i, origin, crop in _crops(video, t, centers, H, venue):
        x, y = np.rint(centers[i] - origin).astype(int)
        if min(x, y, crop.shape[0] - y, crop.shape[1] - x) < 48:
            continue
        patch = crop[y - 48 : y + 48, x - 48 : x + 48].astype(np.int16)
        tiles[i] = np.clip(128 + patch[:, :, 0] - patch[:, :, 2], 0, 255)
    pos, _, _, _, good, sign = ring(tiles, np.full((len(t), 2), 48.0), diam / 2, with_polarity=True)
    return {i: np.rint(centers[i]) + pos[i] - 48 for i in np.flatnonzero(good & (sign > 0))}


def _measure(video, t, H, raw, release, source, boxes, venue):
    first = int(np.argmin(abs(t - release)))
    if 0 not in raw or first not in raw or abs(t[first] - release) > 0.001:
        return None
    # Restrict the search to a single observed reversal near the keeper.
    bounces = []
    for i, box in boxes.items():
        if i <= first or any(j not in raw for j in (i - 1, i, i + 1)):
            continue
        x, y = raw[i]
        l, top, r, bottom = box
        if (
            raw[i - 1][1] < y > raw[i + 1][1]
            and abs(y - bottom) <= 0.25 * (bottom - top)
            and abs(x - (l + r) / 2) <= 2 * (bottom - top)
        ):
            bounces.append(i)
    if len(bounces) != 1:
        return None
    bounce = bounces[0]
    reception = _catch(t, raw, boxes, bounce)
    if not reception:
        return None
    rising, inside = reception
    arc = _arc(t, H, raw, first, bounce, source, venue)
    if arc is None:
        return None
    anchors, centers, height, takeoff, normal = arc
    catch = inside[0]
    if not t[0] < takeoff < t[first] or t[catch] - takeoff > MAX_PASS_FLIGHT_S:
        return None
    # The rebounding ball is still airborne. Its radius in the image follows
    # the measured height, not the radius it would have on the floor.
    uv = np.array([raw[i] for i in rising])
    z = _intersect(H[rising], uv, source, normal)[:, 2]
    if not (np.all(np.diff(z) > 0) and R < z[-1] < KEEP_RADIUS_M):
        return None
    height[rising] = z
    height[catch + 1] = z[-1]
    # Predict the roll from two pre-kick detections with camera motion removed.
    before = t < takeoff
    last = next((i for i in sorted(raw) if i and before[i]), None)
    if last is None or t[last] - t[0] > MAX_GAP:
        return None
    ref = _project(np.linalg.inv(venue.H) @ H[[0, last]], np.array([raw[0], raw[last]]))
    velocity = (ref[1] - ref[0]) / (t[last] - t[0])
    centers[before] = _project(np.linalg.inv(H[before]) @ venue.H, ref[0] + (t[before] - t[0])[:, None] * velocity)
    for i in rising + inside:
        centers[i] = raw[i]
    # Only seek a continuation for one frame into the keeper's hands.
    first_hold = catch + 1
    prev = rising[-2]
    centers[first_hold] = raw[catch] + (raw[catch] - raw[prev]) * (t[first_hold] - t[catch]) / (t[catch] - t[prev])
    seek = np.arange(first_hold + 1)
    if not np.all(np.isfinite(centers[seek])):
        return None
    _, ok, _, ht, diam = geometry(H[seek], centers[seek], height[seek, None])
    if not ok.all() or not np.all((ht > height[seek]) & (diam > 0) & np.isfinite(diam)):
        return None
    air = (t[seek] >= t[first]) & (t[seek] <= t[bounce])
    disks, fresh = _disks(video, t[seek], centers[seek], diam / 2, air)
    foot = _rolling(video, t[before], H[before], centers[before], diam[before[seek]], venue)
    if last not in foot or t[first] - t[max(foot)] > MAX_GAP:
        return None
    kick = max(foot)
    measured = {i: p for i, p in disks.items() if air[i]}
    measured.update({i: p for i, p in foot.items() if fresh[i]})
    if kick not in measured:
        return None
    if first_hold in disks and first_hold in boxes:
        x, y = disks[first_hold]
        l, top, r, bottom = boxes[first_hold]
        if l <= x <= r and top <= y <= bottom:
            measured[first_hold] = disks[first_hold]
    for i in [0, last, *anchors, *rising, *inside]:
        if i <= first_hold and not fresh[i]:
            return None
        measured[i] = raw[i]
    ids = sorted(measured)
    if not all(
        _sustained(t, part) for part in (ids, [i for i in ids if first <= i <= bounce], [i for i in ids if i >= catch])
    ):
        return None
    # Check every measured point, including the recovered section, for a
    # physically continuous flight. A prediction never fills an absent point.
    path = [i for i in ids if first <= i <= catch]
    pix = np.array([measured[i] for i in path])
    xyz = _intersect(H[path], pix, source, normal)
    z = xyz[:, 2]
    start = geometry(H[kick : kick + 1], measured[kick][None])[0][0]
    if not (
        np.linalg.norm(start - source) <= 1.15
        and np.linalg.norm(xyz[0] - [*start, R]) <= MAX_BALL_SPEED_MS * (t[first] - t[kick])
        and np.all((0 <= xyz[:, 0]) & (xyz[:, 0] <= venue.length_m) & (0 <= xyz[:, 1]) & (xyz[:, 1] <= venue.width_m))
        and np.all(abs(z - height[path]) <= 2 * R)
        and _path(xyz[:, :2], t[catch] - t[first])
        and np.all(edge_speeds(t[path], xyz) <= MAX_BALL_SPEED_MS)
    ):
        return None
    return measured, kick


def measure_flight(video, registration, venue, raw, t, frames, release, source, boxes):
    reg = registration.filter(pl.col('frame_id').is_between(frames[0], frames[-1])).sort('ts')
    if (
        reg['frame_id'].to_list() != frames
        or np.any(abs(reg['ts'].to_numpy() - t) > 0.001)
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(t) > MAX_GAP)
    ):
        return None
    H = venue.H @ reg.select([f'h{i}' for i in range(9)]).to_numpy().reshape(-1, 3, 3)
    if not np.isfinite(H).all() or np.any(np.linalg.matrix_rank(H) != 3):
        return None
    lookup = {f: i for i, (f, status) in enumerate(reg.select('frame_id', 'status').iter_rows()) if status == 'ok'}
    detections = raw.filter(
        pl.col('frame_id').is_between(frames[0], frames[-1])
        & (pl.col('cls') == 'ball')
        & (pl.col('conf') >= max(0.25, venue.conf_ball))
    )
    points = {}
    for f, x, y, w, h in (
        detections.filter(pl.len().over('frame_id') == 1).select('frame_id', 'x1', 'y1', 'x2', 'y2').iter_rows()
    ):
        if f in lookup:
            points[lookup[f]] = np.array([(x + w) / 2, (y + h) / 2])
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            return _measure(video, t, H, points, release, source, boxes, venue)
        except np.linalg.LinAlgError:
            return None
