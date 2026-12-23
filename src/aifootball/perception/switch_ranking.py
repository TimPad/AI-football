"""Offline change-point ranking on raw trajectories. Never consume a review boundary as a feature."""

import numpy as np
import polars as pl

from aifootball.perception.teammate_switches import _overlap, appearance


def _distance(v):
    return np.sqrt(np.sum(v * v, axis=1))


def _compensate(frame, center, same, dt):
    """Approximate pan by the consensus displacement of people visible in both frames."""
    delta = center - np.roll(center, 1, axis=0)
    ok = same & (dt <= 0.052)
    steps = (
        pl.DataFrame(dict(f=frame[ok], x=delta[ok, 0], y=delta[ok, 1]))
        .group_by('f')
        .agg(pl.len(), pl.col('x', 'y').median())
        .filter(pl.col('len') >= 3)
    )
    motion = np.zeros((len(np.unique(frame)), 2))
    seq, order = np.unique(frame, return_inverse=True)
    motion[np.searchsorted(seq, steps['f'].to_numpy())] = steps.select('x', 'y').to_numpy()
    return center - motion.cumsum(axis=0)[order]


def _windows(t, ids):
    """Indices for local means, never cross track boundaries, even across a long loss."""
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(t)]
    lo, hi = np.repeat(starts[:-1], np.diff(starts)), np.repeat(starts[1:], np.diff(starts))
    clock = t + lo * (np.ptp(t) + 10)

    def span(i, sec):
        return np.maximum(lo[i], np.searchsorted(clock, clock[i - 1] - sec)), np.minimum(
            hi[i], np.searchsorted(clock, clock[i] + sec, side='right')
        )

    def nearest(j, offset):
        target = clock[j] + offset
        right = np.minimum(np.searchsorted(clock, target), hi[j] - 1)
        left = np.maximum(lo[j], right - 1)
        return np.where(abs(clock[left] - target) < abs(clock[right] - target), left, right)

    return span, lo, hi, nearest


def _means(x, weight):
    def sums(v):
        return np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0, dtype=np.float64)])

    s = sums(x * weight[:, None])
    w = sums(weight[:, None])

    def mean(a, b):
        return (s[b] - s[a]) / np.maximum(1e-8, w[b] - w[a])

    return mean


def _motion(features, pos, ht, t, i, span, lo, hi):
    before = i - 1
    norm = (ht[i] + ht[before]) / 2
    for radius in (0.16, 0.5, 1.2):
        a, b = span(i, radius)
        b = b - 1
        left = pos[before] - pos[a]
        right = pos[b] - pos[i]
        diff = pos[i] - pos[before]
        dt = (t[i] - t[before])[:, None]
        v = left / np.maximum(0.05, t[before] - t[a])[:, None]
        u = right / np.maximum(0.05, t[b] - t[i])[:, None]
        features.update(
            {
                f'm{radius}_{name}': value
                for name, value in {
                    'velocity': _distance(v - u) / norm,
                    'speed': (_distance(v) + _distance(u)) / norm,
                    'reverse': (_distance(left) + _distance(right) - _distance(left + right)) / norm,
                    'residual': _distance(diff - (v + u) * dt / 2) / norm,
                    'dy': np.abs(pos[a, 1] - pos[b, 1]) / norm,
                    'scale': np.abs(np.log(ht[a] / ht[b])),
                    'duration': np.minimum(t[before] - t[a], t[b] - t[i]),
                }.items()
            }
        )
    features['m_shorter'] = np.minimum(i - lo[i], hi[i] - i)
    features['m_longer'] = np.maximum(i - lo[i], hi[i] - i)


def _neighbours(features, pos, ht, i, overlap, partner, t, span, lo, hi, nearest):
    peak = np.maximum.reduce([overlap[np.clip(i + k, lo[i], hi[i] - 1)] for k in range(-5, 6)])
    # Evaluate whether another track intersecting this player offers a better continuation.
    for sec in (0.24, 0.65):
        a, b = span(i, sec)
        b -= 1
        p = np.where(overlap[i] > overlap[i - 1], i, i - 1)
        j = np.maximum(0, partner[p])
        valid = overlap[p] > 0
        left = nearest(j, t[a] - t[p])
        right = nearest(j, t[b] - t[p])
        valid &= (abs(t[left] - t[a]) < 0.09) & (abs(t[right] - t[b]) < 0.09)
        x = pos[p]
        straight = _distance(pos[a] + pos[b] - 2 * x) + _distance(pos[left] + pos[right] - 2 * pos[j])
        swap = _distance(pos[a] + pos[right] - x - pos[j]) + _distance(pos[left] + pos[b] - x - pos[j])
        features[f'n_swap{sec}'] = np.where(valid, (straight - swap) / ht[i], 0)
    features['n_peak'] = peak
    features['n_direct'] = np.maximum(overlap[i], overlap[i - 1])
    features['n_two'] = np.minimum(overlap[i], overlap[i - 1])


def _colors(patch, order):
    # Small batches keep memory bounded even for a full match.
    import cv2

    out = np.empty((len(order), 80), np.float32)
    for k in range(0, len(order), 4096):
        keys = order[k : k + 4096]
        part = patch[keys]
        bins = appearance(np.empty((len(part), 0)), part)
        lab = cv2.cvtColor(part.reshape(-1, 512, 3), cv2.COLOR_BGR2LAB).reshape(part.shape)
        avg = np.column_stack(
            [lab[:, a:b, 5:11].mean(axis=(1, 2)) for a, b in [(0, 6), (6, 15), (15, 21), (21, 28), (28, 32)]]
        )
        out[k : k + len(keys)] = np.column_stack([bins, avg / 255])
    return out


def _look(features, col, weight, i, span):
    mean = _means(col, weight)
    for sec in (0.22, 0.65, 1.6):
        a, b = span(i, sec)
        diff = mean(a, i) - mean(i, b)
        hist = _distance(diff[:, :65])
        features[f'a_hist{sec}'] = hist
        features[f'a_lab{sec}'] = _distance(diff[:, 65:])
        for j, part in enumerate(('head', 'shirt', 'shorts', 'shins', 'feet')):
            features[f'a_{part}{sec}'] = _distance(diff[:, 13 * j : 13 * j + 13])
            features[f'a_{part}_lab{sec}'] = _distance(diff[:, 65 + 3 * j : 68 + 3 * j])
        mid = (a + i) // 2
        end = (i + b + 1) // 2
        noise = _distance((mean(a, mid) - mean(mid, i))[:, :65]) * (mid > a)
        noise += _distance((mean(i, end) - mean(end, b))[:, :65]) * (end < b)
        features[f'a_contrast{sec}'] = hist - 0.5 * noise
        features[f'a_ratio{sec}'] = hist / (0.05 + noise)
    features['a_jump'] = _distance(col[i, :65] - col[i - 1, :65])


def candidate_features(tracks: pl.DataFrame, patches: np.ndarray, *, frame_width: int = 1920) -> pl.DataFrame:
    """Patches in input order. Return the original row, not a segment or player ID."""
    if patches.shape != (len(tracks), 32, 16, 3) or patches.dtype != np.uint8:
        raise ValueError('Expected one 16x32 BGR crop per observation')
    if not len(tracks) or tracks.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Expected unique nonempty tracks')
    rows = tracks.with_row_index('_row').sort('track_id', 'ts')
    ids = rows['track_id'].to_numpy()
    frame = rows['frame_id'].to_numpy()
    t = rows['ts'].to_numpy()
    box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
    conf = rows['conf'].to_numpy()
    same = np.r_[False, ids[1:] == ids[:-1]]
    dt = t - np.roll(t, 1)
    if (
        np.any(dt[same] <= 0)
        or not np.isfinite(np.column_stack([box, t, conf])).all()
        or np.any(box[:, 2:] <= box[:, :2])
    ):
        raise ValueError('Invalid times or boxes')
    overlap, _, partner = _overlap(frame, ids, box, np.zeros(len(rows), int))
    pos = _compensate(frame, (box[:, :2] + box[:, 2:]) / 2, same, dt)
    ht = box[:, 3] - box[:, 1]
    wd = box[:, 2] - box[:, 0]
    border = np.minimum(box[:, 0], frame_width - box[:, 2])
    delta = pos - np.roll(pos, 1, axis=0)
    jump = _distance(delta) / np.maximum(ht, np.roll(ht, 1))
    scale = np.abs(np.log(ht / np.roll(ht, 1)))
    span, lo, hi, nearest = _windows(t, ids)
    eligible = rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
    sample = (dt > 0.052) | (jump > 0.09) | (scale > 0.12) | (overlap > 0.2) | ((np.arange(len(t)) - lo) % 5 == 1)
    i = np.flatnonzero(same & eligible & sample)
    f = dict(
        m_gap=dt[i],
        m_jump=jump[i],
        m_scale=scale[i],
        m_dy=np.abs(delta[i, 1]) / ht[i],
        m_width=np.abs(np.log(wd[i] / wd[i - 1])),
        m_min_conf=np.minimum(conf[i], conf[i - 1]),
        m_min_ht=np.minimum(ht[i], ht[i - 1]),
        m_edge=np.minimum(border[i], border[i - 1]),
        m_aspect=np.maximum(wd[i] / ht[i], wd[i - 1] / ht[i - 1]),
    )
    _motion(f, pos, ht, t, i, span, lo, hi)
    _neighbours(f, pos, ht, i, overlap, partner, t, span, lo, hi, nearest)
    # A shorter duplicate box can jump within a single full-size detection.
    shared = ids[partner[i]] == ids[partner[i - 1]]
    f['shared_overlap'] = np.where(shared, f['n_two'], 0)
    order = rows['_row'].to_numpy()
    weight = np.clip(conf, 0.05, 1) ** 2 * np.where(border < 4, 0.15, 1) * np.exp(-5 * overlap)
    _look(f, _colors(patches, order), weight, i, span)
    return pl.DataFrame(
        dict(
            row=order[i], track_id=ids[i], frame_id=frame[i], ts=t[i], **{k: v.astype('float32') for k, v in f.items()}
        )
    )


def training_rows(features: pl.DataFrame, examples: list[dict], *, seed=42, background=6000):
    """Build a compact training fold from timestamped changes and unlabeled background.

    Unlabeled observations are weak negatives. Around every change keep a guard band.
    Use time of the first observation of the new player as the target.
    """
    ids = features['track_id'].to_numpy()
    ts = features['ts'].to_numpy()
    if np.any(np.diff(ids) < 0):
        raise ValueError('Sort candidates by track_id and time')
    weight = np.zeros(len(features), dtype=np.float32)
    ignore = np.zeros(len(features), dtype=bool)
    for event in examples:
        lo, hi = np.searchsorted(ids, [event['track_id'], event['track_id'] + 1])
        err = np.abs(ts[lo:hi] - event['ts'])
        ignore[lo:hi] |= err <= 1
        for k in np.argsort(err)[:2]:
            if err[k] > 0.12:
                continue
            weight[lo + k] = max(weight[lo + k], event.get('weight', 1) * (0.5 if err[k] > 0.04 else 1))
    take = np.flatnonzero(~ignore)
    rng = np.random.default_rng(seed)
    take = rng.choice(take, min(background, len(take)), replace=False)
    keep = np.sort(np.r_[take, np.flatnonzero(weight)])
    return (
        features[keep]
        .drop('track_id', 'ts', 'row', 'frame_id', 'shared_overlap', strict=False)
        .with_columns(pl.Series('target_weight', weight[keep]))
    )


def rank_scores(train: pl.DataFrame, test: pl.DataFrame, *, channels='man', learner='trees', seed=42):
    """Use only the requested movement, appearance and neighbourhood channels."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    fields = [key for key in train.columns if key[0] in channels and key.startswith(('m_', 'm0.', 'm1.', 'a_', 'n_'))]
    if not fields or set(channels) - set('man'):
        raise ValueError('Unknown channels')
    weights = train['target_weight'].to_numpy()
    y = weights > 0
    if not y.any() or y.all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('Need both known changes and background')
    if learner == 'trees':
        clf = ExtraTreesClassifier(
            n_estimators=96, min_samples_leaf=2, max_features='sqrt', random_state=seed, n_jobs=2
        )
    elif learner == 'boost':
        clf = HistGradientBoostingClassifier(
            max_iter=70, max_leaf_nodes=9, l2_regularization=1, early_stopping=False, random_state=seed
        )
    else:
        raise ValueError('Unknown learner')
    clf.fit(train.select(fields).to_numpy(), y, sample_weight=np.where(y, weights, 1.0))
    return clf.predict_proba(test.select(fields).to_numpy())[:, 1]


def select_changes(features, scores, *, limit, blocked=(), minimum=0.0):
    """Non-maximum suppression in original track time. Never use review IDs as model inputs."""
    from collections import defaultdict

    reserved = defaultdict(list)
    for track_id, ts in blocked:
        reserved[track_id].append(ts)
    scores = np.asarray(scores)
    if scores.shape != (len(features),) or not np.isfinite(scores).all() or limit < 0:
        raise ValueError('Invalid ranking')
    selected = []
    ids = features['track_id'].to_numpy()
    ts = features['ts'].to_numpy()
    for i in np.argsort(-scores, kind='stable'):
        if len(selected) >= limit or scores[i] < minimum:
            break
        if any(abs(ts[i] - t) <= 1.0 for t in reserved[ids[i]]):
            continue
        selected.append(int(i))
        reserved[ids[i]].append(ts[i])
    return selected


def local_contrast(tracks, patches, features, *, frame_width=1920, seed=42):
    """Learn appearance differences from the match itself, without any assigned player.

    Two non-overlapping people in one frame provide a negative identity pair. Two
    nearby windows of one original track provide a noisy positive identity pair.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    rows = tracks.with_row_index('_row').sort('track_id', 'ts')
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    frame = rows['frame_id'].to_numpy()
    box = rows.select('x1', 'y1', 'x2', 'y2').to_numpy()
    if not np.issubdtype(box.dtype, np.floating):
        box = box.astype(float)
    order = rows['_row'].to_numpy()
    i = np.argsort(order)[features['row'].to_numpy()]
    if not np.array_equal(ids[i], features['track_id'].to_numpy()) or not np.array_equal(
        frame[i], features['frame_id'].to_numpy()
    ):
        raise ValueError('Features and observations differ')
    overlap, _, _ = _overlap(frame, ids, box, np.zeros(len(ids)))
    border = np.minimum(box[:, 0], frame_width - box[:, 2])
    weight = np.clip(rows['conf'].to_numpy(), 0.05, 1) ** 2 * np.where(border < 4, 0.15, 1) * np.exp(-5 * overlap)
    col = _colors(patches, order)
    mean = _means(col, weight)
    span, lo, hi, _ = _windows(ts, ids)
    eligible = rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
    ok = np.flatnonzero(eligible & (weight > 0.22) & (box[:, 3] - box[:, 1] > 55))
    rng = np.random.default_rng(seed)
    q = ok[rng.permutation(len(ok))]
    q = q[np.argsort(frame[q], kind='stable')]
    r = np.roll(q, -1)
    valid = (
        (frame[q] == frame[r])
        & (ids[q] != ids[r])
        & (np.abs(box[q, 0] - box[r, 0]) > np.maximum(box[q, 2] - box[q, 0], box[r, 2] - box[r, 0]))
    )
    valid &= (q - lo[q] > 7) & (hi[q] - q > 7) & (hi[r] - r > 7)
    pick = rng.choice(np.flatnonzero(valid), min(9000, int(valid.sum())), replace=False)
    if len(pick) < 40:
        return np.zeros(len(i), dtype='float32')
    x, y = q[pick], r[pick]

    def pair(a, b):
        d = abs(a - b)
        hist = np.linalg.norm(d[:, :65].reshape(-1, 5, 13), axis=2)
        return np.column_stack([hist, d[:, 65:], d[:, :65]])

    def windows(ix):
        a, b = span(ix, 0.95)
        return mean(a, ix), mean(ix, b)

    left, right = windows(x)
    different = windows(y)[1]
    model = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=12, l2_regularization=1, early_stopping=False, random_state=seed
    )
    model.fit(np.vstack([pair(left, right), pair(left, different)]), np.repeat([0, 1], len(x)))
    return model.predict_proba(pair(*windows(i)))[:, 1].astype('float32')


def court_features(tracks, state, features):
    """Measure deviations from the projected trajectory at three time scales."""
    state = state.filter(pl.col('role').is_in(['player', 'goalkeeper'])).select(
        'track_id', 'frame_id', 'x_m', 'y_m', 'vx', 'vy'
    )
    if state.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Ambiguous projected observations')
    t = (
        tracks.with_row_index('_row')
        .select('_row', 'track_id', 'frame_id', 'ts')
        .sort('track_id', 'ts')
        .join(state, on=['track_id', 'frame_id'], how='left', maintain_order='left')
    )
    ids = t['track_id'].to_numpy()
    ts = t['ts'].to_numpy()
    i = np.argsort(t['_row'].to_numpy())[features['row'].to_numpy()]
    if not t[i].select('track_id', 'frame_id').equals(features.select('track_id', 'frame_id')):
        raise ValueError('Different candidates')
    xy = t.select('x_m', 'y_m').to_numpy()
    sp = t.select('vx', 'vy').to_numpy()
    span, _, _, _ = _windows(ts, ids)
    out = {}
    for rad in [0.14, 0.4, 1.2]:
        a, b = span(i, rad)
        b -= 1
        v = sp[a]
        u = sp[b]
        d = xy[b] - xy[a]
        dt = (ts[b] - ts[a])[:, None]
        for k, x in {
            'v': _distance(v - u),
            'res': _distance(d - 0.5 * (v + u) * dt),
            'dist': _distance(d),
            'speed': _distance(d) / np.maximum(dt[:, 0], 0.02),
            'min': np.minimum(_distance(d - v * dt), _distance(d - u * dt)),
            'max': np.maximum(_distance(v), _distance(u)),
        }.items():
            out['n_pitch_' + k + str(rad)] = np.nan_to_num(x.astype('float32'), nan=-1, posinf=-1, neginf=-1)
    return pl.DataFrame(out)


def contact_scores(test, mixed):
    """Require a visible contact. Avoid large camera gaps and clipped silhouettes."""
    good = (test['m_edge'] > 4) & (test['m_min_ht'] >= 50) & (test['m_gap'] <= 0.65) & (test['n_peak'] > 0.25)
    return np.where(good.to_numpy(), mixed, 0.0)


def compare_rankers(train, test):
    """Match-level comparison. Scores rank hypotheses and are not calibrated probabilities."""
    core = train.drop([k for k in train.columns if k.startswith('n_pitch') or k == 'a_local'])
    scores = {
        name: rank_scores(core, test, channels=ch)
        for name, ch in [
            ('motion', 'm'),
            ('appearance', 'a'),
            ('neighbours', 'mn'),
            ('motion_appearance', 'ma'),
            ('trees', 'man'),
        ]
    }
    scores['boost'] = rank_scores(core, test, learner='boost')
    scores['mix'] = (scores['trees'] + scores['boost']) / 2
    scores['joint'] = np.mean([scores[k] for k in ('trees', 'boost', 'motion_appearance', 'appearance')], axis=0)
    scores['local'] = test['a_local'].to_numpy()
    scores['court'] = rank_scores(train.drop('a_local'), test)
    scores['learn'] = rank_scores(train.drop([k for k in train.columns if k.startswith('n_pitch')]), test)
    scores['gated'] = contact_scores(test, scores['mix'])
    scores['consensus'] = contact_scores(test, (scores['mix'] + scores['court'] + scores['learn']) / 3)
    return scores


def contact_models(train, test):
    """Only the three fitted models needed for the default pass."""
    core = train.drop([k for k in train.columns if k.startswith('n_pitch') or k == 'a_local'])
    mixed = (rank_scores(core, test) + rank_scores(core, test, learner='boost')) / 2
    return contact_scores(test, mixed), rank_scores(core, test, channels='mn')


def corroborated_changes(features, primary, neighbours, *, blocked=(), limit=15, minimum=0.8):
    """Two independent shortlists. Never refill a rejected hypothesis from the long tail."""
    first = select_changes(features, primary, limit=limit, blocked=blocked, minimum=minimum)
    extra = select_changes(features, neighbours, limit=limit, blocked=blocked, minimum=0.5)
    result = [(i, 'contact', float(primary[i])) for i in first]
    for j in extra:
        row = features.row(j, named=True)
        if any(features['track_id'][i] == row['track_id'] and abs(features['ts'][i] - row['ts']) <= 1 for i in first):
            continue
        residual = min(row['m0.5_residual'], row['m1.2_residual'])
        if (
            row['m_min_ht'] < 50
            or row['m_edge'] <= 4
            or row['shared_overlap'] >= 0.5
            or row['a_contrast0.65'] < 0.1
            or residual < 0.4
            or row['m_gap'] > 3
            or (row['m_gap'] > 0.5 and (residual < 0.8 or row['m0.5_speed'] > 1.5))
        ):
            continue
        result.append((j, 'neighbours', float(neighbours[j])))
    return result


def suggested_action(row, left, right):
    """Abstain on weak transitions. Do not manufacture identities for tiny fragments."""
    brief = min(left, right) < 5
    residual = min(row['m0.5_residual'], row['m1.2_residual'])
    if min(left, right) < 1 or row['m_gap'] > (0.25 if brief else 0.65) or (residual < 0.3 and row['a_ratio0.65'] < 1):
        return 'hold'
    if brief:
        return 'mask_start' if left < right else 'mask_end'
    return 'split'
