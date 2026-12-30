"""Resolve short contacts by checking all changed edges of a local path cover."""

from collections import defaultdict
from itertools import permutations

import numpy as np
import polars as pl

from aifootball.analytics.identity_links import TOUCHLINE_M
from aifootball.perception.switch_repair import _materialize, _Paths
from aifootball.perception.visibility import _pairs
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import POSITION_TOLERANCE_M, audit_steps

# For each output: source of the surviving ID, then the segment indices in
# chronological order. The same layout drives evidence collection and commit.
_LAYOUT = {
    'terminal': ((0, (0, 1, 4)), (2, (2, 3))),
    'relay': ((0, (0, 1)), (2, (2, 3))),
    'dropout': ((0, (0, 1)), (2, (2, 3)), (4, (4,))),
    'rotation': ((0, (0, 1)), (2, (2, 3)), (4, (4, 5))),
    'overlap_exit': ((0, (0, 1)), (1, (2,))),
    'split_exit': ((0, (0, 1)), (3, (2, 3))),
    'cascade': ((0, (0, 1)), (2, (2, 3, 4)), (5, (5, 6, 7, 8))),
    'return_exit': ((0, (0, 1, 5)), (2, (2, 3, 4))),
    'diverted': ((0, (0, 1)), (2, (2, 3, 4)), (6, (6, 5))),
}


class _Contacts(_Paths):
    def __init__(self, rows, xy, features, witnesses, kit, venue):
        super().__init__(rows, xy, features)
        self.w = witnesses
        self.kit = kit
        self.v = venue
        self.ends = np.array(sorted(z[-1] for z in self.seq.values()))
        self.end_times = self.ts[self.ends]

    def ends_near(self, lo, hi):
        a, b = np.searchsorted(self.end_times, [lo, hi])
        return self.ends[a:b]

    def step(self, i, j):
        dt = float(self.ts[j] - self.ts[i])
        if self.frame[j] <= self.frame[i] or not 0 < dt <= min(1.00001, self.v.max_gap_s):
            return
        pts = self.xy[[i, j]]
        dist = float(np.linalg.norm(pts[0] - pts[1]))
        limit = dt * self.v.max_physical_speed + POSITION_TOLERANCE_M
        if not np.isfinite(dist) or dist > limit:
            return
        if self.v.bench is None:
            if pts[:, 1].max() <= TOUCHLINE_M or pts[:, 1].min() >= self.v.width_m - TOUCHLINE_M:
                return
        else:
            lo, hi, side = self.v.bench
            if any(lo <= x <= hi and abs(y - side) <= 1.2 for x, y in pts):
                return
        return [round(dt, 5), round(dist, 3), round(dist / limit, 4)]

    def support(self, i, j):
        return sorted(name for name, v in self.w.items() if v[i] >= 0 and v[i] == v[j])

    def sample(self, z):
        if not len(z):
            return 0, None, None
        z = z[:80]
        sel = z[self.clean[z] & (np.abs(self.ts[z] - self.ts[z[0]]) < 2)][:25]
        if not len(sel):
            return 0, None, None
        p = np.median(self.kit[sel], axis=0)
        _, emb = self.features.take(sel)
        vec = None
        if len(emb) >= 2:
            mean = emb.mean(axis=0)
            norm = np.linalg.norm(mean)
            if norm > 0.65:
                vec = mean / norm
        return len(sel), p, vec

    def describe(self, before, after):
        a, x, p = self.sample(before[::-1])
        b, y, q = self.sample(after)
        kit = (
            None if x is None or y is None else [round(float(n), 2) for n in np.linalg.norm(x - y, axis=2).mean(axis=1)]
        )
        sim = None if p is None or q is None else round(float(p @ q), 3)
        motion = self.geometry(before[::-1], after)
        err = round(motion['error_m'], 3) if motion and np.isfinite(motion['error_m']) else None
        i, j = before[-1], after[0]
        return dict(
            clean=[a, b],
            kit=kit,
            cosine=sim,
            error_m=err,
            witnesses=self.support(i, j),
            step=self.step(i, j),
            frames=[int(self.frame[i]), int(self.frame[j])],
        )

    def event(self, kind, parts):
        links = [(i, j) for _, route in _LAYOUT[kind] for i, j in zip(route, route[1:], strict=False)]
        edges = []
        for i, j in links:
            x, y = parts[i], parts[j]
            if self.step(x[-1], y[0]) is None:
                return
            edges.append(self.describe(x, y))
        segments = []
        for z in parts:
            segments.append([int(self.ids[z[0]]), int(self.rank[z[0]]), int(self.rank[z[-1]]) + 1])
        return dict(kind=kind, at=float(self.ts[parts[0][-1]]), segments=segments, edges=edges)

    def terminal(self):
        # The second path ends just after the exchange. A may resume where B stops.
        t = self.ts
        for b, y in self.seq.items():
            for j in range(max(6, len(y) - 10), len(y) - 2):
                if not 0.06 <= t[y[-1]] - t[y[j]] <= 0.4:
                    continue
                l, r = np.searchsorted(t, [t[y[j]] - 0.09, t[y[j]]])
                for i in range(l, r):
                    if self.ids[i] == b or len(self.support(i, y[j])) < 3:
                        continue
                    a = int(self.ids[i])
                    x = self.seq[a]
                    k = self.rank[i] + 1
                    if k < 6 or k >= len(x) or len(self.support(y[j - 1], x[k])) < 3:
                        continue
                    end = np.searchsorted(t[x], t[y[-1]], side='right')
                    if end < k + 3 or end + 4 >= len(x) or t[x[end]] - t[y[-1]] > 0.13:
                        continue
                    if len(self.support(y[-1], x[end])) < 2:
                        continue
                    e = self.event('terminal', [x[:k], y[j:], y[:j], x[k:end], x[end:]])
                    if e:
                        yield e

    def missing(self):
        t = self.ts
        for b, y in self.seq.items():
            if len(y) < 6 or t[y[-1]] - t[y[0]] < 0.23:
                continue
            u = y[0]
            nearby = self.ends_near(t[u] - 1.05, t[u] + 0.05)
            if not len(nearby):
                continue
            for last in nearby:
                c = int(self.ids[last])
                z = self.seq[c]
                if len(z) < 8 or c == b:
                    continue
                l, r = np.searchsorted(t, [t[last] + 0.00001, min(t[last] + 0.22, t[u] + 0.17)])
                for nxt in range(l, r):
                    a = int(self.ids[nxt])
                    if a in (b, c) or len(self.support(last, nxt)) < 2:
                        continue
                    x = self.seq[a]
                    cut = self.rank[nxt]
                    if cut < 5 or len(x) - cut < 8 or t[x[cut - 1]] >= t[u]:
                        continue
                    if t[x[cut - 1]] < t[last] - 0.65 or t[x[cut - 1]] > t[last] + 0.12:
                        continue
                    if t[u] - t[x[cut - 1]] < 0.135:
                        continue
                    if self.step(last, nxt) is None or self.step(x[cut - 1], u) is None:
                        continue
                    e = self.event('relay', [x[:cut], y, z, x[cut:]])
                    if e:
                        e.update(old=self.describe(x[:cut], x[cut:]), same_raw=bool(self.raw[last] == self.raw[u]))
                        yield e

    def dropout(self):
        t = self.ts
        gaps = np.array([i for z in self.seq.values() for i in z[np.flatnonzero(np.diff(t[z]) >= 0.55) + 1]], dtype=int)
        gaps.sort()
        for u in gaps:
            a = int(self.ids[u])
            x = self.seq[a]
            cut = self.rank[u]
            if cut < 6 or len(x) - cut < 6:
                continue
            i = x[cut - 1]
            l, h = np.searchsorted(t[gaps], [t[u] - 0.14, t[u] + 0.14])
            for v in gaps[l:h]:
                b = int(self.ids[v])
                y = self.seq[b]
                j = self.rank[v]
                if a == b or j < 6 or len(y) - j < 6 or abs(t[y[j - 1]] - t[i]) > 0.12 or not self.support(i, v):
                    continue
                if self.step(i, v) is None:
                    continue
                for last in self.ends_near(t[i] - 0.10, t[i] + 0.10):
                    c = int(self.ids[last])
                    z = self.seq[c]
                    if c in (a, b) or len(z) < 6 or not self.support(last, u):
                        continue
                    e = self.event('dropout', [x[:cut], y[j:], z, x[cut:], y[:j]])
                    if e:
                        e.update(old=self.describe(x[:cut], x[cut:]), other=self.describe(y[:j], y[j:]))
                        yield e

    def triple(self):
        t = self.ts
        adjacent = defaultdict(set)
        for ia, ib, iou in _pairs(self.frame, self.box):
            for i, j in zip(ia[iou >= 0.16], ib[iou >= 0.16], strict=True):
                adjacent[i].add(j)
                adjacent[j].add(i)
        for x in self.seq.values():
            for cut in np.flatnonzero((np.diff(t[x]) > 0.11) & (np.diff(t[x]) < 0.52)) + 1:
                if cut < 6 or len(x) - cut < 6:
                    continue
                for i in [x[cut - 1], x[cut]]:
                    if len(adjacent.get(i, ())) < 2:
                        continue
                    for j, k in permutations(sorted(adjacent[i]), 2):
                        if k not in adjacent[j]:
                            continue
                        y, z = [self.seq[self.ids[q]] for q in (j, k)]
                        for dt in [-0.12, -0.06, 0, 0.06, 0.12]:
                            stamp = t[i] + dt
                            u, v = (np.searchsorted(t[q], stamp, 'right') for q in (y, z))
                            if min(u, v, len(y) - u, len(z) - v) < 5:
                                continue
                            if not self.support(z[v - 1], x[cut]) and not self.support(y[u - 1], z[v]):
                                continue
                            e = self.event('rotation', [x[:cut], y[u:], y[:u], z[v:], z[:v], x[cut:]])
                            if e:
                                e.update(
                                    old=self.describe(x[:cut], x[cut:]),
                                    other=self.describe(y[:u], y[u:]),
                                    third=self.describe(z[:v], z[v:]),
                                )
                                yield e

    def overlap_exit(self):
        # The tracking runs disagree during the brief overlap of two paths.
        t = self.ts
        for b, y in self.seq.items():
            if len(y) < 6 or t[y[-1]] - t[y[0]] < 0.25:
                continue
            u = y[0]
            l, h = np.searchsorted(t, [t[u] - 1.00001, t[u] - 0.16])
            for i in range(l, h):
                a = int(self.ids[i])
                x = self.seq[a]
                k = self.rank[i] + 1
                if k < 5 or k + 10 >= len(x) or t[x[k]] - t[i] < 0.06:
                    continue
                q = x[k]
                if not self.step(i, u):
                    continue
                for last in self.ends_near(t[q], t[q] + 0.14):
                    c = int(self.ids[last])
                    z = self.seq[c]
                    if c in (a, b) or len(z) < 10:
                        continue
                    cross = [self.support(n, q) for n in z[-8:] if 0 < t[q] - t[n] < 0.21]
                    if not cross or max(map(len, cross)) < 2:
                        continue
                    support = max(cross, key=len)
                    before = [self.support(n, u) for n in x[max(0, k - 4) : k]]
                    if max(map(len, before)) < 1:
                        continue
                    e = self.event('overlap_exit', [x[:k], y, x[k:]])
                    if e:
                        e.update(
                            old=self.describe(x[:k], x[k:]),
                            anchor=self.describe(z, x[k:]),
                            corroboration=support,
                            prior=max(before, key=len),
                            anchor_id=c,
                        )
                        yield e

    def split_exit(self):
        # A short middle fragment between two appearance splits.
        t = self.ts
        starts = {z[0] for z in self.seq.values()}
        for a, x in self.seq.items():
            if len(x) < 8 or not 0.3 <= t[x[-1]] - t[x[0]] <= 0.75 or self.raw[x[0]] != self.raw[x[-1]]:
                continue
            l, r = np.searchsorted(t, [t[x[-1]] + 0.00001, t[x[-1]] + 0.09])
            for d in range(l, r):
                if d not in starts or self.raw[d] != self.raw[x[-1]]:
                    continue
                z = self.seq[self.ids[d]]
                if len(z) < 12 or len(self.support(x[-1], d)) < 3:
                    continue
                for k in range(4, len(x) - 3):
                    i = x[k - 1]
                    if t[x[k]] - t[i] < 0.09:
                        continue
                    lo, hi = np.searchsorted(t, [t[x[k]], t[x[-1]]])
                    for u in range(lo, hi):
                        if u not in starts or self.ids[u] in (a, self.ids[d]) or not self.support(i, u):
                            continue
                        y = self.seq[self.ids[u]]
                        if len(y) < 15:
                            continue
                        e = self.event('split_exit', [x[:k], y, x[k:], z])
                        if e:
                            e.update(old=self.describe(x[:k], z))
                            yield e

    def cascade(self):
        # A doubly split third player runs between two continuous IDs.
        t = self.ts
        starts = {z[0] for z in self.seq.values()}
        for m, mid in self.seq.items():
            if not 4 <= len(mid) <= 20 or self.raw[mid[0]] != self.raw[mid[-1]]:
                continue
            head = [u for u in self.ends_near(t[mid[0]] - 0.1, t[mid[0]]) if self.raw[u] == self.raw[mid[0]]]
            l, h = np.searchsorted(t, [t[mid[-1]] + 0.00001, t[mid[-1]] + 0.1])
            tail = [u for u in range(l, h) if u in starts and self.raw[u] == self.raw[mid[-1]]]
            if len(head) != 1 or len(tail) != 1:
                continue
            z = self.seq[self.ids[head[0]]]
            w = self.seq[self.ids[tail[0]]]
            if min(len(z), len(w)) < 8:
                continue
            for cut in np.flatnonzero(np.diff(t[mid]) >= 0.14) + 1:
                if min(cut, len(mid) - cut) < 2:
                    continue
                l, h = np.searchsorted(t, [t[mid[cut]] - 0.09, t[mid[cut]]])
                for i in range(l, h):
                    b = int(self.ids[i])
                    y = self.seq[b]
                    j = self.rank[i] + 1
                    if (
                        j < 8
                        or len(y) - j < 8
                        or abs(t[y[j]] - t[mid[cut]]) > 0.04
                        or len(self.support(i, mid[cut])) < 2
                    ):
                        continue
                    for k in range(j + 1, min(j + 8, len(y) - 6)):
                        ll, hh = np.searchsorted(t, [t[y[k]] - 0.10, t[y[k]]])
                        for q in range(ll, hh):
                            a = int(self.ids[q])
                            x = self.seq[a]
                            n = self.rank[q] + 1
                            if n < 6 or n + 6 > len(x) or len({a, b, m, self.ids[z[0]], self.ids[w[0]]}) != 5:
                                continue
                            if min(len(self.support(q, y[k])), len(self.support(y[k - 1], x[n]))) < 2:
                                continue
                            e = self.event('cascade', [x[:n], y[k:], y[:j], mid[cut:], w, z, mid[:cut], y[j:k], x[n:]])
                            if e:
                                e.update(
                                    old=self.describe(x[:n], x[n:]),
                                    other=self.describe(y[:j], w),
                                    third=self.describe(z, x[n:]),
                                )
                                yield e

    def diverted(self):
        # A continuation is broken off at contact while the original ID is
        # attached to another raw track across a longer pause.
        t = self.ts
        starts = {z[0] for z in self.seq.values()}
        for a, x in self.seq.items():
            for n in np.flatnonzero((np.diff(t[x]) > 0.42) & (np.diff(self.frag[x]) != 0)) + 1:
                if n < 12 or len(x) - n < 6:
                    continue
                i = x[n - 1]
                l, h = np.searchsorted(t, [t[i] + 0.00001, t[i] + 0.09])
                for u in range(l, h):
                    if u not in starts or self.raw[u] != self.raw[i] or len(self.support(i, u)) < 3:
                        continue
                    z = self.seq[self.ids[u]]
                    if len(z) < 7:
                        continue
                    for k in range(max(n - 6, 7), n - 1):
                        l, h = np.searchsorted(t, [t[x[k - 1]] + 0.00001, t[x[k - 1]] + 0.09])
                        for v in range(l, h):
                            b = int(self.ids[v])
                            y = self.seq[b]
                            j = self.rank[v]
                            if b in (a, self.ids[u]) or j < 8 or len(y) - j < 8 or t[y[j - 1]] >= t[x[k]]:
                                continue
                            if not self.step(x[k - 1], v) or not self.step(y[j - 1], x[k]):
                                continue
                            # If the two split tails meet again, restore both or neither.
                            kind = 'diverted'
                            if self.raw[y[-1]] == self.raw[x[n]]:
                                if not 0 < t[x[n]] - t[y[-1]] < 0.09 or len(self.support(y[-1], x[n])) < 3:
                                    continue
                                kind = 'return_exit'
                            pieces = [x[:k], y[j:], y[:j], x[k:n], z, x[n:]]
                            if kind == 'diverted':
                                # Never leave the displaced suffix without a predecessor.
                                # Require a unique free end confirmed by independent runs.
                                candidates = [
                                    q
                                    for q in self.ends_near(t[x[n]] - 0.5, t[x[n]])
                                    if self.ids[q] not in (a, b, self.ids[u])
                                    and len(self.support(q, x[n])) >= 2
                                    and self.step(q, x[n]) is not None
                                ]
                                if len(candidates) != 1:
                                    continue
                                pieces.append(self.seq[self.ids[candidates[0]]])
                            e = self.event(kind, pieces)
                            if e:
                                e.update(
                                    old=self.describe(x[:k], z),
                                    other=self.describe(y[:j], y[j:]),
                                    third=self.describe(y[:j], z),
                                    detached=self.describe(x[:k], x[n:]),
                                )
                                yield e


def _proof(e):
    """Require evidence for each topology. Missing appearance never counts as a match."""
    kind = e['kind']
    edges = e['edges']
    x = edges[0]
    old = e.get('old')
    if any(v['error_m'] is None for v in edges):
        return
    error = max(v['error_m'] for v in edges)
    reach = max(v['step'][2] for v in edges)
    if kind == 'overlap_exit':
        # The anchor overlaps the exit in time. Compare it, never join it.
        anchor = e['anchor']
        if not (anchor['kit'] and old['kit']):
            return
        if (
            x['clean'][1] == 0
            and error <= 1.1
            and min(anchor['clean']) >= 8
            and anchor['cosine'] is not None
            and old['cosine'] is not None
            and anchor['cosine'] >= 0.85
            and anchor['cosine'] - old['cosine'] > 0.12
            and old['kit'][1] - anchor['kit'][1] > 25
        ):
            return 'anchor_reid_shorts'
        if (
            x['kit']
            and len(x['witnesses']) >= 2
            and len(e['corroboration']) >= 3
            and reach < 0.8
            and old['kit'][0] - max(x['kit'][0], anchor['kit'][0]) > 35
        ):
            return 'anchor_shirt_consensus'
        return
    y = edges[1]
    if kind == 'terminal':
        y = edges[2]  # The middle edge returns to the first path.
        if (
            min(x['clean'][0], y['clean'][0]) >= 8
            and x['clean'][1] == y['clean'][1] == 0
            and reach < 0.8
            and error < 1.5
        ):
            return 'reciprocal_return'
        return
    if kind == 'relay':
        if (
            e['same_raw']
            and len(y['witnesses']) >= 3
            and y['cosine'] is not None
            and y['cosine'] >= 0.85
            and y['kit']
            and sum(y['kit']) <= 35
            and x['error_m'] < 0.8
            and y['error_m'] < 0.5
            and x['clean'][1] >= 5
            and x['clean'][0] == 0
        ):
            return 'raw_exit_reid'
        return
    if kind == 'split_exit':
        if old['kit'] and old['kit'][0] > 50 and len(y['witnesses']) >= 4 and y['clean'][1] >= 8 and error < 2.5:
            return 'split_consensus'
        return
    if not x['kit'] or not old['kit']:
        return
    if kind == 'dropout':
        if (
            old['kit'][0] - x['kit'][0] > 20
            and min(*x['clean'], *y['clean']) >= 6
            and x['cosine'] is not None
            and x['cosine'] >= 0.8
            and y['cosine'] is not None
            and y['cosine'] >= 0.88
            and error < 3
        ):
            return 'two_reid_exits'
    elif kind == 'rotation':
        z = edges[2]
        if (
            y['kit']
            and max(sum(x['kit']), sum(y['kit'])) < 35
            and None not in (x['cosine'], y['cosine'], old['cosine'])
            and min(x['cosine'], y['cosine']) >= 0.7
            and x['cosine'] - old['cosine'] > 0.10
            and sum(x['kit']) + 20 < sum(old['kit'])
            and len(z['witnesses']) >= 2
            and error < 1.5
        ):
            return 'two_kits_third_exit'
    elif kind == 'cascade':
        if (
            sum(x['kit']) + 30 < sum(old['kit'])
            and error <= 1.0
            and reach < 0.6
            and all(e[key]['kit'] and sum(e[key]['kit']) < 70 for key in ('other', 'third'))
            and sum(len(v['witnesses']) >= 2 for v in edges) >= len(edges) - 1
        ):
            return 'two_contacts_three_kits'
    elif kind in ('diverted', 'return_exit'):
        if kind == 'diverted':
            replacement = edges[-1]
            if (
                e['detached']['error_m'] is None
                or replacement['error_m'] > 0.9
                or e['detached']['error_m'] - replacement['error_m'] < 1.0
                or not replacement['kit']
                or sum(replacement['kit']) > 40
                or replacement['cosine'] is None
                or replacement['cosine'] < 0.7
            ):
                return
        if (
            sum(x['kit']) < 45
            and old['kit'][0] - x['kit'][0] > 20
            and reach < 0.8
            and e['third']['cosine'] is not None
            and e['third']['cosine'] >= 0.83
            and e['other']['cosine'] is not None
            and e['third']['cosine'] - e['other']['cosine'] > 0.04
            and e['third']['error_m'] is not None
            and e['third']['error_m'] < 0.8
        ):
            return 'split_reid_gain'


def _proposals(view):
    journal = []
    for generate in (
        view.terminal,
        view.missing,
        view.dropout,
        view.triple,
        view.overlap_exit,
        view.split_exit,
        view.cascade,
        view.diverted,
    ):
        for e in generate():
            proof = _proof(e)
            # Prefer low residuals at the cut, then the earliest tied frame.
            score = sum(len(x['witnesses']) - (x['error_m'] if x['error_m'] is not None else 10) for x in e['edges'])
            e.update(
                proof=proof,
                score=round(score / len(e['edges']), 6),
                reason='proposed' if proof else 'insufficient_evidence',
            )
            journal.append(e)
    return sorted(journal, key=lambda e: (not e['proof'], -e['score'], e['at'], e['kind'], e['segments']))


def _problem(view, rows, original, replacement, terminal=None):
    before = np.concatenate([view.seq[tid] for tid in original])
    after = np.concatenate(list(replacement.values()))
    if not np.array_equal(np.sort(before), np.sort(after)):
        return 'coverage'
    for path in replacement.values():
        if np.any(np.diff(view.frame[path]) <= 0) or np.any(np.diff(view.ts[path]) <= 0):
            return 'overlap'
        raw = view.raw[path]
        runs = raw[np.r_[True, raw[1:] != raw[:-1]]]
        if len(np.unique(runs)) != len(runs):
            # A bounded swap may return to the same raw chain only when
            # every replaced frame has a counterpart and both cuts agree.
            if terminal is None or not np.array_equal(path, terminal):
                return 'chain_split'
            if len(runs) != 3 or runs[0] != runs[2]:
                return 'chain_split'
    trial = rows[after].with_columns(
        track_id=pl.Series(np.repeat(list(replacement), list(map(len, replacement.values()))), dtype=pl.Int32)
    )
    audit = audit_steps(project_tracks(trial.sort('frame_id', 'track_id'), view.v), view.v.max_physical_speed)
    if audit.invalid or audit.jumps:
        return 'path_rejected'


def _apply(view, rows, journal, previous):
    ids = view.ids.copy()
    paths = view.seq.copy()
    touched = set()
    reserved = set()
    prior = [e for e in previous if e['reason'] == 'accepted']
    for e in journal:
        if not e['proof']:
            continue
        parts = e['segments']
        original = {tid for tid, _, _ in parts}
        involved = original | ({e['anchor_id']} if 'anchor_id' in e else set())
        if involved & reserved:
            e['reason'] = 'competing_cut'
            continue
        if any(
            involved.intersection(q['result_ids']) and q['start'] - 1.4 <= e['at'] <= q.get('exit', q)['stop'] + 1.4
            for q in prior
        ):
            e['reason'] = 'prior_repair'
            continue
        pieces = [view.seq[tid][lo:hi] for tid, lo, hi in parts]
        replacement = {
            parts[owner][0]: np.concatenate([pieces[k] for k in route]) for owner, route in _LAYOUT[e['kind']]
        }
        terminal = None
        if e['kind'] == 'terminal' and np.array_equal(view.frame[pieces[1]], view.frame[pieces[3]]):
            terminal = replacement[parts[0][0]]
        reason = _problem(view, rows, original, replacement, terminal)
        if reason:
            e['reason'] = reason
            continue
        for tid in original:
            del paths[tid]
        for tid, seq in replacement.items():
            ids[seq] = tid
            paths[tid] = seq
        reserved.update(involved)
        touched.update(original)
        e.update(reason='accepted', result_ids=list(replacement), retired=sorted(original - replacement.keys()))
    return _materialize(view, rows, paths, ids, touched)


def repair_contacts(rows, venue, xy, features, witnesses, kit, previous):
    """Resolve contacts only on automatic tracks with registered clean features."""
    if rows.is_empty() or features is None or venue.H is None or kit is None or not witnesses:
        return rows, []
    rows = rows.sort('ts', 'frame_id', 'track_id')
    order = rows['_sample'].to_numpy()
    view = _Contacts(
        rows,
        xy[order],
        features.aligned(order),
        {name: ids[order] for name, ids in witnesses.items()},
        kit[order],
        venue,
    )
    journal = _proposals(view)
    return _apply(view, rows, journal, previous), journal
