"""Prediction inputs only; no video verdicts or identity labels."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from data18 import E, box, result
from policy import decide
from visual import overlap


def dist(tt, seq, source):
    c = Counter()
    for a, m in zip(seq, tt, strict=True):
        if -0.99 <= a['t'] <= -0.16 and str(source) in m:
            c[m[str(source)]] += 1
    if not c:
        return {}
    tid, count = c.most_common(1)[0]
    out = Counter()
    total = sum(0.12 <= a['t'] <= 1.05 for a in seq)
    for a, m in zip(seq, tt, strict=True):
        if 0.12 <= a['t'] <= 1.05:
            for idx, x in m.items():
                if x == tid:
                    out[int(idx)] += 1
    return {j: h / max(1, total) * min(1, count / 3) for j, h in out.items()}


def competitors(d, j):
    return max([v for i, v in d.items() if i != j], default=0)


def gen(n, all_margins=False):
    e = E[n - 1]
    src = e['target']
    f = e['frames']
    z = result(n)
    q = decide(z, f)
    fs = {}
    fam = {}
    raw = json.load(open(f'cache/raw{n}.json'))
    for stage, seq in [('raw', raw), ('kit', f)]:
        tracks = json.load(open(f'cache/{stage}{n}.tracks'))
        for kind, states in tracks.items():
            vote = dist(states, seq, src)
            fs[f'{stage}_{kind}'] = vote
            key = 'deep' if '_dino' in kind else stage
            fam.setdefault(key, []).append(vote)
    v = json.load(open(f'cache/visual{n}.json'))
    for kind, d in v.items():
        fs[kind] = {int(i): s for i, s in d.items()}
    app = json.load(open(f'cache/app{n}.json'))
    for kind, M in app.items():
        fs[kind] = {int(i): s for i, s in M.get(str(src), {}).items()}
        fs[kind + '_mutual'] = {
            j: s if s >= max((r.get(str(j), 0.0) for r in M.values()), default=0) else 0 for j, s in fs[kind].items()
        }
    fs['sam'] = {int(i): s for i, s in z['rank']}
    fs['sam_back'] = {q['continuation']: min(q['score'], q['reverse_score'])} if q['back'] == src else {}

    def summary(key):
        ds = fam[key]
        return {i: float(np.mean([d.get(i, 0.0) for d in ds])) for i in set().union(*ds)}

    for name in fam:
        fs['vote_' + name] = summary(name)
    selected = [k for k, a in enumerate(f) if 0 <= a['t'] <= 1.05]
    pre = [k for k, a in enumerate(f) if -0.99 <= a['t'] <= -0.14]
    anchors = [k for k in pre if box(f[k], src)]

    def native(a):
        if 0 <= a['t'] <= 1.05:
            return box(a, src)
        return None

    rawp = [(a, b) for a in raw if (b := native(a))]
    srcseen = sum(1 for k in selected if box(f[k], src))
    out = []
    ids = sorted({b[0] for k in selected for b in f[k]['boxes']} - {src})
    for j in ids:
        after = [k for k in selected if box(f[k], j)]
        if len(after) < 2:
            continue
        cj = [k for k in pre if box(f[k], j)]
        both = [(a, b, p) for a, b in rawp if (p := box(a, j))]
        diff = [a['t'] for a, b, p in both if overlap(b, p) < 0.3]
        margins = []
        matches = []
        distinct = []
        ends = []
        conflict = []
        srcfits = []
        for k in selected:
            a = f[k]
            p = box(a, src)
            b = box(a, j)
            row = z['forward'].get(str(k), {})
            v_j = row.get(str(j), 0)
            v_src = row.get(str(src), 0)
            srcfits.append(v_src)
            if v_j >= 0.5:
                matches.append(k)
                if p and b and overlap(p, b) < 0.30 and v_src < 0.3:
                    distinct.append(k)
                if not p:
                    ends.append(k)
                elif v_src < 0.40:
                    conflict.append(k)
            margins.append(v_j - v_src)
        rev = [
            f[int(k)]['t']
            for k, row in z['back'].items()
            if f[int(k)]['t'] < 0
            and row.get(str(src), 0) >= 0.55
            and row[str(src)] > max((v for a, v in row.items() if int(a) != src), default=0) + 0.1
        ]
        record = dict(n=n, j=j)
        for tag, d in fs.items():
            record[tag] = float(d.get(j, 0.0))
            if all_margins or not tag.startswith(('kit_', 'raw_')):
                record[tag + '_gap'] = float(d.get(j, 0) - competitors(d, j))
                record[tag + '_old'] = float(d.get(src, 0))
        best = q['continuation'] == j
        record.update(
            rev=float(q['reverse_score'] if q['back'] == src and best else 0),
            rev_gap=float(q['reverse_lead'] if q['back'] == src and best else 0),
            os_mask=z['embeddings'].get('mask_' + str(j), 0.0),
            os_full=z['embeddings'].get('full_' + str(j), 0.0),
            os_old=z['embeddings'].get('mask_' + str(src), 0.0),
            pre=len(anchors),
            past=max([-f[k]['t'] for k in anchors], default=0),
            seed=-f[z['seed']]['t'],
            ret=max([-t for t in rev], default=0) if best else 0,
            pre_alt=len(cj),
            after=len(after),
            old_after=srcseen,
            raw_old=len(rawp),
            first=f[min(after)]['t'],
            end=f[max(after)]['t'],
            both=len(both),
            separate=len(diff),
            raw_old_duration=max([a['t'] for a, b in rawp], default=0),
            sep_duration=(max(diff) - min(diff) if diff else 0),
            matches=len(matches),
            distinct=len(distinct),
            empty=len(ends),
            conflicts=len(conflict),
            mean_gain=float(np.mean(margins)),
            peak_gain=max(margins),
            old_fit=float(np.mean(srcfits)),
            stable=int(q['forward'] and best),
            cycle=int(q['proposed'] and best),
            leader=int(best),
            area=float(np.mean([box(f[k], j)[4] - box(f[k], j)[2] for k in after])),
            confidence=float(np.mean([box(f[k], j)[-1] for k in after])),
        )
        out.append(record)
    return out, list(fs)


if __name__ == '__main__':
    start = time.time()
    table = []
    for n in range(1, len(E) + 1):
        part, methods = gen(n)
        table += part
        if n % 25 == 0:
            print(n, len(table), round(time.time() - start, 1), flush=True)
    Path('features.json').write_text(json.dumps(table, allow_nan=False))
    Path('methods.json').write_text(json.dumps(methods))

    all_scores = [a for n in range(1, len(E) + 1) for a in gen(n, True)[0]]
    Path('margins.json').write_text(json.dumps(all_scores, allow_nan=False))
