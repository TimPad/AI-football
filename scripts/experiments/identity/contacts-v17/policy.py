"""Only mask tracks and temporal geometry enter this decision. No referee labels or roster."""


def top(row):
    if not row:
        return None, 0.0, 0.0
    i, s = row[0]
    return i, s, s - (row[1][1] if len(row) > 1 else 0.0)


def reliable(samples, frames, target, back):
    times = []
    for k, row in samples.items():
        t = frames[int(k)]['t']
        if (t < 0) != back or abs(t) < 0.10:
            continue
        if (
            row.get(str(target), 0.0) >= 0.55
            and max((v for i, v in row.items() if i != str(target)), default=0.0) + 0.1 < row[str(target)]
        ):
            times.append(t)
    return len(times) >= 3 and max(times) - min(times) >= 0.16


def decide(z, frames):
    i = z['source']
    j, s, d = top(z['rank'])
    k, r, h = top(z['rev'])
    forward = j is not None and j != i and s >= 0.58 and d >= 0.18 and reliable(z['forward'], frames, j, False)
    reciprocal = forward and k == i and r >= 0.58 and h >= 0.18 and reliable(z['back'], frames, i, True)
    m = z['embeddings'].get('mask_' + str(j))
    a = z['embeddings'].get('full_' + str(j))
    # Veto large disagreement of both views, with missing features going to review.
    supported = reciprocal and m is not None and a is not None and max(m, a) >= 0.45
    return dict(
        target=i,
        continuation=j,
        back=k,
        score=s,
        lead=round(d, 4),
        reverse_score=r,
        reverse_lead=round(h, 4),
        whole=a,
        masked=m,
        forward=forward,
        cycle=reciprocal,
        proposed=supported,
    )
