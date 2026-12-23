def bget(a, i):
    return next((b for b in a['boxes'] if b[0] == i), None)


def separated(a, b):
    x, y, r, d = a[1:5]
    u, v, w, h = b[1:5]
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return inter < 0.3 * min((r - x) * (d - y), (w - u) * (h - v))


def separation(z, seq):
    i = z['source']
    if not z['rank']:
        return []
    j = z['rank'][0][0]
    if i == j:
        return []
    valid = []
    for k, v in z['forward'].items():
        a = seq[int(k)]
        t = a['t']
        if t < 0:
            continue
        p, q = bget(a, i), bget(a, j)
        if p and q and separated(p, q) and v.get(str(j), 0) >= 0.55 and v.get(str(i), 0) < 0.30:
            valid.append(t)
    return valid


def strict(z, seq):
    times = separation(z, seq)
    return any(0.06 <= b - a <= 0.21 for a, b in zip(times, times[1:]))
