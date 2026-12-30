"""Original frame times for replay evaluation."""

from fractions import Fraction

TICK = Fraction(1, 90000)
NAMES = {'20': 'JWH', 'aa': 'Рехаб', 'd6': 'Резервуар', 'd7': 'Мархур', 'f7': 'Шаурляндия'}


def timeline(index):
    start = 0
    chapters = []
    keys = sorted(index, key=lambda k: (k[:2], int(k[2:])))
    for i, k in enumerate(keys):
        n, fps, _ = index[k]
        if fps not in (25, 30) or n < 1:
            raise ValueError(k)
        end = start + n * (90000 // fps)
        chapters.append(
            dict(id=i + 1, start=start, end=end, time_base=TICK, metadata={'title': f'{NAMES[k[:2]]} · {int(k[2:])}'})
        )
        start = end
    return keys, chapters
