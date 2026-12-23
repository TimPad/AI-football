import numpy as np
from scripts.identity_seed_quality import screen_examples


def test_time_order_and_two_disjoint_groups_are_required():
    # Five peers of each kind. Only the last track changes from A to B.
    idx = np.repeat(np.arange(11), 12)
    time = np.tile(np.arange(12), 11).astype(float)
    vec = np.eye(2)[((idx >= 5) & (idx < 10) | ((idx == 10) & (time >= 6))).astype(int)]
    ordered = np.random.default_rng(42).permutation(len(idx))
    scores = np.zeros((11, 11))
    scores[:5, :5] = scores[5:10, 5:10] = 0.95
    np.fill_diagonal(scores, 0)
    side = np.zeros(11, int)
    aspect = np.full(len(idx), 2.0)

    def run():
        d = dict(sample=idx[ordered], tid=np.arange(11), side=side, quality=np.ones(len(idx)))
        f = {k: vec[ordered] for k in ('dino', 'siglip', 'osnet')}
        f['hsv'] = colors[ordered]
        return screen_examples(d, f, time[ordered], aspect[ordered], scores).tolist()

    colors = np.ones((len(idx), 6))
    assert run()[-1] == ''
    colors = np.tile(vec, (1, 3))
    assert run() == [''] * 10 + ['mixed']
    scores[:5, 5:10] = scores[5:10, :5] = 0.95
    assert run()[-1] == ''
    scores[:5, 5:10] = scores[5:10, :5] = 0
    side[5:10] = 1
    assert run()[-1] == ''
    side[:] = 0
    aspect[-6:] = 1.0
    assert run()[-1] == ''
    aspect[:] = 2
    time[-6:] = time[-1]
    assert run()[-1] == 'sparse'
