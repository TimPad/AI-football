import json
from pathlib import Path

import numpy as np
from bench import g, games, ids, labels, results
from fusion import matrix, probabilities
from sweep import metric_counts, utility

if __name__ == '__main__':
    out = np.zeros(151, dtype=int)
    folds = []
    for h in games:
        params, p = matrix(probabilities(h))
        scores = metric_counts(labels[ids - 1, p], g != h)
        u = utility(scores)
        # Break ties toward the grid centre. Never look at the evaluation-match score.
        center = np.array([0.675, 0.14, 0.725, 0.55, 0.9, 0.18, 0.45, 0.5])
        diff = np.sum(((params - center) / np.ptp(params, axis=0)) ** 2, axis=1)
        chosen = int(np.lexsort((np.arange(len(u)), diff, -u))[0])
        out[g == h] = p[chosen, g == h]
        folds.append(
            dict(
                game=h,
                index=chosen,
                parameters=params[chosen].tolist(),
                train=scores[chosen].tolist(),
                test=metric_counts(labels[ids - 1, p[chosen : chosen + 1]], g == h)[0].tolist(),
            )
        )
        print(h, folds[-1], flush=True)
    results('calibrated', out)
    np.save('cross.npy', out)
    Path('last-folds.json').write_text(json.dumps(folds, indent=2))
