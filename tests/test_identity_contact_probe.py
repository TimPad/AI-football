import hashlib
import json

import cv2
import numpy as np
import pytest
from scripts.probe_identity_contacts import crops, score, views


def test_window_integrity_and_refusal_without_two_sides(tmp_path):
    payload = cv2.imencode('.jpg', np.full((64, 64, 3), 110, np.uint8))[1].tobytes()
    (tmp_path / '1.jpg').write_bytes(payload)
    rows = [
        dict(file='1.jpg', sha256=hashlib.sha256(payload).hexdigest(), time=t, boxes=[[8, 4, 0, 45, 63, 0.8]])
        for t in [-0.5, -0.4, -0.3, -0.2, 0.2, 0.3, 0.4, 0.5]
    ]
    buf = json.dumps(rows).encode()
    (tmp_path / 'frames.json').write_bytes(buf)
    event = dict(target=8, sha256=hashlib.sha256(buf).hexdigest())
    sequence = crops(tmp_path, event)
    assert views(sequence[:4]) is None
    samples = views(sequence)
    assert len(samples) == 8 and all(len(batch) == 4 for _, batch in samples)
    (tmp_path / '1.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError, match='Checksum'):
        crops(tmp_path, event)


def test_separate_scores_for_unchanged_and_changed_appearance():
    features = np.zeros((4, 4, 2))
    features[:, :, 0] = 1
    features[2:, 0, :] = [0, 1]
    result = score(features, np.array([0, 0, 1, 1]))
    assert result == {'whole': 1.0, 'parts': 0.0, 'foreground': 0.0}
