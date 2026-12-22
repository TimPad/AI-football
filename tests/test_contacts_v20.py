"""Synthetic checks of protection, gaps, resets and bounded exchanges."""

import cv2
import numpy as np
import polars as pl
import pytest

from aifootball.perception.contacts_v20 import (
    Contact,
    Suggestion,
    choose,
    eligible_candidates,
    propose,
    refine,
    supported,
)

mask = {'leader': True, 'sam': 0.72, 'sam_gap': 0.20, 'rev': 0.84}


def example():
    w = [dict(both=6, swap=0.1, new=0.7, old=0.45, second=0.8) for _ in range(9)]
    c = dict(
        frames=5,
        start=0.1,
        end=0.35,
        strength=40.0,
        duration=0.25,
        score=0.42,
        sampled=6,
        continuous=0.94,
        reset=0.83,
        recovery=0.0,
    )
    return dict(npre=9, ndpre=8, w=w, colour=c, closest=0.2, s_end=2.0, d_end=2.0, d_start=-2.0, nearly=0, ds=7)


def call(z, arrivals=None, **kwargs):
    return propose(z, contact().candidates[0], arrivals or [], **kwargs)


def test_eligibility():
    assert not eligible_candidates(contact(), 0, [(2, 1.05)])
    assert not eligible_candidates(contact(previous=0), 0, [])
    assert not eligible_candidates(contact(role='goalkeeper'), 0, [])
    referee = contact(role='referee', candidates=[dict(track_id=2, role='referee', **mask)])
    assert not eligible_candidates(referee, 0, [])


def test_conflict():
    assert choose([]) is None and choose([123, 321]) is None and choose([22]) == 22


def test_temporary():
    z = example()
    z['w'][0]['swap'] = 0.75
    r = call(z)
    assert r.kind == 'temporary' and r.end == 0.35
    z['colour']['reset'] = 0.05
    assert call(z) is None


def test_delayed():
    z = example()
    z['w'][0]['swap'] = -0.5
    for k in (4, 5):
        z['w'][k]['swap'] = 0.46
    assert call(z).kind == 'delayed'
    z['w'][5]['both'] = 0
    assert call(z) is None


def test_disappeared():
    z = example()
    z.update(ds=0, nearly=8, d_start=-0.1, retnew=0.73, retbad=0.18)
    assert call(z).kind == 'gap'
    z['retbad'] = 0.7
    assert call(z) is None


def test_compatible_arrival_required():
    z = example()
    z.update(s_end=0.22, d_end=0.59)
    z['w'][1]['swap'] = 0.75
    assert call(z) is None and call(z, [(33, 0.15)]).kind == 'short'


def test_extension_is_separate():
    z = example()
    z['colour'].update(start=1.2, end=1.6, duration=0.4)
    for r in z['w'][6:8]:
        r['swap'] = 0.6
    assert call(z) is None and call(z, extended=True).kind == 'after'


@pytest.fixture
def exchange(tmp_path):
    """Two uniform kits briefly trade positions in the detector's boxes and return."""
    video = tmp_path / 'exchange.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*'mp4v'), 25.0, (160, 128))
    assert writer.isOpened()
    boxes = []
    try:
        for i in range(151):
            frame = np.zeros((128, 160, 3), np.uint8)
            colours = [(0, 0, 240), (240, 0, 0)]
            if 100 <= i <= 108:
                colours.reverse()
            for j, colour in enumerate(colours):
                x = 56 + 24 * j
                frame[8:120, x : x + 24] = colour
                boxes.append(dict(frame_id=i, ts=i / 25, track_id=j + 1, x1=x, x2=x + 24, y1=8, y2=120, conf=0.93))
            writer.write(frame)
    finally:
        writer.release()
    return video, pl.DataFrame(boxes)


def contact(**changes):
    fields = dict(
        frame=100,
        source=1,
        role='player',
        status='review',
        previous=None,
        candidates=[dict(track_id=2, role='player', **mask)],
    )
    return Contact(**(fields | changes))


def test_video_recovers_only_supported_interval(exchange):
    (result,) = refine(*exchange, [contact()])
    assert result['suggestion'] == dict(
        candidate=2, kind='temporary', start=0.0, end=0.32, support=list(range(100, 109))
    )


@pytest.mark.parametrize(('track', 'status'), [(1, 'manual'), (2, 'link')])
def test_review_does_not_replace_nearby_protected_or_prior_decisions(exchange, track, status):
    lock = contact(frame=126, source=track, status=status, candidates=[])
    prior = contact(previous=2)
    decisions = refine(*exchange, [contact(), lock, prior])
    assert [r['suggestion'] for r in decisions] == [None] * 3
    assert decisions[-1]['previous'] == 2
    outside = contact(frame=127, source=track, status=status, candidates=[])
    assert refine(*exchange, [contact(), outside])[0]['suggestion']['candidate'] == 2


def test_frame_support_skips_missing_frames_and_requires_two_observations():
    obs = np.array([[0, 100, 2], [0.04, 101, 1], [0.0805, 102, 2]])
    assert supported(Suggestion('short', 0, 0.04), 2, obs) is None
    assert supported(Suggestion('short', 0, 0.08), 2, obs)['support'] == [100, 102]


def test_malformed_contacts():
    with pytest.raises(ValueError, match='status'):
        contact(status='unconfirmed')
    with pytest.raises(ValueError, match='self match'):
        contact(source=2)
    with pytest.raises(ValueError, match='scores'):
        contact(candidates=[dict(track_id=2, role='player', **(mask | {'sam': float('nan')}))])
