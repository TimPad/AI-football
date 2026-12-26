"""Short player tracks on decoded video. All coordinates are in the input image, never pitch metres."""

from dataclasses import dataclass

import cv2
import numpy as np

# Five columns and ten rows, ordered from shoulders to hips. Both sets share the LK pyramids.
_GRID = np.mgrid[-0.26:0.26:5j, -0.34:0.23:10j].transpose(2, 1, 0).reshape(-1, 2).astype(np.float32)
_LK = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.03))
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Step:
    box: Box | None
    motion: tuple[float, float] | None  # total translation from the seed, in pixels
    support: tuple[float, float]
    reason: str | None  # trigger, even if a refresh was rejected
    committed: bool


def _kit(frame, center, size):
    w, h = size
    patch = cv2.getRectSubPix(frame, (max(3, round(0.58 * w)), max(4, round(0.32 * h))), tuple(center - [0, 0.18 * h]))
    ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    hist = cv2.calcHist([ycc], [0, 1, 2], None, [5, 6, 6], [0, 256, 0, 256, 0, 256])
    return hist / hist.sum()


def _region(displacements, valid, tolerance):
    points = displacements[valid]
    if len(points):
        center = np.median(points, axis=0)
        points = points[np.linalg.norm(points - center, axis=1) < tolerance]
    if not len(points):
        return np.zeros(2, dtype=np.float32), 0.0
    return np.median(points, axis=0), len(points) / len(valid)


def _gray(frame):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or frame.size == 0:
        raise ValueError('Expected a non-empty BGR uint8 frame')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class PlayerROI:
    """Follow a player between reliable keyframes without using identity or track labels.

    Pass consecutive frames at the same resolution. Optional detections on the
    current frame are unlabelled xyxy boxes. Never feed an extrapolation back
    into the match observations. A lost tracker needs a new, observed seed.
    """

    def __init__(self, frame: np.ndarray, box, *, interval: int = 8):
        if type(interval) is not int or interval < 1:
            raise ValueError('Keyframe interval must be a positive number of frames')
        self.interval = interval
        self.previous = _gray(frame)
        self.shape = frame.shape
        b = np.asarray(box, dtype=np.float32)
        if (
            b.shape != (4,)
            or not np.isfinite(b).all()
            or np.any(b[:2] < 0)
            or np.any(b[2:] > self.shape[1::-1])
            or np.any(b[2:] - b[:2] < 6)
        ):
            raise ValueError('Expected an in-frame player ROI at least 6 pixels wide and high')
        self.size = b[2:] - b[:2]
        self.center = (b[:2] + b[2:]) / 2
        self.origin = self.center.copy()
        self.initial_size = self.size.copy()
        self.pending = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.age = self.missed = 0
        self.retry_at = None
        self.lost = self.deferred = False
        self.kit = _kit(frame, self.center, self.size)
        self.anchor = self.original = self._patch(frame)

    def _patch(self, frame):
        w, h = self.size
        return cv2.getRectSubPix(
            frame, (max(5, round(0.78 * w)), max(6, round(0.72 * h))), tuple(self.center - [0, 0.07 * h])
        )

    def _flow(self, gray):
        # Track two independent grids in a single batch, using the same crop in both frames.
        position = self.center + self.pending
        radius = np.maximum(self.size * [1.45, 1.1], 48)
        x, y = np.maximum(0, (position - radius).astype(int))
        r, b = np.minimum(self.shape[1::-1], (position + radius).astype(int))
        first, second = self.previous[y:b, x:r], gray[y:b, x:r]
        points = _GRID * self.size + (position - [x, y]).astype(np.float32)
        moved, ok, err = cv2.calcOpticalFlowPyrLK(first, second, points, None, **_LK)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(second, first, moved, None, **_LK)
        good = (ok[:, 0] > 0) & (valid[:, 0] > 0) & (err[:, 0] < 32) & (np.linalg.norm(back - points, axis=1) < 1.8)
        tolerance = max(2.0, 0.09 * self.size[0])
        shifts = moved - points
        torso, a = _region(shifts[:25], good[:25], tolerance)
        hips, b = _region(shifts[25:], good[25:], tolerance)
        # Both regions measure the same movement. Average them before accumulating over time.
        delta = (torso * a + hips * b) / (a + b) if max(a, b) >= 0.2 else self.velocity.copy()
        weak = min(a, b) < 0.48 or np.linalg.norm(torso - hips) > max(2.0, 0.1 * self.size[0])
        return delta, (a, b), weak

    def _trigger(self, predicted, centers, weak):
        if len(centers):
            distances = np.abs((centers - predicted) / self.size)
            if np.sum((distances[:, 0] < 1.05) & (distances[:, 1] < 0.65)) > 1:
                return 'contact'
            if not np.any((distances[:, 0] < 0.35) & (distances[:, 1] < 0.24)):
                return 'drift'
            if self.deferred:
                return 'retry'
        if weak:
            return 'weak'
        if self.retry_at is not None:
            return 'retry' if self.age >= self.retry_at else None
        return 'period' if self.age >= self.interval else None

    def _detection(self, frame, centers, sizes, predicted):
        distances = np.linalg.norm((centers - predicted) / self.size, axis=1)
        possible = np.flatnonzero(
            (distances < 1.3)
            & (sizes[:, 0] > 0.35 * self.size[0])
            & (sizes[:, 1] > 0.5 * self.size[1])
            & (sizes[:, 1] < 1.85 * self.size[1])
        )
        votes = []
        for i in possible:
            sample = _kit(frame, centers[i], sizes[i])
            diff = cv2.compareHist(self.kit, sample, cv2.HISTCMP_BHATTACHARYYA)
            shape = abs(np.log(sizes[i, 1] / self.size[1]))
            cost = 0.52 * distances[i] + diff + 0.35 * shape
            if diff < 0.62 and cost < 0.86:
                votes.append((cost, i))
        votes.sort()
        ambiguous = len(votes) > 1 and votes[1][0] - votes[0][0] < 0.13
        return (votes[0][1] if votes and not ambiguous else None), ambiguous

    def _correction(self, frame, predicted):
        # Only the residual between the accumulated flow and the direct match is added.
        h, w = self.anchor.shape[:2]
        location = predicted - [0, 0.07 * self.size[1]]
        margin = np.maximum([7, 7], self.size * [0.55, 0.26]) * (1 + 0.25 * self.missed)
        x, y = np.maximum(0, np.floor(location - [w / 2, h / 2] - margin).astype(int))
        r, b = np.minimum(self.shape[1::-1], np.ceil(location + [w / 2, h / 2] + margin).astype(int))
        if r - x < w or b - y < h or np.max(self.anchor.std(axis=(0, 1))) < 3:
            return None
        search = frame[y:b, x:r]
        corr = cv2.matchTemplate(search, self.anchor, cv2.TM_CCOEFF_NORMED)
        if self.anchor is not self.original:
            initial = cv2.resize(self.original, (w, h))
            corr = 0.78 * corr + 0.22 * cv2.matchTemplate(search, initial, cv2.TM_CCOEFF_NORMED)
        _, score, _, (ix, iy) = cv2.minMaxLoc(corr)
        correction = np.array([x + ix + (w - 1) / 2, y + iy + (h - 1) / 2], np.float32) - location
        if score < 0.42 or np.linalg.norm(correction / self.size) > 0.46:
            return None
        return correction.astype(np.float32)

    def _refresh(self, frame, centers, sizes, predicted):
        index, ambiguous = self._detection(frame, centers, sizes, predicted)
        if ambiguous:
            return False
        if index is None:
            correction = self._correction(frame, predicted)
            if correction is None:
                return False
            updated = predicted + 0.55 * correction
        else:
            updated = 0.28 * predicted + 0.72 * centers[index]
        if np.any(updated < 0) or np.any(updated >= self.shape[1::-1]):
            return False
        if index is not None:
            self.size = np.clip(
                0.75 * self.size + 0.25 * sizes[index], self.initial_size * 0.70, self.initial_size * 1.35
            )
        self.center = updated
        self.pending.fill(0)
        self.anchor = self._patch(frame)
        self.age = 0
        return True

    def update(self, frame: np.ndarray, boxes=()) -> Step:
        if frame.shape != self.shape:
            raise ValueError('Frame shape changed')
        if self.lost:
            return Step(None, None, (0.0, 0.0), None, False)
        detections = np.asarray(boxes, dtype=np.float32)
        if not detections.size:
            detections = np.empty((0, 4), dtype=np.float32)
        if (
            detections.ndim != 2
            or detections.shape[1] != 4
            or not np.isfinite(detections).all()
            or np.any(detections[:, 2:] <= detections[:, :2])
            or np.any(detections[:, :2] < 0)
            or np.any(detections[:, 2:] > self.shape[1::-1])
        ):
            raise ValueError('Expected in-frame xyxy boxes')
        gray = _gray(frame)
        delta, support, weak = self._flow(gray)
        self.previous = gray
        self.age += 1
        self.pending += delta
        self.velocity = 0.55 * self.velocity + 0.45 * delta
        predicted = self.center + self.pending
        centers = (detections[:, :2] + detections[:, 2:]) * 0.5
        reason = self._trigger(predicted, centers, weak)
        committed = False
        if reason:
            self.deferred = not len(centers)
            sizes = detections[:, 2:] - detections[:, :2]
            committed = self._refresh(frame, centers, sizes, predicted)
            # Retry a rejected match soon, without replacing the trusted anchor.
            self.retry_at = None if committed else self.age + min(self.interval, 2)
        position = self.center + self.pending
        reliable = committed or max(support) >= 0.32
        self.missed = 0 if reliable else self.missed + 1
        self.lost = bool(self.missed > 3 or np.any(position < 0) or np.any(position >= self.shape[1::-1]))
        if self.lost or not reliable:
            return Step(None, None, support, reason, committed)
        lower = np.maximum(position - self.size / 2, 0)
        upper = np.minimum(position + self.size / 2, self.shape[1::-1])
        return Step(
            tuple(map(float, (*lower, *upper))), tuple(map(float, position - self.origin)), support, reason, committed
        )
