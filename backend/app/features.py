"""Landmark preprocessing shared by the server, data collection and training.

Wire format from the browser: 126 floats = 2 hands x 21 landmarks x [x, y, z],
zero-padded when only one hand is detected. MediaPipe x/y are normalized to the
image (0..1) and z is relative depth.

For classification we make the features translation- and scale-invariant:
each hand is shifted so the wrist (landmark 0) is the origin and divided by the
hand size (max distance from wrist). Hands are also ordered deterministically
(left-most in image first) so slot order does not depend on MediaPipe's
handedness label, which flips with mirrored video.
"""
from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
NUM_HANDS = 2
HAND_DIM = NUM_LANDMARKS * 3
INPUT_DIM = NUM_HANDS * HAND_DIM  # 126


def parse_raw(values) -> np.ndarray | None:
    """Validate a raw payload and return a (2, 21, 3) float array, or None if invalid."""
    try:
        arr = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.shape != (INPUT_DIM,) or not np.all(np.isfinite(arr)):
        return None
    return arr.reshape(NUM_HANDS, NUM_LANDMARKS, 3)


def hand_present(hand: np.ndarray) -> bool:
    return bool(np.any(np.abs(hand) > 1e-9))


def count_hands(raw: np.ndarray) -> int:
    return int(sum(hand_present(h) for h in raw))


def _normalize_hand(hand: np.ndarray) -> np.ndarray:
    pts = hand - hand[0]  # wrist-relative
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if scale < 1e-6:
        return np.zeros_like(pts)
    return pts / scale


def order_hands(raw: np.ndarray) -> np.ndarray:
    """Return hands with present ones first, ordered by wrist x (left-most first)."""
    present = [h for h in raw if hand_present(h)]
    present.sort(key=lambda h: float(h[0, 0]))
    out = np.zeros_like(raw)
    for i, h in enumerate(present[:NUM_HANDS]):
        out[i] = h
    return out


def to_features(raw: np.ndarray) -> np.ndarray:
    """(2,21,3) raw landmarks -> flat normalized 126-dim feature vector."""
    ordered = order_hands(raw)
    feats = np.zeros_like(ordered)
    for i, h in enumerate(ordered):
        if hand_present(h):
            feats[i] = _normalize_hand(h)
    return feats.reshape(-1)
