"""Synthetic hand landmarks for tests (image coords: x right, y down, hand upright)."""
from __future__ import annotations

import numpy as np

WRIST = (0.5, 0.8)
MCP = {"index": (0.44, 0.60), "middle": (0.50, 0.58), "ring": (0.56, 0.60), "pinky": (0.62, 0.63)}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(up=(), dx=0.0, dy=0.0, rng=None, jitter=0.0) -> np.ndarray:
    """Build a (21, 3) hand with the named fingers extended (any of thumb/index/middle/ring/pinky)."""
    h = np.zeros((21, 3), dtype=np.float32)
    h[0, :2] = WRIST
    for name, (mx, my) in MCP.items():
        b = BASE[name]
        h[b, :2] = (mx, my)
        if name in up:
            h[b + 1, :2] = (mx, my - 0.07)
            h[b + 2, :2] = (mx, my - 0.12)
            h[b + 3, :2] = (mx, my - 0.17)
        else:
            h[b + 1, :2] = (mx, my - 0.05)
            h[b + 2, :2] = (mx, my + 0.00)
            h[b + 3, :2] = (mx, my + 0.06)
    h[1, :2] = (0.46, 0.76)
    h[2, :2] = (0.43, 0.72)
    if "thumb" in up:
        h[3, :2] = (0.36, 0.68)
        h[4, :2] = (0.30, 0.62)
    else:
        h[3, :2] = (0.42, 0.68)
        h[4, :2] = (0.46, 0.65)
    h[:, 0] += dx
    h[:, 1] += dy
    if jitter and rng is not None:
        h += rng.normal(0, jitter, h.shape).astype(np.float32)
    return h


def raw_from(*hands) -> np.ndarray:
    out = np.zeros((2, 21, 3), dtype=np.float32)
    for i, h in enumerate(hands[:2]):
        out[i] = h
    return out
