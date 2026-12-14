"""Temporal smoothing + debouncing of per-frame predictions."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass


@dataclass
class SmoothedResult:
    label: str
    confidence: float
    stable: bool  # label has been held for `stable_frames` consecutive votes
    event: bool   # True exactly once when a label first becomes stable (use for auto-add)


class Smoother:
    """Majority vote over a sliding window, then fire a single event per held sign.

    * Frames below ``min_confidence`` count as "no sign" so noise does not vote.
    * A label must win the vote ``stable_frames`` times in a row to become stable.
    * ``event`` fires once; the same sign must be released (no hands / low confidence /
      different sign for a while) before it can fire again, so holding a sign does not
      spam repeated characters.
    """

    def __init__(self, window: int = 7, stable_frames: int = 4, min_confidence: float = 0.55):
        self.window = window
        self.stable_frames = stable_frames
        self.min_confidence = min_confidence
        self._votes: deque[tuple[str, float]] = deque(maxlen=window)
        self._streak_label = ""
        self._streak = 0
        self._fired_label = ""

    def reset(self) -> None:
        self._votes.clear()
        self._streak_label = ""
        self._streak = 0
        self._fired_label = ""

    def update(self, label: str, confidence: float) -> SmoothedResult:
        if not label or confidence < self.min_confidence:
            label, confidence = "", 0.0
        self._votes.append((label, confidence))

        counts = Counter(l for l, _ in self._votes)
        top, top_n = counts.most_common(1)[0]
        # require a clear majority of the window to avoid flicker between two labels
        if top_n * 2 <= len(self._votes):
            top = ""  # no strict majority: undecided

        if top and top == self._streak_label:
            self._streak += 1
        elif top:
            self._streak_label, self._streak = top, 1
        else:
            self._streak_label, self._streak = "", 0

        avg_conf = 0.0
        if top:
            confs = [c for l, c in self._votes if l == top]
            avg_conf = sum(confs) / len(confs)

        stable = bool(top) and self._streak >= self.stable_frames
        event = False
        if stable and self._fired_label != top:
            event = True
            self._fired_label = top
        if not top:
            # release: allow the same sign to fire again after a gap
            if sum(1 for l, _ in self._votes if l == "") * 2 > len(self._votes):
                self._fired_label = ""

        return SmoothedResult(top, round(avg_conf, 4), stable, event)
