"""Sign classifiers.

* ``ModelClassifier``  - loads a scikit-learn model trained by ``train_model.py``.
* ``RuleBasedClassifier`` - works with zero training. It detects which fingers are
  extended and maps simple finger patterns to labels. It is a demo fallback
  (numbers 0-10 plus a few gestures), NOT a real ISL alphabet recognizer.
  Train your own model for real ISL signs.
"""
from __future__ import annotations

import logging
import os
from typing import Protocol

import numpy as np

from .features import NUM_HANDS, hand_present, order_hands, to_features

log = logging.getLogger("isl.classifier")

# MediaPipe landmark indices
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP = 5
FINGERS = {  # name: (pip, tip)
    "index": (6, 8),
    "middle": (10, 12),
    "ring": (14, 16),
    "pinky": (18, 20),
}


class Classifier(Protocol):
    name: str

    def predict(self, raw: np.ndarray) -> tuple[str, float]:
        """raw: (2, 21, 3) landmarks. Returns (label, confidence in 0..1). Empty label = no sign."""
        ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def finger_states(hand: np.ndarray) -> tuple[dict[str, bool], float]:
    """Return which fingers are extended and a 0..1 certainty for that reading.

    A finger counts as extended when its tip is clearly farther from the wrist than
    its PIP joint (thumb: tip farther from the index base than the IP joint). Using
    distances rather than image-y makes this independent of hand rotation.
    """
    pts = hand[:, :2]
    size = float(np.max(np.linalg.norm(pts - pts[WRIST], axis=1))) or 1.0
    states: dict[str, bool] = {}
    margins: list[float] = []

    for name, (pip, tip) in FINGERS.items():
        d_tip = float(np.linalg.norm(pts[tip] - pts[WRIST]))
        d_pip = float(np.linalg.norm(pts[pip] - pts[WRIST]))
        margin = (d_tip - d_pip) / size
        states[name] = margin > 0.04
        margins.append(abs(margin))

    d_tip = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_MCP]))
    d_ip = float(np.linalg.norm(pts[THUMB_IP] - pts[INDEX_MCP]))
    t_margin = (d_tip - d_ip) / size
    states["thumb"] = t_margin > 0.06
    margins.append(abs(t_margin))

    certainty = float(_sigmoid(12.0 * (float(np.mean(margins)) - 0.07)))
    return states, certainty


_SINGLE_HAND_WORDS = {
    ("thumb",): "YES",
    ("pinky",): "I",
    ("index", "pinky"): "LOVE",
    ("thumb", "pinky"): "CALL",
}


class RuleBasedClassifier:
    name = "rule-based-fallback"

    def predict(self, raw: np.ndarray) -> tuple[str, float]:
        hands = [h for h in order_hands(raw) if hand_present(h)]
        if not hands:
            return "", 0.0

        readings = [finger_states(h) for h in hands[:NUM_HANDS]]
        certainty = float(np.mean([c for _, c in readings]))
        ups = [tuple(f for f in ("thumb", "index", "middle", "ring", "pinky") if s[f]) for s, _ in readings]

        if len(hands) == 1 and ups[0] in _SINGLE_HAND_WORDS:
            return _SINGLE_HAND_WORDS[ups[0]], certainty

        total = sum(len(u) for u in ups)
        return str(total), certainty


class ModelClassifier:
    def __init__(self, model, classes: list[str]):
        self.model = model
        self.classes = classes
        self.name = f"trained-model({len(classes)} classes)"

    def predict(self, raw: np.ndarray) -> tuple[str, float]:
        if not any(hand_present(h) for h in raw):
            return "", 0.0
        x = to_features(raw).reshape(1, -1)
        proba = self.model.predict_proba(x)[0]
        i = int(np.argmax(proba))
        return str(self.model.classes_[i]), float(proba[i])


def load_classifier(model_path: str | None = None) -> Classifier:
    model_path = model_path or os.getenv("MODEL_PATH", "models/isl_model.joblib")
    if model_path and os.path.exists(model_path):
        try:
            import joblib

            bundle = joblib.load(model_path)
            clf = ModelClassifier(bundle["model"], list(bundle["classes"]))
            log.info("Loaded trained model from %s (%s)", model_path, clf.name)
            return clf
        except Exception as exc:  # corrupt file, sklearn version mismatch, ...
            log.warning("Could not load %s (%s); using rule-based fallback", model_path, exc)
    else:
        log.info("No trained model at %s; using rule-based fallback", model_path)
    return RuleBasedClassifier()
