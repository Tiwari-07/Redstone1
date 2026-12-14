"""Shared training helpers used by train_model.py and the in-app /teach API."""
from __future__ import annotations

import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .features import INPUT_DIM, parse_raw, to_features


def load_csv(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for p in paths:
        if not Path(p).exists():
            continue
        with open(p, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            for row in reader:
                if len(row) != INPUT_DIM + 1:
                    continue
                try:
                    raw = parse_raw([float(v) for v in row[1:]])
                except ValueError:
                    continue
                if raw is None:
                    continue
                X.append(to_features(raw))
                y.append(row[0])
    if not X:
        raise ValueError("No valid samples found.")
    return np.stack(X), np.array(y)


def augment(X: np.ndarray, y: np.ndarray, copies: int, noise: float, seed: int = 0):
    """Add jittered copies so the model tolerates small landmark noise."""
    if copies <= 0:
        return X, y
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(X + rng.normal(0, noise, X.shape).astype(np.float32))
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def train(X: np.ndarray, y: np.ndarray, augment_copies: int = 2, noise: float = 0.01, seed: int = 42):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Need at least 2 different gestures to train.")
    stratify = y if counts.min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify)
    X_aug, y_aug = augment(X_tr, y_tr, augment_copies, noise, seed)
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    model.fit(X_aug, y_aug)
    acc = float(model.score(X_te, y_te))
    return model, acc, classification_report(y_te, model.predict(X_te), zero_division=0)


def save_model(model, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": [str(c) for c in model.classes_]}, out)
