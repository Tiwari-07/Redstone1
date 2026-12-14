"""In-app teaching API: record gesture samples, train, hot-reload the classifier.

Endpoints (all under /teach):
  GET    /teach/labels            -> {"labels": {"HELLO": 80, ...}, "classifier": "..."}
  POST   /teach/samples           -> append samples for a label
  DELETE /teach/labels/{label}    -> remove a gesture's samples
  POST   /teach/train             -> train on all samples, activate immediately
  POST   /teach/reset             -> delete the trained model, back to the fallback

Disable on public deployments with ENABLE_TEACH=false (anyone could otherwise edit the model).
"""
from __future__ import annotations

import csv
import os
import threading
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .classifier import ModelClassifier, RuleBasedClassifier
from .features import INPUT_DIM, count_hands, parse_raw
from .trainer import load_csv, save_model, train

router = APIRouter(prefix="/teach", tags=["teach"])
_lock = threading.Lock()

MAX_LABEL_LEN = 40
MAX_SAMPLES_PER_REQUEST = 600


def data_path() -> Path:
    return Path(os.getenv("DATA_PATH", "data/samples.csv"))


def model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "models/isl_model.joblib"))


def _enabled() -> None:
    if os.getenv("ENABLE_TEACH", "true").lower() in ("0", "false", "no", "off"):
        raise HTTPException(403, "Teaching is disabled on this server (ENABLE_TEACH=false).")


def _read_rows() -> list[list[str]]:
    p = data_path()
    if not p.exists():
        return []
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    return rows[1:] if rows else []


def _write_rows(rows: list[list[str]]) -> None:
    p = data_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label"] + [f"f{i}" for i in range(INPUT_DIM)])
        w.writerows(rows)


def _counts() -> dict[str, int]:
    return dict(sorted(Counter(r[0] for r in _read_rows() if r).items()))


class SamplesIn(BaseModel):
    label: str = Field(min_length=1, max_length=MAX_LABEL_LEN)
    samples: list[list[float]] = Field(min_length=1, max_length=MAX_SAMPLES_PER_REQUEST)


@router.get("/labels")
def labels(request: Request):
    _enabled()
    return {"labels": _counts(), "classifier": request.app.state.classifier.name}


@router.post("/samples")
def add_samples(body: SamplesIn):
    _enabled()
    label = body.label.strip()
    if not label:
        raise HTTPException(400, "Label cannot be empty.")
    good: list[list[str]] = []
    for s in body.samples:
        raw = parse_raw(s)
        if raw is None or count_hands(raw) == 0:
            continue
        good.append([label] + [f"{v:.6f}" for v in raw.reshape(-1)])
    if not good:
        raise HTTPException(400, "No valid samples (need 126 numbers with at least one hand visible).")
    with _lock:
        rows = _read_rows()
        rows.extend(good)
        _write_rows(rows)
    return {"added": len(good), "labels": _counts()}


@router.delete("/labels/{label}")
def delete_label(label: str):
    _enabled()
    with _lock:
        rows = _read_rows()
        kept = [r for r in rows if r and r[0] != label]
        if len(kept) == len(rows):
            raise HTTPException(404, f"No samples for '{label}'.")
        _write_rows(kept)
    return {"removed": len(rows) - len(kept), "labels": _counts()}


@router.post("/train")
def train_now(request: Request):
    _enabled()
    with _lock:
        try:
            X, y = load_csv([str(data_path())])
            model, acc, _ = train(X, y)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        save_model(model, model_path())
    clf = ModelClassifier(model, [str(c) for c in model.classes_])
    request.app.state.classifier = clf  # hot-reload: live connections use it on the next frame
    return {"accuracy": round(acc, 3), "classes": clf.classes, "samples": int(len(X)), "classifier": clf.name}


@router.post("/reset")
def reset_model(request: Request):
    _enabled()
    mp = model_path()
    if mp.exists():
        mp.unlink()
    request.app.state.classifier = RuleBasedClassifier()
    return {"classifier": request.app.state.classifier.name}
