"""FastAPI server: WebSocket /ws/predict for real-time sign classification."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .classifier import load_classifier
from .features import count_hands, parse_raw
from .smoothing import Smoother
from .teach import router as teach_router

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("isl.server")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = load_classifier()
    log.info("Classifier ready: %s", app.state.classifier.name)
    yield


app = FastAPI(title="ISL Recognition API", lifespan=lifespan)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(teach_router)


@app.get("/")
def root():
    return {"service": "isl-recognition", "ws": "/ws/predict", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "classifier": app.state.classifier.name}


def _extract(message: str):
    """Accept either a bare JSON array of 126 floats or {"landmarks": [...]}."""
    data = json.loads(message)
    if isinstance(data, dict):
        data = data.get("landmarks")
    return data


@app.websocket("/ws/predict")
async def ws_predict(ws: WebSocket):
    await ws.accept()
    smoother = Smoother(
        window=_env_int("SMOOTH_WINDOW", 7),
        stable_frames=_env_int("STABLE_FRAMES", 4),
        min_confidence=_env_float("MIN_CONFIDENCE", 0.55),
    )
    try:
        while True:
            message = await ws.receive_text()
            try:
                raw = parse_raw(_extract(message))
            except (json.JSONDecodeError, TypeError):
                raw = None
            if raw is None:
                await ws.send_json({"error": "expected 126 finite floats (2 hands x 21 landmarks x xyz)"})
                continue

            hands = count_hands(raw)
            label, conf = app.state.classifier.predict(raw)  # re-read so retraining applies live
            if hands == 0:
                smoother.update("", 0.0)
                await ws.send_json(
                    {"label": "", "confidence": 0.0, "hands_detected": 0, "stable": False, "event": False}
                )
                continue

            res = smoother.update(label, conf)
            await ws.send_json(
                {
                    "label": res.label,
                    "confidence": res.confidence,
                    "hands_detected": hands,
                    "stable": res.stable,
                    "event": res.event,
                }
            )
    except WebSocketDisconnect:
        pass
    except Exception:  # keep one bad client from crashing the worker
        log.exception("WebSocket error")
        try:
            await ws.close(code=1011)
        except RuntimeError:
            pass
