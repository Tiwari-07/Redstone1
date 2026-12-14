import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402
from helpers import make_hand, raw_from  # noqa: E402

from app.classifier import ModelClassifier, RuleBasedClassifier, load_classifier  # noqa: E402
from app.features import INPUT_DIM, count_hands, parse_raw, to_features  # noqa: E402
from app.smoothing import Smoother  # noqa: E402

ALL = ("thumb", "index", "middle", "ring", "pinky")


# ---------- features ----------
def test_parse_raw_validates():
    assert parse_raw([0.0] * INPUT_DIM).shape == (2, 21, 3)
    assert parse_raw([0.0] * 10) is None
    assert parse_raw("nope") is None
    assert parse_raw([float("nan")] * INPUT_DIM) is None


def test_features_translation_and_scale_invariant():
    a = to_features(raw_from(make_hand(("index",))))
    shifted = to_features(raw_from(make_hand(("index",), dx=0.2, dy=-0.1)))
    assert np.allclose(a, shifted, atol=1e-5)


def test_count_hands():
    assert count_hands(raw_from()) == 0
    assert count_hands(raw_from(make_hand())) == 1
    assert count_hands(raw_from(make_hand(), make_hand(dx=0.3))) == 2


# ---------- rule-based fallback ----------
@pytest.mark.parametrize(
    "up,expected",
    [
        ((), "0"),
        (("index",), "1"),
        (("index", "middle"), "2"),
        (("index", "middle", "ring"), "3"),
        (("index", "middle", "ring", "pinky"), "4"),
        (ALL, "5"),
        (("thumb",), "YES"),
        (("pinky",), "I"),
        (("index", "pinky"), "LOVE"),
    ],
)
def test_rule_based_single_hand(up, expected):
    label, conf = RuleBasedClassifier().predict(raw_from(make_hand(up)))
    assert label == expected
    assert conf > 0.55


def test_rule_based_two_hands_sum():
    raw = raw_from(make_hand(ALL), make_hand(ALL, dx=0.3))
    assert RuleBasedClassifier().predict(raw)[0] == "10"


def test_rule_based_no_hands():
    assert RuleBasedClassifier().predict(raw_from()) == ("", 0.0)


# ---------- smoothing / debouncing ----------
def test_smoother_fires_once_while_held():
    s = Smoother(window=7, stable_frames=4, min_confidence=0.5)
    events = [s.update("A", 0.9).event for _ in range(30)]
    assert sum(events) == 1


def test_smoother_ignores_flicker():
    s = Smoother(window=7, stable_frames=4, min_confidence=0.5)
    events = 0
    for i in range(40):
        label = "A" if i % 2 == 0 else "B"
        events += s.update(label, 0.9).event
    assert events == 0


def test_smoother_ignores_low_confidence():
    s = Smoother(window=7, stable_frames=4, min_confidence=0.6)
    assert not any(s.update("A", 0.3).event for _ in range(20))


def test_smoother_refires_after_release():
    s = Smoother(window=7, stable_frames=4, min_confidence=0.5)
    total = 0
    for _ in range(3):
        total += sum(s.update("A", 0.9).event for _ in range(12))
        for _ in range(12):
            s.update("", 0.0)
    assert total == 3


def test_smoother_changes_sign():
    s = Smoother(window=7, stable_frames=4, min_confidence=0.5)
    seen = []
    for lab in ["A"] * 12 + ["B"] * 12:
        r = s.update(lab, 0.9)
        if r.event:
            seen.append(r.label)
    assert seen == ["A", "B"]


# ---------- websocket ----------
@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from app.main import app

    with TestClient(app) as c:
        yield c


def _flat(*hands):
    return raw_from(*hands).reshape(-1).tolist()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["classifier"] == "rule-based-fallback"


def test_ws_predict_roundtrip_and_event(client):
    payload = _flat(make_hand(("index", "middle")))
    with client.websocket_connect("/ws/predict") as ws:
        events = 0
        last = None
        for _ in range(15):
            ws.send_json(payload)
            last = ws.receive_json()
            events += last["event"]
        assert last["label"] == "2"
        assert last["hands_detected"] == 1
        assert 0.55 <= last["confidence"] <= 1.0
        assert last["stable"] is True
        assert events == 1  # debounced: one event for a held sign


def test_ws_accepts_wrapped_payload_and_two_hands(client):
    payload = {"landmarks": _flat(make_hand(ALL), make_hand(ALL, dx=0.3))}
    with client.websocket_connect("/ws/predict") as ws:
        for _ in range(8):
            ws.send_json(payload)
            msg = ws.receive_json()
        assert msg["hands_detected"] == 2
        assert msg["label"] == "10"


def test_ws_no_hands_and_bad_input(client):
    with client.websocket_connect("/ws/predict") as ws:
        ws.send_json([0.0] * INPUT_DIM)
        assert ws.receive_json() == {"label": "", "confidence": 0.0, "hands_detected": 0, "stable": False, "event": False}
        ws.send_json([1, 2, 3])
        assert "error" in ws.receive_json()
        ws.send_text("not json")
        assert "error" in ws.receive_json()
        ws.send_json([0.0] * INPUT_DIM)  # connection still alive afterwards
        assert ws.receive_json()["hands_detected"] == 0


# ---------- training pipeline ----------
def test_train_save_load_predict(tmp_path):
    from train_model import augment, train

    rng = np.random.default_rng(0)
    classes = {"A": (), "B": ("index",), "C": ("index", "middle"), "D": ALL}
    X, y = [], []
    for label, up in classes.items():
        for _ in range(40):
            X.append(to_features(raw_from(make_hand(up, rng=rng, jitter=0.004, dx=rng.uniform(-0.1, 0.1)))))
            y.append(label)
    X, y = np.stack(X), np.array(y)
    assert len(augment(X, y, 2, 0.01)[0]) == 3 * len(X)

    model, acc, _ = train(X, y)
    assert acc > 0.9

    import joblib

    path = tmp_path / "m.joblib"
    joblib.dump({"model": model, "classes": [str(c) for c in model.classes_]}, path)

    clf = load_classifier(str(path))
    assert isinstance(clf, ModelClassifier)
    label, conf = clf.predict(raw_from(make_hand(("index", "middle"))))
    assert label == "C" and conf > 0.5
    assert clf.predict(raw_from()) == ("", 0.0)


def test_load_classifier_falls_back_on_corrupt_file(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_text("garbage")
    assert isinstance(load_classifier(str(bad)), RuleBasedClassifier)
