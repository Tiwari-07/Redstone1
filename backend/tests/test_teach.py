import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402
from helpers import make_hand, raw_from  # noqa: E402


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "s.csv"))
    monkeypatch.delenv("ENABLE_TEACH", raising=False)
    from app.main import app

    with TestClient(app) as c:
        yield c


def samples(up, n=40, seed=0):
    rng = np.random.default_rng(seed)
    return [raw_from(make_hand(up, rng=rng, jitter=0.004, dx=float(rng.uniform(-0.1, 0.1)))).reshape(-1).tolist() for _ in range(n)]


def test_full_teach_flow_and_live_reload(client):
    assert client.get("/teach/labels").json()["labels"] == {}
    # one gesture only -> cannot train yet
    assert client.post("/teach/samples", json={"label": "HELLO", "samples": samples(("index",))}).json()["added"] == 40
    assert client.post("/teach/train").status_code == 400

    r = client.post("/teach/samples", json={"label": "THANKS", "samples": samples(("index", "middle"))})
    assert r.json()["labels"] == {"HELLO": 40, "THANKS": 40}

    t = client.post("/teach/train").json()
    assert t["accuracy"] > 0.9 and set(t["classes"]) == {"HELLO", "THANKS"}
    assert client.get("/health").json()["classifier"].startswith("trained-model")

    # an already-open style connection picks up the new model with no restart
    payload = samples(("index", "middle"), n=1, seed=9)[0]
    with client.websocket_connect("/ws/predict") as ws:
        for _ in range(12):
            ws.send_json(payload)
            msg = ws.receive_json()
    assert msg["label"] == "THANKS" and msg["stable"] is True

    assert client.delete("/teach/labels/HELLO").json()["labels"] == {"THANKS": 40}
    assert client.delete("/teach/labels/NOPE").status_code == 404
    assert client.post("/teach/reset").json()["classifier"] == "rule-based-fallback"


def test_samples_validation(client):
    assert client.post("/teach/samples", json={"label": "A", "samples": [[0.0] * 126]}).status_code == 400  # no hand
    assert client.post("/teach/samples", json={"label": "A", "samples": [[1.0, 2.0]]}).status_code == 400  # bad length
    assert client.post("/teach/samples", json={"label": "", "samples": samples(())}).status_code == 422
    assert client.post("/teach/samples", json={"label": "x" * 80, "samples": samples(())}).status_code == 422


def test_labels_with_commas_roundtrip(client):
    client.post("/teach/samples", json={"label": "Hello, world", "samples": samples(())})
    assert client.get("/teach/labels").json()["labels"] == {"Hello, world": 40}


def test_teach_can_be_disabled(client, monkeypatch):
    monkeypatch.setenv("ENABLE_TEACH", "false")
    assert client.get("/teach/labels").status_code == 403
    assert client.post("/teach/train").status_code == 403
