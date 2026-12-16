from fastapi.testclient import TestClient
from app.main import app

VALID = {"ret_1": 0.01, "ret_5": -0.03, "ma_ratio": 1.02,
         "vol_10": 0.04, "volu_chg": 0.1, "oi_chg": 0.01}


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_predict_ok():
    with TestClient(app) as c:
        r = c.post("/predict", json=VALID)
        assert r.status_code == 200
        assert r.json()["label"] in ("up", "down")


def test_predict_invalid():
    with TestClient(app) as c:
        r = c.post("/predict", json={**VALID, "ret_1": 5})
        assert r.status_code == 422


def test_batch_empty():
    with TestClient(app) as c:
        r = c.post("/predict/batch", json={"items": []})
        assert r.status_code == 400