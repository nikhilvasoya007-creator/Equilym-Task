import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)
EXAMPLE = json.loads((Path(__file__).parent / "example_input.json").read_text())


def test_predict_valid_input_returns_class_and_probabilities():
    response = client.post("/predict", json={"features": EXAMPLE})
    assert response.status_code == 200
    body = response.json()
    assert body["class"] == 1
    assert body["label"] == "benign"
    probabilities = body["probabilities"]
    assert set(probabilities) == {"malignant", "benign"}
    assert abs(sum(probabilities.values()) - 1.0) < 1e-6


def test_predict_rejects_wrong_feature_count():
    response = client.post("/predict", json={"features": EXAMPLE[:29]})
    assert response.status_code == 422


def test_predict_rejects_non_numeric_value():
    response = client.post("/predict", json={"features": ["not-a-number"] + EXAMPLE[1:]})
    assert response.status_code == 422


def test_predict_rejects_missing_value():
    response = client.post("/predict", json={"features": [None] + EXAMPLE[1:]})
    assert response.status_code == 422
