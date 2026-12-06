"""Tests de l'API FastAPI (``src/api.py``)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import create_app


# --------------------------------------------------------------- /health ---
def test_health_ok(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "test-version"}


def test_missing_bundle_returns_503(tmp_path, valid_sample) -> None:
    with TestClient(create_app(tmp_path / "absent.pkl")) as c:
        assert c.get("/health").status_code == 503
        assert c.get("/features").status_code == 503
        assert c.post("/predict", json=valid_sample).status_code == 503


def test_corrupted_bundle_returns_503(tmp_path, valid_sample) -> None:
    bad = tmp_path / "bundle.pkl"
    bad.write_bytes(b"pas un pickle")
    with TestClient(create_app(bad)) as c:
        assert c.post("/predict", json=valid_sample).status_code == 503


# ------------------------------------------------------------- /features ---
def test_features_lists_raw_columns(client, synthetic_credit) -> None:
    r = client.get("/features")
    assert r.status_code == 200
    feats = {f["name"]: f for f in r.json()["features"]}
    assert list(feats) == list(synthetic_credit[0].columns)
    assert feats["duration"]["type"] == "numerical"
    assert feats["checking_status"]["type"] == "categorical"
    assert "<0" in feats["checking_status"]["categories"]


# -------------------------------------------------------------- /predict ---
def test_predict_valid_sample_format(client, valid_sample) -> None:
    r = client.post("/predict", json=valid_sample)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"prediction", "probability_bad", "top3_shap_factors"}
    assert body["prediction"] in {"good", "bad"}
    assert 0.0 <= body["probability_bad"] <= 1.0
    # cohérence prédiction / seuil (0.5)
    assert (body["prediction"] == "bad") == (body["probability_bad"] >= 0.5)
    for factor in body["top3_shap_factors"]:
        assert set(factor) == {"feature", "shap_value", "direction"}
        assert factor["feature"] in valid_sample  # nom brut, pas one-hot


def test_predict_matches_pipeline(client, bundle, valid_sample) -> None:
    import pandas as pd

    expected = bundle.pipeline.predict_proba(pd.DataFrame([valid_sample]))[0, 1]
    got = client.post("/predict", json=valid_sample).json()["probability_bad"]
    assert abs(got - expected) < 1e-6


def test_predict_missing_feature_returns_422(client, valid_sample) -> None:
    payload = {k: v for k, v in valid_sample.items() if k != "duration"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    errors = r.json()["detail"]
    assert any(e["loc"] == ["body", "duration"] and e["type"] == "missing" for e in errors)


def test_predict_unknown_feature_returns_422(client, valid_sample) -> None:
    r = client.post("/predict", json={**valid_sample, "salaire": 3000})
    assert r.status_code == 422


def test_predict_unknown_category_returns_422(client, valid_sample) -> None:
    r = client.post("/predict", json={**valid_sample, "checking_status": "inconnu"})
    assert r.status_code == 422


def test_predict_wrong_type_returns_422(client, valid_sample) -> None:
    r = client.post("/predict", json={**valid_sample, "duration": "longtemps"})
    assert r.status_code == 422


def test_top3_has_three_factors_sorted_by_abs_shap(client, synthetic_credit) -> None:
    X = synthetic_credit[0]
    for i in range(10):
        row = {k: v if isinstance(v, str) else float(v) for k, v in X.iloc[i].items()}
        factors = client.post("/predict", json=row).json()["top3_shap_factors"]
        assert len(factors) == 3
        magnitudes = [abs(f["shap_value"]) for f in factors]
        assert magnitudes == sorted(magnitudes, reverse=True)
        assert len({f["feature"] for f in factors}) == 3  # pas de doublon
