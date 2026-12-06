"""Cohérence des explications SHAP : additivité, signe, direction, magnitude."""

from __future__ import annotations

import numpy as np
import pytest

from src.predict import (
    compute_one_hot_shap,
    direction_of,
    explain,
)

ADDITIVITY_TOL = 1e-3  # predict_proba est en float32 -> petite erreur sur le logit


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


# ----------------------------------------------------------- additivité ---
def test_additivity_base_plus_shap_equals_logit_proba(bundle, synthetic_credit) -> None:
    """base_value + Σ SHAP (features brutes agrégées) ≈ logit(probability_bad)."""
    X = synthetic_credit[0].head(50)
    for exp in explain(bundle, X):
        reconstructed = exp.base_value + sum(exp.shap_values.values())
        assert reconstructed == pytest.approx(logit(exp.probability_bad), abs=ADDITIVITY_TOL)


def test_aggregation_preserves_total_contribution(bundle, synthetic_credit) -> None:
    """L'agrégation one-hot -> brut ne crée ni ne perd de contribution."""
    X = synthetic_credit[0].head(50)
    one_hot_totals = compute_one_hot_shap(bundle, X).sum(axis=1)
    raw_totals = np.array([sum(e.shap_values.values()) for e in explain(bundle, X)])
    np.testing.assert_allclose(raw_totals, one_hot_totals, atol=1e-9)


def test_additivity_through_api(client, bundle, valid_sample) -> None:
    """Même propriété vue depuis l'API : les 3 facteurs exposés sont bien les
    valeurs agrégées utilisées dans la reconstruction du logit."""
    import pandas as pd

    exp = explain(bundle, pd.DataFrame([valid_sample]))[0]
    body = client.post("/predict", json=valid_sample).json()
    for factor in body["top3_shap_factors"]:
        assert factor["shap_value"] == pytest.approx(exp.shap_values[factor["feature"]])
    assert body["probability_bad"] == pytest.approx(exp.probability_bad)


# ---------------------------------------------------------- direction ---
@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.3, "increases_risk"), (-0.2, "decreases_risk"), (0.0, "neutral")],
)
def test_direction_of(value: float, expected: str) -> None:
    assert direction_of(value) == expected


def test_directions_match_shap_sign_in_api(client, synthetic_credit) -> None:
    X = synthetic_credit[0]
    for i in range(20):
        row = {k: v if isinstance(v, str) else float(v) for k, v in X.iloc[i].items()}
        for f in client.post("/predict", json=row).json()["top3_shap_factors"]:
            if f["shap_value"] > 0:
                assert f["direction"] == "increases_risk"
            elif f["shap_value"] < 0:
                assert f["direction"] == "decreases_risk"
            else:
                assert f["direction"] == "neutral"


# ----------------------------------------------------- signe / magnitude ---
def test_known_risk_factor_has_positive_shap(bundle, synthetic_credit) -> None:
    """Dans les données synthétiques, ``checking_status == '<0'`` augmente le risque."""
    X = synthetic_credit[0]
    risky = X[X["checking_status"] == "<0"].head(30)
    safe = X[X["checking_status"] != "<0"].head(30)
    risky_shap = np.mean([e.shap_values["checking_status"] for e in explain(bundle, risky)])
    safe_shap = np.mean([e.shap_values["checking_status"] for e in explain(bundle, safe)])
    assert risky_shap > 0
    assert risky_shap > safe_shap


def test_longer_duration_increases_duration_shap(bundle, synthetic_credit) -> None:
    """Toutes choses égales par ailleurs, une durée longue pèse plus vers le défaut."""
    X = synthetic_credit[0].head(30)
    short = X.assign(duration=6.0)
    long_ = X.assign(duration=70.0)
    s = np.array([e.shap_values["duration"] for e in explain(bundle, short)])
    lng = np.array([e.shap_values["duration"] for e in explain(bundle, long_)])
    assert lng.mean() > s.mean()


def test_noise_feature_has_smaller_magnitude(bundle, synthetic_credit) -> None:
    """``age`` est du bruit pur : son |SHAP| moyen doit rester sous celui des vrais signaux."""
    exps = explain(bundle, synthetic_credit[0])
    mean_abs = {
        f: np.mean([abs(e.shap_values[f]) for e in exps]) for f in ("age", "checking_status")
    }
    assert mean_abs["age"] < mean_abs["checking_status"]
