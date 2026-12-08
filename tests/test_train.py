"""Tests unitaires de ``src/data.py`` et ``src/train.py``."""

from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from src.bundle import load_bundle
from src.data import encode_target, sanitize_feature_names, split_feature_types
from src.train import (
    build_pipeline,
    compute_shap_values,
    cross_validate_pipeline,
    evaluate,
    global_shap_importance,
    run_training,
    shap_additivity_error,
)


# ----------------------------------------------------------------- data ---
def test_encode_target_maps_bad_to_one() -> None:
    y = encode_target(pd.Series(["good", "bad", "good"]))
    assert y.tolist() == [0, 1, 0]


def test_encode_target_rejects_unknown_labels() -> None:
    with pytest.raises(ValueError):
        encode_target(pd.Series(["good", "maybe"]))


def test_sanitize_feature_names_is_xgboost_safe() -> None:
    names = sanitize_feature_names(["checking_status_<0", "checking_status_0<=X<200", "a b"])
    assert names == ["checking_status_lt0", "checking_status_0leXlt200", "a_b"]
    assert all(not set(n) & set("[]<>, ") for n in names)


def test_split_feature_types(synthetic_credit) -> None:
    X, _ = synthetic_credit
    cat, num = split_feature_types(X)
    assert set(cat) == {"checking_status", "purpose"}
    assert set(num) == {"duration", "age"}


# ---------------------------------------------------------------- model ---
@pytest.fixture()
def fitted(synthetic_credit, fast_config):
    X, y = synthetic_credit
    cat, num = split_feature_types(X)
    pipe = build_pipeline(cat, num, fast_config.xgb_params)
    pipe.fit(X, y)
    return pipe, X, y


def test_no_leakage_encoder_ignores_unseen_category(fitted) -> None:
    """Une modalité absente du train ne doit ni planter ni créer de colonne."""
    pipe, X, _ = fitted
    n_features = len(pipe.named_steps["preprocessor"].get_feature_names_out())
    X_new = X.head(2).copy()
    X_new["purpose"] = "jamais_vu"
    proba = pipe.predict_proba(X_new)
    assert proba.shape == (2, 2)
    assert pipe.named_steps["preprocessor"].transform(X_new).shape[1] == n_features


def test_cross_validation_returns_bounded_metrics(synthetic_credit, fast_config) -> None:
    X, y = synthetic_credit
    cat, num = split_feature_types(X)
    metrics = cross_validate_pipeline(build_pipeline(cat, num, fast_config.xgb_params), X, y, 3)
    assert set(metrics) == {"cv_auc_mean", "cv_auc_std", "cv_f1_mean", "cv_f1_std"}
    assert 0.5 < metrics["cv_auc_mean"] <= 1.0  # le signal synthétique est apprenable


def test_evaluate_keys(fitted) -> None:
    pipe, X, y = fitted
    m = evaluate(pipe, X, y)
    assert {"val_auc", "val_f1", "val_precision", "val_recall", "val_accuracy"} <= set(m)


# ----------------------------------------------------------------- SHAP ---
def test_shap_shape_and_additivity(fitted) -> None:
    pipe, X, _ = fitted
    res = compute_shap_values(pipe, X)
    assert res.values.shape == res.features.shape
    assert shap_additivity_error(pipe, res) < 1e-3


def test_shap_recovers_known_signal(fitted) -> None:
    """``checking_status == '<0'`` doit pousser vers le défaut (SHAP > 0) ;
    ``age`` (bruit) doit être moins important que ``duration``."""
    pipe, X, _ = fitted
    res = compute_shap_values(pipe, X)
    col = "checking_status_lt0"
    mask = res.features[col] == 1.0
    assert res.values[mask.to_numpy(), res.features.columns.get_loc(col)].mean() > 0
    imp = global_shap_importance(res.values, list(res.features.columns))
    assert imp.index[0] in {col, "duration"}
    assert imp["duration"] > imp["age"]


def test_global_importance_validates_shape() -> None:
    with pytest.raises(ValueError):
        global_shap_importance(np.zeros((3, 2)), ["a"])


# ------------------------------------------------------------ end-to-end ---
def test_run_training_end_to_end(synthetic_credit, fast_config) -> None:
    result = run_training(fast_config, data=synthetic_credit)

    # Artefacts locaux
    ref = np.load(result.reference_shap_path)
    names = json.loads((fast_config.artifacts_dir / "feature_names.json").read_text())
    assert ref.shape[1] == len(names)
    n = len(synthetic_credit[0])
    assert ref.shape[0] == n - int(n * fast_config.test_size)  # référence = train

    # Bundle rechargeable : modèle + explainer cohérents
    bundle = load_bundle(result.bundle_path)
    X = synthetic_credit[0].head(5)
    assert bundle.pipeline.predict_proba(X).shape == (5, 2)
    assert bundle.feature_names == names

    # MLflow
    run = mlflow.get_run(result.run_id)
    for key in ("cv_auc_mean", "cv_f1_mean", "val_auc", "val_f1", "shap_additivity_max_err"):
        assert key in run.data.metrics
    assert run.data.metrics["shap_additivity_max_err"] < 1e-3
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(result.run_id)}
    assert {"shap", "model", "model_bundle", "reference"} <= artifacts
