"""Fixtures partagées : petit dataset synthétique au schéma proche de credit-g."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.bundle import ModelBundle, build_bundle, save_bundle
from src.config import TrainConfig, default_xgb_params
from src.data import split_feature_types
from src.train import build_pipeline


@pytest.fixture(scope="session")
def synthetic_credit() -> tuple[pd.DataFrame, pd.Series]:
    """400 lignes, signal connu : ``checking_status == '<0'`` et ``duration`` élevé
    augmentent le risque de défaut ; ``age`` est du bruit pur."""
    rng = np.random.default_rng(0)
    n = 400
    checking = rng.choice(["<0", "0<=X<200", ">=200", "no checking"], size=n)
    purpose = rng.choice(["radio/tv", "new car", "education"], size=n)
    duration = rng.integers(4, 72, size=n).astype(float)
    age = rng.integers(19, 75, size=n).astype(float)
    logit = -1.5 + 2.0 * (checking == "<0") + 0.05 * (duration - 24)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    X = pd.DataFrame(
        {"checking_status": checking, "purpose": purpose, "duration": duration, "age": age}
    )
    return X, pd.Series(y, name="default")


@pytest.fixture(scope="session")
def bundle(synthetic_credit) -> ModelBundle:
    """Bundle entraîné sur le dataset synthétique (sans MLflow ni réseau)."""
    X, y = synthetic_credit
    cat, num = split_feature_types(X)
    params = {**default_xgb_params(), "n_estimators": 50, "max_depth": 3}
    pipeline = build_pipeline(cat, num, params)
    pipeline.fit(X, y)
    return build_bundle(pipeline, list(X.columns), model_version="test-version")


@pytest.fixture(scope="session")
def bundle_path(bundle, tmp_path_factory) -> Path:
    return save_bundle(bundle, tmp_path_factory.mktemp("artifacts") / "bundle.pkl")


@pytest.fixture(scope="session")
def client(bundle_path) -> Iterator[TestClient]:
    """Client HTTP ; le ``with`` déclenche le lifespan (chargement du bundle)."""
    with TestClient(create_app(bundle_path)) as c:
        yield c


@pytest.fixture()
def valid_sample(synthetic_credit) -> dict[str, Any]:
    """Une demande de crédit valide au format JSON (types Python natifs)."""
    row = synthetic_credit[0].iloc[0].to_dict()
    return {k: v if isinstance(v, str) else float(v) for k, v in row.items()}


@pytest.fixture()
def fast_config(tmp_path) -> TrainConfig:
    """Config légère, MLflow et artefacts isolés dans un dossier temporaire."""
    cfg = TrainConfig(n_splits=3, experiment_name="test-exp")
    cfg.xgb_params.update({"n_estimators": 50, "max_depth": 3})
    cfg.tracking_uri = (tmp_path / "mlruns").as_uri()
    cfg.artifacts_dir = tmp_path / "artifacts"
    return cfg
