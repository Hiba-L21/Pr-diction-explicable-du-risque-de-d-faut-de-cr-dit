"""Artefact de déploiement : pipeline + explainer SHAP + métadonnées.

Défini dans un module à part (et non dans ``train.py``) pour que le pickle
référence ``src.bundle.ModelBundle`` même quand l'entraînement est lancé
via ``python -m src.train`` (sinon la classe serait ``__main__.ModelBundle``
et le bundle serait impossible à recharger depuis l'API).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import shap
from sklearn.pipeline import Pipeline


@dataclass
class ModelBundle:
    """Tout ce dont l'API a besoin pour prédire *et* expliquer.

    Le preprocessor, le modèle et l'explainer voyagent ensemble, ce qui
    garantit leur cohérence de version.
    """

    pipeline: Pipeline
    explainer: shap.TreeExplainer
    feature_names: list[str]
    raw_feature_columns: list[str]
    expected_value: float
    decision_threshold: float
    model_version: str = "unknown"  # run_id MLflow, exposé par GET /health


def calibrated_expected_value(explainer: shap.TreeExplainer, n_features: int) -> float:
    """Valeur de base SHAP *fiable* (log-odds).

    Avec XGBoost >= 2 (``base_score`` estimé automatiquement), l'attribut
    ``explainer.expected_value`` lu juste après la construction diffère de
    celui utilisé par le calcul des SHAP values ; shap le corrige lors du
    premier appel à ``shap_values``. On force donc un appel sur une ligne
    factice pour obtenir la valeur garantissant l'additivité.
    """
    explainer.shap_values(np.zeros((1, n_features)))
    return float(np.ravel(explainer.expected_value)[0])


def build_bundle(
    pipeline: Pipeline,
    raw_feature_columns: list[str],
    decision_threshold: float = 0.5,
    model_version: str = "unknown",
) -> ModelBundle:
    """Construit un bundle à partir d'un pipeline *ajusté* (crée le TreeExplainer).

    Utile hors MLflow (tests, notebooks).
    """
    from src.data import sanitize_feature_names

    feature_names = sanitize_feature_names(
        pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    return ModelBundle(
        pipeline=pipeline,
        explainer=explainer,
        feature_names=feature_names,
        raw_feature_columns=list(raw_feature_columns),
        expected_value=calibrated_expected_value(explainer, len(feature_names)),
        decision_threshold=decision_threshold,
        model_version=model_version,
    )


def save_bundle(bundle: ModelBundle, path: Path) -> Path:
    """Sérialise le bundle avec joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path) -> ModelBundle:
    """Recharge un bundle sauvegardé par :func:`save_bundle`.

    Raises:
        TypeError: si le fichier ne contient pas un :class:`ModelBundle`.
    """
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError(f"Objet inattendu dans {path}: {type(bundle)!r}")
    return bundle
