"""Inférence + explication locale SHAP (indépendant de FastAPI et MLflow).

Le modèle voit les colonnes *one-hot* (``checking_status_lt0``, ...), mais un
utilisateur raisonne en colonnes *brutes* (``checking_status``). Grâce à
l'additivité des SHAP values, la contribution d'une feature brute est la
**somme** des contributions de ses colonnes one-hot : on agrège donc avant de
présenter les facteurs, sans rien perdre de l'additivité
(``base + Σ SHAP_brutes == logit(p)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from src.bundle import ModelBundle

Direction = Literal["increases_risk", "decreases_risk", "neutral"]
Label = Literal["good", "bad"]


@dataclass(frozen=True)
class FeatureSpec:
    """Description d'une feature brute attendue en entrée."""

    name: str
    kind: Literal["categorical", "numerical"]
    categories: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ShapFactor:
    """Contribution SHAP d'une feature brute (espace log-odds)."""

    feature: str
    shap_value: float
    direction: Direction


@dataclass(frozen=True)
class Explanation:
    """Prédiction + explication complète pour une observation."""

    prediction: Label
    probability_bad: float
    base_value: float
    shap_values: dict[str, float]  # feature brute -> SHAP agrégée

    def top_factors(self, k: int = 3) -> list[ShapFactor]:
        """Les ``k`` features au plus fort |SHAP|, triées par |SHAP| décroissant."""
        ranked = sorted(self.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return [
            ShapFactor(feature=name, shap_value=value, direction=direction_of(value))
            for name, value in ranked[:k]
        ]


def direction_of(shap_value: float) -> Direction:
    """Signe SHAP -> sens de l'effet sur le risque de défaut (classe positive)."""
    if shap_value > 0:
        return "increases_risk"
    if shap_value < 0:
        return "decreases_risk"
    return "neutral"


def _preprocessor(bundle: ModelBundle) -> ColumnTransformer:
    return bundle.pipeline.named_steps["preprocessor"]


def get_feature_specs(bundle: ModelBundle) -> list[FeatureSpec]:
    """Reconstruit le schéma d'entrée (colonnes brutes) depuis le preprocessor ajusté.

    Source de vérité unique : ce que le pipeline a réellement vu au fit
    (colonnes, types, modalités).
    """
    specs: dict[str, FeatureSpec] = {}
    for name, transformer, columns in _preprocessor(bundle).transformers_:
        if name == "cat":
            for col, cats in zip(columns, transformer.categories_, strict=True):
                specs[col] = FeatureSpec(col, "categorical", tuple(str(c) for c in cats))
        elif name == "num":
            for col in columns:
                specs[col] = FeatureSpec(col, "numerical")
    missing = set(bundle.raw_feature_columns) - set(specs)
    if missing:
        raise ValueError(f"Colonnes sans transformation connue dans le preprocessor : {missing}")
    return [specs[c] for c in bundle.raw_feature_columns]


def one_hot_to_raw_mapping(bundle: ModelBundle) -> list[str]:
    """Pour chaque colonne en sortie du preprocessor, le nom de la feature brute source.

    L'ordre suit celui du ``ColumnTransformer`` (cat puis num), donc celui du modèle.
    """
    mapping: list[str] = []
    for name, transformer, columns in _preprocessor(bundle).transformers_:
        if name == "cat":
            for col, cats in zip(columns, transformer.categories_, strict=True):
                mapping.extend([col] * len(cats))
        elif name == "num":
            mapping.extend(columns)
    if len(mapping) != len(bundle.feature_names):
        raise ValueError(
            f"Mapping one-hot incohérent : {len(mapping)} colonnes vs "
            f"{len(bundle.feature_names)} features du modèle"
        )
    return mapping


def aggregate_shap_by_raw_feature(
    shap_values: np.ndarray, mapping: list[str], raw_columns: list[str]
) -> pd.DataFrame:
    """Somme les SHAP des colonnes one-hot par feature brute -> ``(n, n_raw)``."""
    frame = pd.DataFrame(shap_values, columns=mapping)
    return frame.T.groupby(level=0, sort=False).sum().T[raw_columns]


def compute_one_hot_shap(bundle: ModelBundle, X: pd.DataFrame) -> np.ndarray:
    """SHAP values ``(n, n_one_hot)`` en appliquant *exactement* le preprocessing
    du pipeline (``named_steps['preprocessor']``) avant l'explainer."""
    transformed = np.asarray(_preprocessor(bundle).transform(X), dtype=np.float64)
    return np.asarray(bundle.explainer.shap_values(transformed), dtype=np.float64)


def explain(bundle: ModelBundle, X: pd.DataFrame) -> list[Explanation]:
    """Prédit et explique chaque ligne de ``X`` (colonnes brutes).

    Args:
        bundle: Bundle chargé (pipeline + explainer).
        X: DataFrame contenant au moins ``bundle.raw_feature_columns``.
    """
    X = X[bundle.raw_feature_columns]
    proba = bundle.pipeline.predict_proba(X)[:, 1]
    raw_shap = aggregate_shap_by_raw_feature(
        compute_one_hot_shap(bundle, X),
        one_hot_to_raw_mapping(bundle),
        bundle.raw_feature_columns,
    )
    # Lue *après* shap_values : c'est la base cohérente avec les valeurs calculées
    # (voir bundle.calibrated_expected_value).
    base_value = float(np.ravel(bundle.explainer.expected_value)[0])
    explanations: list[Explanation] = []
    for p, (_, row) in zip(proba, raw_shap.iterrows(), strict=True):
        explanations.append(
            Explanation(
                prediction="bad" if p >= bundle.decision_threshold else "good",
                probability_bad=float(p),
                base_value=base_value,
                shap_values={k: float(v) for k, v in row.items()},
            )
        )
    return explanations
