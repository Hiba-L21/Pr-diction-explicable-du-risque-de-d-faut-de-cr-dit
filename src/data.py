"""Chargement et preprocessing du German Credit Dataset.

Le preprocessing est encapsulé dans un ``ColumnTransformer`` non ajusté :
il n'est *fit* que sur les données d'entraînement (dans chaque fold de CV
puis sur le train complet), ce qui évite toute fuite d'information
(data leakage) vers la validation.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.config import POSITIVE_LABEL, TARGET_COLUMN


def load_german_credit(data_home: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Télécharge (ou lit depuis le cache) le dataset ``credit-g`` d'OpenML.

    Args:
        data_home: Répertoire de cache scikit-learn. ``None`` = cache par défaut.

    Returns:
        ``(X, y)`` où ``y`` vaut 1 pour un défaut (``bad``) et 0 sinon.
    """
    dataset = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True,
        data_home=str(data_home) if data_home else None,
        parser="auto",
    )
    frame: pd.DataFrame = dataset.frame
    X = frame.drop(columns=[TARGET_COLUMN])
    # dtype "category" -> str : schéma simple et stable pour MLflow et l'API JSON
    categorical, _ = split_feature_types(X)
    X[categorical] = X[categorical].astype(str)
    y = encode_target(frame[TARGET_COLUMN])
    return X, y


def encode_target(target: pd.Series) -> pd.Series:
    """Encode la cible : ``bad`` -> 1 (défaut), ``good`` -> 0.

    Raises:
        ValueError: si la cible contient des labels inattendus.
    """
    labels = set(target.astype(str).unique())
    if not labels <= {"good", "bad"}:
        raise ValueError(f"Labels de cible inattendus : {labels}")
    return (target.astype(str) == POSITIVE_LABEL).astype(int).rename("default")


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sépare les colonnes catégorielles et numériques d'après leur dtype.

    Returns:
        ``(categorical_columns, numerical_columns)``
    """
    categorical = X.select_dtypes(include=["category", "object", "bool"]).columns.tolist()
    numerical = [c for c in X.columns if c not in categorical]
    return categorical, numerical


def build_preprocessor(categorical: list[str], numerical: list[str]) -> ColumnTransformer:
    """Construit un preprocessor *non ajusté* (one-hot pour les catégorielles).

    Les numériques passent telles quelles : les arbres XGBoost n'ont pas besoin
    de standardisation, et garder l'échelle d'origine rend les SHAP lisibles.
    ``handle_unknown="ignore"`` protège l'API contre des modalités inédites.
    """
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                categorical,
            ),
            ("num", "passthrough", numerical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def sanitize_feature_names(names: list[str] | np.ndarray) -> list[str]:
    """Rend les noms de features compatibles XGBoost / MLflow / JSON.

    Les modalités de credit-g contiennent ``<``, ``>=``, espaces, etc.
    """
    replacements = {"<=": "le", ">=": "ge", "<": "lt", ">": "gt", "=": "eq"}
    cleaned: list[str] = []
    for name in names:
        s = str(name)
        for old, new in replacements.items():
            s = s.replace(old, new)
        s = re.sub(r"[^0-9a-zA-Z_]+", "_", s).strip("_")
        cleaned.append(s)
    return cleaned


def train_val_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split stratifié train / validation (la validation n'est jamais vue au fit)."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_val, y_train, y_val
