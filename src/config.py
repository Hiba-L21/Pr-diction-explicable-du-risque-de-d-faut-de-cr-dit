"""Configuration centralisée du projet (chemins, hyperparamètres, constantes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
DATA_DIR: Path = PROJECT_ROOT / "data"
MLRUNS_DIR: Path = PROJECT_ROOT / "mlruns"

TARGET_COLUMN: str = "class"
POSITIVE_LABEL: str = "bad"  # défaut de crédit = classe positive (1)

MODEL_BUNDLE_NAME: str = "bundle.pkl"
REFERENCE_SHAP_NAME: str = "reference_shap.npy"
REFERENCE_FEATURES_NAME: str = "reference_features.npy"
# Features (one-hot) du jeu tenu à l'écart : base de la production simulée
HOLDOUT_FEATURES_NAME: str = "holdout_features.npy"
FEATURE_NAMES_NAME: str = "feature_names.json"


def default_xgb_params() -> dict[str, Any]:
    """Hyperparamètres XGBoost par défaut (raisonnables pour ~1000 lignes)."""
    return {
        "n_estimators": 300,
        # 3 plutôt que 4 : meilleure AUC CV sur credit-g (0.7924 vs 0.7902, 5 folds,
        # seed 42 ; 0.7816 vs 0.7800 en moyenne sur 5 seeds de CV)
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1.0,
        # German Credit : 70 % good / 30 % bad -> rééquilibrage léger
        "scale_pos_weight": 7.0 / 3.0,
        "eval_metric": "auc",
        "tree_method": "hist",
    }


@dataclass
class TrainConfig:
    """Paramètres d'une exécution d'entraînement."""

    random_state: int = 42
    test_size: float = 0.2
    n_splits: int = 5
    decision_threshold: float = 0.5
    xgb_params: dict[str, Any] = field(default_factory=default_xgb_params)
    experiment_name: str = "credit-default-xai"
    tracking_uri: str = field(default_factory=lambda: MLRUNS_DIR.as_uri())
    artifacts_dir: Path = ARTIFACTS_DIR
    data_home: Path = DATA_DIR
    registered_model_name: str | None = None
