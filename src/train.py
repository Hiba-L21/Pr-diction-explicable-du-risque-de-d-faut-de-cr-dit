"""Entraînement XGBoost + explications SHAP + tracking MLflow.

Pipeline :
    1. Chargement du German Credit Dataset (OpenML ``credit-g``).
    2. Split stratifié train / validation (la validation est tenue à l'écart).
    3. Validation croisée stratifiée sur le train : preprocessing + modèle dans
       un même ``Pipeline`` -> le one-hot est ré-ajusté dans chaque fold (pas de leakage).
    4. Fit final sur tout le train, évaluation sur la validation.
    5. SHAP ``TreeExplainer`` sur la validation, importance globale, summary plots.
    6. Logging MLflow (params, métriques, plots, modèle, bundle modèle + explainer).
    7. Référence monitoring : SHAP du **train** (``reference_shap.npy``) et features
       de la validation (``holdout_features.npy``), base de la production simulée.

Usage :
    python -m src.train
    python -m src.train --n-estimators 500 --max-depth 3
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.bundle import ModelBundle, save_bundle
from src.config import (
    FEATURE_NAMES_NAME,
    HOLDOUT_FEATURES_NAME,
    MODEL_BUNDLE_NAME,
    REFERENCE_FEATURES_NAME,
    REFERENCE_SHAP_NAME,
    TrainConfig,
)
from src.data import (
    build_preprocessor,
    load_german_credit,
    sanitize_feature_names,
    split_feature_types,
    train_val_split,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Structures de données
# --------------------------------------------------------------------------- #
@dataclass
class ShapResult:
    """Sortie du calcul SHAP sur un jeu de données transformé."""

    explainer: shap.TreeExplainer
    values: np.ndarray  # (n_samples, n_features), espace log-odds
    expected_value: float
    features: pd.DataFrame  # données transformées (one-hot), colonnes nommées


@dataclass
class TrainResult:
    """Résumé d'une exécution d'entraînement (utile pour les tests)."""

    run_id: str
    cv_metrics: dict[str, float]
    val_metrics: dict[str, float]
    shap_importance: pd.Series
    bundle_path: Path
    reference_shap_path: Path


# --------------------------------------------------------------------------- #
# Modèle
# --------------------------------------------------------------------------- #
def build_pipeline(
    categorical: list[str],
    numerical: list[str],
    xgb_params: dict[str, Any],
    random_state: int = 42,
) -> Pipeline:
    """Assemble preprocessing + XGBoost dans un ``Pipeline`` non ajusté."""
    model = XGBClassifier(**xgb_params, random_state=random_state, n_jobs=-1)
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(categorical, numerical)),
            ("model", model),
        ]
    )


def cross_validate_pipeline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Validation croisée stratifiée (AUC, F1) sur le jeu d'entraînement.

    Le pipeline complet est cloné et ré-ajusté à chaque fold : l'encodeur
    one-hot ne voit jamais le fold de test.

    Returns:
        ``{"cv_auc_mean", "cv_auc_std", "cv_f1_mean", "cv_f1_std"}``
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring={"auc": "roc_auc", "f1": "f1"})
    return {
        "cv_auc_mean": float(np.mean(scores["test_auc"])),
        "cv_auc_std": float(np.std(scores["test_auc"])),
        "cv_f1_mean": float(np.mean(scores["test_f1"])),
        "cv_f1_std": float(np.std(scores["test_f1"])),
    }


def evaluate(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.5,
    prefix: str = "val",
) -> dict[str, float]:
    """Calcule AUC, F1, précision, rappel et accuracy d'un pipeline ajusté."""
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        f"{prefix}_auc": float(roc_auc_score(y, proba)),
        f"{prefix}_f1": float(f1_score(y, pred)),
        f"{prefix}_precision": float(precision_score(y, pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y, pred)),
        f"{prefix}_accuracy": float(accuracy_score(y, pred)),
    }


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def get_feature_names(pipeline: Pipeline) -> list[str]:
    """Noms (nettoyés) des features après one-hot, dans l'ordre du modèle."""
    raw = pipeline.named_steps["preprocessor"].get_feature_names_out()
    return sanitize_feature_names(raw)


def transform_features(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Applique le preprocessor ajusté et renvoie un DataFrame nommé."""
    matrix = pipeline.named_steps["preprocessor"].transform(X)
    return pd.DataFrame(
        np.asarray(matrix, dtype=np.float64), columns=get_feature_names(pipeline), index=X.index
    )


def compute_shap_values(pipeline: Pipeline, X: pd.DataFrame) -> ShapResult:
    """Calcule les SHAP values (TreeExplainer, espace log-odds) d'un pipeline ajusté.

    Pour une classification binaire XGBoost, ``shap_values`` renvoie une
    matrice ``(n_samples, n_features)`` : contribution de chaque feature à
    la marge (log-odds) de la classe positive (défaut).
    """
    features = transform_features(pipeline, X)
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    values = np.asarray(explainer.shap_values(features), dtype=np.float64)
    expected = float(np.ravel(explainer.expected_value)[0])
    return ShapResult(
        explainer=explainer, values=values, expected_value=expected, features=features
    )


def shap_additivity_error(pipeline: Pipeline, shap_result: ShapResult) -> float:
    """Erreur max |base + Σ SHAP − marge du modèle| (propriété d'additivité).

    Doit être ~0 (< 1e-3) : sert de garde-fou à l'entraînement et dans les tests.
    """
    margin = pipeline.named_steps["model"].predict(
        shap_result.features.to_numpy(), output_margin=True
    )
    reconstructed = shap_result.expected_value + shap_result.values.sum(axis=1)
    return float(np.max(np.abs(reconstructed - margin)))


def global_shap_importance(shap_values: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Importance globale = moyenne des |SHAP| par feature, triée décroissante."""
    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"{shap_values.shape[1]} colonnes SHAP pour {len(feature_names)} noms de features"
        )
    importance = np.abs(shap_values).mean(axis=0)
    return pd.Series(importance, index=feature_names, name="mean_abs_shap").sort_values(
        ascending=False
    )


def save_shap_plots(shap_result: ShapResult, output_dir: Path, max_display: int = 20) -> list[Path]:
    """Sauvegarde le summary plot (beeswarm) et le bar plot d'importance globale."""
    plt.switch_backend("Agg")  # backend sans affichage (CI / serveur)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for plot_type, filename in (("dot", "shap_summary.png"), ("bar", "shap_importance_bar.png")):
        shap.summary_plot(
            shap_result.values,
            shap_result.features,
            plot_type=plot_type,
            max_display=max_display,
            show=False,
        )
        path = output_dir / filename
        plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------- #
# Persistance
# --------------------------------------------------------------------------- #
def save_reference_data(
    reference: ShapResult,
    feature_names: list[str],
    output_dir: Path,
    holdout_features: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Sauvegarde les données de référence pour le monitoring PSI.

    - ``reference_shap.npy``     : SHAP values du jeu d'entraînement (référence)
    - ``reference_features.npy`` : features transformées correspondantes
    - ``holdout_features.npy``   : features transformées de la validation, jamais vues
      au fit : base de la production simulée (sans dérive, PSI faible mais non nul)
    - ``feature_names.json``     : ordre des colonnes
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "shap": output_dir / REFERENCE_SHAP_NAME,
        "features": output_dir / REFERENCE_FEATURES_NAME,
        "names": output_dir / FEATURE_NAMES_NAME,
    }
    np.save(paths["shap"], reference.values)
    np.save(paths["features"], reference.features.to_numpy())
    if holdout_features is not None:
        paths["holdout"] = output_dir / HOLDOUT_FEATURES_NAME
        np.save(paths["holdout"], holdout_features.to_numpy())
    paths["names"].write_text(json.dumps(feature_names, indent=2), encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_training(
    config: TrainConfig,
    data: tuple[pd.DataFrame, pd.Series] | None = None,
) -> TrainResult:
    """Exécute l'entraînement complet et logge tout dans MLflow.

    Args:
        config: Paramètres de l'exécution.
        data: ``(X, y)`` optionnels — permet aux tests d'injecter un petit
            dataset sans accès réseau. Par défaut : German Credit (OpenML).
    """
    X, y = data if data is not None else load_german_credit(config.data_home)
    X_train, X_val, y_train, y_val = train_val_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )
    categorical, numerical = split_feature_types(X_train)
    logger.info("Train: %d lignes | Val: %d lignes", len(X_train), len(X_val))

    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    with mlflow.start_run() as run:
        # ---- Paramètres ------------------------------------------------------
        mlflow.log_params({f"xgb_{k}": v for k, v in config.xgb_params.items()})
        mlflow.log_params(
            {
                "random_state": config.random_state,
                "test_size": config.test_size,
                "n_splits": config.n_splits,
                "decision_threshold": config.decision_threshold,
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_categorical": len(categorical),
                "n_numerical": len(numerical),
            }
        )

        # ---- Validation croisée ---------------------------------------------
        pipeline = build_pipeline(categorical, numerical, config.xgb_params, config.random_state)
        cv_metrics = cross_validate_pipeline(
            pipeline, X_train, y_train, config.n_splits, config.random_state
        )
        mlflow.log_metrics(cv_metrics)
        logger.info("CV: %s", cv_metrics)

        # ---- Fit final + évaluation -----------------------------------------
        pipeline.fit(X_train, y_train)
        val_metrics = evaluate(pipeline, X_val, y_val, config.decision_threshold)
        mlflow.log_metrics(val_metrics)
        logger.info("Validation: %s", val_metrics)

        # ---- SHAP ------------------------------------------------------------
        shap_result = compute_shap_values(pipeline, X_val)
        feature_names = list(shap_result.features.columns)
        additivity_err = shap_additivity_error(pipeline, shap_result)
        mlflow.log_metric("shap_additivity_max_err", additivity_err)
        if additivity_err > 1e-3:
            logger.warning("Additivité SHAP violée (err=%.2e)", additivity_err)

        importance = global_shap_importance(shap_result.values, feature_names)
        mlflow.log_metrics(
            {f"shap_imp_{name}": float(v) for name, v in importance.head(10).items()}
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for plot_path in save_shap_plots(shap_result, tmp_dir):
                mlflow.log_artifact(str(plot_path), artifact_path="shap")
            imp_path = tmp_dir / "shap_global_importance.csv"
            importance.to_csv(imp_path, header=True)
            mlflow.log_artifact(str(imp_path), artifact_path="shap")

        # ---- Modèle + explainer ---------------------------------------------
        bundle = ModelBundle(
            pipeline=pipeline,
            explainer=shap_result.explainer,
            feature_names=feature_names,
            raw_feature_columns=list(X_train.columns),
            expected_value=shap_result.expected_value,
            decision_threshold=config.decision_threshold,
            model_version=run.info.run_id,
        )
        bundle_path = save_bundle(bundle, config.artifacts_dir / MODEL_BUNDLE_NAME)
        mlflow.log_artifact(str(bundle_path), artifact_path="model_bundle")

        signature = infer_signature(X_val, pipeline.predict_proba(X_val)[:, 1])
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_val.head(3),
            registered_model_name=config.registered_model_name,
        )

        # ---- Référence monitoring -------------------------------------------
        # Référence = SHAP sur tout le train (plus d'observations -> bins de PSI
        # plus stables) ; la validation, jamais vue au fit, sert de production.
        reference = compute_shap_values(pipeline, X_train)
        mlflow.log_param("n_reference", len(X_train))
        ref_paths = save_reference_data(
            reference, feature_names, config.artifacts_dir, holdout_features=shap_result.features
        )
        for p in ref_paths.values():
            mlflow.log_artifact(str(p), artifact_path="reference")

        mlflow.set_tags({"model_type": "xgboost", "explainer": "shap.TreeExplainer"})

        return TrainResult(
            run_id=run.info.run_id,
            cv_metrics=cv_metrics,
            val_metrics=val_metrics,
            shap_importance=importance,
            bundle_path=bundle_path,
            reference_shap_path=ref_paths["shap"],
        )


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Construit un :class:`TrainConfig` à partir de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraînement XGBoost + SHAP + MLflow")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--experiment-name", type=str, default="credit-default-xai")
    parser.add_argument(
        "--register-model",
        type=str,
        default=None,
        help="Nom du modèle dans le MLflow Model Registry",
    )
    args = parser.parse_args(argv)

    config = TrainConfig(
        random_state=args.random_state,
        test_size=args.test_size,
        n_splits=args.n_splits,
        decision_threshold=args.threshold,
        experiment_name=args.experiment_name,
        registered_model_name=args.register_model,
    )
    overrides = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
    }
    config.xgb_params.update({k: v for k, v in overrides.items() if v is not None})
    return config


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = run_training(parse_args(argv))
    print(f"\nRun MLflow       : {result.run_id}")
    print(
        f"CV AUC           : {result.cv_metrics['cv_auc_mean']:.4f} "
        f"± {result.cv_metrics['cv_auc_std']:.4f}"
    )
    print(f"Validation AUC   : {result.val_metrics['val_auc']:.4f}")
    print(f"Validation F1    : {result.val_metrics['val_f1']:.4f}")
    print(f"Bundle           : {result.bundle_path}")
    print(f"Reference SHAP   : {result.reference_shap_path}")
    print("\nTop 5 features (mean |SHAP|) :")
    print(result.shap_importance.head(5).to_string())


if __name__ == "__main__":
    main()
