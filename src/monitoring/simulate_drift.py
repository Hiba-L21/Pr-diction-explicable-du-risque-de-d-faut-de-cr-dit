"""Génère un jeu de « production » simulé, avec une dérive contrôlée.

On part des features **déjà transformées** (one-hot, telles que vues par le
modèle) du jeu de validation tenu à l'écart (``holdout_features.npy``, jamais vu
au fit) puis on les perturbe :

- numériques   : bruit gaussien ``N(0, (intensité · σ_ref)²)``, borné à 0 si la
  colonne est positive en référence (durée, montant, âge...) ;
- catégorielles : avec une probabilité ``swap_rate``, la modalité d'une ligne est
  remplacée par une modalité tirée uniformément (le « 1 » est déplacé dans le
  groupe one-hot de la feature brute, la ligne reste donc un encodage valide).

Les SHAP values de production sont ensuite **recalculées** avec l'explainer du
bundle : c'est la distribution des explications qu'on monitore, pas celle
des features.

La référence est le jeu d'**entraînement** (``reference_shap.npy``, ~800 lignes) ;
avec ``--drift none`` la production est la validation non perturbée (~200 lignes) :
même population, autre échantillon, donc PSI faible (< 0.10) mais non nul — un
contrôle négatif réaliste. Les anciens artefacts sans ``holdout_features.npy``
retombent sur ``reference_features.npy`` (PSI exactement nul sans dérive).

Usage :
    python -m src.monitoring.simulate_drift --drift moderate
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from src.bundle import ModelBundle, load_bundle
from src.config import (
    ARTIFACTS_DIR,
    HOLDOUT_FEATURES_NAME,
    MODEL_BUNDLE_NAME,
    REFERENCE_FEATURES_NAME,
    REFERENCE_SHAP_NAME,
)
from src.predict import get_feature_specs, one_hot_to_raw_mapping

logger = logging.getLogger(__name__)

DriftLevel = Literal["none", "moderate", "severe"]
PRODUCTION_SHAP_NAME = "production_shap.npy"
PRODUCTION_FEATURES_NAME = "production_features.npy"


@dataclass(frozen=True)
class DriftConfig:
    """Intensité de la perturbation.

    Attributes:
        numeric_noise: Écart-type du bruit, en multiples de l'écart-type de référence.
        categorical_swap_rate: Probabilité de remplacer la modalité d'une feature.
    """

    numeric_noise: float = 0.0
    categorical_swap_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.numeric_noise < 0:
            raise ValueError("numeric_noise doit être ≥ 0")
        if not 0.0 <= self.categorical_swap_rate <= 1.0:
            raise ValueError("categorical_swap_rate doit être dans [0, 1]")


DRIFT_LEVELS: dict[DriftLevel, DriftConfig] = {
    "none": DriftConfig(numeric_noise=0.0, categorical_swap_rate=0.0),
    "moderate": DriftConfig(numeric_noise=0.3, categorical_swap_rate=0.08),
    "severe": DriftConfig(numeric_noise=1.5, categorical_swap_rate=0.6),
}


@dataclass(frozen=True)
class FeatureLayout:
    """Position des colonnes dans la matrice one-hot."""

    numeric: list[int]
    categorical_groups: dict[str, list[int]]  # feature brute -> indices one-hot


def feature_layout(bundle: ModelBundle) -> FeatureLayout:
    """Déduit du bundle quelles colonnes one-hot sont numériques / catégorielles."""
    kinds = {s.name: s.kind for s in get_feature_specs(bundle)}
    numeric: list[int] = []
    groups: dict[str, list[int]] = {}
    for j, raw in enumerate(one_hot_to_raw_mapping(bundle)):
        if kinds[raw] == "numerical":
            numeric.append(j)
        else:
            groups.setdefault(raw, []).append(j)
    return FeatureLayout(numeric=numeric, categorical_groups=groups)


def perturb_features(
    features: np.ndarray,
    layout: FeatureLayout,
    config: DriftConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Applique la dérive à une matrice one-hot ``(n, p)`` (copie, l'entrée est intacte)."""
    out = np.array(features, dtype=np.float64, copy=True)
    n = out.shape[0]

    if config.numeric_noise > 0 and layout.numeric:
        cols = np.asarray(layout.numeric)
        ref = out[:, cols]
        std = ref.std(axis=0)
        noisy = ref + rng.normal(0.0, 1.0, size=ref.shape) * (config.numeric_noise * std)
        non_negative = ref.min(axis=0) >= 0
        noisy[:, non_negative] = np.clip(noisy[:, non_negative], 0.0, None)
        # Colonnes entières en référence (durée en mois, nb de crédits, 1..4...) :
        # on reste entier et >= la valeur min observée, sinon on crée des valeurs
        # impossibles (2.13 crédits) au lieu d'une dérive réaliste.
        integer = np.all(np.mod(ref, 1.0) == 0.0, axis=0)
        noisy[:, integer] = np.maximum(np.round(noisy[:, integer]), ref.min(axis=0)[integer])
        out[:, cols] = noisy

    if config.categorical_swap_rate > 0:
        for idx in layout.categorical_groups.values():
            group = np.asarray(idx)
            rows = np.flatnonzero(rng.random(n) < config.categorical_swap_rate)
            if rows.size == 0:
                continue
            new_cat = rng.integers(0, group.size, size=rows.size)
            out[np.ix_(rows, group)] = 0.0
            out[rows, group[new_cat]] = 1.0
    return out


def compute_shap_on_features(bundle: ModelBundle, features: np.ndarray) -> np.ndarray:
    """SHAP values ``(n, p)`` d'une matrice déjà transformée (one-hot)."""
    return np.asarray(bundle.explainer.shap_values(features), dtype=np.float64)


def simulate_production(
    bundle: ModelBundle,
    base_features: np.ndarray,
    drift: DriftLevel | DriftConfig = "moderate",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturbe ``base_features`` (en pratique : la validation tenue à l'écart) et
    recalcule les SHAP values.

    Returns:
        ``(production_features, production_shap)``
    """
    config = DRIFT_LEVELS[drift] if isinstance(drift, str) else drift
    if base_features.shape[1] != len(bundle.feature_names):
        raise ValueError(
            f"base_features a {base_features.shape[1]} colonnes, le modèle en attend "
            f"{len(bundle.feature_names)} : artefacts de référence et bundle désynchronisés ?"
        )
    rng = np.random.default_rng(seed)
    production = perturb_features(base_features, feature_layout(bundle), config, rng)
    return production, compute_shap_on_features(bundle, production)


def load_reference(artifacts_dir: Path = ARTIFACTS_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Charge ``(reference_features, reference_shap)`` produits par ``src.train``."""
    paths = [artifacts_dir / REFERENCE_FEATURES_NAME, artifacts_dir / REFERENCE_SHAP_NAME]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Artefacts de référence absents : {missing}. Lancez `python -m src.train`."
        )
    return np.load(paths[0]), np.load(paths[1])


def load_production_base(
    artifacts_dir: Path = ARTIFACTS_DIR, fallback: np.ndarray | None = None
) -> np.ndarray:
    """Features de départ de la production simulée : ``holdout_features.npy``.

    Si le fichier est absent (artefacts antérieurs), renvoie ``fallback`` (les
    features de référence) avec un warning ; sans fallback -> ``FileNotFoundError``.
    """
    path = artifacts_dir / HOLDOUT_FEATURES_NAME
    if path.exists():
        return np.load(path)
    if fallback is None:
        raise FileNotFoundError(f"{path} absent. Lancez `python -m src.train`.")
    logger.warning(
        "%s absent : la production simulée part de la référence (PSI nul sans dérive). "
        "Relancez `python -m src.train` pour un contrôle négatif réaliste.",
        path.name,
    )
    return fallback


def save_production(
    production_features: np.ndarray, production_shap: np.ndarray, artifacts_dir: Path
) -> Path:
    """Sauvegarde ``production_shap.npy`` (et les features associées)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.save(artifacts_dir / PRODUCTION_FEATURES_NAME, production_features)
    path = artifacts_dir / PRODUCTION_SHAP_NAME
    np.save(path, production_shap)
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI : génère et sauvegarde ``artifacts/production_shap.npy``."""
    parser = argparse.ArgumentParser(description="Simulation d'un jeu de production dérivé")
    parser.add_argument("--drift", choices=list(DRIFT_LEVELS), default="moderate")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    bundle = load_bundle(args.artifacts_dir / MODEL_BUNDLE_NAME)
    ref_features, _ = load_reference(args.artifacts_dir)
    base = load_production_base(args.artifacts_dir, fallback=ref_features)
    prod_features, prod_shap = simulate_production(bundle, base, args.drift, args.seed)
    path = save_production(prod_features, prod_shap, args.artifacts_dir)
    print(f"Production simulée ({args.drift}) : {prod_shap.shape} -> {path}")


if __name__ == "__main__":
    main()
