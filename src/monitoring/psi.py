"""Population Stability Index (PSI) appliqué aux SHAP values.

    PSI = Σ_bins (p_prod − p_ref) · ln(p_prod / p_ref)

Les bins sont les quantiles du jeu de **référence** (convention standard) :
chaque bin contient ~1/bins des observations de référence. Les bornes
extrêmes sont ouvertes (−∞, +∞) pour que les valeurs de production hors du
support de référence soient comptées et non perdues.

Seuils usuels (industrie du crédit) :
    PSI < 0.10         -> stable
    0.10 ≤ PSI ≤ 0.25  -> warning (à surveiller)
    PSI > 0.25         -> drift (dérive significative)
"""

from __future__ import annotations

from typing import Literal, TypedDict

import numpy as np

DriftStatus = Literal["stable", "warning", "drift"]

PSI_WARNING_THRESHOLD: float = 0.10
PSI_DRIFT_THRESHOLD: float = 0.25
EPSILON: float = 1e-4  # plancher des proportions : évite ln(0) et la division par 0


class FeaturePsi(TypedDict):
    psi: float
    status: DriftStatus


class DriftSummary(TypedDict):
    status: DriftStatus
    max_psi: float
    max_psi_feature: str | None
    n_drift: int
    n_warning: int
    features: dict[str, FeaturePsi]


def psi_status(psi: float) -> DriftStatus:
    """Statut associé à une valeur de PSI selon les seuils standards."""
    if psi > PSI_DRIFT_THRESHOLD:
        return "drift"
    if psi >= PSI_WARNING_THRESHOLD:
        return "warning"
    return "stable"


def _quantile_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Bornes intérieures des bins (quantiles de la référence, dédoublonnés).

    Les SHAP values d'une colonne peu utilisée ont beaucoup d'ex-aequo : les
    quantiles dupliqués sont fusionnés (moins de bins effectifs, jamais de bin vide
    côté référence par construction).
    """
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    return np.unique(np.quantile(reference, quantiles))


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Proportion des valeurs dans chaque bin ``]-inf, e0], ]e0, e1], ..., ]ek, +inf[``."""
    idx = np.searchsorted(edges, values, side="left")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(np.float64)
    return np.clip(counts / counts.sum(), EPSILON, None)


def compute_psi(reference: np.ndarray, production: np.ndarray, bins: int = 10) -> float:
    """PSI entre deux échantillons 1-D.

    Args:
        reference: Distribution de référence (définit les bins).
        production: Distribution observée en production.
        bins: Nombre de bins (quantiles de la référence).

    Returns:
        PSI ≥ 0 (0 = distributions identiques au sens des bins).

    Raises:
        ValueError: entrées vides, non 1-D, non finies, ou ``bins < 2``.
    """
    reference = np.asarray(reference, dtype=np.float64)
    production = np.asarray(production, dtype=np.float64)
    if bins < 2:
        raise ValueError("bins doit être ≥ 2")
    for name, arr in (("reference", reference), ("production", production)):
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError(f"{name} doit être un tableau 1-D non vide (shape={arr.shape})")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contient des NaN ou des infinis")

    edges = _quantile_edges(reference, bins)
    p_ref = _proportions(reference, edges)
    p_prod = _proportions(production, edges)
    return float(np.sum((p_prod - p_ref) * np.log(p_prod / p_ref)))


def compute_shap_psi(
    reference_shap: np.ndarray,
    production_shap: np.ndarray,
    feature_names: list[str],
    bins: int = 10,
) -> dict[str, float]:
    """PSI colonne par colonne entre deux matrices SHAP ``(n_samples, n_features)``.

    Le nombre de lignes peut différer entre référence et production ; le
    nombre de colonnes doit correspondre à ``feature_names``.
    """
    reference_shap = np.asarray(reference_shap)
    production_shap = np.asarray(production_shap)
    if reference_shap.ndim != 2 or production_shap.ndim != 2:
        raise ValueError("Les matrices SHAP doivent être 2-D (n_samples, n_features)")
    n_features = len(feature_names)
    if reference_shap.shape[1] != n_features or production_shap.shape[1] != n_features:
        raise ValueError(
            f"Colonnes incohérentes : ref={reference_shap.shape[1]}, "
            f"prod={production_shap.shape[1]}, noms={n_features}"
        )
    return {
        name: compute_psi(reference_shap[:, j], production_shap[:, j], bins)
        for j, name in enumerate(feature_names)
    }


def summarize_drift(psi_by_feature: dict[str, float]) -> DriftSummary:
    """Statut global = statut de la feature au PSI maximal.

    Returns:
        ``{"status", "max_psi", "max_psi_feature", "n_drift", "n_warning", "features"}``
        où ``features[name] = {"psi": float, "status": ...}``, trié par PSI décroissant.
    """
    ranked = sorted(psi_by_feature.items(), key=lambda kv: kv[1], reverse=True)
    features: dict[str, FeaturePsi] = {
        name: {"psi": float(psi), "status": psi_status(psi)} for name, psi in ranked
    }
    max_feature, max_psi = ranked[0] if ranked else (None, 0.0)
    statuses = [f["status"] for f in features.values()]
    return {
        "status": psi_status(max_psi),
        "max_psi": float(max_psi),
        "max_psi_feature": max_feature,
        "n_drift": statuses.count("drift"),
        "n_warning": statuses.count("warning"),
        "features": features,
    }


def shap_drift_summary(
    reference_shap: np.ndarray,
    production_shap: np.ndarray,
    feature_names: list[str],
    bins: int = 10,
) -> DriftSummary:
    """Raccourci : :func:`compute_shap_psi` puis :func:`summarize_drift`."""
    return summarize_drift(compute_shap_psi(reference_shap, production_shap, feature_names, bins))
