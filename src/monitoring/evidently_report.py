"""Rapport HTML de dérive des SHAP values via Evidently (dépendance optionnelle).

Installer : ``pip install -r requirements-monitoring.txt``.

Deux API Evidently sont gérées :
    - >= 0.7 : ``evidently.Report`` + ``evidently.presets.DataDriftPreset``
    - 0.4.x  : ``evidently.report.Report`` + ``evidently.metric_preset.DataDriftPreset``

Le test de dérive est forcé à **PSI** avec le seuil 0.25, pour rester aligné
sur ``src/monitoring/psi.py``. Les valeurs peuvent néanmoins différer
légèrement : Evidently utilise son propre découpage en bins.

Sans Evidently, :func:`generate_drift_report` logge un warning et renvoie ``None``.
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pandas as pd

from src.monitoring.psi import PSI_DRIFT_THRESHOLD

logger = logging.getLogger(__name__)

DRIFT_REPORT_NAME = "drift_report.html"


def evidently_available() -> bool:
    """``True`` si le paquet ``evidently`` est importable."""
    return importlib.util.find_spec("evidently") is not None


def _report_v07(reference: pd.DataFrame, production: pd.DataFrame, output: Path) -> None:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset(method="psi", threshold=PSI_DRIFT_THRESHOLD)])
    snapshot = report.run(current_data=production, reference_data=reference)
    snapshot.save_html(str(output))


def _report_legacy(reference: pd.DataFrame, production: pd.DataFrame, output: Path) -> None:
    from evidently.metric_preset import DataDriftPreset  # type: ignore[import-not-found]
    from evidently.report import Report  # type: ignore[import-not-found]

    report = Report(
        metrics=[DataDriftPreset(stattest="psi", stattest_threshold=PSI_DRIFT_THRESHOLD)]
    )
    report.run(reference_data=reference, current_data=production)
    report.save_html(str(output))


def generate_drift_report(
    reference: pd.DataFrame, production: pd.DataFrame, output: Path
) -> Path | None:
    """Génère ``output`` (HTML) comparant les SHAP values de référence et de production.

    Args:
        reference: SHAP de référence, une colonne par feature.
        production: SHAP de production, mêmes colonnes.
        output: Chemin du fichier HTML.

    Returns:
        Le chemin du rapport, ou ``None`` si Evidently est absent ou a échoué
        (le monitoring PSI ne doit jamais tomber à cause du rapport).
    """
    if list(reference.columns) != list(production.columns):
        raise ValueError("reference et production doivent avoir les mêmes colonnes")
    if not evidently_available():
        logger.warning(
            "Evidently non installé : rapport HTML ignoré "
            "(pip install -r requirements-monitoring.txt)."
        )
        return None

    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            _report_v07(reference, production, output)
        except ImportError:
            _report_legacy(reference, production, output)
    except Exception:
        logger.exception("Échec de la génération du rapport Evidently")
        return None
    return output
