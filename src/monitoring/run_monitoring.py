"""Monitoring de la dérive des explications SHAP (référence vs production simulée).

Étapes :
    1. Charge le bundle, ``reference_features.npy`` / ``reference_shap.npy`` (jeu
       d'entraînement) et ``holdout_features.npy`` (validation, jamais vue au fit).
    2. Vérifie que la référence est cohérente avec le bundle (sinon : faux positifs).
    3. Génère un jeu de production simulé à partir de la validation
       (``--drift none|moderate|severe``) ; ``none`` donne un PSI faible mais non nul.
    4. Calcule le PSI par feature SHAP et affiche un tableau.
    5. Écrit ``psi_report.json`` et, si Evidently est installé, ``drift_report.html``.

Par défaut, les SHAP one-hot sont **agrégées par feature brute** (20 colonnes
lisibles comme ``checking_status``) ; ``--level one-hot`` monitore les 61
colonnes du modèle.

Codes de sortie (pour la CI) :
    0 = aucune feature en dérive (stable ou warning)
    1 = au moins une feature en dérive (PSI > 0.25)
    2 = artefacts absents ou référence incohérente avec le bundle

Usage :
    python -m src.monitoring.run_monitoring --drift severe
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.bundle import ModelBundle, load_bundle
from src.config import ARTIFACTS_DIR, MODEL_BUNDLE_NAME
from src.monitoring.evidently_report import DRIFT_REPORT_NAME, generate_drift_report
from src.monitoring.psi import DriftSummary, shap_drift_summary
from src.monitoring.simulate_drift import (
    DRIFT_LEVELS,
    compute_shap_on_features,
    load_production_base,
    load_reference,
    save_production,
    simulate_production,
)
from src.predict import aggregate_shap_by_raw_feature, one_hot_to_raw_mapping

logger = logging.getLogger(__name__)

Level = Literal["raw", "one-hot"]
PSI_REPORT_NAME = "psi_report.json"
REFERENCE_TOLERANCE = 1e-4
STATUS_STYLE = {"stable": "green", "warning": "yellow", "drift": "bold red"}

EXIT_OK, EXIT_DRIFT, EXIT_ERROR = 0, 1, 2


def to_level(
    bundle: ModelBundle, shap_values: np.ndarray, level: Level
) -> tuple[np.ndarray, list[str]]:
    """Ramène une matrice SHAP one-hot au niveau de monitoring demandé."""
    if level == "one-hot":
        return shap_values, list(bundle.feature_names)
    raw = aggregate_shap_by_raw_feature(
        shap_values, one_hot_to_raw_mapping(bundle), bundle.raw_feature_columns
    )
    return raw.to_numpy(), list(raw.columns)


def reference_mismatch(
    bundle: ModelBundle, reference_features: np.ndarray, reference_shap: np.ndarray
) -> float:
    """Écart max entre la référence stockée et les SHAP recalculées par le bundle.

    Un écart > 0 signifie que le bundle a été ré-entraîné sans régénérer la
    référence : tout le PSI serait alors un artefact (faux positifs).
    """
    if reference_shap.shape != (reference_features.shape[0], len(bundle.feature_names)):
        return float("inf")
    recomputed = compute_shap_on_features(bundle, reference_features)
    return float(np.max(np.abs(recomputed - reference_shap)))


def render_table(summary: DriftSummary, title: str, console: Console) -> None:
    """Affiche feature / PSI / statut, trié par PSI décroissant."""
    table = Table(title=title)
    table.add_column("Feature SHAP")
    table.add_column("PSI", justify="right")
    table.add_column("Statut")
    for name, info in summary["features"].items():
        style = STATUS_STYLE[info["status"]]
        table.add_row(name, f"{info['psi']:.4f}", f"[{style}]{info['status']}[/{style}]")
    console.print(table)
    style = STATUS_STYLE[summary["status"]]
    console.print(
        f"Statut global : [{style}]{summary['status'].upper()}[/{style}] — "
        f"PSI max = {summary['max_psi']:.4f} ({summary['max_psi_feature']}), "
        f"{summary['n_drift']} en dérive, {summary['n_warning']} en warning"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monitoring PSI des SHAP values")
    parser.add_argument("--drift", choices=list(DRIFT_LEVELS), default="moderate")
    parser.add_argument("--level", choices=["raw", "one-hot"], default="raw")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--no-report", action="store_true", help="Ne pas générer le HTML")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, console: Console | None = None) -> int:
    """Point d'entrée ; renvoie le code de sortie."""
    args = parse_args(argv)
    console = console or Console()
    artifacts: Path = args.artifacts_dir

    try:
        bundle = load_bundle(artifacts / MODEL_BUNDLE_NAME)
        ref_features, ref_shap = load_reference(artifacts)
    except FileNotFoundError as exc:
        console.print(f"[bold red]Erreur :[/] {exc}")
        return EXIT_ERROR

    mismatch = reference_mismatch(bundle, ref_features, ref_shap)
    if mismatch > REFERENCE_TOLERANCE:
        console.print(
            f"[bold red]Référence incohérente avec le bundle[/] (écart SHAP max = {mismatch:.2e})."
            " Relancez `python -m src.train` pour régénérer bundle et référence ensemble."
        )
        return EXIT_ERROR

    base_features = load_production_base(artifacts, fallback=ref_features)
    prod_features, prod_shap = simulate_production(bundle, base_features, args.drift, args.seed)
    save_production(prod_features, prod_shap, artifacts)

    ref_lvl, names = to_level(bundle, ref_shap, args.level)
    prod_lvl, _ = to_level(bundle, prod_shap, args.level)
    summary = shap_drift_summary(ref_lvl, prod_lvl, names, bins=args.bins)

    render_table(
        summary,
        f"Dérive des SHAP values — drift={args.drift}, niveau={args.level}, "
        f"n_ref={len(ref_lvl)}, n_prod={len(prod_lvl)}",
        console,
    )

    report = {"drift_level": args.drift, "level": args.level, "bins": args.bins, **summary}
    (artifacts / PSI_REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.no_report:
        html = generate_drift_report(
            pd.DataFrame(ref_lvl, columns=names),
            pd.DataFrame(prod_lvl, columns=names),
            artifacts / DRIFT_REPORT_NAME,
        )
        if html is not None:
            console.print(f"Rapport Evidently : {html}")

    return EXIT_DRIFT if summary["n_drift"] > 0 else EXIT_OK


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
