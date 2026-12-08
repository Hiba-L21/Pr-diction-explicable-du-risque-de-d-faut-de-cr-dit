"""Tests du monitoring de dérive SHAP (``src/monitoring``).

Aucun accès réseau, MLflow ou ``artifacts/`` : tableaux NumPy synthétiques et
bundle construit en mémoire (``conftest.bundle``) ; les tests de bout en bout
écrivent leurs artefacts dans ``tmp_path``.
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest
from rich.console import Console

from src.bundle import save_bundle
from src.config import REFERENCE_FEATURES_NAME, REFERENCE_SHAP_NAME
from src.monitoring import evidently_report
from src.monitoring.psi import (
    compute_psi,
    compute_shap_psi,
    psi_status,
    shap_drift_summary,
    summarize_drift,
)
from src.monitoring.run_monitoring import EXIT_DRIFT, EXIT_ERROR, EXIT_OK, main, to_level
from src.monitoring.simulate_drift import (
    DRIFT_LEVELS,
    DriftConfig,
    compute_shap_on_features,
    feature_layout,
    perturb_features,
    simulate_production,
)

RNG_SEED = 123


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(RNG_SEED)


# =========================================================== compute_psi ===
def test_psi_zero_when_identical(rng) -> None:
    a = rng.normal(size=1000)
    assert compute_psi(a, a) == pytest.approx(0.0, abs=1e-12)
    assert compute_psi(a, a.copy()[::-1]) == pytest.approx(0.0, abs=1e-12)  # ordre indifférent


def test_psi_zero_for_identical_discrete_values() -> None:
    """SHAP d'une colonne one-hot : peu de valeurs distinctes, beaucoup d'ex-aequo."""
    a = np.repeat([-0.3, 0.0, 0.2], [50, 400, 50])
    assert compute_psi(a, a) == pytest.approx(0.0, abs=1e-12)


def test_psi_increases_with_drift_intensity(rng) -> None:
    reference = rng.normal(size=5000)
    noise = rng.normal(size=5000)
    psis = [compute_psi(reference, noise + shift) for shift in (0.0, 0.25, 0.5, 1.0, 2.0)]
    assert all(b > a for a, b in zip(psis, psis[1:], strict=False)), psis
    assert psis[0] < 0.1  # même loi, échantillon différent -> stable
    assert psis[-1] > 0.25  # décalage de 2σ -> dérive


def test_psi_quasi_symmetric(rng) -> None:
    a = rng.normal(0.0, 1.0, size=5000)
    b = rng.normal(0.3, 1.2, size=5000)
    ab, ba = compute_psi(a, b), compute_psi(b, a)
    # Le PSI est symétrique à bins fixés ; ici les bins dépendent de la référence,
    # d'où un écart faible mais non nul.
    assert ab == pytest.approx(ba, rel=0.15)


def test_psi_is_non_negative(rng) -> None:
    for _ in range(20):
        a, b = rng.normal(size=300), rng.standard_t(3, size=300)
        assert compute_psi(a, b) >= 0.0


def test_psi_detects_values_outside_reference_support(rng) -> None:
    """Les bornes extrêmes sont ouvertes : rien n'est perdu hors du support."""
    reference = rng.uniform(0, 1, size=1000)
    assert compute_psi(reference, reference + 10.0) > 0.25


def test_psi_constant_reference_does_not_crash() -> None:
    """Feature jamais utilisée par le modèle : SHAP toujours nulle."""
    zeros = np.zeros(200)
    assert compute_psi(zeros, zeros) == pytest.approx(0.0)
    assert compute_psi(zeros, np.ones(200)) > 0.25


@pytest.mark.parametrize(
    ("reference", "production", "bins"),
    [
        (np.array([]), np.ones(5), 10),
        (np.ones((3, 2)), np.ones(5), 10),
        (np.array([1.0, np.nan]), np.ones(5), 10),
        (np.ones(5), np.array([np.inf]), 10),
        (np.ones(5), np.ones(5), 1),
    ],
)
def test_psi_rejects_invalid_inputs(reference, production, bins) -> None:
    with pytest.raises(ValueError):
        compute_psi(reference, production, bins)


@pytest.mark.parametrize(
    ("psi", "status"),
    [(0.0, "stable"), (0.0999, "stable"), (0.1, "warning"), (0.25, "warning"), (0.2501, "drift")],
)
def test_psi_status_thresholds(psi: float, status: str) -> None:
    assert psi_status(psi) == status


# ====================================================== compute_shap_psi ===
def test_shap_psi_one_entry_per_feature(rng) -> None:
    names = [f"f{i}" for i in range(7)]
    ref, prod = rng.normal(size=(300, 7)), rng.normal(size=(150, 7))  # n différents : OK
    result = compute_shap_psi(ref, prod, names)
    assert list(result) == names
    assert all(isinstance(v, float) and v >= 0 for v in result.values())


def test_shap_psi_only_drifted_column_moves(rng) -> None:
    ref = rng.normal(size=(2000, 3))
    prod = rng.normal(size=(2000, 3))
    prod[:, 1] += 1.5
    result = compute_shap_psi(ref, prod, ["a", "b", "c"])
    assert result["b"] > 0.25
    assert result["a"] < 0.1 and result["c"] < 0.1


@pytest.mark.parametrize(
    ("ref_shape", "prod_shape", "n_names"),
    [((10, 3), (10, 4), 3), ((10, 3), (10, 3), 2), ((10,), (10,), 1)],
)
def test_shap_psi_rejects_shape_mismatch(ref_shape, prod_shape, n_names) -> None:
    with pytest.raises(ValueError):
        compute_shap_psi(
            np.zeros(ref_shape), np.zeros(prod_shape), [f"f{i}" for i in range(n_names)]
        )


# ================================================================ statut ===
def test_global_status_reflects_max_psi_feature() -> None:
    summary = summarize_drift({"a": 0.02, "b": 0.31, "c": 0.15})
    assert summary["status"] == "drift"
    assert summary["max_psi"] == pytest.approx(0.31)
    assert summary["max_psi_feature"] == "b"
    assert summary["n_drift"] == 1 and summary["n_warning"] == 1
    assert list(summary["features"]) == ["b", "c", "a"]  # trié par PSI décroissant
    assert summary["features"]["c"] == {"psi": 0.15, "status": "warning"}


@pytest.mark.parametrize(
    ("psis", "expected"),
    [
        ({"a": 0.01, "b": 0.05}, "stable"),
        ({"a": 0.01, "b": 0.12}, "warning"),
        ({"a": 0.26, "b": 0.12}, "drift"),
    ],
)
def test_global_status_matches_max(psis: dict[str, float], expected: str) -> None:
    summary = summarize_drift(psis)
    assert summary["status"] == expected == psi_status(max(psis.values()))


def test_shap_drift_summary_end_to_end(rng) -> None:
    ref = rng.normal(size=(1000, 2))
    summary = shap_drift_summary(ref, ref, ["x", "y"])
    assert summary["status"] == "stable" and summary["max_psi"] == pytest.approx(0.0)


# ============================================================ simulation ===
@pytest.fixture()
def reference_features(bundle, synthetic_credit) -> np.ndarray:
    """Features one-hot de référence, comme ``reference_features.npy``."""
    X = synthetic_credit[0].tail(150)
    return np.asarray(bundle.pipeline.named_steps["preprocessor"].transform(X), dtype=float)


def test_feature_layout(bundle) -> None:
    layout = feature_layout(bundle)
    assert set(layout.categorical_groups) == {"checking_status", "purpose"}
    assert len(layout.categorical_groups["checking_status"]) == 4
    assert len(layout.numeric) == 2


def test_no_alert_without_drift(bundle, credit_split) -> None:
    """Contrôle négatif réaliste : référence = SHAP du train (800), production = test
    jamais vu (200) sans perturbation. Même population mais autre échantillon :
    PSI moyen faible (< 0.10), aucune feature en dérive, et chaque PSI strictement
    positif (pas un zéro artificiel). Une feature isolée peut passer en « warning »
    par simple bruit d'échantillonnage (sur credit-g réel : age ≈ 0.12)."""
    X_train, X_test, _, _ = credit_split
    preprocessor = bundle.pipeline.named_steps["preprocessor"]
    train_features = np.asarray(preprocessor.transform(X_train), dtype=float)
    test_features = np.asarray(preprocessor.transform(X_test), dtype=float)
    ref_shap = compute_shap_on_features(bundle, train_features)

    prod_features, prod_shap = simulate_production(bundle, test_features, "none")
    np.testing.assert_array_equal(prod_features, test_features)  # "none" = aucune perturbation
    assert (len(ref_shap), len(prod_shap)) == (800, 200)

    ref_raw, names = to_level(bundle, ref_shap, "raw")
    prod_raw, _ = to_level(bundle, prod_shap, "raw")
    summary = shap_drift_summary(ref_raw, prod_raw, names)
    psis = [info["psi"] for info in summary["features"].values()]
    assert summary["n_drift"] == 0 and summary["status"] != "drift"  # pas d'alerte
    assert all(psi > 0.0 for psi in psis), psis  # pas de zéro exact
    assert 0.0 < float(np.mean(psis)) < 0.10, psis


def test_perturbation_keeps_valid_encoding(bundle, reference_features, rng) -> None:
    original = reference_features.copy()
    layout = feature_layout(bundle)
    out = perturb_features(reference_features, layout, DriftConfig(2.0, 0.9), rng)
    np.testing.assert_array_equal(reference_features, original)  # entrée intacte
    for idx in layout.categorical_groups.values():
        np.testing.assert_array_equal(out[:, idx].sum(axis=1), 1.0)  # one-hot valide
    num = out[:, layout.numeric]
    assert np.all(num >= 0) and np.all(np.mod(num, 1.0) == 0)  # entiers positifs (durée, âge)
    assert not np.array_equal(out, reference_features)


def test_shap_psi_increases_with_simulated_drift_level(bundle, reference_features) -> None:
    ref_shap = compute_shap_on_features(bundle, reference_features)
    mean_psi = {}
    for level in DRIFT_LEVELS:
        values = []
        for seed in range(3):
            _, prod_shap = simulate_production(bundle, reference_features, level, seed)
            psi = compute_shap_psi(ref_shap, prod_shap, bundle.feature_names)
            values.append(np.mean(list(psi.values())))
        mean_psi[level] = float(np.mean(values))
    assert mean_psi["none"] < mean_psi["moderate"] < mean_psi["severe"], mean_psi


def test_simulation_rejects_desynchronized_reference(bundle, reference_features) -> None:
    with pytest.raises(ValueError, match="désynchronisés"):
        simulate_production(bundle, reference_features[:, :-1], "moderate")


def test_drift_config_validation() -> None:
    with pytest.raises(ValueError):
        DriftConfig(numeric_noise=-1.0)
    with pytest.raises(ValueError):
        DriftConfig(categorical_swap_rate=1.5)


# ============================================================= evidently ===
def test_report_skipped_gracefully_without_evidently(monkeypatch, tmp_path, caplog, rng) -> None:
    import pandas as pd

    monkeypatch.setattr(evidently_report, "evidently_available", lambda: False)
    df = pd.DataFrame(rng.normal(size=(50, 2)), columns=["a", "b"])
    with caplog.at_level(logging.WARNING):
        result = evidently_report.generate_drift_report(df, df, tmp_path / "r.html")
    assert result is None
    assert not (tmp_path / "r.html").exists()
    assert "Evidently non installé" in caplog.text


def test_report_generated_when_evidently_installed(tmp_path, rng) -> None:
    pytest.importorskip("evidently")
    import pandas as pd

    ref = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    prod = ref + 1.0
    out = evidently_report.generate_drift_report(ref, prod, tmp_path / "drift_report.html")
    assert out is not None and out.stat().st_size > 0


# ======================================================== run_monitoring ===
@pytest.fixture()
def artifacts_dir(tmp_path, bundle, reference_features):
    """Artefacts minimaux dans un dossier temporaire (jamais dans artifacts/)."""
    save_bundle(bundle, tmp_path / "bundle.pkl")
    np.save(tmp_path / REFERENCE_FEATURES_NAME, reference_features)
    np.save(tmp_path / REFERENCE_SHAP_NAME, compute_shap_on_features(bundle, reference_features))
    return tmp_path


def _run(*args: str) -> tuple[int, str]:
    buffer = io.StringIO()
    code = main([*args, "--no-report"], console=Console(file=buffer, width=120))
    return code, buffer.getvalue()


def test_run_monitoring_exit_ok_without_drift(artifacts_dir) -> None:
    code, output = _run("--drift", "none", "--artifacts-dir", str(artifacts_dir))
    assert code == EXIT_OK
    assert "STABLE" in output
    report = json.loads((artifacts_dir / "psi_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "stable"
    assert (artifacts_dir / "production_shap.npy").exists()


def test_run_monitoring_exit_1_on_severe_drift(artifacts_dir) -> None:
    code, output = _run("--drift", "severe", "--artifacts-dir", str(artifacts_dir))
    assert code == EXIT_DRIFT
    assert "DRIFT" in output


def test_run_monitoring_raw_level_reports_raw_features(artifacts_dir, synthetic_credit) -> None:
    _run("--drift", "none", "--artifacts-dir", str(artifacts_dir))
    report = json.loads((artifacts_dir / "psi_report.json").read_text(encoding="utf-8"))
    assert set(report["features"]) == set(synthetic_credit[0].columns)


def test_run_monitoring_missing_artifacts(tmp_path) -> None:
    code, output = _run("--artifacts-dir", str(tmp_path))
    assert code == EXIT_ERROR
    assert "Erreur" in output


def test_run_monitoring_detects_stale_reference(artifacts_dir) -> None:
    """Référence ne correspondant plus au bundle -> erreur, pas un faux 'drift'."""
    stale = np.load(artifacts_dir / REFERENCE_SHAP_NAME) + 0.5
    np.save(artifacts_dir / REFERENCE_SHAP_NAME, stale)
    code, output = _run("--drift", "none", "--artifacts-dir", str(artifacts_dir))
    assert code == EXIT_ERROR
    assert "incohérente" in output
