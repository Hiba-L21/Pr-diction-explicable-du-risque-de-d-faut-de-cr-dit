# Credit XAI MLOps — prédiction explicable du risque de défaut

[![CI](https://github.com/Hiba-L21/credit-xai-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Hiba-L21/credit-xai-mlops/actions/workflows/ci.yml)

Mini-projet MLOps (ENSAM Rabat) : un modèle XGBoost de risque de défaut de crédit
entraîné sur le **German Credit Dataset**, dont chaque prédiction est expliquée
par des **SHAP values**, servi par une **API FastAPI**, et dont les explications
sont **monitorées** (PSI) pour détecter une dérive en production.

| Brique | Outil |
|---|---|
| Modèle | XGBoost + `shap.TreeExplainer` |
| Tracking | MLflow (local, `mlruns/`) |
| API | FastAPI + Pydantic v2 |
| Monitoring | PSI sur les SHAP values (+ rapport Evidently optionnel) |
| Tests | pytest (72 tests, sans réseau) |
| CI | GitHub Actions : lint → tests → contrat SHAP |
| Déploiement | Docker (`python:3.11-slim`) |

---

## Démarrage rapide

> `artifacts/bundle.pkl` (modèle + explainer) **n'est pas versionné** : il est
> généré par l'entraînement.

```bash
pip install -r requirements.txt      # 1. dépendances
python -m src.train                  # 2. entraînement -> artifacts/bundle.pkl + référence SHAP
uvicorn src.api:app --reload         # 3. API sur http://127.0.0.1:8000 (doc : /docs)
```

Le premier entraînement télécharge `credit-g` depuis OpenML (mis en cache dans `data/`).

Autres commandes :

```bash
mlflow ui --backend-store-uri ./mlruns                     # runs, métriques, plots SHAP
python -m src.monitoring.run_monitoring --drift moderate   # monitoring de dérive
pytest                                                     # tests
pip install -r requirements-monitoring.txt                 # (optionnel) rapport HTML Evidently
```

---

## Structure

```
src/
├── config.py            chemins, hyperparamètres, TrainConfig
├── data.py              chargement OpenML, one-hot (fit sur train uniquement), split
├── train.py             CV stratifiée, fit, SHAP, logging MLflow, référence monitoring
├── bundle.py            ModelBundle = pipeline + TreeExplainer + métadonnées (pickle)
├── predict.py           prédiction + SHAP agrégées par feature brute (sans FastAPI)
├── api.py               API FastAPI
└── monitoring/
    ├── psi.py               PSI, PSI par feature SHAP, statut global
    ├── simulate_drift.py    production simulée (none / moderate / severe)
    ├── evidently_report.py  rapport HTML (import optionnel)
    └── run_monitoring.py    script principal (exit 1 si dérive)
tests/                   test_train, test_api, test_shap_consistency, test_monitoring
```

**Requirements :** `requirements-api.txt` contient le strict nécessaire à l'API (utilisé par
l'image Docker) ; `requirements.txt` l'inclut et ajoute entraînement, MLflow, tests et lint.
Les versions ML (scikit-learn, XGBoost, shap) doivent être identiques entre entraînement et
service, car `bundle.pkl` est un pickle.

---

## Entraînement (`python -m src.train`)

1. Split stratifié train (80 %) / validation (20 %).
2. Validation croisée stratifiée à 5 plis sur le train ; le one-hot est dans le `Pipeline`, donc
   ré-ajusté dans chaque pli (pas de fuite de données).
3. Fit final, évaluation sur la validation.
4. SHAP (`TreeExplainer`, espace log-odds) sur la validation ; vérification de l'additivité.
   SHAP de **référence** pour le monitoring calculées sur tout le **train** (800 lignes).
5. MLflow : paramètres, métriques (AUC, F1, précision, rappel…), importance SHAP globale,
   summary plot et bar plot, modèle sklearn, bundle, fichiers de référence.
6. `artifacts/` : `bundle.pkl`, `reference_shap.npy` / `reference_features.npy` (train, 800),
   `holdout_features.npy` (validation, 200, base de la production simulée), `feature_names.json`.

Résultats actuels (`max_depth=3`) : **AUC CV 0.792 ± 0.040**, **AUC validation 0.796**,
**F1 validation 0.602** (précision 0.55, rappel 0.67),
erreur d'additivité SHAP ≈ 3e-6.

---

## API

| Méthode | Route | Description |
|---|---|---|
| `POST` | `/predict` | Prédiction + 3 principaux facteurs SHAP |
| `GET` | `/health` | État du service et version du modèle (run_id MLflow) |
| `GET` | `/features` | Features brutes attendues (type, modalités autorisées) |

### `POST /predict`

Entrée : les 20 colonnes **brutes** du German Credit (le one-hot est fait par le pipeline).
Toutes sont obligatoires ; les catégorielles doivent être une modalité connue (voir `/features`).

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "checking_status": "<0", "duration": 48, "credit_history": "existing paid",
  "purpose": "radio/tv", "credit_amount": 5951, "savings_status": "<100",
  "employment": "1<=X<4", "installment_commitment": 2,
  "personal_status": "female div/dep/mar", "other_parties": "none",
  "residence_since": 2, "property_magnitude": "real estate", "age": 22,
  "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
  "job": "skilled", "num_dependents": 1, "own_telephone": "none",
  "foreign_worker": "yes"
}'
```

Réponse :

```json
{
  "prediction": "bad",
  "probability_bad": 0.756,
  "top3_shap_factors": [
    {"feature": "duration",        "shap_value":  0.987, "direction": "increases_risk"},
    {"feature": "checking_status", "shap_value":  0.793, "direction": "increases_risk"},
    {"feature": "credit_amount",   "shap_value": -0.452, "direction": "decreases_risk"}
  ]
}
```

- `shap_value` : contribution au **log-odds** du défaut. Les SHAP des colonnes one-hot d'une
  même variable sont sommées, ce qui préserve l'additivité :
  `base_value + Σ shap = logit(probability_bad)`.
- `direction` : `increases_risk` (SHAP > 0), `decreases_risk` (SHAP < 0), `neutral` (= 0).
- Les facteurs sont triés par |SHAP| décroissant.

### Erreurs

| Code | Cas |
|---|---|
| `422` | feature manquante, feature inconnue, mauvais type, modalité inconnue |
| `503` | `bundle.pkl` absent ou illisible (l'API démarre quand même ; `/health` renvoie `unavailable`) |

Chemin du bundle : `artifacts/bundle.pkl` par défaut, surchargeable via `CREDIT_BUNDLE_PATH`.

---

## Monitoring des explications

On ne surveille pas les features mais **la distribution des SHAP values**, en comparant la
référence (SHAP du **train**, 800 lignes) à un jeu de production simulé à partir de la
**validation jamais vue** (200 lignes) : bruit gaussien sur les numériques (arrondis, car entiers dans credit-g) et remplacement
aléatoire de modalités, puis recalcul des SHAP avec l'explainer du bundle.

| PSI | Statut |
|---|---|
| < 0.10 | `stable` |
| 0.10 – 0.25 | `warning` |
| > 0.25 | `drift` |

Exemple de sortie (`python -m src.monitoring.run_monitoring --drift moderate`) :

```
┌────────────────────────┬────────┬─────────┐
│ Feature SHAP           │    PSI │ Statut  │
├────────────────────────┼────────┼─────────┤
│ credit_amount          │ 0.1493 │ warning │
│ duration               │ 0.1147 │ warning │
│ age                    │ 0.0869 │ stable  │
│ job                    │ 0.0801 │ stable  │
│ other_parties          │ 0.0787 │ stable  │
│ checking_status        │ 0.0755 │ stable  │
│ ...                    │    ... │ ...     │
│ existing_credits       │ 0.0168 │ stable  │
└────────────────────────┴────────┴─────────┘
Statut global : WARNING — PSI max = 0.1493 (credit_amount), 0 en dérive, 2 en warning
```

| `--drift` | Statut global observé | PSI max | Code de sortie |
|---|---|---|---|
| `none` | warning (age seul) | ≈ 0.12 (moyenne ≈ 0.045) | 0 |
| `moderate` | warning | ≈ 0.16 | 0 |
| `severe` | drift | ≈ 0.74 | 1 |

Sans dérive, le PSI n'est pas nul : la production (validation) est un autre échantillon de la
même population que la référence (train). Le PSI moyen reste < 0.10 et aucune feature n'est
en dérive ; une feature isolée peut passer en `warning` par bruit d'échantillonnage (n = 200).

Codes de sortie : `0` pas de dérive, `1` au moins une feature en dérive, `2` artefacts absents
ou référence incohérente avec le bundle (évite une fausse alerte si le modèle a été ré-entraîné
sans régénérer la référence).

Options : `--level one-hot` (61 colonnes du modèle au lieu des 20 features brutes),
`--bins`, `--seed`, `--no-report`. Sorties : `artifacts/production_shap.npy`,
`artifacts/psi_report.json` et, si Evidently est installé, `artifacts/drift_report.html`.

---

## Tests

```bash
pytest -v
```

Les 72 tests tournent **sans réseau, sans serveur MLflow et sans `artifacts/`** (dataset
synthétique avec signal connu, bundle construit en mémoire, MLflow local dans un dossier
temporaire). Ils couvrent notamment :

- l'absence de fuite de données (modalité inconnue gérée) ;
- l'**additivité SHAP** : `base + Σ SHAP ≈ logit(p)` ;
- la cohérence du **signe** (un facteur de risque connu a une SHAP > 0) et de la **magnitude**
  (une feature de bruit pèse moins qu'un vrai signal) ;
- le format de l'API, les erreurs 422 / 503, le tri du top 3 ;
- le PSI (nul sur des données identiques, croissant avec la dérive, quasi symétrique ;
  train 800 vs test 200 sans dérive : PSI moyen < 0.10 mais > 0)
  et les codes de sortie du monitoring.

---

## CI (GitHub Actions)

Déclenchée sur `push` et `pull_request` vers `main` :

1. **lint** : `ruff check .` puis `mypy src/`
2. **test** : `pytest tests/ -v --tb=short --junit-xml=test-results.xml` (rapport JUnit en artifact)
3. **validate-shap**, le « contrat SHAP » :
   - `python -m src.train` (seul job qui accède au réseau, pour OpenML ; dataset en cache) ;
   - `run_monitoring --drift none` doit renvoyer 0, avec un PSI moyen dans ]0, 0.10[ ;
   - smoke test de l'API sur le bundle réellement entraîné.

   Si un changement de code rend les explications non reproductibles ou incohérentes, la CI échoue.

---

## Docker

```bash
python -m src.train                       # le bundle doit exister avant le build
docker build -t credit-xai-api .
docker run -p 8000:8000 credit-xai-api
```

Image `python:3.11-slim` avec uniquement `src/`, `requirements-api.txt` et
`artifacts/bundle.pkl`, un utilisateur non-root et un `HEALTHCHECK` sur `GET /health`.
