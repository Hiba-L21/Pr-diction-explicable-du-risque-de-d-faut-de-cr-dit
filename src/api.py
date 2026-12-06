"""API FastAPI : prédiction du risque de défaut + 3 principaux facteurs SHAP.

Endpoints :
    POST /predict   -> {prediction, probability_bad, top3_shap_factors}
    GET  /health    -> {status, model_version}
    GET  /features  -> features brutes attendues (type, modalités)

Le bundle est chargé une seule fois au démarrage (lifespan). Chemin par défaut :
``artifacts/bundle.pkl``, surchargeable via la variable ``CREDIT_BUNDLE_PATH``.

Lancement :
    uvicorn src.api:app --reload
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from src.bundle import ModelBundle, load_bundle
from src.config import ARTIFACTS_DIR, MODEL_BUNDLE_NAME
from src.predict import FeatureSpec, explain, get_feature_specs

logger = logging.getLogger(__name__)

BUNDLE_PATH_ENV = "CREDIT_BUNDLE_PATH"
DEFAULT_BUNDLE_PATH = ARTIFACTS_DIR / MODEL_BUNDLE_NAME
TOP_K = 3


# --------------------------------------------------------------------------- #
# Schémas de sortie (statiques)
# --------------------------------------------------------------------------- #
class ShapFactorOut(BaseModel):
    feature: str = Field(description="Feature brute (avant one-hot)")
    shap_value: float = Field(description="Contribution au log-odds de défaut")
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class PredictionResponse(BaseModel):
    prediction: Literal["good", "bad"]
    probability_bad: float = Field(ge=0.0, le=1.0)
    top3_shap_factors: list[ShapFactorOut]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "unavailable"]
    model_version: str | None


class FeatureInfo(BaseModel):
    name: str
    type: Literal["categorical", "numerical"]
    categories: list[str] | None = None


class FeaturesResponse(BaseModel):
    features: list[FeatureInfo]


# --------------------------------------------------------------------------- #
# Schéma d'entrée (dynamique, généré depuis le bundle)
# --------------------------------------------------------------------------- #
def build_request_model(specs: list[FeatureSpec]) -> type[BaseModel]:
    """Génère le modèle Pydantic v2 de la requête à partir des features brutes.

    - catégorielle -> ``Literal[<modalités vues au fit>]`` (une faute de frappe
      donne un 422 explicite au lieu d'être silencieusement ignorée par le one-hot)
    - numérique    -> ``float``
    - toutes obligatoires, champs inconnus interdits (``extra="forbid"``)
    """
    fields: dict[str, Any] = {}
    for spec in specs:
        if spec.kind == "categorical" and spec.categories:
            annotation: Any = Literal[spec.categories]  # type: ignore[valid-type]
        else:
            annotation = float
        fields[spec.name] = (annotation, Field(..., description=f"Feature {spec.kind}"))
    return create_model(  # type: ignore[call-overload, no-any-return]
        "CreditApplication", __config__=ConfigDict(extra="forbid"), **fields
    )


@dataclass
class ModelService:
    """Singleton applicatif : bundle + schéma d'entrée dérivé."""

    bundle: ModelBundle
    specs: list[FeatureSpec]
    request_model: type[BaseModel]

    @classmethod
    def from_path(cls, path: Path) -> ModelService:
        bundle = load_bundle(path)
        specs = get_feature_specs(bundle)
        return cls(bundle=bundle, specs=specs, request_model=build_request_model(specs))

    @property
    def model_version(self) -> str:
        return getattr(self.bundle, "model_version", "unknown")


def get_service(request: Request) -> ModelService:
    """Dépendance FastAPI : renvoie le service ou 503 si le bundle n'est pas chargé."""
    service: ModelService | None = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèle indisponible (bundle absent) : lancez `python -m src.train`.",
        )
    return service


ServiceDep = Annotated[ModelService, Depends(get_service)]


def validate_payload(service: ModelService, payload: dict[str, Any]) -> BaseModel:
    """Valide le JSON avec le modèle dynamique ; erreurs -> 422 au format FastAPI."""
    try:
        return service.request_model.model_validate(payload)
    except ValidationError as exc:
        errors = [{**err, "loc": ("body", *err["loc"])} for err in exc.errors(include_url=False)]
        raise RequestValidationError(errors) from exc


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
def create_app(bundle_path: Path | None = None) -> FastAPI:
    """Fabrique l'application (paramétrable pour les tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        path = bundle_path or Path(os.getenv(BUNDLE_PATH_ENV, str(DEFAULT_BUNDLE_PATH)))
        try:
            app.state.service = ModelService.from_path(path)
            logger.info("Bundle chargé depuis %s", path)
        except FileNotFoundError:
            logger.error("Bundle introuvable : %s", path)
            app.state.service = None
        except Exception:  # bundle corrompu / incompatible : l'API démarre en mode 503
            logger.exception("Impossible de charger le bundle %s", path)
            app.state.service = None
        yield
        app.state.service = None

    app = FastAPI(
        title="Credit Default XAI API",
        description="Prédiction explicable du risque de défaut (XGBoost + SHAP).",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> Any:
        service: ModelService | None = getattr(request.app.state, "service", None)
        if service is None:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "unavailable", "model_version": None},
            )
        return HealthResponse(status="ok", model_version=service.model_version)

    @app.get("/features", response_model=FeaturesResponse)
    def features(service: ServiceDep) -> FeaturesResponse:
        return FeaturesResponse(
            features=[
                FeatureInfo(
                    name=s.name,
                    type=s.kind,
                    categories=list(s.categories) if s.categories else None,
                )
                for s in service.specs
            ]
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: Annotated[dict[str, Any], Body(description="Features brutes German Credit")],
        service: ServiceDep,
    ) -> PredictionResponse:
        application = validate_payload(service, payload)
        frame = pd.DataFrame([application.model_dump()])
        explanation = explain(service.bundle, frame)[0]
        return PredictionResponse(
            prediction=explanation.prediction,
            probability_bad=explanation.probability_bad,
            top3_shap_factors=[
                ShapFactorOut(feature=f.feature, shap_value=f.shap_value, direction=f.direction)
                for f in explanation.top_factors(TOP_K)
            ],
        )

    return app


app = create_app()
