# Image de production de l'API (prédiction + explications SHAP).
# Prérequis : artifacts/bundle.pkl doit exister -> `python -m src.train` avant le build.
#   docker build -t credit-xai-api .
#   docker run -p 8000:8000 credit-xai-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # numba (utilisé par shap) met en cache dans site-packages par défaut,
    # non inscriptible pour l'utilisateur non-root
    NUMBA_CACHE_DIR=/tmp/numba-cache

# libgomp1 : runtime OpenMP requis par XGBoost, absent de l'image slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dépendances d'exécution uniquement (pas de mlflow / pytest / ruff) ; couche
# mise en cache tant que requirements-api.txt ne change pas.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY artifacts/bundle.pkl artifacts/bundle.pkl

RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000

# python:slim n'a pas curl : on interroge /health avec la stdlib (503 -> échec)
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
