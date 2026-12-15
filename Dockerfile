FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

# Répertoire de travail dans le conteneur ; les commandes suivantes s'y exécutent.
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONPATH=/app

# Dépendance pour LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# R2cupère seulement les fichiers de dépendances
COPY pyproject.toml uv.lock README.md ./

# Installe les dépendances
RUN uv sync --frozen --no-dev --no-install-project

# Récupère le code de l'api
COPY app.py ./
COPY model/ ./model/
COPY monitoring/ ./monitoring/
COPY sql/ ./sql/

# Finalise l'environnement virtuel après ajout des fichiers applicatifs.
RUN uv sync --frozen --no-dev

# uvicorn et les bibliothèques installées par uv sont dans .venv/bin.
ENV PATH="/app/.venv/bin:$PATH"

# Port HTTP exposé par uvicorn
EXPOSE 8000

# Démarre l'API sur le port 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
