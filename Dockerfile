# edde-agentic-vision-api: the EDDE server API (edde_server/) with edde-vision as the script each wave runs.
# A drop-in for edde-api's edde-server container (same service and container name, port, token and host
# folders: docker-compose.server.yml), so echo-data-wizard needs no change. A wave runs edde_server_entry.py
# (Azure OpenAI vision + Document Intelligence) in place of EDDE's torch pipeline: no torch, no transformer models.
# Build (at cutover, on the droplet):  docker compose -f docker-compose.server.yml build
# The models (lib/*.joblib), building_bifurcation/, config.ini, credentials.json and .env are mounted, never baked in.
FROM python:3.14-slim-trixie

WORKDIR /app

# curl: the health check. libgomp1: OpenMP for scikit-learn (the discipline / building models).
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EDDE_SERVER_SCRIPT=/app/edde_server_entry.py

COPY requirements.txt .
# The import line fails the build here, not at the first wave, if a wheel needs a system library this slim image lacks.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && python -c "import fitz, numpy, pandas, sklearn, scipy, joblib, PIL, openpyxl, openai, azure.ai.documentintelligence, fastapi, uvicorn, pymongo, bson, httpx, cryptography, dotenv, shapely, trimesh, mapbox_earcut, manifold3d, ifcopenshell, ifcopenshell.geom, ifctester.ids"

COPY *.py ./
COPY agent/ ./agent/
COPY bench/ ./bench/
COPY extract/ ./extract/
COPY tools/ ./tools/
# 2D -> 3D (config.ini [MODEL3D]; off unless switched on): each wave's drawings, after its rows
COPY model3d/ ./model3d/
COPY vision_engine/ ./vision_engine/
COPY edde_server/ ./edde_server/
COPY cloud_sync/ ./cloud_sync/
# The engine's keyword list and locked rules are code (tracked); the models beside them are mounted.
COPY lib/keywords.csv lib/discipline_rules_spec.json ./lib/

RUN mkdir -p edde_jobs resized_images sync_queue sync_quarantine logs

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fs http://localhost:8001/ | grep -q '"status":"running"' || exit 1

CMD ["uvicorn", "edde_server.app:get_app", "--factory", "--host", "0.0.0.0", "--port", "8001"]
