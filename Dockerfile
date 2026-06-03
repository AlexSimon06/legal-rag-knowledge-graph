# LegalRAG Knowledge-Graph — App-Image
# Python 3.10, weil die gepinnten torch/transformers-Versionen darauf abgestimmt sind.
FROM python:3.10-slim

# Systempakete: build-essential als Fallback, falls ein Dependency-Wheel
# fuer die Zielplattform kompiliert werden muss. curl fuer Healthchecks/Debug.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies zuerst (besseres Layer-Caching).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Paket installieren (editable, ohne erneutes Aufloesen der Deps).
COPY pyproject.toml ./
COPY src ./src
RUN pip install -e . --no-deps

# Mitgelieferte Artefakte + Hilfsdateien.
# Hinweis: data/ wird zur Laufzeit per Bind-Mount ueberlagert (docker-compose),
# damit generierte Daten auf dem Host persistieren.
COPY data ./data
COPY docs ./docs
COPY scripts ./scripts

# HuggingFace-Cache in ein per Volume gemountetes Verzeichnis legen,
# damit das gBERT-Modell (~1.3 GB) nicht bei jedem Run neu geladen wird.
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

ENTRYPOINT ["legalrag"]
CMD ["--help"]
