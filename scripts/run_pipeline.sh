#!/usr/bin/env bash
# End-to-End-Reproduktion der LegalRAG-Knowledge-Graph-Pipeline im Container.
#
# Voraussetzung: .env ist angelegt (cp .env.example .env) und Neo4j laeuft
#   docker compose up -d neo4j
#   docker compose build app
#
# Aufruf:
#   ./scripts/run_pipeline.sh            # voller Lauf inkl. GerDaLIR-Download
#   SKIP_DOWNLOAD=1 ./scripts/run_pipeline.sh   # Download/Subset ueberspringen
#
# Hinweis: extract-concepts / generate-parents / merge-parents werden bewusst
# NICHT ausgefuehrt — diese (teuren, OpenAI-pflichtigen) Artefakte sind unter
# data/processed/semantics/ bereits mitgeliefert.

set -euo pipefail

SPLIT="${SPLIT:-dev}"
MODE="${MODE:-lr3_full}"
RUN="docker compose run --rm app"

echo ">>> [0/8] Konfiguration"
$RUN show-config

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
  echo ">>> [1/8] GerDaLIR-Rohdaten herunterladen (~2 GB)"
  $RUN download
  echo ">>> [2/8] Deterministisches Subset (seed=42)"
  $RUN build-subset
else
  echo ">>> [1-2/8] Download/Subset uebersprungen (SKIP_DOWNLOAD=1)"
fi

echo ">>> [3/8] Daten pruefen"
$RUN check-data

echo ">>> [4/8] BM25-Index bauen"
$RUN build-bm25

echo ">>> [5/8] Concept-Embeddings (gBERT) + Clustering"
$RUN embed-concepts
$RUN cluster-concepts

echo ">>> [6/8] Graph-CSVs exportieren"
$RUN export-graph-csv

echo ">>> [7/8] Graph nach Neo4j importieren"
$RUN import-graph --reset

echo ">>> [8/8] Retrieval + Evaluation (split=${SPLIT}, mode=${MODE})"
$RUN retrieve --split "$SPLIT" --mode "$MODE"
$RUN evaluate --split "$SPLIT" --mode "$MODE"

echo ">>> Fertig."
