#!/usr/bin/env bash
# Entfernt lokal erzeugte Pipeline-Ausgaben und den Neo4j-Graphen.
# Behalten werden:
# - .env
# - data/cache/llm/
# - mitgelieferte Semantik-JSONL-Dateien unter data/processed/semantics/
# - HuggingFace-Cache-Volume

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Stopping app containers if any are running ..."
docker ps -q --filter "name=legal-rag-knowledge-graph-app" | xargs -r docker stop >/dev/null

echo "Stopping Neo4j ..."
docker compose stop neo4j >/dev/null 2>&1 || true

echo "Removing Neo4j data volume ..."
docker volume rm legal-rag-knowledge-graph_neo4j_data >/dev/null 2>&1 || true

echo "Removing generated data ..."
rm -rf \
  data/raw \
  data/queries \
  data/qrels \
  data/processed/bm25 \
  data/processed/graph_csv \
  data/processed/retrieval_runs \
  data/processed/evaluation \
  data/processed/run_history \
  data/processed/analysis \
  data/processed/judge \
  data/processed/scaling

rm -f \
  data/collection.tsv \
  data/refmap.tsv \
  data/processed/semantics/concept_embeddings.npz \
  data/processed/semantics/case_embeddings.npz

mkdir -p data/processed/semantics

echo "Kept:"
echo "  .env (if present)"
echo "  data/cache/llm/ (if present)"
echo "  data/processed/semantics/*.jsonl"
echo "  Docker volume legal-rag-knowledge-graph_hf_cache (if present)"
echo
echo "Reset complete. To rebuild:"
echo "  docker compose up -d neo4j"
echo "  ./scripts/run_pipeline.sh"

