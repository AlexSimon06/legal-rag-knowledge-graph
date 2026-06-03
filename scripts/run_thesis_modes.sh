#!/usr/bin/env bash
# Voller Dev-Durchlauf ueber die SECHS in der Bachelorarbeit evaluierten
# Retrieval-Modi (Arbeitsname -> CLI-Impl., siehe KAPITEL_4_METHODIK.md):
#
#   BM25       -> bm25
#   GraphRRF   -> lr3_full
#   TopicFirst -> matcha
#   SeedExpand -> mokka
#   TriFusion  -> schmaus
#   LLMPlan    -> sandor      (braucht OpenAI pro Query; nutzt den LLM-Cache.
#                              Ohne gueltigen OPENAI_API_KEY nur, soweit gecacht.)
#
# Voraussetzung: Setup ist gelaufen (download/subset/bm25/embed/cluster/graph-import)
# und Neo4j ist healthy:  docker compose up -d neo4j
#
# Aufruf:
#   ./scripts/run_thesis_modes.sh
#   SPLIT=dev MODES="bm25 lr3_full" ./scripts/run_thesis_modes.sh   # Teilmenge

set -uo pipefail

SPLIT="${SPLIT:-dev}"
MODES="${MODES:-bm25 lr3_full matcha mokka schmaus sandor}"
RUN="docker compose run --rm app"
RUN_ID="${RUN_ID:-$(date '+%Y-%m-%d_%H-%M-%S')}"
HISTORY_DIR="${HISTORY_DIR:-data/processed/run_history/${RUN_ID}_${SPLIT}_thesis_modes}"
mkdir -p "${HISTORY_DIR}/retrieval_runs" "${HISTORY_DIR}/evaluation" "${HISTORY_DIR}/judge"

echo "============================================================"
echo " BA-Retrieval-Lauf  |  split=${SPLIT}  |  modi: ${MODES}"
echo " Start: $(date)"
echo " History: ${HISTORY_DIR}"
echo "============================================================"

for m in $MODES; do
  echo ""
  echo ">>> [$m] retrieve  ($(date '+%H:%M:%S'))"
  if ! $RUN retrieve --split "$SPLIT" --mode "$m"; then
    echo "!!! [$m] RETRIEVE FEHLGESCHLAGEN — ueberspringe Evaluation, mache weiter."
    continue
  fi
  echo ">>> [$m] evaluate  ($(date '+%H:%M:%S'))"
  if ! $RUN evaluate --split "$SPLIT" --mode "$m"; then
    echo "!!! [$m] EVALUATE FEHLGESCHLAGEN."
  else
    run_path="data/processed/retrieval_runs/${SPLIT}_${m}.jsonl"
    eval_path="data/processed/evaluation/${SPLIT}_${m}.json"
    if [ -f "$run_path" ]; then
      cp -p "$run_path" "${HISTORY_DIR}/retrieval_runs/"
    fi
    if [ -f "$eval_path" ]; then
      cp -p "$eval_path" "${HISTORY_DIR}/evaluation/"
    fi
    echo ">>> [$m] historisiert -> ${HISTORY_DIR}"
  fi
  echo ">>> [$m] fertig ($(date '+%H:%M:%S'))"
done

echo ""
echo "============================================================"
echo " ALLE MODI ABGEARBEITET — Ende: $(date)"
echo " Reports unter: data/processed/evaluation/${SPLIT}_<mode>.json"
echo " Historie unter: ${HISTORY_DIR}"
echo "============================================================"
