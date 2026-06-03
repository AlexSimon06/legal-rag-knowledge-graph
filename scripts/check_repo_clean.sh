#!/usr/bin/env bash
# Prüft vor dem GitHub-Upload, ob lokale Daten/Secrets ignoriert sind.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

fail=0
is_git_repo=0
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  is_git_repo=1
fi

is_ignored() {
  local path="${1#./}"
  if [ "$is_git_repo" -eq 1 ]; then
    git check-ignore -q "$path" 2>/dev/null
    return $?
  fi

  case "$path" in
    .env|.env.*|.venv|.venv/*|venv|venv/*|env|env/*|.DS_Store|*.log) return 0 ;;
    data/cache/llm|data/cache/llm/*) return 1 ;;
    data/cache/*) return 0 ;;
    data/raw|data/raw/*) return 0 ;;
    data/collection.tsv|data/refmap.tsv) return 0 ;;
    data/queries|data/queries/*|data/qrels|data/qrels/*) return 0 ;;
    data/processed/bm25|data/processed/bm25/*) return 0 ;;
    data/processed/graph_csv|data/processed/graph_csv/*) return 0 ;;
    data/processed/retrieval_runs|data/processed/retrieval_runs/*) return 0 ;;
    data/processed/evaluation|data/processed/evaluation/*) return 0 ;;
    data/processed/run_history|data/processed/run_history/*) return 0 ;;
    data/processed/firetests|data/processed/firetests/*) return 0 ;;
    data/processed/analysis|data/processed/analysis/*) return 0 ;;
    data/processed/scaling|data/processed/scaling/*) return 0 ;;
    data/processed/judge|data/processed/judge/*) return 0 ;;
    data/processed/semantics/*.npz) return 0 ;;
    .cache|.cache/*|.mplcache|.mplcache/*) return 0 ;;
  esac
  return 1
}

check_ignored() {
  local path="$1"
  if [ ! -e "$path" ]; then
    echo "OK: $path existiert lokal nicht"
    return
  fi
  if is_ignored "$path"; then
    echo "OK: $path ist ignoriert"
  else
    echo "WARN: $path existiert und ist NICHT ignoriert"
    fail=1
  fi
}

echo "== Kritische lokale Pfade =="
check_ignored ".env"
check_ignored ".venv"
if [ -d "data/cache/llm" ]; then
  echo "OK: data/cache/llm wird mitgeführt"
fi
check_ignored "data/raw"
check_ignored "data/collection.tsv"
check_ignored "data/refmap.tsv"
check_ignored "data/queries"
check_ignored "data/qrels"
check_ignored "data/processed/bm25"
check_ignored "data/processed/graph_csv"
check_ignored "data/processed/retrieval_runs"
check_ignored "data/processed/evaluation"
check_ignored "data/processed/run_history"
check_ignored "data/processed/firetests"
check_ignored "data/processed/judge"

echo
echo "== Unignorierte Dateien über 100 MB =="
large_unignored=0
while IFS= read -r -d '' file; do
  if is_ignored "$file"; then
    continue
  fi
  size="$(du -h "$file" | cut -f1)"
  echo "WARN: $file ($size) ist nicht ignoriert"
  large_unignored=1
done < <(find . -type f -size +100M -not -path './.git/*' -print0)

if [ "$large_unignored" -eq 0 ]; then
  echo "OK: keine unignorierten Dateien über 100 MB gefunden"
else
  fail=1
fi

echo
echo "== Git-Status (kurz) =="
if [ "$is_git_repo" -eq 1 ]; then
  git status --short
else
  echo "Hinweis: Noch kein Git-Repository initialisiert; Prüfung nutzt lokale Fallback-Regeln."
fi

echo
if [ "$fail" -eq 0 ]; then
  echo "Check abgeschlossen: keine kritischen Probleme gefunden."
else
  echo "Check abgeschlossen: bitte WARN-Hinweise prüfen."
fi

exit "$fail"

