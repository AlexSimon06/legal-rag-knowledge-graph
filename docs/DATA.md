# Daten und Artefakte

Das Projekt nutzt den GerDaLIR-Benchmark als Referenzdatensatz. Die großen
Rohdaten und erzeugten Indizes werden nicht versioniert. Sie werden lokal mit
der CLI erzeugt.

## Nicht versionierte Daten

Folgende Dateien und Ordner werden lokal erzeugt und sind nicht Bestandteil des
Repositories:

- `data/raw/`
- `data/collection.tsv`
- `data/refmap.tsv`
- `data/queries/`
- `data/qrels/`
- `data/processed/bm25/`
- `data/processed/graph_csv/`
- `data/processed/retrieval_runs/`
- `data/processed/evaluation/`
- `data/processed/run_history/`
- Cache-Artefakte außerhalb von `data/cache/llm/`

Diese Daten können mit `./scripts/run_pipeline.sh` bzw. den einzelnen
`legalrag`-Kommandos reproduziert werden.

## Mitgelieferte Semantik-Artefakte

Unter `data/processed/semantics/` werden kleinere Artefakte mitgeliefert, die
für die Reproduktion ohne erneute LLM-Extraktion relevant sind:

- `concepts.jsonl`
- `concept_clusters.jsonl`
- `parents.jsonl`
- `parents_merged.jsonl`

Diese Dateien vermeiden die erneute Ausführung der LLM-Schritte S5, S8 und S9
im Standardablauf.
Embeddings (`*.npz`) werden lokal erzeugt und nicht versioniert.

## GerDaLIR-Subset

Das Subset wird deterministisch erzeugt:

```bash
legalrag download
legalrag build-subset
```

Die Standardparameter verwenden `seed=42`. Nach dem Aufbau enthält die
Collection 26.290 Fälle. Die Query-Splits und Qrels werden unter `data/queries`
und `data/qrels` abgelegt.

## LLM-Cache

`data/cache/llm/` enthält zwischengespeicherte LLM-Antworten aus den
Pipeline-Schritten. Der Ordner wird in dieser Abgabe mitgeführt, damit
wiederholte OpenAI-Aufrufe vermieden werden können. Für neue, nicht gecachte
LLM-Schritte ist weiterhin ein gültiger `OPENAI_API_KEY` erforderlich.

