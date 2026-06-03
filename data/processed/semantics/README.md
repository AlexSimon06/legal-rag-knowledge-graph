# Semantics-Artefakte

Die Pipeline-Schritte S5–S9 sind **vorberechnet und mitgeliefert**, damit
der Replikationslauf keine teuren LLM-Calls (~30–60 min + OpenAI-Kosten)
und keinen Embedding-Pass benötigt. Alle hier committeten Dateien können
per CLI jederzeit neu erzeugt werden:

| Datei | Schritt | Erzeugung |
|---|---|---|
| `concepts.jsonl` | S5 | `legalrag extract-concepts` |
| `concept_embeddings.npz` | S6 | `legalrag embed-concepts` |
| `concept_clusters.jsonl` | S7 | `legalrag cluster-concepts` |
| `parents.jsonl` | S8 | `legalrag generate-parents` |
| `parents_merged.jsonl` | S9 | `legalrag merge-parents` |

## `concepts.jsonl` (committed)

- **Herkunft**: aus dem LEGALRAG3-Export `batch_all_gpt5mini_normalized/`
  portiert (`scripts/import_legalrag3_concepts.py`).
- **Modell**: `gpt-4o-mini` (Temperatur 0).
- **Umfang**: 13 461 eindeutige Concepts, 65 676 Edges
  (61 976 MENTIONS + 3 700 DEFINES) über 23 079 Cases.
- **Zeilen-Schema**:

  ```json
  {"d_id": "130725",
   "case_slug": "ag-aachen-...",
   "concept_id": "concept_fcf48be...",
   "label": "Direktzahlung an Familie",
   "normalized_label": "direktzahlung an familie",
   "concept_type": "legal_concept" | "procedural_concept",
   "relation": "MENTIONS" | "DEFINES",
   "confidence": 0.9,
   "evidence": "..."}
  ```

## Nachgelagerte Artefakte (committed)

- `concept_embeddings.npz` — S6, L2-normalisierte gBERT-Embeddings
  (`deutsche-telekom/gbert-large-paraphrase-cosine`, 1024d) pro Concept-Label
- `concept_clusters.jsonl` — S7, Union-Find-Cluster bei cosine ≥ 0.72
- `parents.jsonl` — S8, ein LLM-benannter Oberbegriff pro Cluster
- `parents_merged.jsonl` — S9, LLM-konsolidierte Parent-Merges (vgl.
  Gesamtdoku §17: „Prozesskostenhilfe" sammelt verwandte Parents)

## Konsistenz prüfen

```bash
legalrag check-concepts
```

Zeigt, wie viele der aktuellen Subset-`d_id`s tatsächlich Concepts haben.
Die Datei deckt **23 079 / 26 290** Cases ab (~87,7 %). Die Lücke
(~3 200 Cases ohne Concepts) lässt sich später per
`legalrag extract-concepts --only-missing` schließen (Block II).

Die Coverage ist **unabhängig von `--query-fraction`**: Der Doc-Korpus ist
in beiden Varianten (20 % und 100 % Queries) identisch 26 290 Cases stark.
