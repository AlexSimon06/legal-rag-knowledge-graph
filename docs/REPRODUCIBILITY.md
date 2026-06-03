# Reproduzierbarkeit

Die Pipeline reproduziert die qrel-basierten Retrieval-Metriken der
Bachelorarbeit aus dem versionierten Code und den mitgelieferten
Semantik-Artefakten.

## Deterministische Schritte

Diese Schritte sind deterministisch bzw. über feste Parameter kontrolliert:

- GerDaLIR-Subset mit `seed=42`
- BM25-Indexaufbau
- Concept-Clustering aus den mitgelieferten Concepts
- Graph-CSV-Export
- Evaluation gegen die GerDaLIR-Qrels

## Externe Abhängigkeiten

Nicht vollständig im Repository enthalten sind:

- GerDaLIR-Rohdaten
- HuggingFace-Modell-Download
- Neo4j-Datenbankzustand
- OpenAI-Aufrufe für neue, nicht im Cache enthaltene LLM-Anfragen

Die Standard-Reproduktion nutzt mitgelieferte Semantik-Artefakte und führt die
LLM-Schritte S5, S8 und S9 nicht erneut aus. Zusätzlich liegt der LLM-Cache
unter `data/cache/llm/` bei.

## Verifizierte Metriken

Ein Docker-Lauf über die sechs in der Bachelorarbeit evaluierten Modi
reproduzierte die in Kapitel 5 berichteten Werte mit Abweichungen von höchstens
etwa 0,001. Die Ergebnistabelle steht im README.

| BA-Name | CLI-Modus |
| --- | --- |
| BM25 | `bm25` |
| GraphRRF | `lr3_full` |
| TopicFirst | `matcha` |
| SeedExpand | `mokka` |
| TriFusion | `schmaus` |
| LLMPlan | `sandor` |

## Laufzeit

Docker Desktop auf macOS reicht Apple MPS/Metal nicht an Linux-Container durch.
Graph-Modi mit Query-Embeddings laufen im Container daher auf CPU. Für lokale
Auswertungen kann die Python-Anwendung außerhalb von Docker laufen, während
Neo4j weiterhin per Docker bereitgestellt wird.

## LLM-as-a-Judge

Der LLM-Judge ist implementiert (`legalrag judge`), wird aber nicht als Teil
des Standardlaufs ausgeführt. Er nutzt vorhandene Einträge in
`data/cache/llm/`; für neue Anfragen ist ein OpenAI-Key erforderlich.

