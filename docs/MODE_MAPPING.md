# Retrieval-Modi: Arbeitsname ↔ CLI-Implementierungsname

Die Bachelorarbeit evaluiert sechs Retrieval-Modi. Im Text und in den
Ergebnistabellen werden Arbeitsnamen verwendet. In der CLI
(`legalrag retrieve --mode <name>`) stehen die internen Implementierungsnamen.
Die folgende Tabelle ordnet beide Bezeichnungen zu.

Quelle der Zuordnung: `KAPITEL_4_METHODIK.md`, Abschnitt 4.4 (Tabelle der
Retrieval-Modi).

## 1-zu-1-Zuordnung

| BA-Arbeitsname | CLI-Modus (`--mode`) | Retrieval-Prinzip | Rolle im Untersuchungsdesign |
| :--- | :--- | :--- | :--- |
| **BM25** | `bm25` | Okapi-BM25 allein | Lexikalische Baseline |
| **GraphRRF** | `lr3_full` | BM25 (hochgewichtet) + alle Graph-Kanäle, Fusion per RRF | Maximale gleichzeitige Nutzung aller Signale |
| **TopicFirst** | `matcha` | Query-Embedding → ParentMerged-Topics → Concepts → Cases, adaptiver CombSUM mit BM25 | Top-down-Exploration über die Topic-Ebene |
| **SeedExpand** | `mokka` | Multi-Source-Concept-Seeds + Sibling-Expansion über ParentMerged, adaptiver CombSUM mit BM25 | Bottom-up-Exploration aus Passage-Treffern |
| **TriFusion** | `schmaus` | Gewichtete Kombination aus BM25-, TopicFirst- und SeedExpand-Kanal | Kompensation von Schwächen einzelner Graph-Pfade |
| **LLMPlan** | `sandor` | Pro Anfrage LLM-generierter Retrieval-Plan (BM25-Reformulierung, Concept-, Topic-, Expansionsgewichte) | Obere Grenze an Flexibilität |

## Beispielaufrufe

```bash
docker compose run --rm app retrieve --split dev --mode bm25        # BM25
docker compose run --rm app retrieve --split dev --mode lr3_full    # GraphRRF
docker compose run --rm app retrieve --split dev --mode matcha      # TopicFirst
docker compose run --rm app retrieve --split dev --mode mokka       # SeedExpand
docker compose run --rm app retrieve --split dev --mode schmaus     # TriFusion
docker compose run --rm app retrieve --split dev --mode sandor      # LLMPlan
```

Die Evaluations-Reports werden als `data/processed/evaluation/<split>_<cli-modus>.json`
abgelegt (z. B. `dev_lr3_full.json` für GraphRRF).

## Hinweise

- **`sandor` (LLMPlan)** ruft pro Query ein LLM auf. Ohne gültigen
  `OPENAI_API_KEY` läuft er nur für Queries, deren Plan bereits im LLM-Cache
  (`data/cache/llm/`) liegt. Die übrigen fünf Modi benötigen keinen Key.
- Die CLI enthält darüber hinaus weitere, nicht in der Arbeit evaluierte
  Entwicklungs-/Experimentier-Modi (u. a. `graph`, `augmented`,
  `augmented_ftemb`, `graph_passage`, `lr3_replica`, `lr3_adaptive`,
  `full_graph`, `barista`, `dense`, `dense_bm25`). Für die Reproduktion der
  BA-Ergebnisse sind die sechs oben gelisteten Modi relevant.
