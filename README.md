# Legal RAG Knowledge Graph

Retrieval-System für deutsche Rechtsprechung, das **BM25** mit einer
**LLM-normalisierten Knowledge-Graph-Augmentation** kombiniert und per
**LLM-as-a-Judge** bewertet. Das Repository enthält eine Docker-Konfiguration
für Neo4j und die Python-Anwendung; die Pipeline ist über die CLI ausführbar.

Kernidee:

1. **BM25** als primärer Retriever.
2. **Knowledge-Graph-Augmentation**: LLM-extrahierte und -normalisierte Concepts
   verbinden Fälle über einen Neo4j-Graphen und liefern zusätzliche, lexikalisch
   unerreichbare Treffer.
3. **LLM-as-a-Judge** zur Relevanzbewertung.

Referenzdatensatz ist [GerDaLIR](https://github.com/lavis-nlp/GerDaLIR)
(Wrzalik & Krechel, 2021).

---

## Voraussetzungen

- [Docker](https://docs.docker.com/get-docker/) + Docker Compose v2
- OpenAI-API-Key (nur für eigene Indexierung / den Judge — die teuren
  LLM-Artefakte sind bereits mitgeliefert, siehe unten)
- ca. 5–6 GB freier Plattenplatz (Rohdaten + Modell-Cache + Graph)

---

## Schnellstart

```bash
# 1. Secrets anlegen
cp .env.example .env
#    .env bearbeiten: NEO4J_PASSWORD und (optional) OPENAI_API_KEY / HF_TOKEN setzen

# 2. Neo4j starten + App-Image bauen
docker compose up -d neo4j
docker compose build app

# 3. Komplette Pipeline (inkl. GerDaLIR-Download) ausführen
./scripts/run_pipeline.sh
```

Einzelne CLI-Befehle laufen über `docker compose run --rm app <command>`:

```bash
docker compose run --rm app --help          # alle Kommandos
docker compose run --rm app show-config     # aktive Konfiguration
docker compose run --rm app check-data      # Datenstatus
```

Der **Neo4j-Browser** ist nach `docker compose up -d neo4j` unter
<http://localhost:7474> erreichbar (User `neo4j`, Passwort aus `.env`).

---

## Daten

Die großen Daten liegen **nicht** im Repository. Sie werden lokal bzw. im
Container deterministisch mit `seed=42` erzeugt. Mitgeliefert sind nur die
kleineren Semantik-Artefakte unter `data/processed/semantics/`:

| Datei | Inhalt |
|-------|--------|
| `concepts.jsonl` | LLM-extrahierte Concepts pro Fall (S5, teuerster Schritt) |
| `concept_clusters.jsonl` | Concept-Cluster (S7) |
| `parents.jsonl` | LLM-Oberbegriffe pro Cluster (S8) |
| `parents_merged.jsonl` | thematisch gemergte Parents (S9) |

`concepts.jsonl` ist byte-identisch zu dem, was aus dem `seed=42`-Subset
hervorgeht, und passt damit zur per CLI neu erzeugten `collection.tsv`.

Nicht versioniert werden Rohdaten, BM25-Index, Graph-CSVs, Retrieval-Runs,
Evaluationen, Modell-Caches und Docker-Volumes. Der LLM-Cache unter
`data/cache/llm/` ist in dieser Abgabe enthalten. Details:
[`docs/DATA.md`](docs/DATA.md).

Schneller Funktionstest nach dem Pipeline-Aufbau:

---

## Pipeline (End-to-End)

Die Schritte sind idempotent und werden vom Skript `scripts/run_pipeline.sh`
orchestriert. Manuell (jeweils `docker compose run --rm app …`):

```bash
# Phase A — Daten
download                 # S1  GerDaLIR-Rohdaten ziehen (~2 GB)
build-subset             # S2  20 %-Subset (seed=42)
check-data               # S3  Zählstände prüfen

# Phase B — BM25-Baseline
build-bm25               # S4  BM25-Index

# Phase C — Semantik & Parents (Artefakte mitgeliefert)
check-concepts           #     Konsistenz von concepts.jsonl prüfen
embed-concepts           # S6  gBERT-Embeddings (lädt Modell ~1.3 GB)
cluster-concepts         # S7  FAISS + Union-Find
# generate-parents / merge-parents (S8/S9) brauchen OpenAI — mitgeliefert

# Phase D — Graph
export-graph-csv         # S10 Node-/Edge-CSVs
import-graph --reset     # S11 Import nach Neo4j (per Bolt-Batches)

# Phase E — Retrieval & Evaluation
retrieve --split dev --mode lr3_full   # S12
evaluate --split dev --mode lr3_full   # S13
judge    --split dev --mode lr3_full   # S14 optional (OpenAI)
```

Ausführliche Schrittbeschreibung: [`docs/ablaufplan.md`](docs/ablaufplan.md).
Hinweise zur Reproduzierbarkeit: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

### Hinweis zum LLM-Cache
Der mitgelieferte LLM-Cache deckt die in der Arbeit verwendeten 100-Query-
Judge-/Planner-Läufe ab. Für reproduzierbare Läufe ohne eigenen OpenAI-Key
sollten die LLM-basierten Schritte daher mit `--limit 100` ausgeführt werden,
z. B.:
```bash
docker compose run --rm app judge --split dev --mode bm25 --limit 100
docker compose run --rm app judge --split dev --mode lr3_full --limit 100

### Retrieval-Modi

Die Bachelorarbeit evaluiert **sechs** Modi. Ihre Arbeitsnamen im Text
unterscheiden sich von den CLI-Implementierungsnamen (`--mode`):

| BA-Name | CLI-Modus |
| :--- | :--- |
| BM25 | `bm25` |
| GraphRRF | `lr3_full` |
| TopicFirst | `matcha` |
| SeedExpand | `mokka` |
| TriFusion | `schmaus` |
| LLMPlan | `sandor` |

Vollständige 1-zu-1-Zuordnung samt Beschreibung: [`docs/MODE_MAPPING.md`](docs/MODE_MAPPING.md).
Alle sechs Modi auf einmal durchlaufen: `./scripts/run_thesis_modes.sh`.

`--mode` akzeptiert daneben weitere, nicht in der Arbeit evaluierte
Entwicklungs-Modi (siehe `docker compose run --rm app retrieve --help`).

---

## Projektstruktur

```
legal-rag-knowledge-graph/
├── Dockerfile               App-Image (Python 3.10 + legalrag-CLI)
├── docker-compose.yml       Neo4j-Service + App-Service
├── .env.example             Vorlage für Secrets/Config
├── requirements.txt         gepinnte Dependencies
├── pyproject.toml           Paketdefinition (entry point: legalrag)
├── scripts/
│   ├── run_pipeline.sh      End-to-End-Orchestrierung
│   ├── run_thesis_modes.sh  Reproduktion der sechs BA-Modi
│   ├── reset_generated.sh   lokaler Reset generierter Artefakte
│   ├── check_repo_clean.sh  Prüfung vor GitHub-Upload
│   └── analysis/            optionale Analyse-/Visualisierungs-Skripte
├── src/legalrag/            Python-Paket (Pipeline-Module + CLI)
├── data/processed/semantics/  mitgelieferte LLM-Artefakte
└── docs/                    Ablaufplan + Dokumentation
```

---

## Hinweise / Troubleshooting

- **Plattform/Architektur**: Die Dependencies sind auf `torch==2.2.2` +
  `faiss-cpu==1.8.0.post1` gepinnt. Auf Apple Silicon werden die
  linux/arm64-Wheels verwendet. Falls ein Build fehlschlägt, kann im
  `app`-Service `platform: linux/amd64` gesetzt werden (läuft dann emuliert
  und langsamer).
- **Speicher**: Der Passage-Import (`nodes_passage.csv`, ~459 MB) wird in
  Bolt-Batches gestreamt; der Neo4j-Heap ist in `docker-compose.yml` auf 2 GB
  gesetzt. Bei sehr großen Graphen ggf. erhöhen.
- **Modell-Cache**: Das gBERT-Modell wird beim ersten `embed-concepts`-Lauf
  geladen und im Volume `hf_cache` zwischengespeichert.
- **OpenAI**: Nur `extract-concepts`, `generate-parents`, `merge-parents` und
  `judge` benötigen einen API-Key. Der Standard-Reproduktionspfad kommt mit den
  mitgelieferten Artefakten und dem LLM-Cache ohne erneute Ausführung dieser
  Schritte aus.
- **Lokale Ausführung**: Die App kann auch ohne Docker-Container laufen, z. B.
  mit Neo4j aus Docker und Python lokal. Siehe
  [`docs/RUNNING_WITHOUT_DOCKER.md`](docs/RUNNING_WITHOUT_DOCKER.md).
- **Fehlersuche**: Häufige Probleme und Lösungen stehen in
  [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
- **Reset**: Lokal erzeugte Pipeline-Artefakte können mit
  `./scripts/reset_generated.sh` entfernt werden. Der LLM-Cache und die
  mitgelieferten Semantik-Artefakte bleiben erhalten.
- **Upload-Check**: Vor dem Hochladen kann `./scripts/check_repo_clean.sh`
  prüfen, ob große Daten und lokale Secrets ignoriert sind.

---

## Verifizierte Reproduktion

Ein Lauf über alle sechs Modi im Docker-Container reproduzierte die
qrel-basierten Metriken der Bachelorarbeit (Dev-Split, 2.460 Queries) mit
Abweichungen von höchstens etwa 0,001:

| Modus (BA-Name) | CLI-Modus | MRR (Docker / BA) | R@10 (Docker / BA) | R@100 (Docker / BA) | Hit@10 (Docker / BA) |
|---|---|---|---|---|---|
| BM25 | `bm25` | 0.5175 / 0,5175 | 0.6520 / 0,6520 | 0.7902 / 0,7902 | 0.6801 / 0,6801 |
| TriFusion | `schmaus` | 0.5134 / 0,5134 | 0.6468 / 0,6468 | 0.7792 / 0,7792 | 0.6748 / 0,6748 |
| TopicFirst | `matcha` | 0.4989 / 0,4989 | 0.6291 / 0,6291 | 0.7849 / 0,7849 | 0.6565 / 0,6565 |
| SeedExpand | `mokka` | 0.4987 / 0,4986 | 0.6381 / 0,6373 | 0.7792 / 0,7792 | 0.6663 / 0,6654 |
| GraphRRF | `lr3_full` | 0.4043 / 0,4048 | 0.6190 / 0,6192 | 0.7884 / 0,7884 | 0.6484 / 0,6488 |
| LLMPlan | `sandor` | 0.1837 / 0,1841 | 0.3486 / 0,3482 | 0.5999 / 0,6001 | 0.3772 / 0,3768 |

BA-Referenz: Kapitel 5, Abschnitt „Qrel-basierte Metriken". Die Reports der
einzelnen Modi liegen nach einem Lauf unter
`data/processed/evaluation/dev_<modus>.json`. Reproduzieren mit:
`./scripts/run_thesis_modes.sh`.

---

## Lizenz

MIT.
