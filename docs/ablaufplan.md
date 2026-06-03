# Ablaufplan — Legal RAG Knowledge Graph

End-to-End-Pipeline für die Replikation der Bachelorarbeit. Jeder Schritt
hat **genau eine Verantwortung**, ist ein eigener CLI-Befehl, idempotent und
unabhängig wiederholbar. Jeder Schritt produziert nachvollziehbare
Zwischen-Artefakte unter `data/`.

## Pipeline-Überblick

```
┌─────────────────────┐
│  Phase A — Daten    │   S0 Setup
│                     │   S1 download
│                     │   S2 build-subset
│                     │   S3 check-data
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Phase B — BM25     │   S4 build-bm25
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Phase C — Semantik │   S5 extract-concepts      (LLM, pro Fall)
│                     │   S6 embed-concepts        (gBERT → Vektoren)
│                     │   S7 cluster-concepts      (FAISS + Union-Find)
│                     │   S8 generate-parents      (LLM: Cluster → Oberbegriff)
│                     │   S9 merge-parents         (LLM: äquivalente Parents mergen)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Phase D — Graph    │   S10 export-graph-csv
│                     │   S11 import-graph         (Neo4j)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Phase E — Eval     │   S12 retrieve             (BM25 + Augmentation)
│                     │   S13 evaluate             (Metriken)
│                     │   S14 judge                (optional: LLM-as-a-Judge)
└─────────────────────┘
```

Datenfluss (vereinfacht):

```
data/raw/  ──S2──▶  data/collection.tsv  ──S4──▶  data/processed/bm25/index/
                           │
                           └──S5──▶  concepts.jsonl
                                           │
                                           ├──S6──▶  concept_embeddings.npz
                                           │              │
                                           │              └──S7──▶  concept_clusters.jsonl
                                           │                              │
                                           │                              └──S8──▶  parents.jsonl
                                           │                                              │
                                           │                                              └──S9──▶  parents_merged.jsonl
                                           │                                                              │
                                           └──────────────────────S10──────────────────────────────┐     │
                                                                                                   ▼     ▼
                                                                                              data/processed/graph_csv/
                                                                                                   │
                                                                                                   └──S11──▶  Neo4j
                                                                                                                  │
                                                                  data/processed/bm25/index/ ────S12─────────▶ │
                                                                                                                  ▼
                                                                                                         retrieval_runs/
                                                                                                                  │
                                                                                                                  ├──S13──▶ evaluation/<split>_<mode>.json
                                                                                                                  └──S14──▶ judge/<split>_<mode>.jsonl
```

---

# Eigene Datensätze einspielen (statt GerDaLIR)

Die Pipeline ist ab S3 (``check-data``) **datensatz-agnostisch**. Sie kennt
nur ein TSV-Layout unter ``data/``:

```
data/collection.tsv              case_id<TAB>passage   (Zeilen mit gleichem
                                                       case_id müssen zusammen)
data/refmap.tsv      (optional)  case_id<TAB>slug
data/queries/queries.<split>.tsv q_id<TAB>text
data/qrels/qrels.<split>.tsv     q_id<TAB>case_id
```

Wer dieses Layout direkt erzeugen kann, muss nichts weiter tun — alle
weiteren Schritte (S4 BM25 → S14 Judge) laufen unverändert.

Für IR-Standardformate gibt es einen Adapter:

```bash
# TREC-typisches Setup: separate Topics/Qrels pro Split + Collection.
# Akzeptiert Topics als TREC-XML (<top><num>...</num><title>...</title></top>)
# oder als kompaktes TSV; Qrels als 4-spaltig (q_id iter d_id rel) oder als
# 2-spaltiges TSV; Collection als TSV oder JSONL.
legalrag prepare-dataset \
    --name gerlerb \
    --collection /pfad/gerlerb/collection.tsv \
    --queries dev=/pfad/gerlerb/topics.dev.xml \
    --qrels   dev=/pfad/gerlerb/qrels.dev \
    --queries test=/pfad/gerlerb/topics.test.xml \
    --qrels   test=/pfad/gerlerb/qrels.test
```

Was dabei passiert (`src/legalrag/datasets.py`):

1. **Collection** wird gestreamt gelesen, alle Passagen pro ``case_id``
   zusammengezogen (das verlangt ``data.load_cases``) und nach
   ``data/collection.tsv`` geschrieben.
2. **Queries** pro Split werden in ``data/queries/queries.<split>.tsv``
   abgelegt — TREC-XML wird in ``q_id<TAB>title`` flachgeklopft.
3. **Qrels** werden in ``data/qrels/qrels.<split>.tsv`` geschrieben.
   Bei TREC-4-Spalten-Qrels werden nur Zeilen mit ``rel > 0`` übernommen
   (Standard-TREC-Konvention: ``rel == 0`` markiert geprüft-und-irrelevant).
4. Ein Manifest landet unter ``data/manifests/dataset_manifest.json``.

> Die GerDaLIR-Schritte ``S1 download`` und ``S2 build-subset`` (siehe unten)
> sind **GerDaLIR-spezifisch** — sie kennen den lavis.cs.hs-rm.de-Endpoint
> und das deterministische Subset-Verfahren der Bachelorarbeit. Für jeden
> anderen Korpus benutze stattdessen ``prepare-dataset``.

---

# Phase A — Daten (GerDaLIR-Standardweg)

## S0 — Setup (einmalig)

**Ziel**: Python-Umgebung, Paket installieren, Secrets setzen.

```bash
cd legal-rag-knowledge-graph
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

cp .env.example .env
# .env editieren: NEO4J_PASSWORD, OPENAI_API_KEY
```

**Allgemeine Voraussetzungen**

| Komponente          | Version      | Wo gebraucht               |
|---------------------|--------------|----------------------------|
| Python              | ≥ 3.10       | alle Schritte              |
| `pip`, `venv`       | aktuell      | S0                         |
| Internet            | —            | S0, S1, S6, S12 (Modelle)  |
| OpenAI-API-Key      | —            | S5, S8, S9, S14 (optional) |
| Neo4j ≥ 5           | lokal        | S11, S12                   |
| Freier Speicher     | ≈ 6 GB       | gesamt                     |
| RAM                 | ≥ 8 GB       | S4, S12                    |
| GPU/MPS             | optional     | beschleunigt S6            |

**Pro Schritt werden unten nur die zusätzlichen Requirements genannt**, die
über diese Basis hinausgehen.

---

## S1 — Rohdaten laden

**Ziel**: Offizielle GerDaLIR-Dateien von
[lavis.cs.hs-rm.de](https://lavis.cs.hs-rm.de/storage/gerdalir/data) nach
`data/raw/` holen.

```bash
legalrag download
```

**Lädt**
| Datei                 | Größe (dekomp.) | Inhalt                             |
|-----------------------|-----------------|------------------------------------|
| `collection.tsv.gz`   | 2.0 GB          | 3 095 383 Passagen / 131 446 Docs |
| `queries.tar.gz`      | 127 MB          | 122 975 Queries (train/dev/test)  |
| `qrels.tar.gz`        | 1.7 MB          | 144 324 Labels (train/dev/test)   |
| `filemap.tsv.gz`      | 6.2 MB          | Mapping d_id → slug + Aktenzeichen |

**Output**: `data/raw/collection.tsv`, `data/raw/refmap.tsv`,
`data/raw/queries/queries.{train,dev,test}.tsv`,
`data/raw/qrels/qrels.{train,dev,test}.tsv`

**Requirements**: Internetverbindung, ≈ 2.2 GB freier Speicher.
**Laufzeit**: ~5–15 min, idempotent.

---

## S2 — Subset bauen

**Ziel**: Deterministisches Subset aus den Rohdaten schneiden.

```bash
legalrag build-subset                        # default: 20 % Queries, seed=42
legalrag build-subset --query-fraction 1.0   # volle Evaluation auf allen Queries
legalrag build-subset --seed 123             # alternativer Seed
```

**Logik** (Port aus `legalRAG/src/benchmark/build_subset.py`, byte-identisch
verifiziert für `query_fraction=0.2`):

1. Pro Split `query_fraction` der Queries ziehen (sortiert nach `q_id`, dann
   `rng.sample` mit festem Seed).
2. Alle Qrels zu diesen Queries behalten → `relevant_doc_ids`.
3. Distraktoren bis `⌈doc_fraction · |alle_d_ids|⌉` auffüllen (praktisch
   bleibt es bei ~26 290, weil die Qrels fast den ganzen Korpus abdecken).
4. `collection.tsv` **streaming** filtern.
5. `refmap.tsv` auf gewählte d_ids zuschneiden.

**Erwartete Zählstände**

| Entität       | `--query-fraction 0.2` | `--query-fraction 1.0` |
|---------------|-----------------------:|-----------------------:|
| Dokumente     |                 26 290 |                 26 290 |
| Queries dev   |                  2 460 |                 12 298 |
| Queries test  |                  2 460 |                 12 298 |
| Queries train |                 19 676 |                 98 379 |
| Qrels dev     |              ~2 900    |              ~14 600   |

> **Wichtig**: Der Dokumentenkorpus ist in beiden Varianten identisch,
> weil die Qrels (auch bei 20 % Queries) bereits fast alle d_ids
> abdecken und die Distraktoren auf `⌈0.2·N⌉` auffüllen. Nur die
> Query-Seite verändert sich.

**Output**: `data/collection.tsv`, `data/refmap.tsv`,
`data/queries/*.tsv`, `data/qrels/*.tsv`,
`data/manifests/subset_manifest.json` (Seed + Zählstände).

**Determinismus**: Mit gleichem Seed ist das Subset **byte-identisch** auf
jeder Maschine. Das ist die Voraussetzung dafür, dass die in S5
mitgelieferten Concepts genau auf die hier erzeugten `d_id`s passen
(siehe S5).

**Requirements**: Nur lokal, keine zusätzlichen Abhängigkeiten.
**Laufzeit**: ~2–5 min.

---

## S3 — Daten verifizieren

```bash
legalrag check-data
```

Zählt Fälle / Queries / Qrels pro Split und vergleicht mit dem Subset-Manifest.
Muss die Zahlen aus S2 exakt reproduzieren.

**Requirements**: keine.
**Laufzeit**: < 1 min.

---

# Phase B — BM25-Baseline

## S4 — BM25-Index (geplant)

**Ziel**: Lexikalischer Baseline-Retriever.

```bash
legalrag build-bm25
```

- Algorithmus: `bm25s.BM25`, `method="robertson"`, `k1=1.5`, `b=0.75`.
  Gleiche Okapi-BM25-Formel wie der akademische Standard (`rank_bm25.BM25Okapi`),
  aber vektorisiert über eine CSC-Sparse-Matrix — pro Query nur eine
  Matrix-Vektor-Multiplikation statt Python-Loop über alle Docs.
  Scores sind bis auf Floating-Point-Rauschen identisch.
- Tokenisierung: eigener Unicode-Tokenizer (`\w+`, lowercased). Wird separat
  aufgerufen und das Ergebnis an `bm25s` übergeben — so bleiben Tokens
  identisch zur früheren Pipeline.
- Eine BM25-Einheit = **ein Case** (Passagen konkateniert).
- Input: `data/collection.tsv`
- Output: `data/processed/bm25/index/` — Verzeichnis mit CSC-Matrix,
  Parametern und `doc_ids.json`.
- Smoke-Test: `legalrag search "<query>" --top-k 10`

**Requirements**: `bm25s` (über `pip install -e .` schon dabei),
≥ 4 GB RAM für den Index.
**Laufzeit**: ~3–5 min für den Index-Build; pro Query später ~2–4 ms
(5–10× schneller als `rank_bm25`, was auf `--split all` mit 24 596 Queries
den Retrieval-Lauf von ~15 min auf ~1–2 min drückt).

---

# Phase C — Semantik-Extraktion & Parent-Building

## S5 — Concept-Extraktion (LLM) — vor-berechnet, mitgeliefert

**Ziel**: Pro Fall eine Liste juristischer Concepts + Statute-Refs erzeugen.

> **Besonderheit**: Dieser Schritt ist **der einzige teure/langlaufende**
> der gesamten Pipeline und deshalb als **fertiges Artefakt** im Repo enthalten.
> Voraussetzung: Das Subset aus S2 ist deterministisch (`seed=42`) → die
> ausgelieferten `d_id`s stimmen 1:1 mit den mitgelieferten Concepts überein.
>
> Du kannst den Schritt also **überspringen**. Der Regenerierungs-Befehl bleibt
> als Option, z. B. wenn du das Modell wechseln oder den Prompt anpassen willst.

**Mitgeliefertes Artefakt** (unter `data/processed/semantics/`):
- `concepts.jsonl` — eine Zeile pro Concept-Vorkommen (`d_id, concept_id, label,
  normalized_label, concept_type, relation, confidence, evidence`).

**Herkunft**: portiert aus `LEGALRAG3/.../batch_all_gpt5mini_normalized/`
(LLM: `gpt-4o-mini`, Temperatur 0). Siehe
`scripts/import_legalrag3_concepts.py` und
`data/processed/semantics/README.md` für Details.

**Umfang**:
- 13 461 eindeutige Concepts,
- 65 676 Concept-Edges (61 976 `MENTIONS` + 3 700 `DEFINES`),
- verteilt auf **23 079 von 26 290 Cases** des Subsets (~87,7 % Coverage).

Die ~3 200 Cases ohne Concepts haben keine erfolgreiche LLM-Extraktion
durchlaufen (leere/zu kurze Texte, Parse-Fehler). Retrieval für diese
Cases funktioniert über BM25 weiterhin; sie tragen lediglich **kein
Graph-Signal** bei.

**Verifikation** (kein LLM-Call):
```bash
legalrag check-concepts           # prüft d_id-Konsistenz vs. data/collection.tsv
```

**Optionale Regenerierung / Backfill**:
```bash
legalrag extract-concepts                   # alles neu (teuer, ~1-3 h)
legalrag extract-concepts --only-missing    # nur die fehlenden ~3 200 Cases
```

- Modell: `gpt-4o-mini`, strukturierte Ausgabe (`response_format=json_schema`).
- Pro Fall max. ~15 Concepts (z. B. „Einstweiliger Rechtsschutz gem.
  § 123 VwGO", „Verhältnismäßigkeitsprüfung").
- Checkpointing pro Fall → Abbruch/Fortsetzung sicher.
- Input: `data/collection.tsv`.
- Output: `concepts.jsonl` wird erweitert (append oder overwrite je nach Flag).

**Requirements (nur für Regenerierung)**: `OPENAI_API_KEY` in `.env`,
stabile Internetverbindung, ca. **30–60 min** Laufzeit (voll: 1–3 h).

---

## S6 — Concept-Embeddings

**Ziel**: Vektor-Repräsentation jedes Concept-Labels — Grundlage sowohl für
S7 (Clustering) als auch für einen Retrieval-Channel in S12.

```bash
legalrag embed-concepts
```

- Modell: `deutsche-telekom/gbert-large-paraphrase-cosine` (sentence-transformers)
- Normalisiert (`normalize_embeddings=True`) → Cosine ≡ Dot-Product
- Input: deduplizierte Labels aus `concepts.jsonl`
- Output: `data/cache/concept_embeddings.npz`
  (`concept_ids`, `concept_labels`, `embeddings[N, 1024]`)
- Kein LLM, lokale Inferenz

**Requirements**: `sentence-transformers` (schon über `pip install -e .`),
erster Lauf lädt gBERT (~1.4 GB) aus HuggingFace nach, GPU/MPS optional.
**Laufzeit**: ~5–10 min auf CPU, ~1 min auf GPU/MPS.

---

## S7 — Concept-Clustering (FAISS + Union-Find)

**Ziel**: Ähnliche Concepts in Cluster gruppieren — **Vorstufe** für die
LLM-Oberbegriffs-Generierung.

```bash
legalrag cluster-concepts --sim-threshold 0.72
```

Verfahren (aus LEGALRAG3 `build_concept_hierarchy.py`):
1. **FAISS**-Nachbarsuche (`IndexFlatIP`, `k=200`) über die Embeddings
2. **Union-Find** mit Cosine-Schwelle `sim ≥ 0.72`
3. Cluster mit `size < 2` verwerfen (bleiben Singletons)
4. Für jeden Cluster einen deterministischen Seed wählen (kürzestes Label)

- Input: `concept_embeddings.npz`
- Output: `data/processed/semantics/concept_clusters.jsonl`
  - Ein Record pro Cluster: `cluster_id`, `seed_concept_id`, `member_concept_ids`
- Erwartung: ~1 500–2 000 Cluster (Multi-Member) + ~3 000 Singletons
- Kein LLM

**Requirements**: `faiss-cpu` (schon dabei), ~2 GB RAM.
**Laufzeit**: ~2–5 min.

---

## S8 — Parent-Generierung (LLM: Cluster → Oberbegriff)

**Ziel**: Für jeden Cluster einen **allgemeinen juristischen Oberbegriff**
erzeugen. Das ist der Kernschritt der Thesis — er reduziert die
Konzept-Granularität und ermöglicht die Graph-Kanäle.

```bash
legalrag generate-parents                        # default: 4 Worker
legalrag generate-parents --workers 8            # schneller, mehr Parallelität
legalrag generate-parents --max-members-in-prompt 20
```

**Verfahren** (`src/legalrag/llm_parents.py`):
1. Lade `concept_clusters.jsonl` (Output S7).
2. **Singletons** (Cluster mit 1 Mitglied) werden ohne LLM-Call abgefackelt:
   `parent_label = member_label`.
3. **Multi-Cluster** gehen parallel (ThreadPool) an den LLM:
   - System-Prompt: „Finde einen 1-3-Wort-Oberbegriff (Nominativ Singular),
     der alle Mitglieder subsumiert."
   - Strukturierte Ausgabe (`{parent_label, parent_type}`).
4. `parent_id = parent_<sha1(normalized_label)[:16]>` → deterministisch.

**Input**: `data/processed/semantics/concept_clusters.jsonl`
**Output**: `data/processed/semantics/parents.jsonl`, eine Zeile pro Cluster:
```json
{"parent_id": "parent_...", "cluster_id": "cl_000042",
 "parent_label": "Mietminderung", "parent_type": "legal_concept",
 "member_concept_ids": [...], "member_labels": [...],
 "source": "llm"}
```

**Cache**: Jeder LLM-Call wird nach `data/cache/llm/<hash>.json` geschrieben.
Reruns sind gratis.

**Requirements**: `OPENAI_API_KEY`, Internet. Default-Modell: `gpt-5`
(ueberschreibbar via `OPENAI_NORMALIZATION_MODEL`).
**Laufzeit**: ~20–40 min fuer ~400 Multi-Cluster bei 4 Workern (GPT-5
braucht 5–20 s pro Call wegen Reasoning; mit `gpt-4o-mini` ~5–10 min).

---

## S9 — Parent-Merging (Embedding-Pre-Filter + LLM-Verifikation)

**Ziel**: Äquivalente Parents aus S8 zusammenführen (z. B.
„Mietminderung" und „Minderung der Miete"). Direkt paarweise LLM-Calls
wären O(N²); daher kombinieren wir Embeddings und LLM:

```bash
legalrag merge-parents                                    # default: sim=0.70 (LLM entscheidet)
legalrag merge-parents --sim-threshold 0.80 --neighbor-k 30
```

**Verfahren** (`src/legalrag/llm_merge.py`):
1. **Embedding-Pre-Filter**: Parent-Labels werden per gBERT embedded (reuse
   `embeddings.embed_labels`), FAISS-KNN mit `sim_threshold=0.70` liefert
   Kandidatengruppen via Union-Find. Die Schwelle ist bewusst locker —
   die eigentliche juristische Entscheidung trifft der LLM in Schritt 2.
2. **LLM-Verifikation** pro Kandidatengruppe ≥ 2 Mitglieder:
   - Input an LLM: ID + Label + Top-3 Children pro Parent.
   - Output: Liste synonymer ID-Gruppen (strukturiert via JSON-Schema).
   - Regel im Prompt: Nur mergen, wenn praktisch austauschbar; Ober-/Unterbegriff-Beziehung nicht mergen.
3. **Finale Union-Find** auf LLM-Verdikten → Merge-Klassen.
4. Für jede Klasse: `canonical_label = Label des ersten alphabetisch sortierten Parents`.

**Input**: `data/processed/semantics/parents.jsonl`
**Output**: `data/processed/semantics/parents_merged.jsonl`, eine Zeile pro Merge-Klasse:
```json
{"parent_merged_id": "parentm_...", "canonical_label": "Mietminderung",
 "canonical_type": "legal_concept",
 "source_parent_ids": ["parent_a", "parent_b"],
 "all_member_concept_ids": [...]}
```

**Erwartung**: ~15–25 % Reduktion der Parent-Zahl.

**Requirements**: `OPENAI_API_KEY`, Internet. Default-Modell: `gpt-5`
(ueberschreibbar via `OPENAI_NORMALIZATION_MODEL`).
gBERT-Modell muss bereits aus S6 im HF-Cache liegen.
**Laufzeit**: ~10–30 min mit `gpt-5`, ~5–15 min mit `gpt-4o-mini`.

---

# Phase D — Graph

## S10 — Graph-CSVs exportieren

**Ziel**: Node- und Edge-Listen als CSVs schreiben — trennt den reinen
Schreibvorgang sauber vom Neo4j-Import und ermöglicht Debugging
(in Excel/Pandas sichtbar).

```bash
legalrag export-graph-csv
```

**Verfahren** (`src/legalrag/graph_export.py`):
1. Streamt `data/collection.tsv` und fasst aufeinanderfolgende Zeilen mit
   gleichem `d_id` zu **Passages** zusammen (Position je Case 0-indexiert).
2. Liest `data/processed/semantics/concepts.jsonl` und dedupliziert nach
   `concept_id`.
3. Liest `data/processed/semantics/parents_merged.jsonl` und zieht die
   `all_member_concept_ids` als Kanten heraus.

**Output** unter `data/processed/graph_csv/`:

| Datei | Spalten |
|---|---|
| `nodes_case.csv` | `d_id, slug` |
| `nodes_passage.csv` | `passage_id, d_id, position, text` |
| `nodes_concept.csv` | `concept_id, label, normalized_label, concept_type` |
| `nodes_parent_merged.csv` | `parent_merged_id, canonical_label, canonical_type` |
| `edges_case_has_passage.csv` | `d_id, passage_id, position` |
| `edges_case_mentions_concept.csv` | `d_id, concept_id, relation, confidence, evidence` |
| `edges_concept_has_parent.csv` | `concept_id, parent_merged_id` |

- Kein LLM, kein DB-Call — rein lokale I/O
- Standard-CSV mit korrekt gequotetem Text (auch mit Tabs/Newlines in
  `text`/`evidence`)

**Requirements**: keine (Python-Stdlib reicht).
**Laufzeit**: ~2–4 min.

---

## S11 — Neo4j-Import

**Ziel**: CSVs aus S10 in Neo4j laden, Constraints + Fulltext-Index anlegen.

```bash
legalrag import-graph                  # Schema + Daten
legalrag import-graph --skip-schema    # nur Daten (wenn Schema schon existiert)
legalrag import-graph --reset          # alles loeschen + neu laden (MATCH (n) DETACH DELETE n)
legalrag import-graph --batch-size 10000
```

**Verfahren** (`src/legalrag/graph_import.py` + `neo4j_client.py`):

1. **Schema** (idempotent):
   ```
   CREATE CONSTRAINT case_d_id IF NOT EXISTS FOR (c:Case) REQUIRE c.d_id IS UNIQUE
   CREATE CONSTRAINT passage_id IF NOT EXISTS FOR (p:Passage) REQUIRE p.passage_id IS UNIQUE
   CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.concept_id IS UNIQUE
   CREATE CONSTRAINT parent_merged_id IF NOT EXISTS FOR (p:ParentMerged) REQUIRE p.parent_merged_id IS UNIQUE
   CREATE FULLTEXT INDEX passage_text IF NOT EXISTS FOR (p:Passage) ON EACH [p.text]
   CREATE FULLTEXT INDEX concept_label IF NOT EXISTS FOR (c:Concept) ON EACH [c.label, c.normalized_label]
   ```

   Der `concept_label`-Index wird in S12 vom Graph-Channel gebraucht, damit
   Query-Tokens direkt gegen Concept-Labels matchen können.

2. **Daten**: Jede CSV wird zeilenweise gestreamt und in Batches von
   `--batch-size` Zeilen per
   `UNWIND $rows AS row MERGE (n:Label {id: row.id}) SET ...`
   geschrieben. MENTIONS und DEFINES landen im selben Batch-Query,
   getrennt per `FOREACH CASE row.relation WHEN ...` → kein APOC nötig.

3. **Idempotent**: Reruns sind sicher, weil alle Writes `MERGE` nutzen
   und Constraints `IF NOT EXISTS` sind.

**Resultierendes Schema**:

```
(:Case {d_id, slug})
   -[:HAS_PASSAGE {position}]-> (:Passage {passage_id, d_id, position, text})
   -[:MENTIONS {confidence, evidence}]-> (:Concept {concept_id, label, normalized_label, concept_type})
   -[:DEFINES {confidence, evidence}]-> (:Concept ...)

(:Concept) -[:HAS_PARENT]-> (:ParentMerged {parent_merged_id, canonical_label, canonical_type})
```

**Erwartete Zählstände** (subset, 20 %-Queries):
- Cases: 26 290
- Passages: ~120 000
- Concepts: ~13 500
- ParentsMerged: ~1 500
- MENTIONS + DEFINES: ~65 700
- HAS_PARENT: ~13 500

**Requirements**: **laufende Neo4j-Instanz** (Neo4j Desktop oder Docker),
`NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` in `.env`.
Neo4j ≥ 5 wegen `CREATE CONSTRAINT ... REQUIRE`.
**Laufzeit**: ~5–10 min bei `batch_size=5000`.

---

# Phase E — Retrieval & Evaluation

## S12 — Retrieval-Lauf

**Ziel**: Für jede Query eines Splits Rankings berechnen und persistieren.
**Getrennt von der Metrik-Berechnung**, damit verschiedene Evaluationen
denselben Lauf wiederverwenden können.

**Split-Wahl**: Der Split trennt nur **Queries**, nie Dokumente — gegen den
kompletten Dokumenten-Korpus (26 290 Cases) wird immer retrieved. Für die
Endmessung wird auf dem `dev`-Split (2 460 Queries) evaluiert — Standard
in IR-Papern und statistisch ausreichend (95%-CI für Recall@10 ca. ±1.5 pp).
Für eine komplette Auswertung über alle 24 596 Queries kann optional
`--split all` (= `train` ∪ `dev` ∪ `test`) verwendet werden.

```bash
# Baseline (Sparse-Index aus S4, kein Neo4j nötig)
legalrag retrieve --split dev --mode bm25       --top-k 100

# GraphRRF (BA-Modus; Neo4j nötig)
legalrag retrieve --split dev --mode lr3_full   --top-k 100

# Alle sechs in der BA evaluierten Modi
./scripts/run_thesis_modes.sh

# Dry-Run auf die ersten 50 Queries
legalrag retrieve --split dev --mode lr3_full --limit 50
```

**Channels**

- **BM25-Channel**: Sparse-Index aus S4 (`bm25s`, CSC-Matrix) → Top-K Cases nach lexikalischem Score.
- **Graph-Channel** (Neo4j): Query → Fulltext gegen `Concept.label` →
  `HAS_PARENT` → geteilte `ParentMerged` → Sibling-Concepts →
  `MENTIONS|DEFINES` zurück zu Cases. Ein Case wird genau dann gefunden,
  wenn er ein Concept enthält, das mit einem Query-Concept unter einem
  gemeinsamen Parent hängt — genau die „lexikalisch entfernte" Relevanz,
  die die Thesis adressiert.
- **Fusion**: Reciprocal Rank Fusion.
  `score(d) = Σ_channel 1 / (k + rank_channel(d))`, default `k=60`.
  RRF braucht keine Score-Normalisierung und ist robust gegen
  unterschiedliche Skalen.

**Output** — eine Zeile pro Query nach
`data/processed/retrieval_runs/<split>_<mode>.jsonl`:

```json
{
  "q_id": "...",
  "query": "Mietminderung wegen Schimmel",
  "mode": "lr3_full",
  "results": [
    {"d_id": "42", "score": 0.0314, "rank": 1,
     "channels": {"bm25_rank": 3, "graph_rank": 1}},
    ...
  ]
}
```

**Requirements**:
- `bm25` — nur Sparse-Index (bm25s), kein Neo4j.
- Graph-Modi (`lr3_full`, `matcha`, `mokka`, `schmaus`, `sandor`) —
  Neo4j läuft (S11), `.env` gesetzt.
- Query-Text wird vor dem Fulltext-Call von Lucene-Spezialzeichen
  (`+`, `-`, `"`, `~`, `*` …) bereinigt.

**Laufzeit** (mit `bm25s`, vektorisiert):

| Mode | `--split dev` (2 460 Q) | `--split all` (24 596 Q) |
|---|---:|---:|
| `bm25` | ~15 s | ~1–2 min |
| Graph-Modi | ~60–150 min | nicht als Standardlauf vorgesehen |

---

## S13 — Evaluation (Metriken)

**Ziel**: Metriken auf den Retrieval-Läufen berechnen — **kein** neuer
Retrieval-Lauf. Dieselbe Run-Datei kann beliebig oft evaluiert werden.

```bash
# Default k-Werte: 10, 50, 100
legalrag evaluate --split dev --mode lr3_full
legalrag evaluate --split dev --mode bm25 --ks 10,100
legalrag evaluate --split dev --run data/processed/retrieval_runs/dev_lr3_full.jsonl
```

**Metriken** (pro Query berechnet, dann gemittelt über Queries mit ≥ 1 Qrel):

- **Recall@k** — Anteil relevanter Dokumente in den Top-k.
- **Precision@k** — Anteil relevanter Dokumente unter den Top-k.
- **Hit@k** — Anteil Queries, die in Top-k ≥ 1 Relevantes enthalten.
- **MRR** — Mean Reciprocal Rank des ersten relevanten Treffers
  (keine k-Kappung — robust gegen Rank-Noise jenseits k).

- Input: `retrieval_runs/<split>_<mode>.jsonl` + `qrels.<split>.tsv`
- Output: `data/processed/evaluation/<split>_<mode>.json` + Summary-Tabelle
  auf STDOUT.
- Kein LLM, kein Neo4j → rein lokal.

Beispiel-Report:

```json
{
  "split": "dev", "mode": "lr3_full",
  "num_queries": 2460, "num_queries_with_qrels": 2460,
  "ks": [10, 50, 100],
  "recall_at_k":    {"10": 0.6190, "50": 0.7599, "100": 0.7884},
  "precision_at_k": {"10": 0.0719, "50": 0.0179, "100": 0.0093},
  "hit_at_k":       {"10": 0.6484, "50": 0.7829, "100": 0.8089},
  "mrr": 0.4044
}
```

**Requirements**: keine externen Services.
**Laufzeit**: Sekunden.

---

## S14 — LLM-as-a-Judge (optional)

**Ziel**: Top-K jeder Run-Datei vom LLM auf Relevanz bewerten lassen —
adressiert die BM25-Pooling-Verzerrung der GerDaLIR-Qrels. Wird typischer-
weise sowohl auf `bm25` als auch `lr3_full` laufen, damit die Ergebnisse
direkt verglichen werden können.

```bash
# Bewerte Top-10 jeder Query im Run
legalrag judge --split dev --mode bm25      --top-k 10 --workers 4
legalrag judge --split dev --mode lr3_full  --top-k 10 --workers 4

# Expliziter Run-Pfad
legalrag judge --run data/processed/retrieval_runs/dev_lr3_full.jsonl --top-k 10
```

**Prompt & Schema**

- Default-Modell: `gpt-5` (konfigurierbar via `OPENAI_JUDGE_MODEL`).
- Skala (3-stufig):
  - `2 = relevant`     — beantwortet die Query direkt.
  - `1 = partial`      — berührt das Thema.
  - `0 = not_relevant` — nicht passend.
- Fall-Text wird auf `--max-chars` (default **12.000**) gekürzt.
- Strict JSON-Schema (`relevance`, `reason`).
- Antworten werden über `llm_client` im Filesystem-Cache gespeichert —
  ein erneuter Lauf kostet nichts.

- Input: `retrieval_runs/<split>_<mode>.jsonl` + `collection.tsv`
- Output: `data/processed/judge/<split>_<mode>.jsonl`, eine Zeile pro
  Query-Doc-Paar:

```json
{"q_id": "...", "d_id": "...", "rank": 1,
 "relevance": 2, "reason": "Urteil definiert Mietminderung bei Schimmel."}
```

- Zusammenfassung auf STDOUT: Verteilung der Urteile + mittlerer Score.

**Requirements**: `OPENAI_API_KEY`, Internet.
**Laufzeit** (pro Run, Top-10, parallel 4 Worker, mit `gpt-5`):
- `--split dev`: ~6–12 min (~24 k LLM-Calls, mit Cache < 1 min).
- `--split all`: ~60–120 min (~246 k LLM-Calls, mit Cache < 5 min).

---

## S15 — Post-Hoc-Analysen (100er-Sample)

**Ziel**: Aus den bestehenden Retrieval-Runs (S12) und Judge-Outputs (S14)
die vier LLM-Judge-basierten Kern-Analysen der Arbeit berechnen, ohne neue
LLM-Calls. Alle Analysen laufen auf dem aktuellen 100er-Pilot-Sample
(`--limit 100`, die ersten 100 Queries in TSV-Reihenfolge).

**Inputs**:
- `data/processed/retrieval_runs/dev_bm25.jsonl` und der zu untersuchende
  Graph-Modus, standardmäßig `dev_lr3_full.jsonl` (S12, je 2 460 Queries ×
  Top-100).
- `data/processed/judge/dev_bm25.limit100.jsonl`,
  `dev_lr3_full.limit100.jsonl` (S14, 1 000 Paare, Skala 0/1/2).
- BM25-Index unter `data/processed/bm25/index/` (für Recall-Ceiling).

**CLI**:

```bash
# Einzeln
legalrag analyze judge-summary  --split dev --suffix limit100
legalrag analyze typ-ab         --split dev --suffix limit100 --top-k 10
legalrag analyze displacement   --split dev --suffix limit100 --top-k 10
legalrag analyze recall-ceiling --split dev --suffix limit100 --top-k 10

# Alle vier hintereinander
legalrag analyze all --split dev --suffix limit100
```

**Outputs** (unter `data/processed/analysis/`):

| Datei | Entspricht Kap. | Inhalt |
|---|---|---|
| `judge_summary_dev.limit100.json` | 6.2 | Score-Verteilung, Mean Relevance, Precision@1/3/5/10 bei Thresholds ≥1 und ≥2 |
| `graph_discovery_dev.limit100.json` + `.csv` | 6.4 | Typ-A/B-Klassifikation der GraphRRF-Top-10, Relevanzrate pro Typ |
| `displacement_dev.limit100.json` | 6.8 D1/D3 | Displaced-BM25-Docs, Graph-Intruder, Δ-Relevance, BM25-Rang-Profil der Intruder |
| `bm25_recall_ceiling_dev.limit100.json` + `.csv` | 6.6 | BM25-Vollkorpus-Rang für graph-exklusive relevante Docs (≥ 2), Coverage @ 10/50/100/500/1 000 |

**Skala**: Judge-Urteile 0/1/2. `relevant := relevance ≥ 2`,
`weak_relevant := relevance ≥ 1`. (LEGALRAG3-Vergleich: dort 0–3, ≥ 2
entspricht ebenfalls dem „relevant"-Begriff.)

**Sampling-Basis**: 100 Queries in TSV-Reihenfolge (`--limit 100`), nicht
`random.sample(seed=42)`. Das ist im `sampling`-Feld jeder Output-JSON
vermerkt.

**Scope-Klarstellung**: Diese Analysen sind optional und setzen vorhandene
Judge-Dateien voraus. Der Standard-Reproduktionspfad der Abgabe endet bei den
qrel-basierten Metriken aus S13.

**Laufzeit**: Judge-Summary + Typ-A/B + Displacement je < 10 s.
Recall-Ceiling lädt den BM25-Index und scored den Vollkorpus pro Kandidaten-
Query — typisch 2–5 min für die wenigen Kandidaten-Queries des 100er-
Samples.

---

# Gesamt-Zeitbudget & Requirements-Übersicht

| Phase | Schritt                 | Laufzeit          | Requirements                   |
|-------|-------------------------|-------------------|--------------------------------|
| A     | S0 Setup                | ~2 min            | Python ≥ 3.10                  |
| A     | S1 download             | 5–15 min          | Internet                       |
| A     | S2 build-subset         | 2–5 min           | —                              |
| A     | S3 check-data           | < 1 min           | —                              |
| B     | S4 build-bm25 (bm25s)   | 3–5 min           | ≥ 4 GB RAM                     |
| C     | S5 extract-concepts     | **mitgeliefert**  | nur für Regen.: OpenAI-Key     |
| C     | S6 embed-concepts       | 5–10 min          | Internet (Modell-Download 1×)  |
| C     | S7 cluster-concepts     | 2–5 min           | faiss                          |
| C     | S8 generate-parents     | 5–10 min          | OpenAI-Key                     |
| C     | S9 merge-parents        | 5–15 min          | OpenAI-Key                     |
| D     | S10 export-graph-csv    | 1–2 min           | —                              |
| D     | S11 import-graph        | 3–8 min           | Neo4j läuft                    |
| E     | S12 retrieve (dev)      | je nach Modus     | Neo4j läuft (Graph-Modi)       |
| E     | S13 evaluate            | Sekunden          | —                              |
| E     | S14 judge (dev, opt.)   | 6–12 min pro Run  | OpenAI-Key                     |
| E     | S15 analyze (dev)       | 2–5 min           | BM25-Index (S4)                |
| **Σ** | **dev ohne S14**        | **~30–55 min**    | Internet + OpenAI + Neo4j      |
| **Σ** | **dev mit S14**         | **~45–80 min**    | + zusätzliche Judge-Calls      |
| **Σ** | **all mit S14 (optional)** | **~135–250 min** | + größerer Korpus an Queries |

> Das Zeitbudget ist durch **vor-berechnetes S5** deutlich kürzer als eine
> vollständige from-scratch-Extraktion (die mit S5 ~2–3 h dauern würde).

---

# Artefakt-Übersicht

Nach vollständigem Lauf liegen unter `data/`:

```
data/
├── raw/                                     (S1)  GerDaLIR-Original, wird nicht committed
├── collection.tsv, refmap.tsv,              (S2)  Subset
│   queries/*.tsv, qrels/*.tsv
├── manifests/subset_manifest.json           (S2)  Zählstände + Seed
├── processed/
│   ├── bm25/index/                          (S4)  CSC-Matrix + doc_ids.json
│   ├── semantics/
│   │   ├── concepts.jsonl                   (S5, im Repo enthalten)
│   │   ├── concept_embeddings.npz           (S6, lokal erzeugt)
│   │   ├── concept_clusters.jsonl           (S7)
│   │   ├── parents.jsonl                    (S8)
│   │   └── parents_merged.jsonl             (S9)
│   ├── graph_csv/                           (S10)
│   ├── retrieval_runs/                      (S12)
│   │   ├── dev_bm25.jsonl
│   │   ├── dev_lr3_full.jsonl
│   │   ├── dev_matcha.jsonl
│   │   ├── dev_mokka.jsonl
│   │   ├── dev_schmaus.jsonl
│   │   └── dev_sandor.jsonl
│   ├── evaluation/                          (S13)
│   │   ├── dev_bm25.json
│   │   ├── dev_lr3_full.json
│   │   ├── dev_matcha.json
│   │   ├── dev_mokka.json
│   │   ├── dev_schmaus.json
│   │   └── dev_sandor.json
│   ├── judge/                               (S14)
│   │   ├── dev_bm25.jsonl
│   │   ├── dev_bm25.limit100.jsonl
│   │   └── dev_lr3_full.limit100.jsonl
│   └── analysis/                            (S15)
│       ├── judge_summary_dev.limit100.json
│       ├── graph_discovery_dev.limit100.json + .csv
│       ├── displacement_dev.limit100.json
│       └── bm25_recall_ceiling_dev.limit100.json + .csv
```

---

# Non-Goals

- Kein Training eigener Embedding-Modelle.
- Keine GUI / kein Web-Interface.
- Kein Produktivbetrieb / kein Kubernetes-Deployment. Docker dient der
  Reproduktion der Abgabe.
- Keine Unterstützung anderer Datensätze _out of the box_ — nur das
  TSV-Format ist portierbar.
- Keine Cross-Encoder-Reranker (bleibt bei BM25 + Graph-Kanälen).
