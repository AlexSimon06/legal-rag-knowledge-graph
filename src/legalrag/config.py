"""Zentrale Config-Datei. Liest `.env` und leitet alle Projekt-Pfade ab."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env", override=False)
DATA_DIR: Path = Path(os.getenv("LEGALRAG_DATA_DIR", PROJECT_ROOT / "data"))

COLLECTION_TSV: Path = DATA_DIR / "collection.tsv"
REFMAP_TSV: Path = DATA_DIR / "refmap.tsv"
QUERIES_DIR: Path = DATA_DIR / "queries"
QRELS_DIR: Path = DATA_DIR / "qrels"

RAW_DIR: Path = DATA_DIR / "raw"
RAW_COLLECTION_TSV: Path = RAW_DIR / "collection.tsv"
RAW_REFMAP_TSV: Path = RAW_DIR / "refmap.tsv"
RAW_QUERIES_DIR: Path = RAW_DIR / "queries"
RAW_QRELS_DIR: Path = RAW_DIR / "qrels"

MANIFESTS_DIR: Path = DATA_DIR / "manifests"
CACHE_DIR: Path = DATA_DIR / "cache"
PROCESSED_DIR: Path = DATA_DIR / "processed"

BM25_DIR: Path = PROCESSED_DIR / "bm25"
BM25_INDEX_DIR: Path = BM25_DIR / "index"

SEMANTICS_DIR: Path = PROCESSED_DIR / "semantics"
CONCEPTS_JSONL: Path = SEMANTICS_DIR / "concepts.jsonl"
CONCEPT_EMBEDDINGS: Path = SEMANTICS_DIR / "concept_embeddings.npz"
CASE_EMBEDDINGS: Path = SEMANTICS_DIR / "case_embeddings.npz"
CONCEPT_CLUSTERS_JSONL: Path = SEMANTICS_DIR / "concept_clusters.jsonl"
PARENTS_JSONL: Path = SEMANTICS_DIR / "parents.jsonl"
PARENTS_MERGED_JSONL: Path = SEMANTICS_DIR / "parents_merged.jsonl"

GRAPH_CSV_DIR: Path = PROCESSED_DIR / "graph_csv"
GRAPH_NODES_CASE_CSV: Path = GRAPH_CSV_DIR / "nodes_case.csv"
GRAPH_NODES_PASSAGE_CSV: Path = GRAPH_CSV_DIR / "nodes_passage.csv"
GRAPH_NODES_CONCEPT_CSV: Path = GRAPH_CSV_DIR / "nodes_concept.csv"
GRAPH_NODES_PARENT_MERGED_CSV: Path = GRAPH_CSV_DIR / "nodes_parent_merged.csv"
GRAPH_EDGES_CASE_PASSAGE_CSV: Path = GRAPH_CSV_DIR / "edges_case_has_passage.csv"
GRAPH_EDGES_CASE_CONCEPT_CSV: Path = GRAPH_CSV_DIR / "edges_case_mentions_concept.csv"
GRAPH_EDGES_CONCEPT_PARENT_CSV: Path = GRAPH_CSV_DIR / "edges_concept_has_parent.csv"

RETRIEVAL_RUNS_DIR: Path = PROCESSED_DIR / "retrieval_runs"
EVALUATION_DIR: Path = PROCESSED_DIR / "evaluation"
JUDGE_DIR: Path = PROCESSED_DIR / "judge"
ANALYSIS_DIR: Path = PROCESSED_DIR / "analysis"

RRF_K: int = 60
RETRIEVE_TOP_K: int = 100
EVAL_KS: tuple[int, ...] = (10, 50, 100)

SUBSET_SEED: int = 42
SUBSET_QUERY_FRACTION: float = 0.2
SUBSET_DOC_FRACTION: float = 0.2

GERDALIR_BASE_URL: str = "https://lavis.cs.hs-rm.de/storage/gerdalir/data"
GERDALIR_FILES: dict[str, str] = {
    "collection.tsv.gz": "collection.tsv.gz",
    "queries.tar.gz": "queries.tar.gz",
    "qrels.tar.gz": "qrels.tar.gz",
    "filemap.tsv.gz": "filemap.tsv.gz",
}

EMBEDDING_MODEL: str = os.getenv(
    "LEGALRAG_EMBEDDING_MODEL", "deutsche-telekom/gbert-large-paraphrase-cosine"
)
DENSE_MODEL: str = os.getenv(
    "LEGALRAG_DENSE_MODEL", "deutsche-telekom/gbert-large-paraphrase-cosine"
)

NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD: str | None = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE: str = os.getenv("NEO4J_DATABASE", "neo4j")

OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
OPENAI_EXTRACTION_MODEL: str = os.getenv("OPENAI_EXTRACTION_MODEL", "gpt-4o-mini")
OPENAI_NORMALIZATION_MODEL: str = os.getenv("OPENAI_NORMALIZATION_MODEL", "gpt-5")
OPENAI_JUDGE_MODEL: str = os.getenv("OPENAI_JUDGE_MODEL", "gpt-5")

JUDGE_SCALE_MAX: int = int(os.getenv("LEGALRAG_JUDGE_SCALE_MAX", "2"))

# S7 Concept-Clustering (FAISS-kNN + Union-Find).
# Verifizierte Parameter der Bachelorarbeit: sim=0.85, k=50 erzeugen exakt
# die berichteten 8.692 Cluster (1.162 Multi-Member, 7.530 Singletons).
# Hinweis: k=50 und k=200 liefern identische Cluster, da Nachbarn jenseits
# von ~50 ohnehin unter der Schwelle liegen.
CLUSTER_SIM_THRESHOLD: float = 0.85
CLUSTER_NEIGHBOR_K: int = 50
CLUSTER_MIN_SIZE: int = 2

# S9 Topic-Clustering (Parent-Ebene).
# Verifizierte Parameter der Bachelorarbeit: sim=0.80, k=20.
TOPIC_SIM_THRESHOLD: float = 0.80
TOPIC_NEIGHBOR_K: int = 20
TOPIC_MAX_MEMBERS_IN_PROMPT: int = 30

# Adaptive Fusion (lr3_adaptive)
ADAPTIVE_GAP_K: int = 5
ADAPTIVE_MAX_GAP: float = 8.0
ADAPTIVE_PASSAGE_W: float = 0.70
ADAPTIVE_CONCEPT_AGG_W: float = 0.0

# full_graph — Passage-informierter Graph-Expanded-Channel
FULL_GRAPH_PASSAGE_TOP_N: int = 10
FULL_GRAPH_MAX_CLUSTER_SIZE: int = 50
FULL_GRAPH_TOP_N_PER_CASE: int = 3
FULL_GRAPH_PARENT_DIVERSITY: float = 0.3
FULL_GRAPH_EXPANDED_W: float = 1.5
FULL_GRAPH_MAX_GAP: float = 12.0

# matcha — Top-Down Topic Retriever
MATCHA_TOPIC_TOP_K: int = 10
MATCHA_MAX_CLUSTER_SIZE: int = 50
MATCHA_TOP_N_PER_CASE: int = 3
MATCHA_BREADTH_BONUS: float = 0.3
MATCHA_TOPIC_W: float = 1.5
MATCHA_MAX_GAP: float = 12.0

# schmaus — Drei-Channel Fusion (BM25 + Mokka + Matcha)
SCHMAUS_EXPANDED_W: float = 0.8
SCHMAUS_TOPIC_W: float = 0.8
SCHMAUS_MAX_GAP: float = 12.0

# dense — Bi-Encoder Dense Retrieval
DENSE_W: float = 1.5
DENSE_MAX_GAP: float = 12.0

# sandor — LLM-gesteuerter Retrieval-Planner
SANDOR_PLANNER_MODEL: str = os.getenv("LEGALRAG_SANDOR_MODEL", "gpt-4o-mini")
SANDOR_TOPIC_TOP_K: int = 10


def ensure_dirs() -> None:
    for p in (
        DATA_DIR,
        QUERIES_DIR,
        QRELS_DIR,
        RAW_DIR,
        RAW_QUERIES_DIR,
        RAW_QRELS_DIR,
        MANIFESTS_DIR,
        CACHE_DIR,
        PROCESSED_DIR,
        BM25_DIR,
        SEMANTICS_DIR,
        GRAPH_CSV_DIR,
        RETRIEVAL_RUNS_DIR,
        EVALUATION_DIR,
        JUDGE_DIR,
        ANALYSIS_DIR,
    ):
        p.mkdir(parents=True, exist_ok=True)
