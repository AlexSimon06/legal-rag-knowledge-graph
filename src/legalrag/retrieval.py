"""
Retrieval mit BM25 + Graph-Augmentation
Modi:
- bm25             — reine Lexical-Baseline

- graph            — Neo4j-Fulltext gegen Concept.label → HAS_PARENT →
                     Sibling-Concepts → MENTIONS|DEFINES → Cases

- augmented        — BM25 + Graph-Fulltext (Concepts) per Reciprocal Rank Fusion

- graph_ftemb      — Graph-Fulltext + Graph-Embedding per RRF

- augmented_ftemb  — BM25 + Graph-Fulltext + Graph-Embedding per RRF
                     (LRFINAL-eigene Variante mit Concept-Embeddings)

- graph_passage    — Passage-Fulltext (max-Score pro Case). Mit Graph-Embedding (gBERT) statt BM25

- lr3_replica      — LEGALRAG3-Replikation (schlank): BM25 + Passage-
                     Fulltext per Weighted-RRF (BM25 × 2 + Passage × 1)
                     Entspricht HybridBM25Neo4jWeightedRRFRetriever aus LEGALRAG3.

- lr3_full         — LEGALRAG3-Replikation (voll): BM25 × 2 + Passage × 1
                     + Concept-Aggregated × 1 mit LR3-Filtern (Stopwörter, Mindestlänge), DEFINES/MENTIONS-Gewichtsmatrix und
                     Top-3-Aggregation pro Case (LR3 finalize_graph_channel_scores)
                     Erwartet höhere Type-B-Discovery als lr3_replica.

- lr3_adaptive     — wie lr3_full, aber mit dynamischen Gewichten:
                     alpha = clamp(1 - bm25_gap / max_gap, 0, 1)
                     Graph-Weights skalieren mit alpha, BM25-Weight bleibt fix.
                     Score-Fusion (CombSUM) statt RRF.

- mokka             — Passage-informierter Graph-Expanded-Channel + BM25.
                     Drei Seed-Quellen (Passage-Top-N → Concepts, Lucene-FT,
                     gBERT-Embedding) → Sibling-Expansion über ParentMerged →
                     Cases mit Gewichtsmatrix + Parent-Diversity-Bonus.
                     Adaptive Fusion (CombSUM) mit eigenem MAX_GAP.

- matcha            — Top-Down Topic Retriever + BM25.
                     Query-Embedding → Cosine-Sim gegen Topic-Embeddings
                     (Mean-Pool pro ParentMerged-Cluster) → Top-K Topics →
                     Concept-Expansion → Cases mit Gewichtsmatrix +
                     Topic-Breadth-Bonus. Adaptive Fusion mit eigenem MAX_GAP.

- schmaus           — Drei-Channel Fusion: BM25 + Mokka + Matcha.
                     Kombiniert Bottom-Up (Passage-informierte Sibling-
                     Expansion) mit Top-Down (Topic-Matching) für maximale
                     Type-B Discovery. Adaptive Fusion mit reduzierten
                     Einzelgewichten (je 0.8 statt 1.5).

- sandor            — LLM-gesteuerter Retrieval-Planner.
                     Pro Query generiert ein LLM einen strukturierten Plan:
                     BM25-Query-Reformulierung, Concept-Auswahl, Topic-
                     Auswahl, Graph-Expanded ja/nein + individuelle Gewichte.
                     Executor nutzt bestehende Channels, Fusion per Plan.

- dense             — Bi-Encoder Dense Retrieval (fine-tuned gBERT).
                     Query-Embedding → Cosine gegen vorberechnete Case-
                     Embeddings (case_embeddings.npz). Kein BM25, kein Graph.

- dense_bm25        — Dense + BM25 per Adaptive Fusion.
                     Wie Mokka/Matcha: BM25 als Anker, Dense als
                     semantischer Channel mit dynamischer Alpha-Gewichtung.

Output: retrieval_runs/<split>_<mode>.jsonl — eine Zeile pro Query
"""

#imports
from __future__ import annotations
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Literal
import numpy as np
from tqdm import tqdm
from legalrag import bm25, concept_agg_retriever, config, data, graph_expanded_retriever, passage_retriever, topic_retriever, barista_planner
from legalrag.models import Query

#Definiert die Mode-Klasse
Mode = Literal[
    "bm25",
    "graph",
    "augmented",
    "graph_ftemb",
    "augmented_ftemb",
    "graph_passage",
    "lr3_replica",
    "lr3_full",
    "lr3_adaptive",
    "mokka",
    "matcha",
    "schmaus",
    "sandor",
    "dense",
    "dense_bm25",
]

#Definiert die ModeSpec-Klasse
@dataclass(frozen=True)
class ModeSpec:
    use_bm25: bool
    use_graph_ft: bool
    use_graph_emb: bool
    use_graph_passage: bool
    use_graph_concept_agg: bool = False
    use_graph_expanded: bool = False
    use_topic_retriever: bool = False
    use_sandor_planner: bool = False
    use_dense: bool = False
    bm25_copies: int = 1
    # ``lr3_full`` aktiviert auch Embedding-Seeds im ConceptAgg-Channel
    concept_agg_use_embeddings: bool = False

#Definiert die _MODE_SPECS-Variable mit den verschiedenen Modi als Key und den ModeSpec als Value   
_MODE_SPECS: dict[str, ModeSpec] = {
    "bm25":             ModeSpec(True,  False, False, False),
    "graph":            ModeSpec(False, True,  False, False),
    "augmented":        ModeSpec(True,  True,  False, False),
    "graph_ftemb":      ModeSpec(False, True,  True,  False),
    "augmented_ftemb":  ModeSpec(True,  True,  True,  False),
    "graph_passage":    ModeSpec(False, False, False, True),
    # LEGALRAG3-Replikation (schlank): BM25 doppelt + Passage × 1
    "lr3_replica":      ModeSpec(True,  False, False, True,  bm25_copies=2),
    # LEGALRAG3-Replikation (voll): BM25×2 + Passage×1 + ConceptAgg×1
    # ConceptAgg nutzt Fulltext-Seeds + Embedding-Seeds (gBERT) und
    # LR3-Filter / Top-3-Aggregation. Default-Gewicht 1 (kann später erhöht
    # werden, wenn Discovery zu schwach bleibt).
    "lr3_full":         ModeSpec(
        True, False, False, True,
        use_graph_concept_agg=True,
        bm25_copies=2,
        concept_agg_use_embeddings=True,
    ),
    "lr3_adaptive":     ModeSpec(
        True, False, False, True,
        use_graph_concept_agg=True,
        bm25_copies=1,
        concept_agg_use_embeddings=True,
    ),
    # Passage-informierter Graph-Expanded-Channel + BM25 per Adaptive Fusion.
    # Passage-Seeds + Lucene-FT + gBERT-Embeddings → Sibling-Expansion →
    # Cases (Gewichtsmatrix + Parent-Diversity-Bonus).
    "mokka":            ModeSpec(
        True, False, False, False,
        use_graph_expanded=True,
        bm25_copies=1,
        concept_agg_use_embeddings=True,
    ),
    # Top-Down Topic Retriever: Query-Embedding → Topic-Matching →
    # Concept-Expansion → Cases + Topic-Breadth-Bonus.
    "matcha":           ModeSpec(
        True, False, False, False,
        use_topic_retriever=True,
        bm25_copies=1,
    ),
    # Drei-Channel Fusion: BM25 + Mokka (Bottom-Up) + Matcha (Top-Down).
    # Kombiniert Passage-informierte Sibling-Expansion mit semantischem
    # Topic-Matching für maximale Type-B Discovery.
    "schmaus":          ModeSpec(
        True, False, False, False,
        use_graph_expanded=True,
        use_topic_retriever=True,
        bm25_copies=1,
        concept_agg_use_embeddings=True,
    ),
    # LLM-gesteuerter Retrieval-Planner: LLM wählt pro Query die
    # optimale Kombination aus BM25, Concept-Lookup, Topic-Match und
    # Graph-Expanded mit individuellen Gewichten.
    "sandor":           ModeSpec(
        True, False, False, False,
        use_sandor_planner=True,
        use_topic_retriever=True,
        use_graph_expanded=True,
        bm25_copies=1,
        concept_agg_use_embeddings=True,
    ),
    # Dense Retrieval: Bi-Encoder (fine-tuned SentenceTransformer) über
    # vorberechnete Case-Embeddings. Cosine-Similarity Query↔Case.
    "dense":            ModeSpec(False, False, False, False, use_dense=True),
    # Dense + BM25: Adaptive Fusion wie bei Mokka/Matcha.
    "dense_bm25":       ModeSpec(True,  False, False, False, use_dense=True),
}

#Definiert die _LUCENE_SPECIALS-Variable mit den Lucene-Spezialzeichen als Regex    
_LUCENE_SPECIALS = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')
#Definiert die sanitize_fulltext-Funktion
def sanitize_fulltext(text: str) -> str:
    cleaned = _LUCENE_SPECIALS.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip()

#Definiert die ChannelRanks-Klasse
@dataclass
class ChannelRanks:
    bm25_rank: int | None = None
    graph_rank: int | None = None
    graph_emb_rank: int | None = None
    graph_passage_rank: int | None = None
    graph_concept_agg_rank: int | None = None
    graph_expanded_rank: int | None = None
    topic_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    graph_score: float | None = None
    graph_emb_score: float | None = None
    graph_passage_score: float | None = None
    graph_concept_agg_score: float | None = None
    graph_expanded_score: float | None = None
    topic_score: float | None = None
    dense_score: float | None = None

#Definiert die RankedCandidate-Klasse
@dataclass
class RankedCandidate:
    d_id: str
    score: float
    rank: int
    channels: ChannelRanks = field(default_factory=ChannelRanks)

    def to_dict(self) -> dict:
        return {
            "d_id": self.d_id,
            "score": self.score,
            "rank": self.rank,
            "channels": asdict(self.channels),
        }

#Definiert die rank_bm25-Funktion
def rank_bm25(query_text: str, top_k: int, index: bm25.BM25Index) -> list[RankedCandidate]:
    results = index.search(query_text, top_k=top_k)
    return [
        RankedCandidate(
            d_id=r.case_id,
            score=r.score,
            rank=r.rank,
            channels=ChannelRanks(bm25_rank=r.rank, bm25_score=float(r.score)),
        )
        for r in results
    ]

def rank_dense(
    query_text: str,
    top_k: int,
    case_store: object,
    model: object,
) -> list[RankedCandidate]:
    """Dense Retrieval: Query-Embedding → Cosine gegen vorberechnete Vektoren.

    Unterstützt Document-Level und Passage-Level Embeddings. Bei Passage-Level
    wird per max-score auf Case-Ebene aggregiert.
    """
    q_vec = model.encode(query_text, normalize_embeddings=True, convert_to_numpy=True)
    sims = case_store.embeddings @ q_vec

    if case_store.is_passage_level:
        case_scores: dict[str, float] = {}
        for idx, score in enumerate(sims):
            cid = case_store.case_ids[idx]
            if cid not in case_scores or score > case_scores[cid]:
                case_scores[cid] = float(score)
        ranked = sorted(case_scores.items(), key=lambda x: -x[1])[:top_k]
        return [
            RankedCandidate(
                d_id=cid, score=score, rank=rank,
                channels=ChannelRanks(dense_rank=rank, dense_score=score),
            )
            for rank, (cid, score) in enumerate(ranked, start=1)
        ]

    top_idx = np.argsort(-sims)[:top_k]
    return [
        RankedCandidate(
            d_id=case_store.case_ids[i],
            score=float(sims[i]),
            rank=rank,
            channels=ChannelRanks(dense_rank=rank, dense_score=float(sims[i])),
        )
        for rank, i in enumerate(top_idx, start=1)
    ]


#Definiert die GRAPH_CYPHER-Variable mit dem Cypher-Query für den Graph-Retrieval
GRAPH_CYPHER = """
// Schritt 1: Lucene-Top-N Seed-Concepts mit Lucene-Score
CALL db.index.fulltext.queryNodes('concept_label', $lucene_q) YIELD node AS c, score AS concept_score
WITH c, concept_score
ORDER BY concept_score DESC
LIMIT $concept_limit

// Schritt 2: Sibling-Expansion nur, wenn der Cluster kein Mega-Hub ist
//            (member_count <= max_cluster_size). Generische Hubs werden so
//            on-the-fly entschaerft, ohne Blacklist.
OPTIONAL MATCH (c)-[:HAS_PARENT]->(pm:ParentMerged)
WHERE coalesce(pm.member_count, 1) <= $max_cluster_size
OPTIONAL MATCH (pm)<-[:HAS_PARENT]-(sib:Concept)
WHERE coalesce(pm.member_count, 1) <= $max_cluster_size

// Schritt 3: Per-Concept-Beitraege bilden (IDF-gewichtet)
//            Seeds: concept_score * c.idf
//            Sibs : concept_score * sib.idf
WITH c, concept_score, collect(DISTINCT sib) AS sibs
WITH [{ac: c, w: concept_score * coalesce(c.idf, 1.0)}] +
     [s IN sibs | {ac: s, w: concept_score * coalesce(s.idf, 1.0)}] AS contribs
UNWIND contribs AS hit
WITH hit.ac AS ac, hit.w AS weighted_score
WHERE ac IS NOT NULL

// Schritt 4: Cases ueber MENTIONS|DEFINES finden, Score aggregieren
MATCH (case:Case)-[r:MENTIONS|DEFINES]->(ac)
WITH case.d_id AS d_id,
     count(DISTINCT ac) AS matched_concepts,
     sum(weighted_score) AS base_score
RETURN d_id,
       matched_concepts,
       base_score + 50.0 * (matched_concepts - 1) AS graph_score
ORDER BY graph_score DESC, matched_concepts DESC
LIMIT $top_k
"""

#Definiert die rank_graph-Funktion
def rank_graph(
    client,
    query_text: str,
    top_k: int,
    concept_limit: int = 50,
    max_cluster_size: int = 50,
) -> list[RankedCandidate]:
    cleaned = sanitize_fulltext(query_text)
    if not cleaned:
        return []
    try:
        rows = client.run_read(
            GRAPH_CYPHER,
            lucene_q=cleaned,
            concept_limit=concept_limit,
            top_k=top_k,
            max_cluster_size=max_cluster_size,
        )
    except Exception as exc:
        import sys
        print(f"[rank_graph] Fehler: {type(exc).__name__}: {exc}", file=sys.stderr)
        return []

    out: list[RankedCandidate] = []
    for rank, row in enumerate(rows, start=1):
        gs = float(row.get("graph_score") or 0.0)
        out.append(
            RankedCandidate(
                d_id=str(row["d_id"]),
                score=gs,
                rank=rank,
                channels=ChannelRanks(graph_rank=rank, graph_score=gs),
            )
        )
    return out

#Definiert die GRAPH_EMB_CYPHER-Variable mit dem Cypher-Query für den Graph-Embedding-Retrieval
GRAPH_EMB_CYPHER = """
UNWIND $seeds AS seed
MATCH (c:Concept {concept_id: seed.cid})
WITH c, seed.score AS concept_score

OPTIONAL MATCH (c)-[:HAS_PARENT]->(pm:ParentMerged)
WHERE coalesce(pm.member_count, 1) <= $max_cluster_size
OPTIONAL MATCH (pm)<-[:HAS_PARENT]-(sib:Concept)
WHERE coalesce(pm.member_count, 1) <= $max_cluster_size

WITH c, concept_score, collect(DISTINCT sib) AS sibs
WITH [{ac: c, w: concept_score * coalesce(c.idf, 1.0)}] +
     [s IN sibs | {ac: s, w: concept_score * coalesce(s.idf, 1.0)}] AS contribs
UNWIND contribs AS hit
WITH hit.ac AS ac, hit.w AS weighted_score
WHERE ac IS NOT NULL

MATCH (case:Case)-[r:MENTIONS|DEFINES]->(ac)
RETURN case.d_id AS d_id,
       count(DISTINCT ac) AS matched_concepts,
       sum(weighted_score) AS graph_score
ORDER BY graph_score DESC
LIMIT $top_k
"""

#Definiert die _top_k_concept_ids-Funktion
def _top_k_concept_ids(
    store,
    model,
    query_text: str,
    concept_top_k: int,
) -> list[dict]:
    """Cosine-Top-K-Concepts per gBERT-Embedding.

    Gibt Liste von ``{"cid": concept_id, "score": cosine}`` zurück,
    sortiert nach Score absteigend.
    """
    q_vec = model.encode(
        [query_text], normalize_embeddings=True, convert_to_numpy=True,
    )
    q_vec = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    sims = store.embeddings @ q_vec  # (N,)
    k = min(concept_top_k, sims.shape[0])
    if k <= 0:
        return []
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return [
        {"cid": store.concept_ids[i], "score": float(sims[i])}
        for i in top_idx.tolist()
    ]

#Definiert die rank_graph_embedding-Funktion
def rank_graph_embedding(
    client,
    query_text: str,
    top_k: int,
    store,
    model,
    concept_top_k: int = 15,
    max_cluster_size: int = 50,
) -> list[RankedCandidate]:
    """Graph-Retrieval über Concept-Embeddings (semantisch statt lexikalisch).

    Query wird via gBERT embeddet, Cosine-Top-``concept_top_k`` Concepts
    bilden den Einstieg in den Graph — Rest der Traversierung (HAS_PARENT-
    Siblings, MENTIONS/DEFINES → Cases) analog zum Fulltext-Kanal.
    """
    if not query_text or not query_text.strip():
        return []
    seeds = _top_k_concept_ids(store, model, query_text, concept_top_k)
    if not seeds:
        return []
    try:
        rows = client.run_read(
            GRAPH_EMB_CYPHER,
            seeds=seeds,
            top_k=top_k,
            max_cluster_size=max_cluster_size,
        )
    except Exception as exc:
        import sys
        print(
            f"[rank_graph_embedding] Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    out: list[RankedCandidate] = []
    for rank, row in enumerate(rows, start=1):
        gs = float(row.get("graph_score") or 0.0)
        out.append(
            RankedCandidate(
                d_id=str(row["d_id"]),
                score=gs,
                rank=rank,
                channels=ChannelRanks(graph_emb_rank=rank, graph_emb_score=gs),
            )
        )
    return out

#Definiert die rank_graph_concept_agg-Funktion
def rank_graph_concept_agg(
    client,
    query_text: str,
    top_k: int,
    *,
    concept_ft_limit: int = 15,
    concept_emb_top_k: int = 0,
    embedding_store=None,
    embedding_model=None,
    top_n_per_case: int = 3,
) -> list[RankedCandidate]:
    """LR3-style Concept-Aggregated-Channel.

    Concept-Seeds (Fulltext + optional Embedding) → Cases via MENTIONS/DEFINES,
    Score je (Case, Concept) = ``concept_weight × ft_score``, danach Top-3
    Beiträge pro Case aufsummieren — entspricht LR3
    ``finalize_graph_channel_scores``.
    """
    hits = concept_agg_retriever.rank_by_concept_agg(
        client,
        query_text,
        top_k=top_k,
        concept_ft_limit=concept_ft_limit,
        concept_emb_top_k=concept_emb_top_k,
        embedding_store=embedding_store,
        embedding_model=embedding_model,
        top_n_per_case=top_n_per_case,
    )
    return [
        RankedCandidate(
            d_id=h.d_id,
            score=h.score,
            rank=rank,
            channels=ChannelRanks(
                graph_concept_agg_rank=rank,
                graph_concept_agg_score=float(h.score),
            ),
        )
        for rank, h in enumerate(hits, start=1)
    ]

def rank_graph_expanded(
    client,
    query_text: str,
    top_k: int,
    *,
    passage_top_n: int = 10,
    passage_hit_limit: int = 1200,
    concept_ft_limit: int = 15,
    concept_emb_top_k: int = 0,
    embedding_store=None,
    embedding_model=None,
    max_cluster_size: int = 50,
    top_n_per_case: int = 3,
    parent_diversity_factor: float = 0.3,
) -> list[RankedCandidate]:
    """Passage-informierter Graph-Expanded-Channel (``full_graph``).

    Drei Seed-Quellen (Passage-informiert + Lucene-FT + gBERT-Embedding) →
    Sibling-Expansion → Cases mit Gewichtsmatrix + Parent-Diversity-Bonus.
    """
    hits = graph_expanded_retriever.rank_graph_expanded(
        client,
        query_text,
        top_k=top_k,
        passage_top_n=passage_top_n,
        passage_hit_limit=passage_hit_limit,
        concept_ft_limit=concept_ft_limit,
        concept_emb_top_k=concept_emb_top_k,
        embedding_store=embedding_store,
        embedding_model=embedding_model,
        max_cluster_size=max_cluster_size,
        top_n_per_case=top_n_per_case,
        parent_diversity_factor=parent_diversity_factor,
    )
    return [
        RankedCandidate(
            d_id=h.d_id,
            score=h.score,
            rank=rank,
            channels=ChannelRanks(
                graph_expanded_rank=rank,
                graph_expanded_score=float(h.score),
            ),
        )
        for rank, h in enumerate(hits, start=1)
    ]


def rank_topic(
    client,
    query_text: str,
    top_k: int,
    topic_store: topic_retriever.TopicEmbeddingStore,
    model,
    *,
    topic_top_k: int = 10,
    max_cluster_size: int = 50,
    top_n_per_case: int = 3,
    topic_breadth_factor: float = 0.3,
) -> list[RankedCandidate]:
    """Top-Down Topic Retriever (``matcha``).

    Query-Embedding → Topic-Matching → Concept-Expansion → Cases.
    """
    hits = topic_retriever.rank_topic_retriever(
        client,
        query_text,
        top_k=top_k,
        topic_store=topic_store,
        model=model,
        topic_top_k=topic_top_k,
        max_cluster_size=max_cluster_size,
        top_n_per_case=top_n_per_case,
        topic_breadth_factor=topic_breadth_factor,
    )
    return [
        RankedCandidate(
            d_id=h.d_id,
            score=h.score,
            rank=rank,
            channels=ChannelRanks(
                topic_rank=rank,
                topic_score=float(h.score),
            ),
        )
        for rank, h in enumerate(hits, start=1)
    ]


#Definiert die rank_graph_passage-Funktion
def rank_graph_passage(
    client,
    query_text: str,
    top_k: int,
    hit_limit: int = 1200,
) -> list[RankedCandidate]:
    """Passage-Fulltext (LR3-Replikations-Kanal).

    Volltext über ``:Passage.text`` → max-Passage-Score je ``d_id`` →
    Case-Ranking. Entspricht ``Neo4jPassageRetriever`` aus LEGALRAG3.
    """
    hits = passage_retriever.rank_by_passage_fulltext(
        client, query_text, top_k=top_k, hit_limit=hit_limit
    )
    return [
        RankedCandidate(
            d_id=h.d_id,
            score=h.score,
            rank=rank,
            channels=ChannelRanks(
                graph_passage_rank=rank,
                graph_passage_score=float(h.score),
            ),
        )
        for rank, h in enumerate(hits, start=1)
    ]

#Definiert die reciprocal_rank_fusion-Funktion
def reciprocal_rank_fusion(
    rankings: list[list[RankedCandidate]],
    k: int = 60,
    top_k: int = 100,
    weights: list[int] | None = None,
) -> list[RankedCandidate]:
    """RRF-Score pro d_id: ``sum_i w_i / (k + rank_i(d))``.

    ``weights`` gibt für jeden Kanal eine ganzzahlige Gewichtung an
    (Default: 1 pro Kanal). Gewicht > 1 entspricht RRF-Kopien wie in LR3s
    ``HybridBM25Neo4jWeightedRRFRetriever`` (``bm25_rrf_copies=2``).
    """
    if weights is None:
        weights = [1] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(
            f"weights ({len(weights)}) muss rankings ({len(rankings)}) entsprechen"
        )

    scores: dict[str, float] = defaultdict(float)
    channels: dict[str, ChannelRanks] = defaultdict(ChannelRanks)

    for ranking, w in zip(rankings, weights):
        for cand in ranking:
            scores[cand.d_id] += w * 1.0 / (k + cand.rank)
            ch = channels[cand.d_id]
            if cand.channels.bm25_rank is not None:
                ch.bm25_rank = cand.channels.bm25_rank
                ch.bm25_score = cand.channels.bm25_score
            if cand.channels.graph_rank is not None:
                ch.graph_rank = cand.channels.graph_rank
                ch.graph_score = cand.channels.graph_score
            if cand.channels.graph_emb_rank is not None:
                ch.graph_emb_rank = cand.channels.graph_emb_rank
                ch.graph_emb_score = cand.channels.graph_emb_score
            if cand.channels.graph_passage_rank is not None:
                ch.graph_passage_rank = cand.channels.graph_passage_rank
                ch.graph_passage_score = cand.channels.graph_passage_score
            if cand.channels.graph_concept_agg_rank is not None:
                ch.graph_concept_agg_rank = cand.channels.graph_concept_agg_rank
                ch.graph_concept_agg_score = cand.channels.graph_concept_agg_score
            if cand.channels.graph_expanded_rank is not None:
                ch.graph_expanded_rank = cand.channels.graph_expanded_rank
                ch.graph_expanded_score = cand.channels.graph_expanded_score
            if cand.channels.topic_rank is not None:
                ch.topic_rank = cand.channels.topic_rank
                ch.topic_score = cand.channels.topic_score
            if cand.channels.dense_rank is not None:
                ch.dense_rank = cand.channels.dense_rank
                ch.dense_score = cand.channels.dense_score

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    out: list[RankedCandidate] = []
    for rank, (d_id, score) in enumerate(ordered[:top_k], start=1):
        out.append(
            RankedCandidate(d_id=d_id, score=score, rank=rank, channels=channels[d_id])
        )
    return out

#Definiert die _normalize_scores-Funktion
def _normalize_scores(
    raw: dict[str, float],
    method: Literal["minmax", "zscore", "sigmoid"] = "minmax",
) -> dict[str, float]:
    """Normalisiert Roh-Scores eines Channels in [0, 1] (minmax/sigmoid) bzw.
    standardisiert sie (zscore).

    Leerer Input → leerer Output. Konstante Inputs (alle gleich) → 1.0 für jeden
    Eintrag (verhindert Division durch null).
    """
    if not raw:
        return {}
    vals = np.asarray(list(raw.values()), dtype=np.float64)
    if method == "minmax":
        lo, hi = float(vals.min()), float(vals.max())
        if hi - lo < 1e-12:
            return {k: 1.0 for k in raw}
        return {k: (v - lo) / (hi - lo) for k, v in raw.items()}
    if method == "zscore":
        mu, sigma = float(vals.mean()), float(vals.std())
        if sigma < 1e-12:
            return {k: 0.0 for k in raw}
        return {k: (v - mu) / sigma for k, v in raw.items()}
    if method == "sigmoid":
        mu, sigma = float(vals.mean()), float(vals.std())
        if sigma < 1e-12:
            return {k: 0.5 for k in raw}
        z = (vals - mu) / sigma
        s = 1.0 / (1.0 + np.exp(-z))
        return {k: float(s[i]) for i, k in enumerate(raw)}
    raise ValueError(f"Unbekannte Norm-Methode: {method}")


#Definiert die score_fusion-Funktion
def score_fusion(
    rankings: list[list[RankedCandidate]],
    weights: list[float] | None = None,
    method: Literal["minmax", "zscore", "sigmoid"] = "minmax",
    top_k: int = 100,
) -> list[RankedCandidate]:
    """Channel-Roh-Scores normalisieren, gewichtet linear kombinieren.

    Klassische CombSUM-Variante mit per-Channel-Normalisierung — Alternative
    zu RRF, die Score-Magnituden berücksichtigt statt nur Ränge.

    ``weights`` sind reelle Zahlen (im Gegensatz zu RRFs Integer-Kopien).
    Default: gleiche Gewichtung 1.0 pro Channel. Empfehlung: in [0, 1] und
    Summe 1.0 (konvexe Kombination), aber nicht erzwungen.

    Channels, in denen ein Dokument nicht vorkommt, tragen 0 zum Endscore
    bei (analog zu RRF-Ausschluss aus dem Sigma).
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(
            f"weights ({len(weights)}) muss rankings ({len(rankings)}) entsprechen"
        )

    # Pro Channel: Roh-Scores einsammeln und normalisieren
    norm_per_channel: list[dict[str, float]] = []
    for ranking in rankings:
        raw = {c.d_id: c.score for c in ranking}
        norm_per_channel.append(_normalize_scores(raw, method=method))

    # Linear-Kombination
    total: dict[str, float] = defaultdict(float)
    channels: dict[str, ChannelRanks] = defaultdict(ChannelRanks)
    for ranking, norm, w in zip(rankings, norm_per_channel, weights):
        for cand in ranking:
            total[cand.d_id] += w * norm.get(cand.d_id, 0.0)
            ch = channels[cand.d_id]
            if cand.channels.bm25_rank is not None:
                ch.bm25_rank = cand.channels.bm25_rank
                ch.bm25_score = cand.channels.bm25_score
            if cand.channels.graph_rank is not None:
                ch.graph_rank = cand.channels.graph_rank
                ch.graph_score = cand.channels.graph_score
            if cand.channels.graph_emb_rank is not None:
                ch.graph_emb_rank = cand.channels.graph_emb_rank
                ch.graph_emb_score = cand.channels.graph_emb_score
            if cand.channels.graph_passage_rank is not None:
                ch.graph_passage_rank = cand.channels.graph_passage_rank
                ch.graph_passage_score = cand.channels.graph_passage_score
            if cand.channels.graph_concept_agg_rank is not None:
                ch.graph_concept_agg_rank = cand.channels.graph_concept_agg_rank
                ch.graph_concept_agg_score = cand.channels.graph_concept_agg_score
            if cand.channels.graph_expanded_rank is not None:
                ch.graph_expanded_rank = cand.channels.graph_expanded_rank
                ch.graph_expanded_score = cand.channels.graph_expanded_score
            if cand.channels.topic_rank is not None:
                ch.topic_rank = cand.channels.topic_rank
                ch.topic_score = cand.channels.topic_score

    ordered = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))
    out: list[RankedCandidate] = []
    for rank, (d_id, score) in enumerate(ordered[:top_k], start=1):
        out.append(
            RankedCandidate(d_id=d_id, score=score, rank=rank, channels=channels[d_id])
        )
    return out


def _bm25_alpha(
    bm25_ranking: list[RankedCandidate],
    gap_k: int = config.ADAPTIVE_GAP_K,
    max_gap: float = config.ADAPTIVE_MAX_GAP,
) -> float:
    """BM25-Confidence → alpha in [0, 1].  Hoher Gap → niedriges alpha."""
    scores = [r.score for r in bm25_ranking[:gap_k]]
    if len(scores) < 2:
        return 1.0
    gap = scores[0] - scores[-1]
    return max(0.0, min(1.0, 1.0 - gap / max_gap))


def adaptive_score_fusion(
    bm25_ranking: list[RankedCandidate],
    graph_rankings: list[list[RankedCandidate]],
    graph_base_weights: list[float],
    alpha: float,
    norm_method: Literal["minmax", "zscore", "sigmoid"] = "minmax",
    top_k: int = 100,
) -> list[RankedCandidate]:
    """Score-Fusion mit dynamischen Graph-Weights.

    BM25-Weight ist fix 1.0.  Jedes Graph-Channel-Weight wird mit alpha
    skaliert: ``graph_base_weights[i] * alpha``.
    Bei alpha=0 ergibt sich reines BM25-Ranking.
    """
    all_rankings = [bm25_ranking] + graph_rankings
    weights = [1.0] + [w * alpha for w in graph_base_weights]
    return score_fusion(all_rankings, weights=weights, method=norm_method, top_k=top_k)


#Definiert die RetrievalContext-Klasse
@dataclass
class RetrievalContext:
    mode: Mode
    spec: ModeSpec
    bm25_index: bm25.BM25Index | None = None
    neo4j_client: object | None = None
    concept_store: object | None = None
    topic_store: topic_retriever.TopicEmbeddingStore | None = None
    case_store: object | None = None
    encoder_model: object | None = None
    dense_model: object | None = None
    llm_planner: object | None = None
    concept_top_k: int = 15
    passage_hit_limit: int = 1200
    rrf_k: int = 60
    # LR3-konformes ``fuse_depth``: jeder Channel zieht mindestens N Kandidaten
    # in den RRF-Pool, damit Graph-Discoveries gegen den BM25-Anker bestehen
    # können (LR3-Default: 50).
    fuse_depth: int = 50

    #Definiert die build-Methode
    @classmethod
    def build(
        cls,
        mode: Mode,
        rrf_k: int = 60,
        concept_top_k: int = 15,
        passage_hit_limit: int = 1200,
        fuse_depth: int = 50,
    ) -> RetrievalContext:
        if mode not in _MODE_SPECS:
            raise ValueError(
                f"Unbekannter Modus '{mode}'. Erlaubt: {sorted(_MODE_SPECS)}"
            )
        spec = _MODE_SPECS[mode]

        idx = None
        client = None
        store = None
        t_store = None
        model = None

        if spec.use_bm25:
            idx = bm25.load_or_build()
        needs_neo4j = (
            spec.use_graph_ft
            or spec.use_graph_emb
            or spec.use_graph_passage
            or spec.use_graph_concept_agg
            or spec.use_graph_expanded
            or spec.use_topic_retriever
        )
        if needs_neo4j:
            from legalrag.neo4j_client import Neo4jClient
            client = Neo4jClient.from_env()
        needs_embeddings = spec.use_graph_emb or (
            spec.use_graph_concept_agg and spec.concept_agg_use_embeddings
        ) or (
            spec.use_graph_expanded and spec.concept_agg_use_embeddings
        ) or spec.use_topic_retriever
        if needs_embeddings:
            from legalrag.embeddings import ConceptEmbeddingStore
            from sentence_transformers import SentenceTransformer

            if not config.CONCEPT_EMBEDDINGS.exists():
                raise FileNotFoundError(
                    f"{config.CONCEPT_EMBEDDINGS} fehlt. Zuerst "
                    f"`legalrag embed-concepts` ausführen."
                )
            print(f"Lade Concept-Embeddings: {config.CONCEPT_EMBEDDINGS}")
            store = ConceptEmbeddingStore.load(config.CONCEPT_EMBEDDINGS)
            print(
                f"  {len(store.concept_ids)} Concepts × {store.embeddings.shape[1]}-dim"
            )
            print(f"Lade Encoder: {config.EMBEDDING_MODEL}")
            model = SentenceTransformer(config.EMBEDDING_MODEL)

        if (spec.use_topic_retriever or spec.use_sandor_planner) and store is not None:
            print("Baue TopicEmbeddingStore (Mean-Pool pro ParentMerged) ...")
            t_store = topic_retriever.TopicEmbeddingStore.build(store)

        planner = None
        if spec.use_sandor_planner:
            from legalrag.llm_client import OpenAIClient
            planner = OpenAIClient(model=config.SANDOR_PLANNER_MODEL)
            print(f"Sandor-Planner: {config.SANDOR_PLANNER_MODEL}")

        c_store = None
        d_model = None
        if spec.use_dense:
            from legalrag.embeddings import CaseEmbeddingStore
            from sentence_transformers import SentenceTransformer

            passage_path = config.SEMANTICS_DIR / "passage_embeddings.npz"
            emb_path = passage_path if passage_path.exists() else config.CASE_EMBEDDINGS
            if not emb_path.exists():
                raise FileNotFoundError(
                    f"Weder {passage_path} noch {config.CASE_EMBEDDINGS} gefunden. "
                    f"Zuerst `legalrag embed-cases` oder das Trainingsscript ausführen."
                )
            print(f"Lade Embeddings: {emb_path}")
            c_store = CaseEmbeddingStore.load(emb_path)
            level = "Passagen" if c_store.is_passage_level else "Cases"
            print(
                f"  {len(c_store.case_ids):,} {level} × {c_store.embeddings.shape[1]}-dim"
            )
            print(f"Lade Dense-Encoder: {config.DENSE_MODEL}")
            d_model = SentenceTransformer(config.DENSE_MODEL)

        return cls(
            mode=mode,
            spec=spec,
            bm25_index=idx,
            neo4j_client=client,
            concept_store=store,
            topic_store=t_store,
            case_store=c_store,
            encoder_model=model,
            dense_model=d_model,
            llm_planner=planner,
            concept_top_k=concept_top_k,
            passage_hit_limit=passage_hit_limit,
            rrf_k=rrf_k,
            fuse_depth=fuse_depth,
        )

    #Definiert die close-Methode
    def close(self) -> None:
        if self.neo4j_client is not None:
            try:
                self.neo4j_client.close()
            except Exception:
                pass

#Definiert die retrieve_one-Funktion
def retrieve_one(
    ctx: RetrievalContext,
    query_text: str,
    top_k: int,
    fusion: Literal["rrf", "score", "adaptive"] = "rrf",
    fusion_norm: Literal["minmax", "zscore", "sigmoid"] = "minmax",
) -> list[RankedCandidate]:
    """Wendet alle aktiven Kanäle des Modus an und fusioniert.

    Jeder Channel retrievt ``max(top_k, fuse_depth)`` Kandidaten — analog zu
    LR3 ``HybridBM25Neo4jWeightedRRFRetriever``. Erst nach Fusion wird auf
    ``top_k`` geschnitten.

    fusion="adaptive" berechnet alpha aus dem BM25-Score-Gap und skaliert
    Graph-Weights dynamisch (Score-Fusion statt RRF).
    """
    spec = ctx.spec
    depth = max(top_k, ctx.fuse_depth)

    if spec.use_sandor_planner and ctx.llm_planner is not None:
        plan = barista_planner.plan_query(ctx.llm_planner, query_text)
        results = barista_planner.execute_plan(
            plan,
            bm25_index=ctx.bm25_index,
            neo4j_client=ctx.neo4j_client,
            concept_store=ctx.concept_store,
            topic_store=ctx.topic_store,
            encoder_model=ctx.encoder_model,
            top_k=top_k,
            fuse_depth=ctx.fuse_depth,
        )
        return [
            RankedCandidate(
                d_id=d_id,
                score=info["score"],
                rank=info["rank"],
                channels=ChannelRanks(),
            )
            for d_id, info in results.items()
        ]

    bm25_ranking: list[RankedCandidate] | None = None
    graph_rankings: list[list[RankedCandidate]] = []
    graph_base_weights: list[float] = []
    rankings: list[list[RankedCandidate]] = []
    weights: list[int] = []

    if spec.use_bm25:
        assert ctx.bm25_index is not None
        bm25_ranking = rank_bm25(query_text, top_k=depth, index=ctx.bm25_index)
        rankings.append(bm25_ranking)
        weights.append(spec.bm25_copies)
    if spec.use_graph_ft:
        assert ctx.neo4j_client is not None
        r = rank_graph(ctx.neo4j_client, query_text, top_k=depth)
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        graph_base_weights.append(0.5)
    if spec.use_graph_emb:
        assert ctx.neo4j_client is not None
        assert ctx.concept_store is not None and ctx.encoder_model is not None
        r = rank_graph_embedding(
            ctx.neo4j_client,
            query_text,
            top_k=depth,
            store=ctx.concept_store,
            model=ctx.encoder_model,
            concept_top_k=ctx.concept_top_k,
        )
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        graph_base_weights.append(0.5)
    if spec.use_graph_passage:
        assert ctx.neo4j_client is not None
        r = rank_graph_passage(
            ctx.neo4j_client,
            query_text,
            top_k=depth,
            hit_limit=ctx.passage_hit_limit,
        )
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        graph_base_weights.append(config.ADAPTIVE_PASSAGE_W)
    if spec.use_graph_concept_agg:
        assert ctx.neo4j_client is not None
        emb_top_k = ctx.concept_top_k if spec.concept_agg_use_embeddings else 0
        r = rank_graph_concept_agg(
            ctx.neo4j_client,
            query_text,
            top_k=depth,
            concept_ft_limit=ctx.concept_top_k,
            concept_emb_top_k=emb_top_k,
            embedding_store=ctx.concept_store,
            embedding_model=ctx.encoder_model,
        )
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        graph_base_weights.append(config.ADAPTIVE_CONCEPT_AGG_W)
    if spec.use_graph_expanded:
        assert ctx.neo4j_client is not None
        emb_top_k = ctx.concept_top_k if spec.concept_agg_use_embeddings else 0
        r = rank_graph_expanded(
            ctx.neo4j_client,
            query_text,
            top_k=depth,
            passage_top_n=config.FULL_GRAPH_PASSAGE_TOP_N,
            passage_hit_limit=ctx.passage_hit_limit,
            concept_ft_limit=ctx.concept_top_k,
            concept_emb_top_k=emb_top_k,
            embedding_store=ctx.concept_store,
            embedding_model=ctx.encoder_model,
            max_cluster_size=config.FULL_GRAPH_MAX_CLUSTER_SIZE,
            top_n_per_case=config.FULL_GRAPH_TOP_N_PER_CASE,
            parent_diversity_factor=config.FULL_GRAPH_PARENT_DIVERSITY,
        )
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        _expanded_w = config.SCHMAUS_EXPANDED_W if spec.use_topic_retriever else config.FULL_GRAPH_EXPANDED_W
        graph_base_weights.append(_expanded_w)
    if spec.use_topic_retriever:
        assert ctx.neo4j_client is not None
        assert ctx.topic_store is not None and ctx.encoder_model is not None
        r = rank_topic(
            ctx.neo4j_client,
            query_text,
            top_k=depth,
            topic_store=ctx.topic_store,
            model=ctx.encoder_model,
            topic_top_k=config.MATCHA_TOPIC_TOP_K,
            max_cluster_size=config.MATCHA_MAX_CLUSTER_SIZE,
            top_n_per_case=config.MATCHA_TOP_N_PER_CASE,
            topic_breadth_factor=config.MATCHA_BREADTH_BONUS,
        )
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        _topic_w = config.SCHMAUS_TOPIC_W if spec.use_graph_expanded else config.MATCHA_TOPIC_W
        graph_base_weights.append(_topic_w)
    if spec.use_dense:
        assert ctx.case_store is not None and ctx.dense_model is not None
        r = rank_dense(query_text, top_k=depth, case_store=ctx.case_store, model=ctx.dense_model)
        rankings.append(r)
        weights.append(1)
        graph_rankings.append(r)
        graph_base_weights.append(config.DENSE_W)

    if not rankings:
        return []
    if len(rankings) == 1:
        return rankings[0][:top_k]

    if fusion == "adaptive" and bm25_ranking is not None and graph_rankings:
        if spec.use_dense and not spec.use_graph_expanded and not spec.use_topic_retriever:
            max_gap = config.DENSE_MAX_GAP
        elif spec.use_graph_expanded and spec.use_topic_retriever:
            max_gap = config.SCHMAUS_MAX_GAP
        elif spec.use_topic_retriever:
            max_gap = config.MATCHA_MAX_GAP
        elif spec.use_graph_expanded:
            max_gap = config.FULL_GRAPH_MAX_GAP
        else:
            max_gap = config.ADAPTIVE_MAX_GAP
        alpha = _bm25_alpha(bm25_ranking, max_gap=max_gap)
        return adaptive_score_fusion(
            bm25_ranking,
            graph_rankings,
            graph_base_weights,
            alpha=alpha,
            norm_method=fusion_norm,
            top_k=top_k,
        )
    if fusion == "score":
        return score_fusion(
            rankings,
            weights=[float(w) for w in weights],
            method=fusion_norm,
            top_k=top_k,
        )
    return reciprocal_rank_fusion(
        rankings, k=ctx.rrf_k, top_k=top_k, weights=weights
    )

#Definiert die retrieve_split-Funktion      
def retrieve_split(
    split: str,
    mode: Mode,
    top_k: int = config.RETRIEVE_TOP_K,
    out_path: Path | None = None,
    rrf_k: int = config.RRF_K,
    concept_top_k: int = 15,
    passage_hit_limit: int = 1200,
    fuse_depth: int = 50,
    fusion: Literal["rrf", "score", "adaptive"] = "rrf",
    fusion_norm: Literal["minmax", "zscore", "sigmoid"] = "minmax",
    limit: int | None = None,
    show_progress: bool = True,
) -> Path:
    """Retrieval für alle Queries eines Splits. Schreibt JSONL-Run-Datei."""
    config.RETRIEVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    dst = out_path or config.RETRIEVAL_RUNS_DIR / f"{split}_{mode}.jsonl"
    if mode in ("lr3_adaptive", "mokka", "matcha", "schmaus", "dense_bm25") and fusion == "rrf":
        fusion = "adaptive"

    queries = list(data.load_queries(split))
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        raise FileNotFoundError(f"Keine Queries für Split '{split}' gefunden.")

    ctx = RetrievalContext.build(
        mode=mode,
        rrf_k=rrf_k,
        concept_top_k=concept_top_k,
        passage_hit_limit=passage_hit_limit,
        fuse_depth=fuse_depth,
    )
    try:
        iterator: Iterable[Query] = queries
        if show_progress:
            iterator = tqdm(iterator, desc=f"retrieve[{mode}]")
        with dst.open("w", encoding="utf-8") as fout:
            for q in iterator:
                results = retrieve_one(
                    ctx,
                    q.text,
                    top_k=top_k,
                    fusion=fusion,
                    fusion_norm=fusion_norm,
                )
                rec = {
                    "q_id": q.q_id,
                    "query": q.text,
                    "mode": mode,
                    "results": [r.to_dict() for r in results],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        ctx.close()

    print(f"Retrieval fertig: {len(queries)} Queries → {dst}")
    return dst
