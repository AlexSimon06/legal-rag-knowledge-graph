"""
Top-Down Topic Retriever (``matcha``-Modus).

Pipeline:
1. Query → gBERT-Embedding → Cosine-Similarity gegen Topic-Embeddings
2. Top-K Topics selektieren → alle Member-Concepts expandieren
3. Concept-Weights = topic_sim (gedämpft nach Cluster-Größe)
4. Concepts → Cases via MENTIONS/DEFINES (Neo4j)
5. Scoring: seed_weight × concept_weight × idf, Top-N-Aggregation pro Case
6. Topic-Breadth-Bonus: Belohnt Cases mit Treffern aus verschiedenen Topics

Ergebnis: Ranking, das als Topic-Channel in die adaptive Fusion
mit BM25 eingeht (CombSUM, Alpha aus BM25-Gap).
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from legalrag import config
from legalrag.concept_agg_retriever import _concept_weight


@dataclass
class TopicEmbeddingStore:
    """Mean-Pool-Embeddings pro ParentMerged-Cluster."""

    topic_ids: list[str]
    topic_labels: list[str]
    topic_member_cids: list[list[str]]
    embeddings: np.ndarray  # (T, D), float32, L2-normalisiert

    @classmethod
    def build(
        cls,
        concept_store,
        parents_merged_path: Path | None = None,
    ) -> TopicEmbeddingStore:
        """Mean-Pool der Concept-Embeddings pro ParentMerged-Cluster."""
        pm_path = parents_merged_path or config.PARENTS_MERGED_JSONL
        if not pm_path.exists():
            raise FileNotFoundError(
                f"{pm_path} fehlt. Zuerst `legalrag merge-parents` ausführen."
            )

        cid_to_idx = {c: i for i, c in enumerate(concept_store.concept_ids)}

        topic_ids: list[str] = []
        topic_labels: list[str] = []
        topic_member_cids: list[list[str]] = []
        topic_embs: list[np.ndarray] = []

        with pm_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pm = json.loads(line)
                member_ids = pm["all_member_concept_ids"]
                idxs = [cid_to_idx[c] for c in member_ids if c in cid_to_idx]
                if not idxs:
                    continue

                vec = concept_store.embeddings[idxs].mean(axis=0)
                norm = np.linalg.norm(vec)
                if norm > 1e-9:
                    vec /= norm

                topic_ids.append(pm["parent_merged_id"])
                topic_labels.append(pm["canonical_label"])
                topic_member_cids.append(member_ids)
                topic_embs.append(vec)

        emb_matrix = np.stack(topic_embs).astype(np.float32)
        print(
            f"[matcha] TopicEmbeddingStore: {len(topic_ids)} Topics "
            f"× {emb_matrix.shape[1]}-dim"
        )
        return cls(
            topic_ids=topic_ids,
            topic_labels=topic_labels,
            topic_member_cids=topic_member_cids,
            embeddings=emb_matrix,
        )


@dataclass
class TopicCase:
    d_id: str
    score: float


# ── Cypher: Von Concepts → Cases ────────────────────────────────────────

TOPIC_CASES_CYPHER = """
UNWIND $concepts AS seed
MATCH (case:Case)-[r:MENTIONS|DEFINES]->(c:Concept {concept_id: seed.concept_id})
RETURN case.d_id AS d_id,
       seed.concept_id AS concept_id,
       seed.weight AS seed_weight,
       seed.topic_idx AS topic_idx,
       coalesce(c.concept_type, 'legal_concept') AS concept_type,
       coalesce(c.idf, 1.0) AS idf,
       type(r) AS rel_type
"""


def _match_topics(
    topic_store: TopicEmbeddingStore,
    model,
    query_text: str,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """Top-K Topics per Cosine-Similarity gegen das Query-Embedding.

    Returns list of (topic_index, cosine_sim) sorted descending.
    """
    q_vec = model.encode(
        [query_text], normalize_embeddings=True, convert_to_numpy=True,
    )
    q_vec = np.asarray(q_vec, dtype=np.float32).reshape(-1)
    sims = topic_store.embeddings @ q_vec
    k = min(top_k, sims.shape[0])
    if k <= 0:
        return []
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return [(int(i), float(sims[i])) for i in top_idx]


def _expand_topic_concepts(
    topic_store: TopicEmbeddingStore,
    matched_topics: list[tuple[int, float]],
    max_cluster_size: int = 50,
) -> list[dict]:
    """Expandiert gematchte Topics zu gewichteten Concepts.

    Jedes Concept bekommt seed_weight = topic_sim, gedämpft nach
    Cluster-Größe (große Cluster → geringerer Beitrag pro Concept).
    """
    concept_weights: dict[str, dict] = {}

    for topic_idx, topic_sim in matched_topics:
        members = topic_store.topic_member_cids[topic_idx]
        cluster_size = len(members)
        if cluster_size > max_cluster_size:
            continue

        specificity = 1.0 / math.log2(cluster_size + 1)
        weight = topic_sim * specificity

        for cid in members:
            if cid not in concept_weights or weight > concept_weights[cid]["weight"]:
                concept_weights[cid] = {
                    "concept_id": cid,
                    "weight": weight,
                    "topic_idx": topic_idx,
                }

    return sorted(concept_weights.values(), key=lambda x: -x["weight"])


def _score_cases(
    client,
    concept_payload: list[dict],
    top_k: int,
    top_n_per_case: int = 3,
    topic_breadth_factor: float = 0.3,
    n_topics_total: int = 1,
) -> list[TopicCase]:
    """Concept-Payload → Cases mit Top-N-Aggregation + Topic-Breadth-Bonus."""
    if not concept_payload:
        return []

    try:
        rows = client.run_read(TOPIC_CASES_CYPHER, concepts=concept_payload)
    except Exception as exc:
        print(
            f"[matcha] Case-Scoring-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    contribs: dict[str, list[float]] = defaultdict(list)
    case_topics: dict[str, set[int]] = defaultdict(set)

    for row in rows:
        d_id = row.get("d_id")
        if d_id is None:
            continue
        d_id = str(d_id)
        seed_w = float(row.get("seed_weight") or 0.0)
        ctype = str(row.get("concept_type") or "legal_concept")
        idf = float(row.get("idf") or 1.0)
        rel = str(row.get("rel_type") or "MENTIONS")
        tidx = int(row.get("topic_idx") or 0)

        cw = _concept_weight(rel, ctype)
        contribs[d_id].append(seed_w * cw * idf)
        case_topics[d_id].add(tidx)

    case_scores: dict[str, float] = {}
    for d_id, vals in contribs.items():
        if not vals:
            continue
        top_vals = sorted(vals, reverse=True)[:top_n_per_case]
        base = sum(top_vals)

        n_topics = len(case_topics[d_id])
        bonus = math.log2(1 + n_topics)
        case_scores[d_id] = base * (1.0 + topic_breadth_factor * bonus)

    ranked = sorted(case_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [TopicCase(d_id=d, score=s) for d, s in ranked[:top_k]]


def rank_topic_retriever(
    client,
    query_text: str,
    top_k: int,
    topic_store: TopicEmbeddingStore,
    model,
    *,
    topic_top_k: int = 10,
    max_cluster_size: int = 50,
    top_n_per_case: int = 3,
    topic_breadth_factor: float = 0.3,
) -> list[TopicCase]:
    """Vollständiger Top-Down Topic Retriever.

    Query → Topic-Matching → Concept-Expansion → Case-Scoring.
    """
    matched = _match_topics(topic_store, model, query_text, top_k=topic_top_k)
    if not matched:
        return []

    concept_payload = _expand_topic_concepts(
        topic_store, matched, max_cluster_size=max_cluster_size,
    )
    if not concept_payload:
        return []

    return _score_cases(
        client,
        concept_payload,
        top_k=top_k,
        top_n_per_case=top_n_per_case,
        topic_breadth_factor=topic_breadth_factor,
        n_topics_total=len(matched),
    )
