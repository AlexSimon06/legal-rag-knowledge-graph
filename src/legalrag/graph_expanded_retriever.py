"""
Passage-informierter Graph-Expanded Retriever (``full_graph``-Modus).

Pipeline:
1. Passage-Fulltext → Top-N Cases
2. Concepts aus diesen Cases extrahieren → Seed-Concepts
3. Optional: Lucene-Fulltext + gBERT-Embedding liefern weitere Seeds
4. Sibling-Expansion über ParentMerged (max_cluster_size-Filter)
5. Expanded Concepts → Cases via MENTIONS/DEFINES
6. Scoring: seed_score × concept_weight × idf, Top-3-Aggregation pro Case
7. Parent-Cluster-Diversitäts-Bonus

Ergebnis: Ranking, das als Graph-Expanded-Channel in die adaptive Fusion
mit BM25 eingeht (CombSUM, Alpha aus BM25-Gap).
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from dataclasses import dataclass

from legalrag import passage_retriever
from legalrag.concept_agg_retriever import (
    EXCLUDED_CONCEPT_LABELS,
    _concept_weight,
    _filter_concept_hit,
    _norm,
    _query_concepts_fulltext,
    _query_concepts_embedding,
    ConceptHit,
)


@dataclass
class ExpandedCase:
    d_id: str
    score: float


# ── Cypher: Concepts eines Cases nachschlagen ──────────────────────────

CASE_CONCEPTS_CYPHER = """
UNWIND $d_ids AS did
MATCH (case:Case {d_id: did})-[r:MENTIONS|DEFINES]->(c:Concept)
RETURN did AS d_id,
       c.concept_id AS concept_id,
       c.label AS label,
       c.normalized_label AS normalized_label,
       coalesce(c.concept_type, 'legal_concept') AS concept_type,
       coalesce(c.idf, 1.0) AS idf,
       type(r) AS rel_type
"""

# ── Cypher: Von expanded Concepts → Cases ──────────────────────────────

EXPANDED_CASES_CYPHER = """
UNWIND $concepts AS seed
MATCH (case:Case)-[r:MENTIONS|DEFINES]->(c:Concept {concept_id: seed.concept_id})
RETURN case.d_id AS d_id,
       seed.concept_id AS concept_id,
       seed.weight AS seed_weight,
       coalesce(c.concept_type, 'legal_concept') AS concept_type,
       coalesce(c.idf, 1.0) AS idf,
       type(r) AS rel_type
"""

# ── Cypher: Sibling-Expansion über ParentMerged ────────────────────────

SIBLING_EXPANSION_CYPHER = """
UNWIND $concept_ids AS cid
MATCH (c:Concept {concept_id: cid})-[:HAS_PARENT]->(pm:ParentMerged)
WHERE coalesce(pm.member_count, 1) <= $max_cluster_size
OPTIONAL MATCH (pm)<-[:HAS_PARENT]-(sib:Concept)
WHERE sib.concept_id <> cid
RETURN cid AS seed_concept_id,
       pm.parent_merged_id AS parent_id,
       coalesce(pm.member_count, 1) AS cluster_size,
       sib.concept_id AS sibling_id,
       sib.label AS sibling_label,
       coalesce(sib.idf, 1.0) AS sibling_idf
"""

# ── Cypher: Parent-Cluster-IDs für Concepts ────────────────────────────

CONCEPT_PARENTS_CYPHER = """
UNWIND $concept_ids AS cid
MATCH (c:Concept {concept_id: cid})-[:HAS_PARENT]->(pm:ParentMerged)
RETURN cid AS concept_id, pm.parent_merged_id AS parent_id
"""


def _extract_passage_seeds(
    client,
    query_text: str,
    passage_top_n: int = 10,
    passage_hit_limit: int = 1200,
) -> list[dict]:
    """Passage-Fulltext → Top-N Cases → deren Concepts als Seeds.

    Returns list of ``{"concept_id", "label", "concept_type", "idf",
    "seed_score"}``, sortiert nach seed_score absteigend.
    """
    passage_hits = passage_retriever.rank_by_passage_fulltext(
        client, query_text, top_k=passage_top_n, hit_limit=passage_hit_limit,
    )
    if not passage_hits:
        return []

    d_ids = [h.d_id for h in passage_hits]
    try:
        rows = client.run_read(CASE_CONCEPTS_CYPHER, d_ids=d_ids)
    except Exception as exc:
        print(
            f"[graph_expanded] Case-Concepts-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    passage_scores = {h.d_id: h.score for h in passage_hits}
    max_ps = max(passage_scores.values()) if passage_scores else 1.0

    seed_data: dict[str, dict] = {}
    for row in rows:
        cid = row.get("concept_id")
        label = row.get("label") or ""
        norm_label = row.get("normalized_label")
        if not cid:
            continue
        if not _filter_concept_hit(label, norm_label):
            continue

        d_id = str(row["d_id"])
        ps = passage_scores.get(d_id, 0.0)
        idf = float(row.get("idf") or 1.0)
        ctype = str(row.get("concept_type") or "legal_concept")

        if cid not in seed_data:
            seed_data[cid] = {
                "concept_id": cid,
                "label": label,
                "concept_type": ctype,
                "idf": idf,
                "n_sources": 1,
                "max_ps": ps,
            }
        else:
            seed_data[cid]["n_sources"] += 1
            if ps > seed_data[cid]["max_ps"]:
                seed_data[cid]["max_ps"] = ps

    for info in seed_data.values():
        info["seed_score"] = (
            info["n_sources"] * info["idf"] * (info["max_ps"] / max_ps)
        )

    return sorted(seed_data.values(), key=lambda x: -x["seed_score"])


def _merge_seeds(
    passage_seeds: list[dict],
    ft_seeds: list[ConceptHit],
    emb_seeds: list[ConceptHit],
) -> dict[str, float]:
    """Vereinigt Seeds aus allen drei Quellen; max seed_score pro concept_id."""
    merged: dict[str, float] = {}
    for s in passage_seeds:
        cid = s["concept_id"]
        merged[cid] = max(merged.get(cid, 0.0), s["seed_score"])
    for h in ft_seeds:
        merged[h.concept_id] = max(merged.get(h.concept_id, 0.0), h.ft_score * h.idf)
    for h in emb_seeds:
        merged[h.concept_id] = max(merged.get(h.concept_id, 0.0), h.ft_score * h.idf)
    return merged


def _expand_siblings(
    client,
    seed_weights: dict[str, float],
    max_cluster_size: int = 50,
) -> dict[str, float]:
    """Sibling-Expansion: Seed → Parent → Siblings mit gedämpftem Score."""
    expanded = dict(seed_weights)
    concept_ids = list(seed_weights.keys())
    if not concept_ids:
        return expanded

    try:
        rows = client.run_read(
            SIBLING_EXPANSION_CYPHER,
            concept_ids=concept_ids,
            max_cluster_size=max_cluster_size,
        )
    except Exception as exc:
        print(
            f"[graph_expanded] Sibling-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return expanded

    for row in rows:
        sib_id = row.get("sibling_id")
        if not sib_id:
            continue
        seed_cid = row["seed_concept_id"]
        cluster_size = int(row.get("cluster_size") or 1)
        specificity = 1.0 / math.log2(cluster_size + 1)
        sib_score = seed_weights.get(seed_cid, 0.0) * 0.5 * specificity
        expanded[sib_id] = max(expanded.get(sib_id, 0.0), sib_score)

    return expanded


def _score_cases(
    client,
    expanded_weights: dict[str, float],
    top_k: int,
    top_n_per_case: int = 3,
    parent_diversity_factor: float = 0.3,
) -> list[ExpandedCase]:
    """Expanded Concepts → Cases mit Top-N-Aggregation + Parent-Bonus."""
    if not expanded_weights:
        return []

    payload = [
        {"concept_id": cid, "weight": w}
        for cid, w in expanded_weights.items()
    ]

    try:
        rows = client.run_read(EXPANDED_CASES_CYPHER, concepts=payload)
    except Exception as exc:
        print(
            f"[graph_expanded] Case-Scoring-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    contribs: dict[str, list[float]] = defaultdict(list)
    case_concepts: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        d_id = row.get("d_id")
        if d_id is None:
            continue
        d_id = str(d_id)
        seed_w = float(row.get("seed_weight") or 0.0)
        ctype = str(row.get("concept_type") or "legal_concept")
        idf = float(row.get("idf") or 1.0)
        rel = str(row.get("rel_type") or "MENTIONS")
        cw = _concept_weight(rel, ctype)
        contribs[d_id].append(seed_w * cw * idf)
        case_concepts[d_id].add(str(row.get("concept_id") or ""))

    # Parent-Cluster-Zuordnung für Diversitäts-Bonus
    all_matched_concepts = set()
    for cids in case_concepts.values():
        all_matched_concepts.update(cids)
    all_matched_concepts.discard("")

    seed_parent_map: dict[str, str] = {}
    if all_matched_concepts:
        try:
            prows = client.run_read(
                CONCEPT_PARENTS_CYPHER,
                concept_ids=list(all_matched_concepts),
            )
            for pr in prows:
                cid = pr.get("concept_id")
                pid = pr.get("parent_id")
                if cid and pid:
                    seed_parent_map[cid] = pid
        except Exception:
            pass

    seed_parent_set = set(
        seed_parent_map.get(cid, "")
        for cid in expanded_weights
    )
    seed_parent_set.discard("")

    case_scores: dict[str, float] = {}
    for d_id, vals in contribs.items():
        if not vals:
            continue
        top_vals = sorted(vals, reverse=True)[:top_n_per_case]
        base = sum(top_vals)

        matched_parents = set()
        for cid in case_concepts[d_id]:
            pid = seed_parent_map.get(cid, "")
            if pid in seed_parent_set:
                matched_parents.add(pid)

        n_parents = len(matched_parents)
        bonus = math.log2(1 + n_parents)
        case_scores[d_id] = base * (1.0 + parent_diversity_factor * bonus)

    ranked = sorted(case_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [ExpandedCase(d_id=d, score=s) for d, s in ranked[:top_k]]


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
) -> list[ExpandedCase]:
    """Vollständiger Graph-Expanded Retriever.

    Kombiniert drei Seed-Quellen (Passage-informiert, Lucene, gBERT),
    expandiert Siblings und scored Cases mit Gewichtsmatrix + Parent-Bonus.
    """
    passage_seeds = _extract_passage_seeds(
        client, query_text,
        passage_top_n=passage_top_n,
        passage_hit_limit=passage_hit_limit,
    )

    ft_seeds = _query_concepts_fulltext(client, query_text, limit=concept_ft_limit)

    emb_seeds: list[ConceptHit] = []
    if concept_emb_top_k > 0 and embedding_store is not None and embedding_model is not None:
        emb_seeds = _query_concepts_embedding(
            embedding_store, embedding_model, query_text, top_k=concept_emb_top_k,
        )

    seed_weights = _merge_seeds(passage_seeds, ft_seeds, emb_seeds)
    if not seed_weights:
        return []

    expanded = _expand_siblings(
        client, seed_weights, max_cluster_size=max_cluster_size,
    )

    return _score_cases(
        client, expanded, top_k=top_k,
        top_n_per_case=top_n_per_case,
        parent_diversity_factor=parent_diversity_factor,
    )
