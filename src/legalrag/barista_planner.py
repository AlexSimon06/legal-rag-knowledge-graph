"""
LLM-gesteuerter Retrieval-Planner (``sandor``-Modus).

Für jede Query generiert ein LLM einen strukturierten Retrieval-Plan,
der festlegt, welche Channels mit welchen Parametern aktiviert werden.
Der Executor führt den Plan mit den bestehenden Channel-Implementierungen
aus und fusioniert die Ergebnisse per Score-Fusion.

Verfügbare Tools im Plan:
- bm25:            BM25-Suche (optional mit reformulierter Query)
- concept_lookup:  Concept-Fulltext im Graph (LLM-extrahierte Begriffe)
- topic_match:     Top-Down Topic-Matching (LLM-benannte Themenfelder)
- graph_expanded:  Mokka-Pipeline (Passage-informed Sibling-Expansion)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass

from legalrag import config
from legalrag.llm_client import LLMError, OpenAIClient

# ── LLM-Planner ────────────────────────────────────────────────────────

_PLANNER_SYSTEM = """\
Du bist ein Retrieval-Planer für ein juristisches Suchsystem.
Gegeben eine juristische Suchanfrage, erstelle einen Retrieval-Plan.

WICHTIG — Laien-Queries:
Die Suchanfrage kann in Alltagssprache formuliert sein, OHNE juristische
Fachbegriffe. Identifiziere den zugrunde liegenden juristischen
Sachverhalt und übersetze ihn in passende Fachbegriffe — sowohl für
die BM25-Reformulierung als auch für die Concept-Auswahl.
Beispiel: "Mein Vermieter will mich rauswerfen, obwohl ich immer
pünktlich gezahlt habe" →
  bm25_query: "Kündigung Mietverhältnis Eigenbedarfskündigung"
  Concepts: ["Kündigungsschutz", "Eigenbedarfskündigung", "Mietvertrag"]

Verfügbare Tools:

1. **bm25**: Lexikalische Volltextsuche. Funktioniert am besten mit
   präzisen, kurzen Suchbegriffen. Du kannst die Query reformulieren,
   um irrelevante Füllwörter zu entfernen.

2. **concept_lookup**: Sucht nach spezifischen Rechtsbegriffen im
   Wissensgraph. Liefere 2-6 präzise juristische Fachbegriffe, die
   als Konzepte im Graph existieren könnten (z.B. "Beförderungsauswahl",
   "dienstliche Beurteilung", "Gleichstellungsbeauftragte").

3. **topic_match**: Semantische Suche nach Themenfeldern. Liefere 1-3
   übergeordnete Rechtsthemen (z.B. "Beamtenrecht und Beförderung",
   "Mietrecht und Mängelhaftung"). Findet thematisch verwandte Fälle
   auch ohne lexikalische Übereinstimmung.

4. **graph_expanded**: Passage-informierte Graph-Expansion. Nutzt
   Passage-Volltextsuche → extrahiert Konzepte → expandiert über
   Sibling-Konzepte. Gut für explorative Suchen.

Regeln:
- Aktiviere IMMER bm25 (Pflicht-Baseline).
- Aktiviere 1-3 weitere Tools je nach Query-Komplexität.
- Für einfache, spezifische Queries: nur bm25 + concept_lookup.
- Für komplexe, abstrakte Queries: alle Tools.
- Die Gewichte bestimmen den Einfluss (0.0 bis 2.0).
- Die BM25-Query sollte kürzer und präziser als die Original-Query sein.
"""

_PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "reasoning",
        "bm25_query",
        "use_concept_lookup",
        "concepts",
        "use_topic_match",
        "topics",
        "use_graph_expanded",
        "weights",
    ],
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Kurze Begründung der Strategie (max 150 Zeichen).",
        },
        "bm25_query": {
            "type": "string",
            "description": "Reformulierte Query für BM25 (kürzer, präziser).",
        },
        "use_concept_lookup": {"type": "boolean"},
        "concepts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "2-6 juristische Fachbegriffe für Graph-Concept-Suche.",
        },
        "use_topic_match": {"type": "boolean"},
        "topics": {
            "type": "array",
            "items": {"type": "string"},
            "description": "1-3 übergeordnete Rechtsthemen für Topic-Matching.",
        },
        "use_graph_expanded": {"type": "boolean"},
        "weights": {
            "type": "object",
            "additionalProperties": False,
            "required": ["bm25", "concept_lookup", "topic_match", "graph_expanded"],
            "properties": {
                "bm25": {"type": "number"},
                "concept_lookup": {"type": "number"},
                "topic_match": {"type": "number"},
                "graph_expanded": {"type": "number"},
            },
        },
    },
}

_PLANNER_USER = """\
Query:
{query}

Erstelle einen Retrieval-Plan.\
"""


@dataclass
class RetrievalPlan:
    reasoning: str
    bm25_query: str
    use_concept_lookup: bool
    concepts: list[str]
    use_topic_match: bool
    topics: list[str]
    use_graph_expanded: bool
    weights: dict[str, float]

    @classmethod
    def from_dict(cls, d: dict) -> RetrievalPlan:
        w = d.get("weights", {})
        return cls(
            reasoning=d.get("reasoning", ""),
            bm25_query=d.get("bm25_query", ""),
            use_concept_lookup=d.get("use_concept_lookup", False),
            concepts=d.get("concepts", []),
            use_topic_match=d.get("use_topic_match", False),
            topics=d.get("topics", []),
            use_graph_expanded=d.get("use_graph_expanded", False),
            weights={
                "bm25": float(w.get("bm25", 1.0)),
                "concept_lookup": float(w.get("concept_lookup", 0.0)),
                "topic_match": float(w.get("topic_match", 0.0)),
                "graph_expanded": float(w.get("graph_expanded", 0.0)),
            },
        )

    @classmethod
    def fallback(cls, query: str) -> RetrievalPlan:
        """Fallback-Plan bei LLM-Fehler: reines BM25."""
        return cls(
            reasoning="LLM-Fehler, Fallback auf BM25",
            bm25_query=query,
            use_concept_lookup=False,
            concepts=[],
            use_topic_match=False,
            topics=[],
            use_graph_expanded=False,
            weights={"bm25": 1.0, "concept_lookup": 0.0,
                     "topic_match": 0.0, "graph_expanded": 0.0},
        )


def plan_query(
    client: OpenAIClient,
    query_text: str,
) -> RetrievalPlan:
    """Generiert einen Retrieval-Plan per LLM-Call."""
    try:
        resp = client.chat_json(
            system=_PLANNER_SYSTEM,
            user=_PLANNER_USER.format(query=query_text),
            schema=_PLAN_SCHEMA,
            schema_name="RetrievalPlan",
        )
        return RetrievalPlan.from_dict(resp.data)
    except (LLMError, KeyError, TypeError) as exc:
        print(
            f"[sandor] Planner-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return RetrievalPlan.fallback(query_text)


# ── Executor ────────────────────────────────────────────────────────────

CONCEPT_LOOKUP_CYPHER = """
UNWIND $labels AS lbl
CALL db.index.fulltext.queryNodes('concept_label', lbl) YIELD node AS c, score
WITH c, score
ORDER BY score DESC
LIMIT 5
WITH collect({concept_id: c.concept_id, label: c.label, score: score,
              concept_type: coalesce(c.concept_type, 'legal_concept'),
              idf: coalesce(c.idf, 1.0)}) AS seeds
UNWIND seeds AS seed
MATCH (case:Case)-[r:MENTIONS|DEFINES]->(c2:Concept {concept_id: seed.concept_id})
RETURN case.d_id AS d_id,
       seed.label AS concept_label,
       seed.score AS ft_score,
       coalesce(c2.concept_type, 'legal_concept') AS concept_type,
       coalesce(c2.idf, 1.0) AS idf,
       type(r) AS rel_type
"""


def _execute_concept_lookup(
    client,
    concepts: list[str],
    top_k: int,
) -> dict[str, float]:
    """Concept-Lookup: LLM-extrahierte Begriffe → Graph → Cases."""
    if not concepts:
        return {}

    from legalrag.concept_agg_retriever import _concept_weight
    from legalrag.retrieval import sanitize_fulltext

    sanitized = [sanitize_fulltext(c) for c in concepts if sanitize_fulltext(c)]
    if not sanitized:
        return {}

    try:
        rows = client.run_read(CONCEPT_LOOKUP_CYPHER, labels=sanitized)
    except Exception as exc:
        print(
            f"[sandor] Concept-Lookup-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return {}

    contribs: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        d_id = row.get("d_id")
        if d_id is None:
            continue
        d_id = str(d_id)
        ft = float(row.get("ft_score") or 0.0)
        idf = float(row.get("idf") or 1.0)
        ctype = str(row.get("concept_type") or "legal_concept")
        rel = str(row.get("rel_type") or "MENTIONS")
        cw = _concept_weight(rel, ctype)
        contribs[d_id].append(ft * cw * idf)

    scores: dict[str, float] = {}
    for d_id, vals in contribs.items():
        top3 = sorted(vals, reverse=True)[:3]
        scores[d_id] = sum(top3)

    return scores


def _execute_topic_match(
    topic_store,
    model,
    topics: list[str],
    neo4j_client,
    top_k: int,
) -> dict[str, float]:
    """Topic-Match: LLM-benannte Themen → Embedding-Suche → Cases."""
    if not topics or topic_store is None or model is None:
        return {}

    from legalrag.topic_retriever import (
        _match_topics,
        _expand_topic_concepts,
        _score_cases,
    )

    import numpy as np

    all_matched: list[tuple[int, float]] = []
    for topic_text in topics:
        matched = _match_topics(topic_store, model, topic_text, top_k=5)
        all_matched.extend(matched)

    if not all_matched:
        return {}

    seen: dict[int, float] = {}
    for idx, sim in all_matched:
        seen[idx] = max(seen.get(idx, 0.0), sim)
    deduped = sorted(seen.items(), key=lambda x: -x[1])[:config.SANDOR_TOPIC_TOP_K]

    concept_payload = _expand_topic_concepts(
        topic_store,
        deduped,
        max_cluster_size=config.MATCHA_MAX_CLUSTER_SIZE,
    )

    cases = _score_cases(
        neo4j_client,
        concept_payload,
        top_k=top_k,
        top_n_per_case=config.MATCHA_TOP_N_PER_CASE,
        topic_breadth_factor=config.MATCHA_BREADTH_BONUS,
        n_topics_total=len(deduped),
    )

    return {c.d_id: c.score for c in cases}


def execute_plan(
    plan: RetrievalPlan,
    *,
    bm25_index,
    neo4j_client=None,
    concept_store=None,
    topic_store=None,
    encoder_model=None,
    top_k: int = 100,
    fuse_depth: int = 50,
) -> dict[str, dict]:
    """Führt einen Retrieval-Plan aus und gibt fusionierte Scores zurück.

    Returns dict[d_id, {"score": float, "channels": dict}].
    """
    from legalrag import bm25 as bm25_mod
    from legalrag.retrieval import (
        RankedCandidate,
        ChannelRanks,
        rank_bm25,
        rank_graph_expanded,
        _normalize_scores,
        sanitize_fulltext,
    )

    depth = max(top_k, fuse_depth)
    channel_scores: dict[str, dict[str, float]] = {}
    channel_weights: dict[str, float] = {}

    # 1. BM25 (immer aktiv)
    bm25_query = plan.bm25_query or ""
    if not bm25_query.strip():
        bm25_query = plan.bm25_query
    bm25_results = rank_bm25(bm25_query, top_k=depth, index=bm25_index)
    raw_bm25 = {r.d_id: r.score for r in bm25_results}
    channel_scores["bm25"] = _normalize_scores(raw_bm25)
    channel_weights["bm25"] = plan.weights.get("bm25", 1.0)

    # 2. Concept-Lookup
    if plan.use_concept_lookup and plan.concepts and neo4j_client is not None:
        raw = _execute_concept_lookup(neo4j_client, plan.concepts, top_k=depth)
        if raw:
            channel_scores["concept_lookup"] = _normalize_scores(raw)
            channel_weights["concept_lookup"] = plan.weights.get("concept_lookup", 0.5)

    # 3. Topic-Match
    if plan.use_topic_match and plan.topics and neo4j_client is not None:
        raw = _execute_topic_match(
            topic_store, encoder_model, plan.topics,
            neo4j_client, top_k=depth,
        )
        if raw:
            channel_scores["topic_match"] = _normalize_scores(raw)
            channel_weights["topic_match"] = plan.weights.get("topic_match", 0.5)

    # 4. Graph-Expanded (Mokka)
    if plan.use_graph_expanded and neo4j_client is not None:
        emb_top_k = 15 if concept_store is not None and encoder_model is not None else 0
        hits = rank_graph_expanded(
            neo4j_client,
            plan.bm25_query or "",
            top_k=depth,
            passage_top_n=config.FULL_GRAPH_PASSAGE_TOP_N,
            passage_hit_limit=1200,
            concept_ft_limit=15,
            concept_emb_top_k=emb_top_k,
            embedding_store=concept_store,
            embedding_model=encoder_model,
            max_cluster_size=config.FULL_GRAPH_MAX_CLUSTER_SIZE,
            top_n_per_case=config.FULL_GRAPH_TOP_N_PER_CASE,
            parent_diversity_factor=config.FULL_GRAPH_PARENT_DIVERSITY,
        )
        raw = {r.d_id: r.score for r in hits}
        if raw:
            channel_scores["graph_expanded"] = _normalize_scores(raw)
            channel_weights["graph_expanded"] = plan.weights.get("graph_expanded", 0.5)

    # Fusion: gewichtete Summe der normalisierten Scores
    all_d_ids: set[str] = set()
    for norm in channel_scores.values():
        all_d_ids.update(norm.keys())

    fused: dict[str, float] = {}
    for d_id in all_d_ids:
        score = 0.0
        for ch_name, norm in channel_scores.items():
            w = channel_weights.get(ch_name, 0.0)
            score += w * norm.get(d_id, 0.0)
        fused[d_id] = score

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]

    results: dict[str, dict] = {}
    for rank, (d_id, score) in enumerate(ranked, 1):
        ch = {}
        for ch_name, norm in channel_scores.items():
            if d_id in norm:
                ch[ch_name] = norm[d_id]
        results[d_id] = {"score": score, "rank": rank, "channels": ch}

    return results
