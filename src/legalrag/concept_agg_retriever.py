"""

Definiert die Logik für den Concept-Aggregated Retriever

1. Seed-Concepts aus Concept-Fulltext (Lucene über ``concept_label``) und
   optional zusätzlich aus Concept-Embeddings (gBERT cosine).
2. Filter: ``EXCLUDED_CONCEPT_LABELS`` + Mindestlänge + harte Stopwörter.
3. Score pro (Case, Concept) = ``concept_weight(rel_type, concept_type)`` × ft_score
   (LR3-Gewichtsmatrix mit ``DEFINES`` als LRFINAL-Pendant zu ``ABOUT``).
4. Aggregation pro Case: **Top-3 Beiträge** addieren — verhindert, dass
   Cases mit vielen schwachen Treffern Cases mit wenigen starken überholen.

Verwendet vom Modus ``lr3_full`` (BM25×2 + Passage×1 + ConceptAgg×1).
"""

#Imports
from __future__ import annotations
import re
import sys
from collections import defaultdict
from dataclasses import dataclass


#Definiert die EXCLUDED_CONCEPT_LABELS-Variable mit den auszuschließenden Konzept-Labels als Frozen Set
EXCLUDED_CONCEPT_LABELS: frozenset[str] = frozenset({
    "revision",
    "berufung",
    "beschwerde",
    "sofortige beschwerde",
    "nichtzulassungsbeschwerde",
    "zurückverweisung",
    "zurueckverweisung",
    "zulassung der revision",
    "revisionszulassung",
    "grundsätzliche bedeutung",
    "grundsaetzliche bedeutung",
    "sicherung einer einheitlichen rechtsprechung",
    "fortbildung des rechts",
    "feststellungsklage",
    "feststellungsantrag",
    "rechtliches gehör",
    "rechtliches gehoer",
    "verfahrensmangel",
    "beschwerdefrist",
    "verzug",
    "zinsen",
    "verzugszinsen",
    "rechtshängigkeit",
    "rechtshaengigkeit",
    "vorgerichtliche anwaltskosten",
    "zahlungsverurteilung",
    "vorläufige vollstreckbarkeit",
    "vorlaeufige vollstreckbarkeit",
    "kostenentscheidung",
    "sicherheitsleistung",
    "bußgeldbescheid",
    "bussgeldbescheid",
    "einspruch gegen bußgeldbescheid",
    "einspruch gegen bussgeldbescheid",
    "ordnungswidrigkeitenverfahren",
    "streitwert",
    "urteil",
    "entscheidung",
    "klaeger",
    "kläger",
})


#Definiert die _LUCENE_SPECIALS-Variable mit den Lucene-Spezialzeichen als Regex
_LUCENE_SPECIALS = re.compile(r'[+\-&|!(){}\[\]^"~*?:\\/]')


#Definiert die _norm-Funktion
def _norm(text: str) -> str:
    text = (text or "").strip().lower()
    return (
        text.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )


#Definiert die _sanitize_lucene-Funktion
def _sanitize_lucene(text: str) -> str:
    cleaned = _LUCENE_SPECIALS.sub(" ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


#Definiert die _concept_weight-Funktion
def _concept_weight(rel_type: str, concept_type: str) -> float:
    """LR3-Gewichtsmatrix.

    ``DEFINES`` ersetzt LR3s ``ABOUT`` (in LRFINAL kein ABOUT-Edge):
    DEFINES = "Case definiert/handelt von Concept"  ≈  LR3-ABOUT.
    """
    if rel_type == "DEFINES" and concept_type == "legal_issue":
        return 6.0
    if rel_type == "DEFINES" and concept_type == "legal_concept":
        return 3.5
    if rel_type == "DEFINES" and concept_type == "procedural_concept":
        return 0.8
    if rel_type == "MENTIONS" and concept_type == "legal_issue":
        return 2.0
    if rel_type == "MENTIONS" and concept_type == "legal_concept":
        return 1.0
    if rel_type == "MENTIONS" and concept_type == "procedural_concept":
        return 0.25
    return 0.2


#Definiert die CONCEPTS_FT_CYPHER-Variable mit dem Cypher-Query für den Concept-Fulltext-Retrieval
CONCEPTS_FT_CYPHER = """
CALL db.index.fulltext.queryNodes('concept_label', $lucene) YIELD node AS c, score
RETURN c.concept_id AS concept_id,
       c.label AS label,
       c.normalized_label AS normalized_label,
       coalesce(c.concept_type, 'legal_concept') AS concept_type,
       coalesce(c.idf, 1.0) AS idf,
       score AS ft_score
ORDER BY score DESC
LIMIT $limit
"""


#Definiert die CONCEPT_CASES_CYPHER-Variable mit dem Cypher-Query für den Concept-Case-Retrieval
CONCEPT_CASES_CYPHER = """
UNWIND $hits AS hit
MATCH (case:Case)-[r:MENTIONS|DEFINES]->(c:Concept {concept_id: hit.concept_id})
RETURN case.d_id AS d_id,
       type(r) AS rel_type,
       coalesce(c.concept_type, 'legal_concept') AS concept_type,
       hit.ft_score AS ft_score,
       hit.idf AS idf
"""


#Definiert die ConceptHit-Klasse
@dataclass
class ConceptHit:
    concept_id: str
    label: str
    normalized_label: str
    concept_type: str
    ft_score: float
    idf: float = 1.0


#Definiert die _filter_concept_hit-Funktion
def _filter_concept_hit(label: str, normalized_label: str | None) -> bool:
    """Wahrheitswert ``True`` = Concept akzeptiert."""
    norm = _norm(normalized_label or label or "")
    if not norm:
        return False
    if norm in EXCLUDED_CONCEPT_LABELS:
        return False
    if len(norm) < 4:
        return False
    return True


#Definiert die _query_concepts_fulltext-Funktion
def _query_concepts_fulltext(
    client,
    query_text: str,
    limit: int,
) -> list[ConceptHit]:
    lucene = _sanitize_lucene(query_text)
    if not lucene:
        return []
    try:
        rows = client.run_read(CONCEPTS_FT_CYPHER, lucene=lucene, limit=limit)
    except Exception as exc:
        print(
            f"[concept_agg] Fulltext-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    out: list[ConceptHit] = []
    for row in rows:
        cid = row.get("concept_id")
        label = row.get("label") or ""
        norm_label = row.get("normalized_label")
        if not cid:
            continue
        if not _filter_concept_hit(label, norm_label):
            continue
        out.append(
            ConceptHit(
                concept_id=str(cid),
                label=label,
                normalized_label=str(norm_label or label),
                concept_type=str(row.get("concept_type") or "legal_concept"),
                ft_score=float(row.get("ft_score") or 0.0),
                idf=float(row.get("idf") or 1.0),
            )
        )
    return out


#Definiert die _query_concepts_embedding-Funktion
def _query_concepts_embedding(
    store,
    model,
    query_text: str,
    top_k: int,
) -> list[ConceptHit]:
    """
    Cosine-Top-K-Concepts via gBERT-Embedding.

    Liefert ``ConceptHit`` mit ``ft_score=cosine``; ``concept_type`` wird aus
    ``store.concept_meta`` gezogen, wenn vorhanden — sonst Default ``legal_concept``.
    """
    if store is None or model is None or not (query_text or "").strip():
        return []
    try:
        import numpy as np
        q_vec = model.encode(
            [query_text], normalize_embeddings=True, convert_to_numpy=True,
        )
        q_vec = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        sims = store.embeddings @ q_vec
        k = min(top_k, sims.shape[0])
        if k <= 0:
            return []
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
    except Exception as exc:
        print(
            f"[concept_agg] Embedding-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []

    labels = getattr(store, "concept_labels", None)
    types = getattr(store, "concept_types", None)
    out: list[ConceptHit] = []
    for i in top_idx.tolist():
        cid = store.concept_ids[i]
        label = labels[i] if labels is not None else ""
        ctype = types[i] if types is not None else "legal_concept"
        if not _filter_concept_hit(label, label):
            continue
        out.append(
            ConceptHit(
                concept_id=str(cid),
                label=str(label),
                normalized_label=_norm(label),
                concept_type=str(ctype or "legal_concept"),
                ft_score=float(sims[i]),
            )
        )
    return out


#Definiert die _merge_seed_concepts-Funktion
def _merge_seed_concepts(
    ft_hits: list[ConceptHit],
    emb_hits: list[ConceptHit],
) -> list[ConceptHit]:
    """Union der beiden Seed-Listen, max-ft_score pro concept_id behalten."""
    by_id: dict[str, ConceptHit] = {}
    for h in ft_hits + emb_hits:
        prev = by_id.get(h.concept_id)
        if prev is None or h.ft_score > prev.ft_score:
            by_id[h.concept_id] = h
    return sorted(by_id.values(), key=lambda x: -x.ft_score)


#Definiert die AggregatedCase-Klasse
@dataclass
class AggregatedCase:
    d_id: str
    score: float


#Definiert die best_concept_agg_score_per_case-Funktion
def best_concept_agg_score_per_case(
    client,
    query_text: str,
    *,
    concept_ft_limit: int = 15,
    concept_emb_top_k: int = 0,
    embedding_store=None,
    embedding_model=None,
    top_n_per_case: int = 3,
) -> dict[str, float]:
    """Aggregierter Concept-Score je ``d_id``.

    Pro Case: Summe der **Top-N** ``concept_weight × ft_score``-Beiträge.
    """
    ft_hits = _query_concepts_fulltext(client, query_text, limit=concept_ft_limit)
    emb_hits: list[ConceptHit] = []
    if concept_emb_top_k > 0 and embedding_store is not None and embedding_model is not None:
        emb_hits = _query_concepts_embedding(
            embedding_store, embedding_model, query_text, top_k=concept_emb_top_k,
        )
    seeds = _merge_seed_concepts(ft_hits, emb_hits)
    if not seeds:
        return {}

    payload = [
        {
            "concept_id": s.concept_id,
            "ft_score": s.ft_score,
            "idf": float(s.idf),
        }
        for s in seeds
    ]
    try:
        rows = client.run_read(CONCEPT_CASES_CYPHER, hits=payload)
    except Exception as exc:
        print(
            f"[concept_agg] Case-Lookup-Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return {}

    contribs: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        d_id = row.get("d_id")
        if d_id is None:
            continue
        rel_type = str(row.get("rel_type") or "")
        ctype = str(row.get("concept_type") or "legal_concept")
        ft = float(row.get("ft_score") or 0.0)
        idf = float(row.get("idf") or 1.0)
        contribs[str(d_id)].append(_concept_weight(rel_type, ctype) * ft * idf)

    out: dict[str, float] = {}
    for d_id, vals in contribs.items():
        if not vals:
            continue
        out[d_id] = sum(sorted(vals, reverse=True)[:top_n_per_case])
    return out


#Definiert die rank_by_concept_agg-Funktion
def rank_by_concept_agg(
    client,
    query_text: str,
    top_k: int,
    *,
    concept_ft_limit: int = 15,
    concept_emb_top_k: int = 0,
    embedding_store=None,
    embedding_model=None,
    top_n_per_case: int = 3,
) -> list[AggregatedCase]:
    scores = best_concept_agg_score_per_case(
        client,
        query_text,
        concept_ft_limit=concept_ft_limit,
        concept_emb_top_k=concept_emb_top_k,
        embedding_store=embedding_store,
        embedding_model=embedding_model,
        top_n_per_case=top_n_per_case,
    )
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [AggregatedCase(d_id=d, score=s) for d, s in ranked[:top_k]]
