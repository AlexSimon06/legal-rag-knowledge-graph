"""
Die Query-Term-Auswahl und der Lucene-Builder werden 1:1 aus LR3 portiert,
damit die Retrieval-Ranglisten identisch sind (für eine echte Replikation
der BA-Zahlen).
"""

#Imports
from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass
from legalrag import config

#Definiert die STOPWORDS-Variable mit den Stopwords als Frozen Set
STOPWORDS: frozenset[str] = frozenset({
    "der", "die", "das", "dem", "den", "des", "ein", "eine", "einer", "eines",
    "und", "oder", "aber", "sowie", "mit", "ohne", "für", "gegen", "wegen",
    "auf", "aus", "bei", "von", "zu", "zum", "zur", "im", "in", "am", "an",
    "ist", "sind", "war", "wird", "werden", "nicht", "nur", "auch", "als",
    "ob", "dass", "wenn", "so", "wie", "einerseits", "andererseits", "über",
    "unter", "durch", "nach", "vor", "hat", "haben", "sein", "seine", "seiner",
    "ihre", "ihrer", "ihren", "einem", "einen",
    "klaeger", "kläger", "beklagte", "beklagter", "antragsteller",
    "antragsgegner", "urteil", "entscheidung", "beschluss", "senat",
})


#Definiert die GENERIC_CONCEPTS-Variable mit den generischen Konzepten als Frozen Set
GENERIC_CONCEPTS: frozenset[str] = frozenset({
    "revision", "berufung", "beschwerde", "sofortige beschwerde",
    "nichtzulassungsbeschwerde", "zurückverweisung", "zurueckverweisung",
    "kostenentscheidung", "vorläufige vollstreckbarkeit",
    "vorlaeufige vollstreckbarkeit", "zinsen", "verzug", "verzugszinsen",
    "sicherheitsleistung", "streitwert", "urteil", "entscheidung",
    "klaeger", "kläger",
})


#Definiert die BAD_LAW_NAMES-Variable mit den schlechten Rechtsbegriffen als Frozen Set
BAD_LAW_NAMES: frozenset[str] = frozenset({
    "rag", "aeg", "lag", "zug", "usg", "gsg", "olg", "beg", "reg", "oeg",
    "weg", "llg", "abg", "alg", "tsg", "fang", "drig",
})


#Definiert die _norm-Funktion
def _norm(text: str) -> str:
    text = text.strip().lower()
    text = (
        text.replace("ä", "ae")
        .replace("ö", "oe")
        .replace("ü", "ue")
        .replace("ß", "ss")
    )
    return text


#Definiert die _tokenize-Funktion
def _tokenize(text: str) -> list[str]:
    text = _norm(text)
    tokens = re.findall(r"[a-zA-Z0-9_§]+", text)
    return [t for t in tokens if len(t) > 2 and t not in STOPWORDS]


#Definiert die select_query_terms-Funktion
def select_query_terms(query_text: str, max_terms: int = 12) -> list[str]:
    """Primäre Term-Auswahl — filtert GENERIC_CONCEPTS & BAD_LAW_NAMES."""
    raw_tokens = _tokenize(query_text)
    counts = Counter(raw_tokens)
    unique_tokens = list(dict.fromkeys(raw_tokens))

    scored: list[tuple[str, float]] = []
    for tok in unique_tokens:
        if tok in GENERIC_CONCEPTS:
            continue
        if tok in BAD_LAW_NAMES:
            continue
        if len(tok) < 4:
            continue
        score = counts[tok] * 0.5 + min(len(tok), 12) * 0.2
        scored.append((tok, score))

    scored.sort(key=lambda x: (-x[1], x[0]))
    return [tok for tok, _ in scored[:max_terms]]


#Definiert die select_query_terms_relaxed-Funktion
def select_query_terms_relaxed(query_text: str, max_terms: int = 20) -> list[str]:
    """Fallback: mehr Terme, kürzere erlaubt, nur Stopwords gefiltert."""
    text = _norm(query_text)
    tokens = re.findall(r"[a-zA-Z0-9_§]+", text)
    raw = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]
    counts = Counter(raw)
    unique_tokens = list(dict.fromkeys(raw))

    scored: list[tuple[str, float]] = []
    for tok in unique_tokens:
        if tok in BAD_LAW_NAMES and len(tok) < 5:
            continue
        score = counts[tok] * 0.5 + min(len(tok), 12) * 0.2
        scored.append((tok, score))

    scored.sort(key=lambda x: (-x[1], x[0]))
    return [tok for tok, _ in scored[:max_terms]]


#Definiert die build_lucene_query-Funktion
def build_lucene_query(terms: list[str]) -> str:
    """Lucene-OR mit Term-Boosting: lange Terme als Phrase × 3, kurze × 2."""
    if not terms:
        return ""
    weighted = [f'"{t}"^3' if len(t) >= 7 else f"{t}^2" for t in terms]
    return " OR ".join(weighted)


#Definiert die build_simple_lucene_fallback-Funktion
def build_simple_lucene_fallback(query_text: str, max_terms: int = 25) -> str:
    """Plain OR der Tokens — letzter Fallback wenn scored queries leer sind."""
    text = _norm(query_text)
    tokens = re.findall(r"[a-zA-Z0-9_§]+", text)
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if len(t) < 3 or t in STOPWORDS:
            continue
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
        if len(out) >= max_terms:
            break
    if not out:
        return ""
    return " OR ".join(out)


#Definiert die build_lucene_for_query-Funktion
def build_lucene_for_query(query_text: str) -> str:
    """Cascade: primäre Term-Auswahl → relaxed → simple fallback."""
    q = build_lucene_query(select_query_terms(query_text))
    if q:
        return q
    q = build_lucene_query(select_query_terms_relaxed(query_text))
    if q:
        return q
    return build_simple_lucene_fallback(query_text)


#Definiert die PASSAGE_FULLTEXT_CYPHER-Variable mit dem Cypher-Query für den Passage-Fulltext-Retrieval
PASSAGE_FULLTEXT_CYPHER = """
CALL db.index.fulltext.queryNodes('passage_text', $lucene) YIELD node, score
RETURN node.d_id AS d_id, score AS score
ORDER BY score DESC
LIMIT $hit_limit
"""


#Definiert die PassageHit-Klasse
@dataclass
class PassageHit:
    d_id: str
    score: float


#Definiert die best_passage_score_per_case-Funktion
def best_passage_score_per_case(
    client,
    query_text: str,
    hit_limit: int = 1200,
) -> dict[str, float]:
    """Max-Passage-Fulltext-Score pro ``d_id`` für eine Query.

    Entspricht ``Neo4jPassageRetriever.best_passage_score_per_case`` aus LR3.
    """
    lucene = build_lucene_for_query(query_text)
    if not lucene:
        return {}
    try:
        rows = client.run_read(
            PASSAGE_FULLTEXT_CYPHER, lucene=lucene, hit_limit=hit_limit
        )
    except Exception as exc:
        import sys
        print(
            f"[passage_retriever] Fehler: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return {}

    best: dict[str, float] = {}
    for row in rows:
        d_id = row.get("d_id")
        if d_id is None:
            continue
        d_id = str(d_id)
        s = float(row["score"])
        prev = best.get(d_id)
        if prev is None or s > prev:
            best[d_id] = s
    return best


#Definiert die rank_by_passage_fulltext-Funktion
def rank_by_passage_fulltext(
    client,
    query_text: str,
    top_k: int,
    hit_limit: int = 1200,
) -> list[PassageHit]:
    """Top-K-Cases nach max-Passage-Score (absteigend)."""
    best = best_passage_score_per_case(client, query_text, hit_limit=hit_limit)
    ranked = sorted(best.items(), key=lambda x: (-x[1], x[0]))
    return [PassageHit(d_id=d, score=s) for d, s in ranked[:top_k]]
