"""Post-Hoc-Analysen des 100er-Samples (S15).

Reine Auswerter auf den Artefakten aus S12 (``retrieval_runs/``) und S14
(``judge/``). Keine LLM-Calls, keine Retrieval-Läufe (außer optional
Vollkorpus-BM25-Rang-Lookup für die Recall-Ceiling-Analyse).

Abgedeckt:

- **6.2 LLM-Judge-Summary** — Aggregate der Judge-Urteile pro Modus.
- **6.4 Typ-A/B-Analyse** — Klassifikation graph-exklusiver Docs nach
  Nähe zum BM25-Ranking.
- **6.6 BM25-Recall-Ceiling** — wo im Vollkorpus stehen relevante Graph-
  Entdeckungen für BM25? Bis Top-1 000 aufgelöst.
- **6.8 D1 Displacement + D3 Intruder-Profile** — welche BM25-Docs werden
  durch die RRF-Fusion aus der Top-10 verdrängt, und was zieht ein?

Skala der Judge-Urteile ist variabel (siehe ``config.JUDGE_SCALE_MAX``):
- 0..3 (Default, LEGALRAG3-kompatibel, ``gpt-4o-mini``): ``strong`` := rel == 3,
  ``weak`` := rel >= 2.
- 0..2 (ältere Runs mit ``gpt-5``): ``strong`` := rel == 2, ``weak`` := rel >= 1.

``scale_max`` wird pro Judge-Record mitgeschrieben und von den Analysen
automatisch erkannt.

Die 100 Judge-Queries sind die ersten 100 in TSV-Reihenfolge (``--limit 100``),
kein ``random.seed(42)``-Sample. Das wird in allen Outputs als ``sampling``
vermerkt.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Iterable

from legalrag import config


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_judgments(split: str, mode: str, suffix: str | None = None) -> list[dict]:
    """Liest ``judge/<split>_<mode>[.suffix].jsonl``.

    ``suffix`` z. B. ``"limit100"`` liefert ``dev_bm25.limit100.jsonl``.
    Ohne Suffix wird der Vollrun (``dev_bm25.jsonl``) gelesen.
    """
    fname = f"{split}_{mode}"
    if suffix:
        fname += f".{suffix}"
    fname += ".jsonl"
    path = config.JUDGE_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"Judge-Datei fehlt: {path}. Zuerst `legalrag judge --split {split} --mode {mode}` ausführen."
        )
    records: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def detect_scale_max(records: list[dict], default: int = 2) -> int:
    """Liest ``scale_max`` aus den Records (ab Phase 1 mitgeschrieben).

    Für ältere Judge-Runs ohne Feld fällt auf ``default=2`` zurück.
    """
    for r in records:
        sm = r.get("scale_max")
        if sm is not None:
            return int(sm)
    return default


def _thresholds(scale_max: int) -> tuple[int, int]:
    """(strong, weak) — strong = höchster Score, weak = relevant-Threshold.

    0..3: strong=3, weak=2 (LR3-Konvention)
    0..2: strong=2, weak=1
    """
    strong = scale_max
    weak = max(1, scale_max - 1)
    return strong, weak


def load_retrieval_run(split: str, mode: str) -> dict[str, dict]:
    """Liest ``retrieval_runs/<split>_<mode>.jsonl`` in ein Dict ``{q_id: record}``."""
    path = config.RETRIEVAL_RUNS_DIR / f"{split}_{mode}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Retrieval-Run fehlt: {path}. Zuerst `legalrag retrieve --split {split} --mode {mode}` ausführen."
        )
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec["q_id"]] = rec
    return out


# ---------------------------------------------------------------------------
# 6.2 Judge-Summary
# ---------------------------------------------------------------------------


def _precision_at_k(
    judgments: list[dict], k: int, threshold: int
) -> tuple[float, int]:
    """Precision@k gemittelt über Queries. ``threshold`` ist 0-2 Skala.

    Berücksichtigt nur Ränge ``rank <= k`` aus den Judge-Records. Fehlende
    Urteile (relevance=None) zählen als 0.
    """
    per_query: dict[str, list[int]] = defaultdict(list)
    for rec in judgments:
        rank = rec.get("rank")
        rel = rec.get("relevance")
        if rank is None or rank > k:
            continue
        per_query[rec["q_id"]].append(1 if (rel is not None and rel >= threshold) else 0)
    if not per_query:
        return 0.0, 0
    sums = [sum(v) / max(len(v), 1) for v in per_query.values()]
    return sum(sums) / len(sums), len(sums)


def judge_summary(
    judgments: list[dict],
    top_ks: Iterable[int] = (1, 3, 5, 10),
) -> dict:
    """Score-Verteilung, Mean Relevance, Precision@k bei zwei Schwellen.

    Schwellen werden aus ``scale_max`` abgeleitet (``_thresholds``). Damit
    funktioniert die Funktion sowohl auf 0..2- als auch 0..3-Skalen.
    """
    scale_max = detect_scale_max(judgments)
    strong, weak = _thresholds(scale_max)

    n_pairs = len(judgments)
    n_errors = sum(1 for r in judgments if r.get("relevance") is None)
    queries = {r["q_id"] for r in judgments}
    n_queries = len(queries)

    hist: Counter[int] = Counter()
    rel_sum = 0
    rel_n = 0
    for r in judgments:
        rel = r.get("relevance")
        if rel is None:
            continue
        hist[int(rel)] += 1
        rel_sum += int(rel)
        rel_n += 1

    score_dist = {str(k): hist.get(k, 0) for k in sorted(hist.keys())}
    mean_rel = (rel_sum / rel_n) if rel_n else 0.0

    precision_at: dict[str, dict[str, float]] = {}
    for k in sorted(set(top_ks)):
        p_weak, _ = _precision_at_k(judgments, k, threshold=weak)
        p_strong, _ = _precision_at_k(judgments, k, threshold=strong)
        precision_at[str(k)] = {
            f">={weak}": round(p_weak, 4),
            f">={strong}": round(p_strong, 4),
        }

    return {
        "scale_max": scale_max,
        "thresholds": {"weak": weak, "strong": strong},
        "n_queries": n_queries,
        "n_pairs": n_pairs,
        "n_errors": n_errors,
        "score_dist": score_dist,
        "mean_relevance": round(mean_rel, 4),
        "precision_at_k": precision_at,
    }


# ---------------------------------------------------------------------------
# 6.4 Typ-A/B
# ---------------------------------------------------------------------------


def _top_k_dids(rec: dict, k: int) -> list[str]:
    return [r["d_id"] for r in rec.get("results", [])[:k]]


def _bm25_rank_lookup(bm25_rec: dict) -> dict[str, int]:
    """Mapping ``d_id → rank`` aus einem BM25-Retrieval-Record (Top-100)."""
    out: dict[str, int] = {}
    for r in bm25_rec.get("results", []):
        d_id = r["d_id"]
        if d_id not in out:
            out[d_id] = int(r["rank"])
    return out


def _classify_doc(
    channels_bm25_rank: int | None,
    bm25_rank_in_run: int | None,
    *,
    bm25_top: int,
    typ_a_ceiling: int,
) -> str:
    """Klassifiziert einen augmented-Treffer als ``both``/``type_a``/``type_b``.

    ``channels_bm25_rank`` ist der Rang im Original-BM25-Output (kann None sein,
    wenn BM25 das Doc nicht unter Top-100 hatte).
    ``bm25_rank_in_run`` ist der Rang aus dem separat geladenen BM25-Retrieval-
    Run (Top-100), fallback auf ``channels_bm25_rank``.
    """
    effective = channels_bm25_rank if channels_bm25_rank is not None else bm25_rank_in_run
    if effective is not None and effective <= bm25_top:
        return "both"
    if effective is not None and effective <= typ_a_ceiling:
        return "type_a"
    return "type_b"


def classify_graph_discoveries(
    aug_run: dict[str, dict],
    bm25_run: dict[str, dict],
    judgments_aug: list[dict],
    *,
    top_k: int = 10,
    bm25_top: int = 10,
    typ_a_ceiling: int = 50,
) -> dict:
    """Typ-A/B-Klassifikation der augmented Top-K-Docs.

    Für jede Query wird für jedes Doc in ``aug_run[q_id].results[:top_k]``
    entschieden:

    - ``both``:   Doc ist auch in BM25-Top-``bm25_top`` (Standard: Top-10).
    - ``type_a``: Doc ist graph-exklusiv, aber in BM25-Top-``typ_a_ceiling``
                  (Standard: Top-50) — lexikalisch nah, nur nicht top.
    - ``type_b``: Doc ist graph-exklusiv und außerhalb BM25-Top-``typ_a_ceiling``
                  (bzw. nicht einmal in BM25-Top-100) — echter Blindfleck.

    Relevanz-Schwellen werden aus ``scale_max`` der Judge-Records
    abgeleitet: 0..3-Skala → strong=3, weak=2; 0..2-Skala → strong=2, weak=1.
    """
    scale_max = detect_scale_max(judgments_aug)
    strong_thr, weak_thr = _thresholds(scale_max)
    judge_lookup: dict[tuple[str, str], int | None] = {
        (j["q_id"], j["d_id"]): j.get("relevance") for j in judgments_aug
    }

    per_query: list[dict] = []
    counts: Counter[str] = Counter()
    rel_sum: dict[str, int] = defaultdict(int)
    rel_strong: dict[str, int] = defaultdict(int)
    rel_weak: dict[str, int] = defaultdict(int)
    judged_n: dict[str, int] = defaultdict(int)

    judged_qids = {j["q_id"] for j in judgments_aug}

    for q_id, aug_rec in aug_run.items():
        if q_id not in judged_qids:
            continue
        bm25_rec = bm25_run.get(q_id)
        bm25_rank = _bm25_rank_lookup(bm25_rec) if bm25_rec else {}

        q_entries: dict[str, list[dict]] = {"both": [], "type_a": [], "type_b": []}
        for r in aug_rec.get("results", [])[:top_k]:
            d_id = r["d_id"]
            channels = r.get("channels") or {}
            ch_bm25 = channels.get("bm25_rank")
            lookup_rank = bm25_rank.get(d_id)
            cls = _classify_doc(
                ch_bm25, lookup_rank, bm25_top=bm25_top, typ_a_ceiling=typ_a_ceiling
            )
            rel = judge_lookup.get((q_id, d_id))
            entry = {
                "d_id": d_id,
                "aug_rank": int(r["rank"]),
                "bm25_rank": ch_bm25 if ch_bm25 is not None else lookup_rank,
                "relevance": rel,
            }
            q_entries[cls].append(entry)
            counts[cls] += 1
            if rel is not None:
                judged_n[cls] += 1
                rel_sum[cls] += int(rel)
                if int(rel) >= strong_thr:
                    rel_strong[cls] += 1
                if int(rel) >= weak_thr:
                    rel_weak[cls] += 1

        per_query.append(
            {
                "q_id": q_id,
                "both": q_entries["both"],
                "type_a": q_entries["type_a"],
                "type_b": q_entries["type_b"],
            }
        )

    def _rate(cls: str, num_map: dict[str, int]) -> float:
        n = judged_n.get(cls, 0)
        return round(num_map.get(cls, 0) / n, 4) if n else 0.0

    summary = {
        "scale_max": scale_max,
        "thresholds": {"weak": weak_thr, "strong": strong_thr},
        "counts": {k: int(counts.get(k, 0)) for k in ("both", "type_a", "type_b")},
        "relevance_rate_strong": {k: _rate(k, rel_strong) for k in ("both", "type_a", "type_b")},
        "relevance_rate_weak": {k: _rate(k, rel_weak) for k in ("both", "type_a", "type_b")},
        "mean_relevance_by_type": {
            k: round(rel_sum[k] / judged_n[k], 4) if judged_n.get(k) else 0.0
            for k in ("both", "type_a", "type_b")
        },
        "n_judged_by_type": {k: judged_n.get(k, 0) for k in ("both", "type_a", "type_b")},
        "params": {"top_k": top_k, "bm25_top": bm25_top, "typ_a_ceiling": typ_a_ceiling},
    }
    return {"summary": summary, "per_query": per_query}


# ---------------------------------------------------------------------------
# 6.8 D1 Displacement + D3 Intruder-Profile
# ---------------------------------------------------------------------------


def displacement(
    aug_run: dict[str, dict],
    bm25_run: dict[str, dict],
    judgments_bm25: list[dict],
    judgments_aug: list[dict],
    *,
    top_k: int = 10,
) -> dict:
    """Displacement-Diagnose der RRF-Fusion.

    Für jede Query wird bestimmt, welche BM25-Top-K-Docs aus der augmented
    Top-K fielen (``displaced``) und welche Graph-Docs stattdessen eingedrungen
    sind (``intruders``). Relevanz-Delta (D1) und BM25-Rang-Profil der
    Intruders (D3) werden aggregiert.
    """
    judged_qids = (
        {j["q_id"] for j in judgments_bm25} & {j["q_id"] for j in judgments_aug}
    )
    rel_bm25: dict[tuple[str, str], int | None] = {
        (j["q_id"], j["d_id"]): j.get("relevance") for j in judgments_bm25
    }
    rel_aug: dict[tuple[str, str], int | None] = {
        (j["q_id"], j["d_id"]): j.get("relevance") for j in judgments_aug
    }

    per_query: list[dict] = []
    n_events = 0
    delta_rel_sum = 0
    delta_rel_n = 0
    displaced_rel_sum = 0
    displaced_rel_n = 0
    intruder_rel_sum = 0
    intruder_rel_n = 0
    rank_buckets = {"1-10": 0, "11-50": 0, "51-100": 0, ">100": 0}

    for q_id in sorted(judged_qids):
        aug_rec = aug_run.get(q_id)
        bm25_rec = bm25_run.get(q_id)
        if not aug_rec or not bm25_rec:
            continue
        aug_top = _top_k_dids(aug_rec, top_k)
        bm25_top = _top_k_dids(bm25_rec, top_k)
        displaced = [d for d in bm25_top if d not in set(aug_top)]
        intruders = [d for d in aug_top if d not in set(bm25_top)]
        n_events += len(intruders)

        d_rel = [rel_bm25.get((q_id, d)) for d in displaced]
        i_rel = [rel_aug.get((q_id, d)) for d in intruders]

        d_scored = [int(r) for r in d_rel if r is not None]
        i_scored = [int(r) for r in i_rel if r is not None]
        displaced_rel_sum += sum(d_scored)
        displaced_rel_n += len(d_scored)
        intruder_rel_sum += sum(i_scored)
        intruder_rel_n += len(i_scored)

        if d_scored and i_scored:
            delta_rel_sum += sum(i_scored) - sum(d_scored)
            delta_rel_n += 1

        intruder_ranks: list[dict] = []
        for d in intruders:
            ch = next(
                (r.get("channels") or {} for r in aug_rec.get("results", []) if r["d_id"] == d),
                {},
            )
            bm25_rank = ch.get("bm25_rank")
            bucket = _rank_bucket(bm25_rank)
            rank_buckets[bucket] += 1
            intruder_ranks.append(
                {"d_id": d, "bm25_rank": bm25_rank, "relevance": rel_aug.get((q_id, d))}
            )

        per_query.append(
            {
                "q_id": q_id,
                "displaced": [
                    {"d_id": d, "relevance": rel_bm25.get((q_id, d))} for d in displaced
                ],
                "intruders": intruder_ranks,
                "delta_relevance": (sum(i_scored) - sum(d_scored)) if (d_scored or i_scored) else None,
            }
        )

    n = len(per_query) or 1
    total = sum(rank_buckets.values()) or 1
    return {
        "n_queries": len(per_query),
        "n_displacement_events": n_events,
        "mean_displaced_relevance": round(displaced_rel_sum / displaced_rel_n, 4)
        if displaced_rel_n
        else 0.0,
        "mean_intruder_relevance": round(intruder_rel_sum / intruder_rel_n, 4)
        if intruder_rel_n
        else 0.0,
        "delta_relevance_per_query_mean": round(delta_rel_sum / delta_rel_n, 4)
        if delta_rel_n
        else 0.0,
        "delta_relevance_per_event_mean": round(
            (intruder_rel_sum - displaced_rel_sum) / max(n_events, 1), 4
        ),
        "intruder_bm25_rank_profile": {
            k: {"count": v, "share": round(v / total, 4)} for k, v in rank_buckets.items()
        },
        "params": {"top_k": top_k},
        "per_query": per_query,
    }


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return ">100"
    if rank <= 10:
        return "1-10"
    if rank <= 50:
        return "11-50"
    if rank <= 100:
        return "51-100"
    return ">100"


# ---------------------------------------------------------------------------
# 6.6 BM25-Recall-Ceiling
# ---------------------------------------------------------------------------


def recall_ceiling(
    aug_run: dict[str, dict],
    bm25_run: dict[str, dict],
    judgments_aug: list[dict],
    bm25_index,
    queries_by_qid: dict[str, str],
    *,
    top_k: int = 10,
    bm25_top: int = 10,
    ks: Iterable[int] = (10, 50, 100, 500, 1000),
    threshold: int | None = None,
    show_progress: bool = True,
) -> dict:
    """BM25-Recall-Ceiling für graph-exklusive relevante Docs.

    Sammelt alle Paare ``(q_id, d_id)`` aus ``aug_run.top_k``, die
    (a) graph-exklusiv sind (d. h. ``d_id`` nicht in BM25-Top-``bm25_top``),
    und (b) vom Judge als relevant eingestuft (``relevance >= threshold``).

    Fehlt ``threshold``, wird er aus ``scale_max`` der Judge-Records als
    "weak"-Schwelle abgeleitet (0..3 → 2; 0..2 → 1).
    """
    scale_max = detect_scale_max(judgments_aug)
    if threshold is None:
        _strong, threshold = _thresholds(scale_max)
    rel_lookup: dict[tuple[str, str], int | None] = {
        (j["q_id"], j["d_id"]): j.get("relevance") for j in judgments_aug
    }

    pairs_per_q: dict[str, list[str]] = defaultdict(list)
    for q_id, aug_rec in aug_run.items():
        bm25_rec = bm25_run.get(q_id)
        bm25_top_ids = set(_top_k_dids(bm25_rec, bm25_top)) if bm25_rec else set()
        for r in aug_rec.get("results", [])[:top_k]:
            d_id = r["d_id"]
            rel = rel_lookup.get((q_id, d_id))
            if rel is None or int(rel) < threshold:
                continue
            if d_id in bm25_top_ids:
                continue
            pairs_per_q[q_id].append(d_id)

    per_doc: list[dict] = []
    q_items = list(pairs_per_q.items())
    if show_progress:
        try:
            from tqdm import tqdm
            q_items = tqdm(q_items, desc="BM25 full-rank", unit="query")
        except ImportError:
            pass

    ks_sorted = sorted(set(ks))
    cap = max(ks_sorted)
    sentinel = cap + 1

    for q_id, d_ids in q_items:
        q_text = queries_by_qid.get(q_id, "")
        if not q_text:
            for d_id in d_ids:
                per_doc.append({"q_id": q_id, "d_id": d_id, "bm25_full_rank": sentinel})
            continue
        rank_map = bm25_index.rank_of_docs(q_text, d_ids, max_k=cap)
        for d_id in d_ids:
            per_doc.append(
                {"q_id": q_id, "d_id": d_id, "bm25_full_rank": rank_map.get(d_id, sentinel)}
            )

    n = len(per_doc)
    coverage: dict[str, dict] = {}
    all_ranks = [e["bm25_full_rank"] for e in per_doc]
    found_ranks = [r for r in all_ranks if r <= cap]
    for k in ks_sorted:
        hits = sum(1 for r in all_ranks if r <= k)
        coverage[str(k)] = {
            "count": hits,
            "share": round(hits / n, 4) if n else 0.0,
        }
    beyond = sum(1 for r in all_ranks if r > cap)
    coverage[f"beyond_{cap}"] = {
        "count": beyond,
        "share": round(beyond / n, 4) if n else 0.0,
    }

    median_rank = int(median(found_ranks)) if found_ranks else -1
    percentiles: dict[str, int] = {}
    if found_ranks:
        sranks = sorted(found_ranks)
        for p in (25, 50, 75, 90):
            idx = min(int(round((p / 100) * (len(sranks) - 1))), len(sranks) - 1)
            percentiles[f"p{p}"] = int(sranks[idx])

    return {
        "scale_max": scale_max,
        "n_graph_exclusive_relevant_docs": n,
        "n_queries_with_candidates": len(pairs_per_q),
        "coverage": coverage,
        "median_bm25_rank": median_rank,
        "percentiles": percentiles,
        "params": {
            "top_k": top_k,
            "bm25_top": bm25_top,
            "relevance_threshold": threshold,
            "ks": list(ks_sorted),
        },
        "per_doc": per_doc,
    }


# ---------------------------------------------------------------------------
# IO-Helfer
# ---------------------------------------------------------------------------


def write_json(obj: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def metadata(split: str, suffix: str | None) -> dict:
    return {
        "split": split,
        "suffix": suffix,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sampling": (
            f"erste {suffix.removeprefix('limit')} Queries in TSV-Reihenfolge "
            f"(--limit {suffix.removeprefix('limit')})"
            if suffix and suffix.startswith("limit")
            else "vollständiger Split"
        ),
        "scale": "0=not_relevant, 1=partial, 2=relevant",
    }
