"""Informationsdiversitaet der Retrieval-Resultsets.

Misst vier Diversitaetsdimensionen pro Retrieval-Modus:
  1. Topic-Coverage  — Wie viele verschiedene ParentMerged-Topics in Top-k?
  2. ILS Jaccard     — Paarweise Jaccard-Aehnlichkeit der Concept-Sets
  3. ILS Embedding   — Paarweise Cosinus-Aehnlichkeit (gBERT-Concept-Embeddings)
  4. Court-Entropy   — Shannon-Entropie ueber Gerichtstypen in Top-k

Alle Metriken werden absolut und prozentual relativ zu BM25 ausgegeben.

Usage:
    python scripts/diversity_analysis.py [--split dev] [--ks 10,50,100]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"
CONCEPTS = ROOT / "data/processed/semantics/concepts.jsonl"
PARENTS_MERGED = ROOT / "data/processed/semantics/parents_merged.jsonl"
CONCEPT_EMBEDDINGS = ROOT / "data/processed/semantics/concept_embeddings.npz"
REFMAP = ROOT / "data/refmap.tsv"


# ── data loading ─────────────────────────────────────────────────────────

def load_qrels(split: str) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                m[p[0]].add(p[1])
    return dict(m)


def load_run(split: str, mode: str) -> dict[str, list[dict]]:
    path = RUNS / f"{split}_{mode}.jsonl"
    if not path.exists():
        return {}
    out: dict[str, list[dict]] = {}
    with path.open() as f:
        for ln in f:
            r = json.loads(ln)
            out[r["q_id"]] = r["results"]
    return out


def load_doc_concepts() -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with CONCEPTS.open() as f:
        for ln in f:
            c = json.loads(ln)
            m[c["d_id"]].add(c["concept_id"])
    return dict(m)


def load_doc_topics() -> tuple[dict[str, set[str]], dict[str, str]]:
    """Returns (doc -> set of parent_merged_ids, parent_merged_id -> label)."""
    concept_to_pm: dict[str, str] = {}
    pm_labels: dict[str, str] = {}
    with PARENTS_MERGED.open() as f:
        for ln in f:
            pm = json.loads(ln)
            pmid = pm["parent_merged_id"]
            pm_labels[pmid] = pm["canonical_label"]
            for cid in pm["all_member_concept_ids"]:
                concept_to_pm[cid] = pmid

    doc_concepts = load_doc_concepts()
    doc_topics: dict[str, set[str]] = defaultdict(set)
    for did, cids in doc_concepts.items():
        for cid in cids:
            pmid = concept_to_pm.get(cid)
            if pmid:
                doc_topics[did].add(pmid)
    return dict(doc_topics), pm_labels


def load_refmap() -> dict[str, str]:
    m: dict[str, str] = {}
    with REFMAP.open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 3:
                m[p[0]] = p[1].split("-")[0]
    return m


def load_doc_embeddings(
    doc_concepts: dict[str, set[str]],
) -> dict[str, np.ndarray]:
    """Mean-pool concept embeddings per document -> (D,) vectors."""
    npz = np.load(str(CONCEPT_EMBEDDINGS), allow_pickle=True)
    cid_list = [str(x) for x in npz["concept_ids"]]
    emb_matrix = npz["embeddings"].astype(np.float32)
    cid_to_idx = {c: i for i, c in enumerate(cid_list)}

    doc_emb: dict[str, np.ndarray] = {}
    for did, cids in doc_concepts.items():
        idxs = [cid_to_idx[c] for c in cids if c in cid_to_idx]
        if idxs:
            vec = emb_matrix[idxs].mean(axis=0)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            doc_emb[did] = vec
    return doc_emb


# ── metrics ──────────────────────────────────────────────────────────────

def shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def topic_coverage(dids: list[str], doc_topics: dict[str, set[str]]) -> int:
    topics: set[str] = set()
    for d in dids:
        topics |= doc_topics.get(d, set())
    return len(topics)


def topic_entropy(dids: list[str], doc_topics: dict[str, set[str]]) -> float:
    topic_counts: Counter = Counter()
    for d in dids:
        for t in doc_topics.get(d, set()):
            topic_counts[t] += 1
    return shannon_entropy(topic_counts)


def marginal_topic_gain(dids: list[str], doc_topics: dict[str, set[str]]) -> list[int]:
    """For each doc (starting at rank 2): how many NEW topics does it add?"""
    seen: set[str] = set()
    gains: list[int] = []
    for i, d in enumerate(dids):
        new = doc_topics.get(d, set()) - seen
        if i > 0:
            gains.append(len(new))
        seen |= doc_topics.get(d, set())
    return gains


def ils_jaccard(dids: list[str], doc_concepts: dict[str, set[str]]) -> float:
    sims: list[float] = []
    for a, b in combinations(dids, 2):
        ca = doc_concepts.get(a, set())
        cb = doc_concepts.get(b, set())
        if ca and cb:
            sims.append(len(ca & cb) / len(ca | cb))
        elif not ca and not cb:
            continue
        else:
            sims.append(0.0)
    return statistics.mean(sims) if sims else 0.0


def ils_embedding(dids: list[str], doc_emb: dict[str, np.ndarray]) -> float:
    vecs = [doc_emb[d] for d in dids if d in doc_emb]
    if len(vecs) < 2:
        return 0.0
    sims: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            sims.append(float(np.dot(vecs[i], vecs[j])))
    return statistics.mean(sims) if sims else 0.0


def court_entropy(dids: list[str], refmap: dict[str, str]) -> float:
    courts = Counter(refmap.get(d, "unknown") for d in dids)
    return shannon_entropy(courts)


def court_count(dids: list[str], refmap: dict[str, str]) -> int:
    return len(set(refmap.get(d, "unknown") for d in dids))


# ── main analysis ────────────────────────────────────────────────────────

def _pct_delta(val: float, base: float) -> str:
    if base == 0:
        return "—"
    pct = 100 * (val - base) / abs(base)
    return f"{pct:+.1f}%"


def analyse(split: str, ks: list[int]) -> None:
    print(f"Lade Daten (split={split})...")
    qrels = load_qrels(split)
    doc_topics_map, pm_labels = load_doc_topics()
    doc_concepts_map = load_doc_concepts()
    refmap = load_refmap()

    print("Lade Concept-Embeddings fuer ILS-Embedding...")
    doc_emb = load_doc_embeddings(doc_concepts_map)
    print(f"  {len(doc_emb)} Docs mit Embedding-Vektor.")

    modes = ["bm25", "lr3_replica", "lr3_full", "lr3_adaptive",
             "augmented", "graph_passage", "mokka", "matcha", "schmaus", "sandor"]
    runs: dict[str, dict[str, list[dict]]] = {}
    for mode in modes:
        r = load_run(split, mode)
        if r:
            runs[mode] = r

    print(f"Queries: {len(qrels)} | Docs mit Topics: {len(doc_topics_map)} "
          f"| Docs mit Concepts: {len(doc_concepts_map)} | Runs: {list(runs.keys())}")

    for k in ks:
        print(f"\n{'='*120}")
        print(f"  k = {k}")
        print(f"{'='*120}")

        # collect all metrics per mode
        mode_metrics: dict[str, dict[str, float]] = {}
        for mode in runs:
            run = runs[mode]
            tc_vals, te_vals, mg_vals = [], [], []
            ils_j_vals, ils_e_vals = [], []
            ce_vals, cn_vals = [], []

            for qid in qrels:
                if qid not in run:
                    continue
                dids = [r["d_id"] for r in run[qid][:k]]
                if not dids:
                    continue

                tc_vals.append(topic_coverage(dids, doc_topics_map))
                te_vals.append(topic_entropy(dids, doc_topics_map))

                gains = marginal_topic_gain(dids, doc_topics_map)
                if gains:
                    mg_vals.append(statistics.mean(gains))

                if k <= 50:
                    ils_j_vals.append(ils_jaccard(dids, doc_concepts_map))
                    ils_e_vals.append(ils_embedding(dids, doc_emb))

                ce_vals.append(court_entropy(dids, refmap))
                cn_vals.append(court_count(dids, refmap))

            mode_metrics[mode] = {
                "TopicCov": statistics.mean(tc_vals) if tc_vals else 0,
                "TopicEnt": statistics.mean(te_vals) if te_vals else 0,
                "MargGain": statistics.mean(mg_vals) if mg_vals else 0,
                "ILS_Jacc": statistics.mean(ils_j_vals) if ils_j_vals else float("nan"),
                "ILS_Emb": statistics.mean(ils_e_vals) if ils_e_vals else float("nan"),
                "CourtEnt": statistics.mean(ce_vals) if ce_vals else 0,
                "CourtN": statistics.mean(cn_vals) if cn_vals else 0,
            }

        bm = mode_metrics.get("bm25", {})

        # absolute table
        header = (f"{'Mode':<18s}  {'TopicCov':>9s}  {'TopicEnt':>9s}  {'MargGain':>9s}  "
                  f"{'ILS_Jacc':>9s}  {'ILS_Emb':>9s}  {'CourtEnt':>9s}  {'CourtN':>7s}")
        print(f"\n  Absolute Werte:\n{header}")
        print("-" * len(header))
        for mode in runs:
            m = mode_metrics[mode]
            ils_j = f"{m['ILS_Jacc']:.4f}" if not math.isnan(m["ILS_Jacc"]) else "—"
            ils_e = f"{m['ILS_Emb']:.4f}" if not math.isnan(m["ILS_Emb"]) else "—"
            print(f"  {mode:<16s}  {m['TopicCov']:>9.2f}  {m['TopicEnt']:>9.3f}  "
                  f"{m['MargGain']:>9.3f}  {ils_j:>9s}  {ils_e:>9s}  "
                  f"{m['CourtEnt']:>9.3f}  {m['CourtN']:>7.2f}")

        # percentage delta table vs BM25
        if bm:
            print(f"\n  Prozentuale Aenderung vs. BM25:")
            header2 = (f"{'Mode':<18s}  {'TopicCov':>9s}  {'TopicEnt':>9s}  {'MargGain':>9s}  "
                       f"{'ILS_Jacc':>9s}  {'ILS_Emb':>9s}  {'CourtEnt':>9s}  {'CourtN':>9s}")
            print(header2)
            print("-" * len(header2))
            for mode in runs:
                if mode == "bm25":
                    continue
                m = mode_metrics[mode]
                cols = []
                for metric in ["TopicCov", "TopicEnt", "MargGain", "ILS_Jacc",
                               "ILS_Emb", "CourtEnt", "CourtN"]:
                    if math.isnan(m.get(metric, 0)) or math.isnan(bm.get(metric, 0)):
                        cols.append("—")
                    else:
                        cols.append(_pct_delta(m[metric], bm[metric]))
                print(f"  {mode:<16s}  {cols[0]:>9s}  {cols[1]:>9s}  {cols[2]:>9s}  "
                      f"{cols[3]:>9s}  {cols[4]:>9s}  {cols[5]:>9s}  {cols[6]:>9s}")

    # Detailed: Top Queries where graph adds most topic diversity
    if "lr3_full" in runs and "bm25" in runs:
        print(f"\n{'='*100}")
        print(f"  Top-10 Queries mit groesstem Topic-Diversitaetsgewinn (lr3_full vs bm25, k=10)")
        print(f"{'='*100}\n")

        bm25_run = runs["bm25"]
        full_run = runs["lr3_full"]
        rows = []
        for qid in qrels:
            if qid not in bm25_run or qid not in full_run:
                continue
            b_dids = [r["d_id"] for r in bm25_run[qid][:10]]
            f_dids = [r["d_id"] for r in full_run[qid][:10]]
            b_tc = topic_coverage(b_dids, doc_topics_map)
            f_tc = topic_coverage(f_dids, doc_topics_map)
            delta = f_tc - b_tc
            if delta > 0:
                b_topics = set()
                for d in b_dids:
                    b_topics |= doc_topics_map.get(d, set())
                f_topics = set()
                for d in f_dids:
                    f_topics |= doc_topics_map.get(d, set())
                new_topics = f_topics - b_topics
                new_labels = [pm_labels.get(t, t)[:50] for t in sorted(new_topics)]
                rows.append((delta, qid, b_tc, f_tc, new_labels))

        rows.sort(reverse=True)
        for delta, qid, b_tc, f_tc, labels in rows[:10]:
            print(f"  q_id={qid}  BM25={b_tc} Topics  lr3_full={f_tc} Topics  (Δ={delta:+d})")
            for lbl in labels[:5]:
                print(f"    + {lbl}")
            if len(labels) > 5:
                print(f"    ... und {len(labels)-5} weitere")
            print()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    p.add_argument("--ks", default="10,50", help="Komma-separierte k-Werte")
    args = p.parse_args()
    ks = [int(x) for x in args.ks.split(",")]
    analyse(args.split, ks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
