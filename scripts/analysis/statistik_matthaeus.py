"""
Aufgabe 3: Matthäus-Effekt — paired t-test pro BM25-Rang-Bucket + Bonferroni.
Berechnet für die 100 Judge-Queries: In welchem BM25-Rang-Bucket liegt das 
Qrel-Dokument, und wie verändert sich der Judge-Score bei GraphRRF?
"""

import json
import numpy as np
from scipy.stats import ttest_rel
from pathlib import Path
from collections import defaultdict

JUDGE_DIR = Path(__file__).parent.parent / "data" / "processed" / "judge"
QRELS_PATH = Path(__file__).parent.parent / "data" / "qrels" / "qrels.dev.tsv"


def load_qrels() -> dict[str, set[str]]:
    """Load qrels: {q_id: set of relevant d_ids}."""
    qrels = defaultdict(set)
    with open(QRELS_PATH) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                qrels[parts[0]].add(parts[1])
    return dict(qrels)


def load_judge(split: str, mode: str) -> dict[str, list[dict]]:
    """Load judge results: {q_id: [{rank, d_id, relevance}, ...]}."""
    filename = f"{split}_{mode}.limit100.jsonl"
    path = JUDGE_DIR / filename
    raw = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["relevance"] is not None:
                raw[row["q_id"]].append(row)
    return {qid: sorted(entries, key=lambda x: x["rank"]) for qid, entries in raw.items()}


def find_qrel_rank(judge_entries, relevant_dids):
    """Find rank of first qrel-relevant document in judge results. None if not found."""
    for entry in judge_entries:
        if entry["d_id"] in relevant_dids:
            return entry["rank"]
    return None


def query_mean_judge(entries: list[dict]) -> float:
    scores = [e["relevance"] for e in entries if e["relevance"] is not None]
    return np.mean(scores) if scores else 0.0


def cohens_d(x, y):
    diff = x - y
    return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0


def main():
    qrels = load_qrels()
    bm25_judge = load_judge("dev", "bm25")
    graph_judge = load_judge("dev", "lr3_full")

    shared_queries = sorted(set(bm25_judge.keys()) & set(graph_judge.keys()))

    buckets = {
        "Rang 1": [],
        "Rang 2": [],
        "Rang 3-10": [],
        "Ab Rang 11 / nicht in Top-10": [],
        "Kein Qrel-Dokument in Queries": [],
    }

    for qid in shared_queries:
        rel_dids = qrels.get(qid, set())
        if not rel_dids:
            buckets["Kein Qrel-Dokument in Queries"].append(qid)
            continue

        bm25_rank = find_qrel_rank(bm25_judge[qid], rel_dids)

        if bm25_rank == 1:
            buckets["Rang 1"].append(qid)
        elif bm25_rank == 2:
            buckets["Rang 2"].append(qid)
        elif bm25_rank is not None and 3 <= bm25_rank <= 10:
            buckets["Rang 3-10"].append(qid)
        else:
            buckets["Ab Rang 11 / nicht in Top-10"].append(qid)

    print("=" * 75)
    print("  AUFGABE 3: Matthäus-Effekt — GraphRRF vs. BM25 per BM25-Rang-Bucket")
    print("  (paired t-test auf Mean Judge Score pro Query, N=100)")
    print("=" * 75)

    num_buckets = sum(1 for b, qs in buckets.items() if len(qs) >= 2)
    alpha_bonf = 0.05 / num_buckets if num_buckets > 0 else 0.05
    print(f"\n  Bonferroni: m={num_buckets} Buckets mit N≥2, α'={alpha_bonf:.4f}\n")

    print(f"  {'Bucket':<35} {'N':>4} {'BM25':>6} {'Graph':>6} {'Δ':>7} {'p (t)':>12} {'Bonf?':>6} {'d':>7}")
    print(f"  {'-'*83}")

    for bucket_name, query_ids in buckets.items():
        n = len(query_ids)
        if n == 0:
            print(f"  {bucket_name:<35} {n:>4}    (keine Queries)")
            continue

        bm25_means = np.array([query_mean_judge(bm25_judge[q]) for q in query_ids])
        graph_means = np.array([query_mean_judge(graph_judge[q]) for q in query_ids])

        delta = graph_means.mean() - bm25_means.mean()

        if n >= 2 and bm25_means.std() + graph_means.std() > 0:
            try:
                t_stat, p_val = ttest_rel(bm25_means, graph_means)
                d = cohens_d(bm25_means, graph_means)
                sig = "ja" if p_val < alpha_bonf else "nein"
                print(f"  {bucket_name:<35} {n:>4} {bm25_means.mean():>6.3f} {graph_means.mean():>6.3f} {delta:>+7.3f} {p_val:>12.2e} {sig:>6} {-d:>+7.2f}")
            except Exception as e:
                print(f"  {bucket_name:<35} {n:>4} {bm25_means.mean():>6.3f} {graph_means.mean():>6.3f} {delta:>+7.3f}  (Test fehlt: {e})")
        else:
            print(f"  {bucket_name:<35} {n:>4} {bm25_means.mean():>6.3f} {graph_means.mean():>6.3f} {delta:>+7.3f}  (N zu klein)")

    print(f"\n  Gesamt:")
    bm25_all = np.array([query_mean_judge(bm25_judge[q]) for q in shared_queries])
    graph_all = np.array([query_mean_judge(graph_judge[q]) for q in shared_queries])
    t_stat, p_val = ttest_rel(bm25_all, graph_all)
    d = cohens_d(bm25_all, graph_all)
    print(f"  N={len(shared_queries)}, BM25={bm25_all.mean():.3f}, GraphRRF={graph_all.mean():.3f}, "
          f"Δ={graph_all.mean()-bm25_all.mean():+.3f}, p={p_val:.2e}, d={-d:+.2f}")


if __name__ == "__main__":
    main()
