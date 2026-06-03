"""
Matthäus-Effekt: paired t-test auf Reciprocal Rank (RR) pro Bucket.
Berechnet BM25-RR und GraphRRF-RR für alle 2460 Dev-Queries aus den 
Qrels + den vollständigen Run-Dateien (rekonstruiert aus BM25-Index).

Da die Run-Dateien nicht im Repo liegen, nutzen wir einen alternativen 
Ansatz: Wir lesen die Judge-Daten für die 100 Queries und berechnen 
den RR des Qrel-Dokuments innerhalb der Top-10 Judge-Ergebnisse.
Für Queries ohne Qrel-Treffer in Top-10 setzen wir RR = 0.
"""

import json
import numpy as np
from scipy.stats import ttest_rel
from pathlib import Path
from collections import defaultdict

JUDGE_DIR = Path(__file__).parent.parent / "data" / "processed" / "judge"
QRELS_PATH = Path(__file__).parent.parent / "data" / "qrels" / "qrels.dev.tsv"


def load_qrels():
    qrels = defaultdict(set)
    with open(QRELS_PATH) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                qrels[parts[0]].add(parts[1])
    return dict(qrels)


def load_judge_full(split, mode):
    """Load all judge entries, return {q_id: [{rank, d_id, relevance}]}."""
    path = JUDGE_DIR / f"{split}_{mode}.limit100.jsonl"
    raw = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            raw[row["q_id"]].append(row)
    return {qid: sorted(entries, key=lambda x: x["rank"]) for qid, entries in raw.items()}


def get_rr(judge_entries, relevant_dids):
    """Reciprocal Rank of first qrel-relevant doc in ranked list."""
    for entry in judge_entries:
        if entry["d_id"] in relevant_dids:
            return 1.0 / entry["rank"]
    return 0.0


def main():
    qrels = load_qrels()
    bm25 = load_judge_full("dev", "bm25")
    graph = load_judge_full("dev", "lr3_full")
    
    shared = sorted(set(bm25.keys()) & set(graph.keys()))
    
    buckets = {
        "Rang 1":       lambda rr: rr == 1.0,
        "Rang 2":       lambda rr: rr == 0.5,
        "Rang 3-10":    lambda rr: 0 < rr < 0.5,
        "Nicht in Top-10": lambda rr: rr == 0.0,
    }
    
    bm25_rrs = {}
    graph_rrs = {}
    
    for qid in shared:
        rel = qrels.get(qid, set())
        bm25_rrs[qid] = get_rr(bm25[qid], rel)
        graph_rrs[qid] = get_rr(graph[qid], rel)
    
    print("=" * 80)
    print("  Matthäus-Effekt: Reciprocal Rank — paired t-test + Bonferroni")
    print("  (100 Judge-Queries, Top-10, RR des Qrel-Dokuments)")
    print("=" * 80)
    
    bucket_data = {}
    for name, condition in buckets.items():
        qids = [q for q in shared if condition(bm25_rrs[q])]
        bucket_data[name] = qids
    
    num_buckets = sum(1 for qs in bucket_data.values() if len(qs) >= 2)
    alpha = 0.05 / num_buckets if num_buckets > 0 else 0.05
    
    print(f"\n  Bonferroni: m={num_buckets}, α'={alpha:.4f}\n")
    print(f"  {'Bucket':<22} {'N':>4} {'BM25 RR':>8} {'Graph RR':>9} {'Δ RR':>7} {'Win%':>6} {'Loss%':>6} {'Tie%':>6} {'p':>12} {'Bonf?':>6}")
    print(f"  {'-'*91}")
    
    for name, qids in bucket_data.items():
        n = len(qids)
        if n == 0:
            print(f"  {name:<22} {n:>4}")
            continue
            
        b = np.array([bm25_rrs[q] for q in qids])
        g = np.array([graph_rrs[q] for q in qids])
        delta = g - b
        
        wins = np.sum(delta > 0)
        losses = np.sum(delta < 0)
        ties = np.sum(delta == 0)
        
        mean_delta = delta.mean()
        
        if n >= 2 and delta.std() > 0:
            t_stat, p_val = ttest_rel(b, g)
            sig = "ja" if p_val < alpha else "nein"
            print(f"  {name:<22} {n:>4} {b.mean():>8.3f} {g.mean():>9.3f} {mean_delta:>+7.3f} {wins/n*100:>5.1f}% {losses/n*100:>5.1f}% {ties/n*100:>5.1f}% {p_val:>12.2e} {sig:>6}")
        elif n >= 2:
            print(f"  {name:<22} {n:>4} {b.mean():>8.3f} {g.mean():>9.3f} {mean_delta:>+7.3f} {wins/n*100:>5.1f}% {losses/n*100:>5.1f}% {ties/n*100:>5.1f}%  (Varianz=0)")
        else:
            print(f"  {name:<22} {n:>4}  (N zu klein)")
    
    # Gesamt
    b_all = np.array([bm25_rrs[q] for q in shared])
    g_all = np.array([graph_rrs[q] for q in shared])
    d_all = g_all - b_all
    t_stat, p_val = ttest_rel(b_all, g_all)
    wins = np.sum(d_all > 0) / len(shared) * 100
    losses = np.sum(d_all < 0) / len(shared) * 100
    print(f"\n  {'GESAMT':<22} {len(shared):>4} {b_all.mean():>8.3f} {g_all.mean():>9.3f} {d_all.mean():>+7.3f} {wins:>5.1f}% {losses:>5.1f}%        {p_val:>12.2e}")


if __name__ == "__main__":
    main()
