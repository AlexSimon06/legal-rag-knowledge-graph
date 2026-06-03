"""
Matthäus-Effekt: paired t-test auf Reciprocal Rank über ALLE 2460 Dev-Queries.
Nutzt die echten Retrieval-Run-Dateien + Qrels.
"""

import json
import numpy as np
from scipy.stats import ttest_rel
from pathlib import Path
from collections import defaultdict

RUNS_DIR = Path(__file__).parent.parent / "data" / "processed" / "retrieval_runs"
QRELS_PATH = Path(__file__).parent.parent / "data" / "qrels" / "qrels.dev.tsv"

MODES = {
    "bm25": "BM25",
    "lr3_full": "GraphRRF",
    "matcha": "TopicFirst",
    "mokka": "SeedExpand",
    "schmaus": "TriFusion",
    "sandor": "LLMPlan",
}


def load_qrels():
    qrels = defaultdict(set)
    with open(QRELS_PATH) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                qrels[parts[0]].add(parts[1])
    return dict(qrels)


def load_run(mode):
    """Load run file, return {q_id: [d_id ranked list]}."""
    path = RUNS_DIR / f"dev_{mode}.jsonl"
    run = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            results = sorted(row["results"], key=lambda x: x["rank"])
            run[row["q_id"]] = [r["d_id"] for r in results]
    return run


def reciprocal_rank(ranked_dids, relevant_dids, cutoff=100):
    for i, did in enumerate(ranked_dids[:cutoff]):
        if did in relevant_dids:
            return 1.0 / (i + 1)
    return 0.0


def main():
    qrels = load_qrels()
    bm25_run = load_run("bm25")
    
    all_qids = sorted(bm25_run.keys())
    print(f"Queries total: {len(all_qids)}")
    
    bm25_rrs = {}
    for qid in all_qids:
        rel = qrels.get(str(qid), set())
        bm25_rrs[qid] = reciprocal_rank(bm25_run[qid], rel)
    
    # Matthäus-Effekt: GraphRRF vs BM25 per Bucket
    graph_run = load_run("lr3_full")
    graph_rrs = {}
    for qid in all_qids:
        rel = qrels.get(str(qid), set())
        graph_rrs[qid] = reciprocal_rank(graph_run[qid], rel)
    
    buckets = {
        "Rang 1 (RR=1.0)":  lambda rr: rr == 1.0,
        "Rang 2 (RR=0.5)":  lambda rr: rr == 0.5,
        "Rang 3-10":        lambda rr: 0 < rr < 0.5,
        "Rang 11+":         lambda rr: False,  # placeholder
        "Nicht gefunden":    lambda rr: rr == 0.0,
    }
    
    # Rang 11+ needs special handling: RR > 0 but < 1/10 = 0.1
    # Actually Rang 3-10 means 0.1 <= RR < 0.5, Rang 11+ means 0 < RR < 0.1
    buckets = {
        "Rang 1 (RR=1.0)":  lambda rr: rr == 1.0,
        "Rang 2 (RR=0.5)":  lambda rr: rr == 0.5,
        "Rang 3-10":        lambda rr: 0.1 <= rr < 0.5,
        "Rang 11+":         lambda rr: 0 < rr < 0.1,
        "Nicht gefunden":    lambda rr: rr == 0.0,
    }
    
    bucket_qids = {}
    for name, cond in buckets.items():
        bucket_qids[name] = [q for q in all_qids if cond(bm25_rrs[q])]
    
    num_testable = sum(1 for qs in bucket_qids.values() if len(qs) >= 2)
    alpha = 0.05 / num_testable
    
    print("=" * 95)
    print("  Matthäus-Effekt: GraphRRF vs. BM25 — paired t-test + Bonferroni")
    print(f"  N = {len(all_qids)} Queries, Bonferroni m={num_testable}, α'={alpha:.4f}")
    print("=" * 95)
    print(f"\n  {'Bucket':<25} {'N':>5} {'Mean Δ RR':>10} {'Win%':>6} {'Loss%':>7} {'Tie%':>6} {'p (t-test)':>14} {'Bonf?':>6}")
    print(f"  {'-'*85}")
    
    for name, qids in bucket_qids.items():
        n = len(qids)
        if n == 0:
            print(f"  {name:<25} {n:>5}")
            continue
        
        b = np.array([bm25_rrs[q] for q in qids])
        g = np.array([graph_rrs[q] for q in qids])
        delta = g - b
        
        wins = np.sum(delta > 0) / n * 100
        losses = np.sum(delta < 0) / n * 100
        ties = np.sum(delta == 0) / n * 100
        
        if n >= 2 and delta.std() > 0:
            t_stat, p_val = ttest_rel(b, g)
            sig = "ja" if p_val < alpha else "nein"
            print(f"  {name:<25} {n:>5} {delta.mean():>+10.4f} {wins:>5.1f}% {losses:>6.1f}% {ties:>5.1f}% {p_val:>14.2e} {sig:>6}")
        elif n >= 2:
            print(f"  {name:<25} {n:>5} {delta.mean():>+10.4f} {wins:>5.1f}% {losses:>6.1f}% {ties:>5.1f}%   (Varianz=0)")
        else:
            print(f"  {name:<25} {n:>5}  (N zu klein)")
    
    # Gesamt
    b_all = np.array([bm25_rrs[q] for q in all_qids])
    g_all = np.array([graph_rrs[q] for q in all_qids])
    d_all = g_all - b_all
    t_stat, p_val = ttest_rel(b_all, g_all)
    print(f"\n  {'GESAMT':<25} {len(all_qids):>5} {d_all.mean():>+10.4f} {(d_all>0).sum()/len(all_qids)*100:>5.1f}% {(d_all<0).sum()/len(all_qids)*100:>6.1f}%        {p_val:>14.2e}")

    # Bonus: Alle 6 Modi vs BM25 auf MRR (für Qrel-Tabelle)
    print("\n\n" + "=" * 95)
    print("  BONUS: Alle Modi — MRR paired t-test + Bonferroni (2460 Queries)")
    print("=" * 95)
    
    graph_modes = [m for m in MODES if m != "bm25"]
    m_tests = len(graph_modes)
    alpha_modes = 0.05 / m_tests
    
    print(f"\n  Bonferroni: m={m_tests}, α'={alpha_modes:.4f}\n")
    print(f"  {'Modus':<14} {'MRR':>7} {'Δ BM25':>8} {'p (t-test)':>14} {'Bonf?':>6}")
    print(f"  {'-'*53}")
    
    bm25_mrr_arr = np.array([bm25_rrs[q] for q in all_qids])
    bm25_mrr = bm25_mrr_arr.mean()
    
    for mode in graph_modes:
        run = load_run(mode)
        mode_rrs = []
        for qid in all_qids:
            rel = qrels.get(str(qid), set())
            if qid in run:
                mode_rrs.append(reciprocal_rank(run[qid], rel))
            else:
                mode_rrs.append(0.0)
        mode_arr = np.array(mode_rrs)
        t_stat, p_val = ttest_rel(bm25_mrr_arr, mode_arr)
        delta = mode_arr.mean() - bm25_mrr
        sig = "ja" if p_val < alpha_modes else "nein"
        print(f"  {MODES[mode]:<14} {mode_arr.mean():>7.4f} {delta:>+8.4f} {p_val:>14.2e} {sig:>6}")


if __name__ == "__main__":
    main()
