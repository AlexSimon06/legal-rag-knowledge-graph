"""Offline-Sweep fuer lr3_adaptive Hyperparameter.

Simuliert adaptive Score-Fusion ueber die existierenden Retrieval-Runs
(bm25 + lr3_full mit Channel-Scores) ohne Neo4j-Calls.

Sweept:  max_gap  ×  passage_w  ×  concept_agg_w  ×  norm_method

Evaluiert MRR, R@10, R@50, R@100 pro Konfiguration gegen die qrels.

Usage:
    python scripts/sweep_adaptive.py --split dev
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"


def load_qrels(split: str) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open() as f:
        for ln in f:
            parts = ln.strip().split("\t")
            if len(parts) >= 2:
                m[parts[0]].add(parts[1])
    return dict(m)


def load_run(split: str, mode: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with (RUNS / f"{split}_{mode}.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            out[r["q_id"]] = r["results"]
    return out


def _minmax(vals: list[float]) -> list[float]:
    if not vals:
        return []
    lo, hi = min(vals), max(vals)
    rng = hi - lo
    if rng < 1e-12:
        return [1.0] * len(vals)
    return [(v - lo) / rng for v in vals]


def simulate_adaptive(
    bm25_run: dict[str, list[dict]],
    lr3_run: dict[str, list[dict]],
    qrels: dict[str, set[str]],
    max_gap: float,
    gap_k: int,
    passage_w: float,
    concept_agg_w: float,
    top_k: int = 100,
) -> dict[str, float]:
    """Simuliert lr3_adaptive offline aus BM25- und LR3-Runs mit Channel-Info."""
    rrs: list[float] = []
    r10s: list[float] = []
    r50s: list[float] = []
    r100s: list[float] = []

    qids = sorted(set(qrels) & set(bm25_run) & set(lr3_run))
    for qid in qids:
        rels = qrels[qid]
        b_results = bm25_run[qid]
        l_results = lr3_run[qid]

        bm25_scores_top = [r["channels"]["bm25_score"] for r in b_results[:gap_k]
                           if r["channels"].get("bm25_score") is not None]
        if len(bm25_scores_top) < 2:
            gap = 0.0
        else:
            gap = bm25_scores_top[0] - bm25_scores_top[-1]
        alpha = max(0.0, min(1.0, 1.0 - gap / max_gap))

        all_dids: set[str] = set()
        bm25_raw: dict[str, float] = {}
        passage_raw: dict[str, float] = {}
        concept_agg_raw: dict[str, float] = {}

        for r in b_results[:top_k]:
            did = r["d_id"]
            all_dids.add(did)
            sc = r["channels"].get("bm25_score")
            if sc is not None:
                bm25_raw[did] = sc

        for r in l_results[:top_k]:
            did = r["d_id"]
            ch = r["channels"]
            all_dids.add(did)
            if ch.get("bm25_score") is not None and did not in bm25_raw:
                bm25_raw[did] = ch["bm25_score"]
            if ch.get("graph_passage_score") is not None:
                passage_raw[did] = ch["graph_passage_score"]
            if ch.get("graph_concept_agg_score") is not None:
                concept_agg_raw[did] = ch["graph_concept_agg_score"]

        bm25_norm = _norm_dict(bm25_raw)
        passage_norm = _norm_dict(passage_raw)
        concept_agg_norm = _norm_dict(concept_agg_raw)

        final: dict[str, float] = {}
        for did in all_dids:
            s = bm25_norm.get(did, 0.0) * 1.0
            s += passage_norm.get(did, 0.0) * passage_w * alpha
            s += concept_agg_norm.get(did, 0.0) * concept_agg_w * alpha
            final[did] = s

        ranked = sorted(final.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        ranked_dids = [d for d, _ in ranked]

        first_rel_rank = None
        for i, did in enumerate(ranked_dids, 1):
            if did in rels:
                first_rel_rank = i
                break
        rrs.append(1.0 / first_rel_rank if first_rel_rank else 0.0)
        top10 = set(ranked_dids[:10])
        top50 = set(ranked_dids[:50])
        top100 = set(ranked_dids[:100])
        n = max(len(rels), 1)
        r10s.append(len(top10 & rels) / n)
        r50s.append(len(top50 & rels) / n)
        r100s.append(len(top100 & rels) / n)

    return {
        "mrr": statistics.mean(rrs),
        "r@10": statistics.mean(r10s),
        "r@50": statistics.mean(r50s),
        "r@100": statistics.mean(r100s),
        "n_queries": len(qids),
    }


def _norm_dict(raw: dict[str, float]) -> dict[str, float]:
    if not raw:
        return {}
    vals = list(raw.values())
    lo, hi = min(vals), max(vals)
    rng = hi - lo
    if rng < 1e-12:
        return {k: 1.0 for k in raw}
    return {k: (v - lo) / rng for k, v in raw.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    p.add_argument("--gap-k", type=int, default=5)
    args = p.parse_args()

    qrels = load_qrels(args.split)
    bm25_run = load_run(args.split, "bm25")
    lr3_run = load_run(args.split, "lr3_full")

    print(f"Sweep auf {args.split}-Split ({len(set(qrels) & set(bm25_run) & set(lr3_run))} Queries)\n")

    # Baselines
    base_bm25 = simulate_adaptive(bm25_run, lr3_run, qrels,
                                  max_gap=0.001, gap_k=5, passage_w=0.0, concept_agg_w=0.0)
    base_lr3 = simulate_adaptive(bm25_run, lr3_run, qrels,
                                 max_gap=999.0, gap_k=5, passage_w=0.5, concept_agg_w=0.3)
    print(f"{'Config':<45s} {'MRR':>7s} {'R@10':>7s} {'R@50':>7s} {'R@100':>7s}")
    print("-" * 80)
    print(f"{'Baseline: pure BM25 (alpha=0)':<45s} "
          f"{base_bm25['mrr']:>7.4f} {base_bm25['r@10']:>7.4f} {base_bm25['r@50']:>7.4f} {base_bm25['r@100']:>7.4f}")
    print(f"{'Baseline: lr3_full-style (alpha=1, fixed)':<45s} "
          f"{base_lr3['mrr']:>7.4f} {base_lr3['r@10']:>7.4f} {base_lr3['r@50']:>7.4f} {base_lr3['r@100']:>7.4f}")
    print("-" * 80)

    max_gaps = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]
    passage_ws = [0.3, 0.5, 0.7, 1.0]
    concept_agg_ws = [0.0, 0.15, 0.3, 0.5]

    best_mrr = 0.0
    best_cfg = ""
    results = []

    for mg, pw, caw in itertools.product(max_gaps, passage_ws, concept_agg_ws):
        r = simulate_adaptive(bm25_run, lr3_run, qrels,
                              max_gap=mg, gap_k=args.gap_k,
                              passage_w=pw, concept_agg_w=caw)
        label = f"mg={mg:<5.1f} pw={pw:.2f} caw={caw:.2f}"
        results.append((r["mrr"], label, r))
        if r["mrr"] > best_mrr:
            best_mrr = r["mrr"]
            best_cfg = label

    results.sort(key=lambda x: -x[0])
    print(f"\nTop 15 Konfigurationen (nach MRR):\n")
    for mrr, label, r in results[:15]:
        delta = mrr - base_bm25["mrr"]
        print(f"  {label:<35s}  MRR={mrr:.4f} ({delta:+.4f})  "
              f"R@10={r['r@10']:.4f}  R@50={r['r@50']:.4f}  R@100={r['r@100']:.4f}")

    print(f"\n{'='*80}")
    print(f"BEST:  {best_cfg}  →  MRR={best_mrr:.4f}  (vs BM25 {best_mrr - base_bm25['mrr']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
