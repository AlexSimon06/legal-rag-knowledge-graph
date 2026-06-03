"""Thesis-Kernanalysen: Pooling-Bias, Typ-A/B, Recall-Ceiling, Fusion-Diagnose.

Reproduziert die fuenf zentralen Erkenntnisse der BA auf dem aktuellen Stand
der Retrieval-Runs (Top-100) und des BM25-Index (Top-1000).

Usage:
    python scripts/thesis_analysis.py [--split dev] [--bm25-depth 1000]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"
QUERIES_DIR = ROOT / "data/queries"

sys.path.insert(0, str(ROOT / "src"))


# ── helpers ──────────────────────────────────────────────────────────────

def load_qrels(split: str) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                m[p[0]].add(p[1])
    return dict(m)


def load_run(split: str, mode: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with (RUNS / f"{split}_{mode}.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            out[r["q_id"]] = r["results"]
    return out


def rr(results: list[dict], rels: set[str]) -> float:
    for r in results:
        if r["d_id"] in rels:
            return 1.0 / r["rank"]
    return 0.0


def recall_at_k(results: list[dict], rels: set[str], k: int) -> float:
    found = sum(1 for r in results[:k] if r["d_id"] in rels)
    return found / len(rels) if rels else 0.0


def _sep(title: str) -> None:
    print(f"\n{'='*90}")
    print(f"  {title}")
    print(f"{'='*90}\n")


# ── 1. Pooling-Bias ─────────────────────────────────────────────────────

def analyse_pooling_bias(
    qrels: dict[str, set[str]],
    bm25: dict[str, list[dict]],
    graph_modes: dict[str, dict[str, list[dict]]],
) -> None:
    _sep("1. POOLING-BIAS DER QRELS")

    all_rel_docs = set()
    for rels in qrels.values():
        all_rel_docs |= rels

    bm25_pool_10 = set()
    bm25_pool_50 = set()
    bm25_pool_100 = set()
    for qid, results in bm25.items():
        for r in results[:10]:
            bm25_pool_10.add(r["d_id"])
        for r in results[:50]:
            bm25_pool_50.add(r["d_id"])
        for r in results[:100]:
            bm25_pool_100.add(r["d_id"])

    rel_in_bm25_100 = sum(1 for qid, rels in qrels.items()
                          for d in rels
                          if d in {r["d_id"] for r in bm25.get(qid, [])[:100]})
    total_rel = sum(len(rels) for rels in qrels.values())
    rel_in_bm25_10 = sum(1 for qid, rels in qrels.items()
                         for d in rels
                         if d in {r["d_id"] for r in bm25.get(qid, [])[:10]})

    print(f"Relevante Query-Doc-Paare gesamt: {total_rel}")
    print(f"Davon in BM25-Top-10 der jeweiligen Query: {rel_in_bm25_10} ({100*rel_in_bm25_10/total_rel:.1f}%)")
    print(f"Davon in BM25-Top-100 der jeweiligen Query: {rel_in_bm25_100} ({100*rel_in_bm25_100/total_rel:.1f}%)")
    print(f"Nicht in BM25-Top-100: {total_rel - rel_in_bm25_100} ({100*(total_rel-rel_in_bm25_100)/total_rel:.1f}%)")
    print()
    print("Interpretation: Wenn ein Grossteil der Qrels aus BM25-Pools stammt,")
    print("sind Graph-exklusive Treffer systematisch benachteiligt, da sie")
    print("gar nicht als 'relevant' annotiert sein koennen.")

    for mode_name, mode_run in graph_modes.items():
        graph_exclusive_rel = 0
        graph_exclusive_total = 0
        for qid, results in mode_run.items():
            if qid not in qrels:
                continue
            rels = qrels[qid]
            bm25_dids = {r["d_id"] for r in bm25.get(qid, [])[:100]}
            for r in results:
                if r["d_id"] not in bm25_dids:
                    graph_exclusive_total += 1
                    if r["d_id"] in rels:
                        graph_exclusive_rel += 1
        pct = 100 * graph_exclusive_rel / graph_exclusive_total if graph_exclusive_total else 0
        print(f"\n  {mode_name}: {graph_exclusive_total} graph-exklusive Docs in Top-100,")
        print(f"    davon {graph_exclusive_rel} relevant laut Qrels ({pct:.2f}%)")

    bm25_exclusive_rel_pct = []
    for qid, results in bm25.items():
        if qid not in qrels:
            continue
        rels = qrels[qid]
        for r in results[:100]:
            if r["d_id"] in rels:
                bm25_exclusive_rel_pct.append(1)
            else:
                bm25_exclusive_rel_pct.append(0)
    bm25_precision = statistics.mean(bm25_exclusive_rel_pct) if bm25_exclusive_rel_pct else 0
    print(f"\n  BM25-Top-100 Precision (Anteil relevant): {bm25_precision:.4f}")
    print(f"  → Graph-exklusive Docs haben systematisch niedrigere Qrel-Abdeckung,")
    print(f"    weil das Pooling BM25-lastig ist.")


# ── 2. Typ-A/B-Analyse ──────────────────────────────────────────────────

def analyse_type_ab(
    qrels: dict[str, set[str]],
    bm25: dict[str, list[dict]],
    fusion_run: dict[str, list[dict]],
    fusion_name: str,
) -> None:
    _sep(f"2. TYP-A/B-ANALYSE ({fusion_name})")

    type_a_total = type_a_rel = 0
    type_b_total = type_b_rel = 0
    type_b_bm25_ranks: list[int | None] = []

    for qid, results in fusion_run.items():
        if qid not in qrels:
            continue
        rels = qrels[qid]
        bm25_dids = {r["d_id"]: r["rank"] for r in bm25.get(qid, [])[:100]}

        for r in results[:100]:
            did = r["d_id"]
            if did in bm25_dids:
                type_a_total += 1
                if did in rels:
                    type_a_rel += 1
            else:
                type_b_total += 1
                if did in rels:
                    type_b_rel += 1
                bm25_rank = bm25_dids.get(did)
                type_b_bm25_ranks.append(bm25_rank)

    total = type_a_total + type_b_total
    print(f"Top-100 Dokumente gesamt: {total}")
    print(f"  Typ A (auch in BM25-Top-100): {type_a_total} ({100*type_a_total/total:.1f}%)")
    print(f"  Typ B (graph-exklusiv):       {type_b_total} ({100*type_b_total/total:.1f}%)")
    print()

    type_a_prec = type_a_rel / type_a_total if type_a_total else 0
    type_b_prec = type_b_rel / type_b_total if type_b_total else 0
    print(f"Precision:")
    print(f"  Typ A: {type_a_rel}/{type_a_total} = {type_a_prec:.4f}")
    print(f"  Typ B: {type_b_rel}/{type_b_total} = {type_b_prec:.4f}")
    print(f"  Ratio: Typ-A ist {type_a_prec/type_b_prec:.1f}x hoeher (Pooling-Bias)" if type_b_prec > 0 else "")
    print()

    outside_50 = sum(1 for r in type_b_bm25_ranks if r is None or r > 50)
    outside_100 = sum(1 for r in type_b_bm25_ranks if r is None)
    print(f"Typ-B BM25-Position (wo lagen diese Docs bei BM25?):")
    print(f"  Ausserhalb BM25-Top-50:  {outside_50}/{len(type_b_bm25_ranks)} ({100*outside_50/len(type_b_bm25_ranks):.1f}%)")
    print(f"  Ausserhalb BM25-Top-100: {outside_100}/{len(type_b_bm25_ranks)} ({100*outside_100/len(type_b_bm25_ranks):.1f}%)")
    print()
    print("→ Der Graph ist ein echter Kandidatengenerator: Er oeffnet einen")
    print("  Suchraum, den BM25 nicht abdeckt.")


# ── 3. Recall-Ceiling ───────────────────────────────────────────────────

def analyse_recall_ceiling(
    qrels: dict[str, set[str]],
    bm25: dict[str, list[dict]],
    fusion_run: dict[str, list[dict]],
    fusion_name: str,
    bm25_depth: int,
) -> None:
    _sep(f"3. RECALL-CEILING ({fusion_name}, BM25-Tiefe={bm25_depth})")

    if bm25_depth > 100:
        print(f"⚠ BM25-Runs haben nur Top-100. Generiere BM25-Top-{bm25_depth} aus Index...")
        try:
            from legalrag.bm25 import load_or_build
            from legalrag.data import load_queries

            index = load_or_build()
            queries = list(load_queries("dev"))
            deep_bm25: dict[str, set[str]] = {}
            for q in queries:
                ranked = index.search(q.text, top_k=bm25_depth)
                deep_bm25[q.q_id] = {r.case_id for r in ranked}
            print(f"  BM25-Top-{bm25_depth} generiert fuer {len(deep_bm25)} Queries.")
        except Exception as e:
            print(f"  Konnte BM25-Index nicht laden: {e}")
            print(f"  Fallback auf Top-100.")
            bm25_depth = 100
            deep_bm25 = {qid: {r["d_id"] for r in res} for qid, res in bm25.items()}
    else:
        deep_bm25 = {qid: {r["d_id"] for r in res[:bm25_depth]} for qid, res in bm25.items()}

    graph_exclusive_rel_total = 0
    graph_exclusive_not_in_deep = 0

    for qid, results in fusion_run.items():
        if qid not in qrels:
            continue
        rels = qrels[qid]
        bm25_top100 = {r["d_id"] for r in bm25.get(qid, [])[:100]}
        bm25_deep = deep_bm25.get(qid, set())

        for r in results[:100]:
            did = r["d_id"]
            if did in rels and did not in bm25_top100:
                graph_exclusive_rel_total += 1
                if did not in bm25_deep:
                    graph_exclusive_not_in_deep += 1

    pct = 100 * graph_exclusive_not_in_deep / graph_exclusive_rel_total if graph_exclusive_rel_total else 0
    print(f"\nGraph-exklusive relevante Docs: {graph_exclusive_rel_total}")
    print(f"Davon nicht in BM25-Top-{bm25_depth}: {graph_exclusive_not_in_deep} ({pct:.1f}%)")
    print()
    print(f"→ {pct:.0f}% der graph-exklusiven Treffer sind selbst mit BM25-Top-{bm25_depth}")
    print(f"  unerreichbar. Das belegt eine fundamentale lexikalische Grenze.")


# ── 4. Fusion vs. Augmentation ──────────────────────────────────────────

def analyse_fusion_displacement(
    qrels: dict[str, set[str]],
    bm25: dict[str, list[dict]],
    fusion_run: dict[str, list[dict]],
    fusion_name: str,
) -> None:
    _sep(f"4. FUSION-DISPLACEMENT ({fusion_name})")

    displaced_relevant = 0
    promoted_irrelevant = 0
    total_queries = 0
    bm25_wins = fusion_wins = ties = 0

    for qid in set(qrels) & set(bm25) & set(fusion_run):
        rels = qrels[qid]
        b_res = bm25[qid][:10]
        f_res = fusion_run[qid][:10]

        b_dids = {r["d_id"] for r in b_res}
        f_dids = {r["d_id"] for r in f_res}

        lost = b_dids - f_dids
        gained = f_dids - b_dids

        displaced_relevant += sum(1 for d in lost if d in rels)
        promoted_irrelevant += sum(1 for d in gained if d not in rels)

        b_rr = rr(b_res, rels)
        f_rr = rr(f_res, rels)
        if b_rr > f_rr:
            bm25_wins += 1
        elif f_rr > b_rr:
            fusion_wins += 1
        else:
            ties += 1
        total_queries += 1

    print(f"Top-10 Vergleich BM25 vs. {fusion_name} ({total_queries} Queries):")
    print(f"  BM25 besser (RR): {bm25_wins} ({100*bm25_wins/total_queries:.1f}%)")
    print(f"  {fusion_name} besser: {fusion_wins} ({100*fusion_wins/total_queries:.1f}%)")
    print(f"  Gleich: {ties} ({100*ties/total_queries:.1f}%)")
    print()
    print(f"Displacement-Bilanz (Top-10):")
    print(f"  Relevante Docs aus BM25-Top-10 verdraengt: {displaced_relevant}")
    print(f"  Irrelevante Docs in Fusion-Top-10 neu:     {promoted_irrelevant}")
    print()

    r10_bm25 = statistics.mean([recall_at_k(bm25[qid], qrels[qid], 10)
                                for qid in set(qrels) & set(bm25)])
    r10_fus = statistics.mean([recall_at_k(fusion_run[qid], qrels[qid], 10)
                               for qid in set(qrels) & set(fusion_run)])
    r50_bm25 = statistics.mean([recall_at_k(bm25[qid], qrels[qid], 50)
                                for qid in set(qrels) & set(bm25)])
    r50_fus = statistics.mean([recall_at_k(fusion_run[qid], qrels[qid], 50)
                               for qid in set(qrels) & set(fusion_run)])
    r100_bm25 = statistics.mean([recall_at_k(bm25[qid], qrels[qid], 100)
                                 for qid in set(qrels) & set(bm25)])
    r100_fus = statistics.mean([recall_at_k(fusion_run[qid], qrels[qid], 100)
                                for qid in set(qrels) & set(fusion_run)])

    print(f"Recall-Vergleich:")
    print(f"  R@10:  BM25={r10_bm25:.4f}  {fusion_name}={r10_fus:.4f}  (Δ={r10_fus-r10_bm25:+.4f})")
    print(f"  R@50:  BM25={r50_bm25:.4f}  {fusion_name}={r50_fus:.4f}  (Δ={r50_fus-r50_bm25:+.4f})")
    print(f"  R@100: BM25={r100_bm25:.4f}  {fusion_name}={r100_fus:.4f}  (Δ={r100_fus-r100_bm25:+.4f})")
    print()
    print("→ Fusion verdraengt gute BM25-Treffer aus den Top-10, bringt aber")
    print("  Recall-Breite ab Top-50. Design-Implikation: Graph-Ergebnisse")
    print("  als separate Ergaenzung statt als gleichgewichtete RRF-Fusion.")


# ── 5. Matthäus-Effekt ──────────────────────────────────────────────────

def analyse_matthew_effect(
    qrels: dict[str, set[str]],
    bm25: dict[str, list[dict]],
    fusion_run: dict[str, list[dict]],
    fusion_name: str,
) -> None:
    _sep(f"5. MATTHAEUS-EFFEKT & PRECISION-ASYMMETRIE ({fusion_name})")

    buckets = {
        "BM25 RR=1.0 (perfekt)": (1.0, 1.01),
        "BM25 RR in [0.5, 1.0)": (0.5, 1.0),
        "BM25 RR in [0.1, 0.5)": (0.1, 0.5),
        "BM25 RR in (0, 0.1)":   (0.001, 0.1),
        "BM25 RR = 0 (miss)":    (0.0, 0.001),
    }

    bucket_data: dict[str, dict] = {}
    for name, (lo, hi) in buckets.items():
        bucket_data[name] = {"n": 0, "bm25_rrs": [], "fusion_rrs": [], "deltas": []}

    for qid in set(qrels) & set(bm25) & set(fusion_run):
        rels = qrels[qid]
        b_rr = rr(bm25[qid], rels)
        f_rr = rr(fusion_run[qid], rels)
        for name, (lo, hi) in buckets.items():
            if lo <= b_rr < hi:
                bd = bucket_data[name]
                bd["n"] += 1
                bd["bm25_rrs"].append(b_rr)
                bd["fusion_rrs"].append(f_rr)
                bd["deltas"].append(f_rr - b_rr)
                break

    print(f"{'BM25-Bucket':<30s}  {'N':>5s}  {'Mean BM25 RR':>13s}  {'Mean Fus. RR':>13s}  {'Mean Δ RR':>10s}  {'Win%':>6s}  {'Loss%':>6s}")
    print("-" * 95)
    for name in buckets:
        bd = bucket_data[name]
        if bd["n"] == 0:
            continue
        mean_b = statistics.mean(bd["bm25_rrs"])
        mean_f = statistics.mean(bd["fusion_rrs"])
        mean_d = statistics.mean(bd["deltas"])
        win_pct = 100 * sum(1 for d in bd["deltas"] if d > 0) / bd["n"]
        loss_pct = 100 * sum(1 for d in bd["deltas"] if d < 0) / bd["n"]
        print(f"  {name:<28s}  {bd['n']:>5d}  {mean_b:>13.4f}  {mean_f:>13.4f}  {mean_d:>+10.4f}  {win_pct:>5.1f}%  {loss_pct:>5.1f}%")

    print()
    print("→ Matthaeus-Effekt: Wo BM25 bereits stark ist (RR ≥ 0.5), schadet")
    print("  die Fusion tendenziell (Verlust durch Displacement). Wo BM25")
    print("  versagt (RR = 0), kann der Graph helfen — aber genau dort")
    print("  greift der Pooling-Bias, sodass die Gewinne nicht in den Qrels sichtbar werden.")


# ── main ─────────────────────────────────────────────────────────────────

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    p.add_argument("--bm25-depth", type=int, default=100,
                   help="BM25-Tiefe fuer Recall-Ceiling (100 = nur gespeicherte Runs, "
                        ">100 = live aus BM25-Index)")
    p.add_argument("--fusion-mode", default="lr3_full",
                   help="Fusion-Modus fuer Typ-A/B, Displacement, Matthew")
    args = p.parse_args()

    qrels = load_qrels(args.split)
    bm25 = load_run(args.split, "bm25")

    modes_to_load = {"lr3_full", "lr3_replica", "lr3_adaptive", "augmented",
                     "graph_passage", args.fusion_mode}
    runs: dict[str, dict[str, list[dict]]] = {}
    for mode in modes_to_load:
        path = RUNS / f"{args.split}_{mode}.jsonl"
        if path.exists():
            runs[mode] = load_run(args.split, mode)

    print(f"Split: {args.split}  |  Queries: {len(qrels)}  |  Rel. Paare: {sum(len(v) for v in qrels.values())}")
    print(f"Geladene Runs: {', '.join(sorted(runs.keys()))}")

    # 1. Pooling-Bias
    analyse_pooling_bias(qrels, bm25, runs)

    # 2. Typ-A/B
    fusion_mode = args.fusion_mode
    if fusion_mode in runs:
        analyse_type_ab(qrels, bm25, runs[fusion_mode], fusion_mode)

    # 3. Recall-Ceiling
    if fusion_mode in runs:
        analyse_recall_ceiling(qrels, bm25, runs[fusion_mode], fusion_mode, args.bm25_depth)

    # 4. Fusion-Displacement
    for mode in ["lr3_replica", "lr3_full", "lr3_adaptive"]:
        if mode in runs:
            analyse_fusion_displacement(qrels, bm25, runs[mode], mode)

    # 5. Matthäus-Effekt
    if fusion_mode in runs:
        analyse_matthew_effect(qrels, bm25, runs[fusion_mode], fusion_mode)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
