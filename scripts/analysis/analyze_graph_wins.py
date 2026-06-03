"""Per-Query-Vergleich zweier Retrieval-Modes (default: bm25 vs. lr3_full).

Findet die Queries, bei denen der Graph-gestuetzte Mode echt besser ist,
und zeigt ueber welchen Graph-Kanal (graph / graph_emb / graph_passage /
graph_concept_agg) die zusaetzlichen relevanten Docs reingekommen sind.

Ausgaben:

- Summary-Print auf stdout (Anzahl Wins/Ties/Losses, Delta-Histogramm).
- Detail-TSV unter --out-tsv (default: data/processed/evaluation/graph_wins_<split>.tsv).
- Optional --dump-top N mit den N groessten Wins inkl. Kanal-Attribution.

Usage:

    python scripts/analyze_graph_wins.py \
        --split dev \
        --base bm25 \
        --candidate lr3_full \
        --metric rr \
        --dump-top 20

Metriken pro Query:
    rr           = 1 / rank(erstes relevantes Doc)  (MRR-Baustein)
    recall_at_10 = |relevant ∩ top10| / |relevant|
    recall_at_50 = |relevant ∩ top50| / |relevant|
    hit_at_10    = 1 falls min. 1 relevantes Doc in top10, sonst 0

"Win" = candidate_metric > base_metric (fuer die gewaehlte --metric).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "processed" / "retrieval_runs"
QRELS_DIR = ROOT / "data" / "qrels"
QUERIES_DIR = ROOT / "data" / "queries"
EVAL_DIR = ROOT / "data" / "processed" / "evaluation"

GRAPH_CHANNELS = (
    "graph_rank",
    "graph_emb_rank",
    "graph_passage_rank",
    "graph_concept_agg_rank",
)


def _load_qrels(split: str) -> dict[str, set[str]]:
    p = QRELS_DIR / f"qrels.{split}.tsv"
    out: dict[str, set[str]] = defaultdict(set)
    with p.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            qid, did = parts[0], parts[1]
            out[qid].add(did)
    return dict(out)


def _load_queries(split: str) -> dict[str, str]:
    p = QUERIES_DIR / f"queries.{split}.tsv"
    out: dict[str, str] = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def _load_run(split: str, mode: str) -> dict[str, list[dict]]:
    p = RUNS / f"{split}_{mode}.jsonl"
    out: dict[str, list[dict]] = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec["q_id"]] = rec.get("results", [])
    return out


def _metrics(results: list[dict], rels: set[str]) -> dict:
    ranks_of_rel = [r["rank"] for r in results if r["d_id"] in rels]
    top10 = {r["d_id"] for r in results[:10]}
    top50 = {r["d_id"] for r in results[:50]}
    top100 = {r["d_id"] for r in results[:100]}
    n_rel = max(len(rels), 1)
    return {
        "rr": 1.0 / min(ranks_of_rel) if ranks_of_rel else 0.0,
        "recall_at_10": len(top10 & rels) / n_rel,
        "recall_at_50": len(top50 & rels) / n_rel,
        "recall_at_100": len(top100 & rels) / n_rel,
        "hit_at_10": 1 if (top10 & rels) else 0,
        "n_rel": len(rels),
    }


def _graph_channel_for(doc: dict) -> str | None:
    """Kanal, ueber den ein Doc in die Fusion kam (der mit bester, also kleinster Rank)."""
    ch = doc.get("channels", {})
    best = None
    best_rank = None
    for name in GRAPH_CHANNELS:
        r = ch.get(name)
        if r is None:
            continue
        if best_rank is None or r < best_rank:
            best_rank = r
            best = name
    return best


def analyze(
    split: str,
    base: str,
    cand: str,
    metric: str,
    dump_top: int,
    out_tsv: Path,
) -> int:
    qrels = _load_qrels(split)
    queries = _load_queries(split)
    base_run = _load_run(split, base)
    cand_run = _load_run(split, cand)

    common_qids = sorted(
        set(qrels.keys()) & set(base_run.keys()) & set(cand_run.keys())
    )
    if not common_qids:
        print("Keine ueberlappenden Queries zwischen qrels, base- und candidate-Runs.",
              file=sys.stderr)
        return 1
    print(f"Analysiere {len(common_qids)} Queries ({split}): {base} vs. {cand}")

    rows: list[dict] = []
    for qid in common_qids:
        rels = qrels[qid]
        b_res = base_run[qid]
        c_res = cand_run[qid]
        b = _metrics(b_res, rels)
        c = _metrics(c_res, rels)

        b_top10 = {r["d_id"] for r in b_res[:10]}
        c_top10 = {r["d_id"] for r in c_res[:10]}
        newly_rel_in_cand_top10 = (c_top10 & rels) - b_top10
        docmap_c = {r["d_id"]: r for r in c_res}
        attribution = Counter()
        for did in newly_rel_in_cand_top10:
            ch = _graph_channel_for(docmap_c[did])
            attribution[ch or "bm25_only"] += 1

        rows.append({
            "q_id": qid,
            "n_rel": b["n_rel"],
            f"{base}_rr": b["rr"],
            f"{cand}_rr": c["rr"],
            f"{base}_r10": b["recall_at_10"],
            f"{cand}_r10": c["recall_at_10"],
            f"{base}_r50": b["recall_at_50"],
            f"{cand}_r50": c["recall_at_50"],
            f"{base}_hit10": b["hit_at_10"],
            f"{cand}_hit10": c["hit_at_10"],
            "delta_rr": c["rr"] - b["rr"],
            "delta_r10": c["recall_at_10"] - b["recall_at_10"],
            "delta_r50": c["recall_at_50"] - b["recall_at_50"],
            "new_rel_in_cand_top10": sorted(newly_rel_in_cand_top10),
            "attribution_top10": dict(attribution),
            "query": queries.get(qid, ""),
        })

    metric_key = f"delta_{metric}"
    if metric_key not in rows[0]:
        print(f"Unbekannte --metric {metric!r}. Erlaubt: rr, r10, r50",
              file=sys.stderr)
        return 2

    rows.sort(key=lambda r: r[metric_key], reverse=True)
    wins = sum(1 for r in rows if r[metric_key] > 0)
    losses = sum(1 for r in rows if r[metric_key] < 0)
    ties = len(rows) - wins - losses

    print()
    print(f"== Zusammenfassung ({metric_key}) ==")
    print(f"  Wins    ({cand} > {base}): {wins}  ({wins/len(rows)*100:.1f}%)")
    print(f"  Ties    ({cand} = {base}): {ties}  ({ties/len(rows)*100:.1f}%)")
    print(f"  Losses  ({cand} < {base}): {losses}  ({losses/len(rows)*100:.1f}%)")
    mean_delta = sum(r[metric_key] for r in rows) / len(rows)
    print(f"  Mean Delta: {mean_delta:+.4f}")

    all_attr: Counter = Counter()
    for r in rows:
        if r[metric_key] > 0:
            for k, v in r["attribution_top10"].items():
                all_attr[k] += v
    if all_attr:
        print()
        print(f"== Channel-Attribution bei Wins (neue relevante Docs in {cand}-top10, nicht in {base}-top10) ==")
        total = sum(all_attr.values())
        for k, v in all_attr.most_common():
            print(f"  {k:<28s} {v:>5d}  ({v/total*100:.1f}%)")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8") as f:
        cols = [
            "q_id", "n_rel",
            f"{base}_rr", f"{cand}_rr", "delta_rr",
            f"{base}_r10", f"{cand}_r10", "delta_r10",
            f"{base}_r50", f"{cand}_r50", "delta_r50",
            f"{base}_hit10", f"{cand}_hit10",
            "attribution_top10", "new_rel_in_cand_top10", "query",
        ]
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join([
                r["q_id"],
                str(r["n_rel"]),
                f"{r[f'{base}_rr']:.4f}", f"{r[f'{cand}_rr']:.4f}", f"{r['delta_rr']:+.4f}",
                f"{r[f'{base}_r10']:.4f}", f"{r[f'{cand}_r10']:.4f}", f"{r['delta_r10']:+.4f}",
                f"{r[f'{base}_r50']:.4f}", f"{r[f'{cand}_r50']:.4f}", f"{r['delta_r50']:+.4f}",
                str(r[f"{base}_hit10"]), str(r[f"{cand}_hit10"]),
                json.dumps(r["attribution_top10"], ensure_ascii=False),
                ",".join(r["new_rel_in_cand_top10"]),
                r["query"].replace("\t", " ").replace("\n", " "),
            ]) + "\n")
    print(f"\nTSV -> {out_tsv}")

    if dump_top > 0:
        print()
        print(f"== Top {dump_top} Graph-Wins (nach {metric_key}) ==")
        for i, r in enumerate(rows[:dump_top], 1):
            if r[metric_key] <= 0:
                break
            print(
                f"\n#{i}  q_id={r['q_id']}  Δ{metric}={r[metric_key]:+.4f}  "
                f"{base}={r[f'{base}_' + metric]:.4f} -> {cand}={r[f'{cand}_' + metric]:.4f}  "
                f"(n_rel={r['n_rel']})"
            )
            print(f"     Query: {r['query'][:220]}")
            if r["new_rel_in_cand_top10"]:
                print(f"     Neue rel. Docs in {cand}-top10 (nicht in {base}-top10): "
                      f"{', '.join(r['new_rel_in_cand_top10'])}")
                print(f"     Attribution: {r['attribution_top10']}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    p.add_argument("--base", default="bm25", help="Baseline-Mode (default bm25)")
    p.add_argument("--candidate", default="lr3_full", help="Graph-gestuetzter Mode (default lr3_full)")
    p.add_argument("--metric", default="rr", choices=["rr", "r10", "r50"],
                   help="Metrik fuer Win/Loss-Bewertung (default rr)")
    p.add_argument("--dump-top", type=int, default=20, help="Top-N Wins detailliert auf stdout")
    p.add_argument("--out-tsv", type=str, default=None,
                   help="Zielpfad fuer TSV (default data/processed/evaluation/graph_wins_<split>.tsv)")
    args = p.parse_args()

    out_tsv = Path(args.out_tsv) if args.out_tsv else EVAL_DIR / f"graph_wins_{args.split}.tsv"
    return analyze(
        split=args.split,
        base=args.base,
        cand=args.candidate,
        metric=args.metric,
        dump_top=args.dump_top,
        out_tsv=out_tsv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
