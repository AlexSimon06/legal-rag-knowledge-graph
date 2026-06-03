"""Interaktiver Inspektor fuer lr3_adaptive Graph-Wins.

Zeigt fuer jede Query detailliert:
  - BM25 vs. Adaptive Top-10 nebeneinander
  - Alpha, Gap, RR-Delta
  - Relevante Docs hervorgehoben
  - Welche Docs der Graph hinzugefuegt/verdraengt hat
  - Passage-Snippets (aus collection.tsv)

Subcommands:

  wins   — Top-N Queries, bei denen adaptive > bm25 (nach Δ RR)
  losses — Top-N Queries, bei denen adaptive < bm25
  query  — Einzelne Query per --qid inspizieren
  json   — JSON-Dump der Top-N Wins mit allen Details

Usage:
    python scripts/inspect_adaptive_wins.py wins --n 10
    python scripts/inspect_adaptive_wins.py losses --n 5
    python scripts/inspect_adaptive_wins.py query --qid 118070
    python scripts/inspect_adaptive_wins.py json --n 30 --out adaptive_wins.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"
QUERIES_DIR = ROOT / "data/queries"
REFMAP = ROOT / "data/refmap.tsv"
COLLECTION = ROOT / "data/collection.tsv"

GAP_K = 5
MAX_GAP = 8.0


def _load_qrels(split: str) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                m[p[0]].add(p[1])
    return dict(m)


def _load_queries(split: str) -> dict[str, str]:
    m: dict[str, str] = {}
    with (QUERIES_DIR / f"queries.{split}.tsv").open() as f:
        for ln in f:
            p = ln.strip().split("\t", 1)
            if len(p) == 2:
                m[p[0]] = p[1]
    return m


def _load_refmap() -> dict[str, tuple[str, str]]:
    m: dict[str, tuple[str, str]] = {}
    with REFMAP.open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 3:
                m[p[0]] = (p[1], p[2])
    return m


def _load_run(split: str, mode: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with (RUNS / f"{split}_{mode}.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            out[r["q_id"]] = r["results"]
    return out


def _load_snippets(needed: set[str], max_len: int = 300) -> dict[str, str]:
    if not needed:
        return {}
    out: dict[str, str] = {}
    with COLLECTION.open() as f:
        for ln in f:
            tab = ln.find("\t")
            if tab <= 0:
                continue
            did = ln[:tab]
            if did in needed and did not in out:
                out[did] = ln[tab + 1:].rstrip()[:max_len]
                if len(out) == len(needed):
                    break
    return out


def _rr(results: list[dict], rels: set[str]) -> float:
    for r in results:
        if r["d_id"] in rels:
            return 1.0 / r["rank"]
    return 0.0


def _alpha(bm25_results: list[dict]) -> tuple[float, float]:
    scores = [r["channels"]["bm25_score"] for r in bm25_results[:GAP_K]
              if r["channels"].get("bm25_score") is not None]
    if len(scores) < 2:
        return 1.0, 0.0
    gap = scores[0] - scores[-1]
    return max(0.0, min(1.0, 1.0 - gap / MAX_GAP)), gap


def _channel_str(ch: dict) -> str:
    parts = []
    if ch.get("bm25_rank") is not None:
        parts.append(f"bm25={ch['bm25_rank']}")
    if ch.get("graph_passage_rank") is not None:
        parts.append(f"passage={ch['graph_passage_rank']}")
    if ch.get("graph_concept_agg_rank") is not None:
        parts.append(f"concept_agg={ch['graph_concept_agg_rank']}")
    if ch.get("graph_rank") is not None:
        parts.append(f"graph={ch['graph_rank']}")
    if ch.get("graph_emb_rank") is not None:
        parts.append(f"graph_emb={ch['graph_emb_rank']}")
    return "  ".join(parts) if parts else "—"


def _build_rows(split: str):
    qrels = _load_qrels(split)
    queries = _load_queries(split)
    refmap = _load_refmap()
    bm25 = _load_run(split, "bm25")
    adaptive = _load_run(split, "lr3_adaptive")

    rows = []
    for qid in sorted(set(qrels) & set(bm25) & set(adaptive)):
        rels = qrels[qid]
        b_res, a_res = bm25[qid], adaptive[qid]
        b_rr = _rr(b_res, rels)
        a_rr = _rr(a_res, rels)
        alpha, gap = _alpha(b_res)
        rows.append({
            "qid": qid,
            "alpha": alpha,
            "gap": gap,
            "b_rr": b_rr,
            "a_rr": a_rr,
            "delta": a_rr - b_rr,
            "n_rel": len(rels),
            "query": queries.get(qid, ""),
            "rels": rels,
            "b_res": b_res,
            "a_res": a_res,
            "refmap": refmap,
        })
    return rows


def _print_query_detail(r: dict, snippets: dict[str, str]) -> None:
    qid = r["qid"]
    rels = r["rels"]
    b_res, a_res = r["b_res"], r["a_res"]
    refmap = r["refmap"]

    print(f"\n{'='*110}")
    print(f"q_id={qid}   alpha={r['alpha']:.2f} (gap={r['gap']:.1f})   "
          f"RR: bm25={r['b_rr']:.3f}  adaptive={r['a_rr']:.3f}  (Δ={r['delta']:+.3f})   "
          f"n_rel={r['n_rel']}")
    print(f"{'='*110}")
    print(f"\nQuery:\n  {r['query'][:500]}\n")

    # Relevante Docs
    print(f"Relevante Docs laut Qrels: {sorted(rels)}")
    for did in sorted(rels):
        slug, az = refmap.get(did, ("?", "?"))
        snip = snippets.get(did, "")
        print(f"  {did}  {slug}  ({az})")
        if snip:
            print(f"    Snippet: {snip[:200]}")

    # Side-by-side Top-10
    b_top10 = b_res[:10]
    a_top10 = a_res[:10]
    b_set = {r["d_id"] for r in b_top10}
    a_set = {r["d_id"] for r in a_top10}

    print(f"\n{'BM25 Top-10':<55s} | {'Adaptive Top-10'}")
    print(f"{'-'*55}-+-{'-'*55}")
    for i in range(10):
        # BM25 side
        if i < len(b_top10):
            bd = b_top10[i]
            b_did = bd["d_id"]
            b_mark = " ★" if b_did in rels else ""
            b_str = f"  {bd['rank']:>2d}. {b_did:<8s} score={bd['score']:.4f}{b_mark}"
        else:
            b_str = ""
        # Adaptive side
        if i < len(a_top10):
            ad = a_top10[i]
            a_did = ad["d_id"]
            a_mark = " ★" if a_did in rels else ""
            a_new = " [NEU]" if a_did not in b_set else ""
            ch = _channel_str(ad.get("channels", {}))
            a_str = f"{ad['rank']:>2d}. {a_did:<8s} score={ad['score']:.4f}{a_mark}{a_new}  ({ch})"
        else:
            a_str = ""
        print(f"{b_str:<55s} | {a_str}")

    # Neue Docs in adaptive Top-10
    new_in_adaptive = a_set - b_set
    lost_from_bm25 = b_set - a_set
    if new_in_adaptive:
        print(f"\n  Neu in Adaptive-Top10 (nicht in BM25-Top10): {sorted(new_in_adaptive)}")
        for did in sorted(new_in_adaptive):
            slug, az = refmap.get(did, ("?", "?"))
            rel_mark = " ★ RELEVANT" if did in rels else ""
            print(f"    {did}  {slug}  ({az}){rel_mark}")
    if lost_from_bm25:
        print(f"  Verdraengt aus BM25-Top10: {sorted(lost_from_bm25)}")
        for did in sorted(lost_from_bm25):
            rel_mark = " ★ RELEVANT" if did in rels else ""
            print(f"    {did}{rel_mark}")


def cmd_wins(args: argparse.Namespace) -> int:
    rows = _build_rows(args.split)
    active = [r for r in rows if r["alpha"] > 0 and r["delta"] > 0]
    active.sort(key=lambda r: r["delta"], reverse=True)
    active = active[:args.n]

    needed = set()
    for r in active:
        needed |= r["rels"]
    snippets = _load_snippets(needed)

    print(f"Top {len(active)} Adaptive-Wins (alpha > 0, Δ RR > 0)\n")
    for r in active:
        _print_query_detail(r, snippets)
    return 0


def cmd_losses(args: argparse.Namespace) -> int:
    rows = _build_rows(args.split)
    active = [r for r in rows if r["alpha"] > 0 and r["delta"] < 0]
    active.sort(key=lambda r: r["delta"])
    active = active[:args.n]

    needed = set()
    for r in active:
        needed |= r["rels"]
    snippets = _load_snippets(needed)

    print(f"Top {len(active)} Adaptive-Losses (alpha > 0, Δ RR < 0)\n")
    for r in active:
        _print_query_detail(r, snippets)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    rows = _build_rows(args.split)
    hit = next((r for r in rows if r["qid"] == args.qid), None)
    if not hit:
        print(f"Query {args.qid} nicht gefunden.", file=sys.stderr)
        return 1
    snippets = _load_snippets(hit["rels"])
    _print_query_detail(hit, snippets)
    return 0


def cmd_json(args: argparse.Namespace) -> int:
    rows = _build_rows(args.split)
    active = [r for r in rows if r["alpha"] > 0 and r["delta"] > 0]
    active.sort(key=lambda r: r["delta"], reverse=True)
    active = active[:args.n]

    needed = set()
    for r in active:
        needed |= r["rels"]
    snippets = _load_snippets(needed)

    out = []
    for rank, r in enumerate(active, 1):
        refmap = r["refmap"]
        b_top10 = [{"d_id": x["d_id"], "rank": x["rank"], "score": round(x["score"], 4),
                     "relevant": x["d_id"] in r["rels"]} for x in r["b_res"][:10]]
        a_top10 = [{"d_id": x["d_id"], "rank": x["rank"], "score": round(x["score"], 4),
                     "relevant": x["d_id"] in r["rels"],
                     "channels": x.get("channels", {})} for x in r["a_res"][:10]]
        rel_docs = []
        for did in sorted(r["rels"]):
            slug, az = refmap.get(did, ("?", "?"))
            b_map = {x["d_id"]: x for x in r["b_res"]}
            a_map = {x["d_id"]: x for x in r["a_res"]}
            rel_docs.append({
                "d_id": did, "case_slug": slug, "aktenzeichen": az,
                "bm25_rank": b_map[did]["rank"] if did in b_map else None,
                "adaptive_rank": a_map[did]["rank"] if did in a_map else None,
                "channels": a_map[did].get("channels") if did in a_map else None,
                "snippet": snippets.get(did, ""),
            })
        out.append({
            "rank": rank,
            "q_id": r["qid"],
            "query": r["query"],
            "alpha": round(r["alpha"], 3),
            "gap": round(r["gap"], 2),
            "bm25_rr": round(r["b_rr"], 4),
            "adaptive_rr": round(r["a_rr"], 4),
            "delta_rr": round(r["delta"], 4),
            "n_rel": r["n_rel"],
            "bm25_top10": b_top10,
            "adaptive_top10": a_top10,
            "relevant_docs": rel_docs,
        })

    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON ({len(out)} Wins) -> {dst}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_w = sub.add_parser("wins", help="Top-N Wins")
    p_w.add_argument("--n", type=int, default=10)
    p_w.set_defaults(func=cmd_wins)

    p_l = sub.add_parser("losses", help="Top-N Losses")
    p_l.add_argument("--n", type=int, default=5)
    p_l.set_defaults(func=cmd_losses)

    p_q = sub.add_parser("query", help="Einzelne Query inspizieren")
    p_q.add_argument("--qid", type=str, required=True)
    p_q.set_defaults(func=cmd_query)

    p_j = sub.add_parser("json", help="JSON-Dump der Top-N Wins")
    p_j.add_argument("--n", type=int, default=30)
    p_j.add_argument("--out", type=str, default="data/processed/evaluation/adaptive_wins_detail.json")
    p_j.set_defaults(func=cmd_json)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
