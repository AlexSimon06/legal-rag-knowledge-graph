"""Detaillierte Graph-Win-Analyse: JSON-Dump + optionale Visualisierung.

Vergleicht zwei Retrieval-Modes (default: bm25 vs. lr3_full) Query-fuer-Query
und gibt einen angereicherten JSON-Bericht plus einen 3-Panel-Plot aus:

  (A) Delta-RR-Histogramm ueber alle Queries
  (B) Promotion-Scatter: BM25-Rank vs. Candidate-Rank jedes relevanten Dokuments
  (C) Channel-Attribution bei Wins (welcher Graph-Kanal brachte neue rel. Docs
      in die Candidate-Top10?)

JSON-Schema:

{
  "split", "base", "candidate", "metric",
  "summary": {
    "n_queries", "n_wins", "n_ties", "n_losses",
    "mean_delta_rr", "channel_attribution_in_wins"
  },
  "top_wins": [
    {
      "rank", "q_id", "query", "n_rel",
      "bm25_rr", "lr3_full_rr", "delta_rr",
      "relevant_docs": [
        {"d_id", "case_slug", "az",
         "bm25_rank", "lr3_full_rank", "channels", "snippet"}
      ]
    }, ...
  ]
}

Usage:

    python scripts/graph_wins_detail.py \
        --split dev --base bm25 --candidate lr3_full \
        --top 30 --metric rr \
        --out-json data/processed/evaluation/graph_wins_dev.json \
        --out-png  data/processed/evaluation/graph_wins_dev.png
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"
QUERIES_DIR = ROOT / "data/queries"
REFMAP = ROOT / "data/refmap.tsv"
COLLECTION = ROOT / "data/collection.tsv"
EVAL_DIR = ROOT / "data/processed/evaluation"

GRAPH_CHANNELS = (
    "graph_rank",
    "graph_emb_rank",
    "graph_passage_rank",
    "graph_concept_agg_rank",
)


def _load_qrels(split: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open(encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]].add(parts[1])
    return dict(out)


def _load_queries(split: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with (QUERIES_DIR / f"queries.{split}.tsv").open(encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def _load_refmap() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    with REFMAP.open(encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 3:
                out[parts[0]] = (parts[1], parts[2])
    return out


def _load_run(split: str, mode: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with (RUNS / f"{split}_{mode}.jsonl").open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            out[rec["q_id"]] = rec.get("results", [])
    return out


def _load_snippets(needed: set[str], max_len: int = 320) -> dict[str, str]:
    """Liest nur die benoetigten d_ids aus collection.tsv und kuerzt auf max_len."""
    if not needed:
        return {}
    out: dict[str, str] = {}
    with COLLECTION.open(encoding="utf-8") as f:
        for ln in f:
            tab = ln.find("\t")
            if tab <= 0:
                continue
            did = ln[:tab]
            if did not in needed or did in out:
                continue
            text = ln[tab + 1:].rstrip("\n")
            out[did] = text[:max_len]
            if len(out) == len(needed):
                break
    return out


def _rr(results: list[dict], rels: set[str]) -> tuple[float, int | None]:
    """Return (RR, rank_of_first_relevant | None)."""
    for r in results:
        if r["d_id"] in rels:
            return 1.0 / r["rank"], r["rank"]
    return 0.0, None


def _recall_at(results: list[dict], rels: set[str], k: int) -> float:
    if not rels:
        return 0.0
    topk = {r["d_id"] for r in results[:k]}
    return len(topk & rels) / len(rels)


def _best_graph_channel(doc: dict) -> str | None:
    ch = doc.get("channels", {})
    best, best_rank = None, None
    for name in GRAPH_CHANNELS:
        r = ch.get(name)
        if r is None:
            continue
        if best_rank is None or r < best_rank:
            best, best_rank = name, r
    return best


def build_report(
    split: str,
    base: str,
    cand: str,
    top_n: int,
) -> dict:
    qrels = _load_qrels(split)
    queries = _load_queries(split)
    refmap = _load_refmap()
    base_run = _load_run(split, base)
    cand_run = _load_run(split, cand)

    qids = sorted(set(qrels) & set(base_run) & set(cand_run))
    if not qids:
        raise SystemExit("Keine gemeinsamen Queries zwischen qrels/runs.")

    per_query: list[dict] = []
    channel_attr_wins: Counter = Counter()
    promotion_points: list[tuple[int, int]] = []

    for qid in qids:
        rels = qrels[qid]
        b_res, c_res = base_run[qid], cand_run[qid]
        b_rr, b_rank = _rr(b_res, rels)
        c_rr, c_rank = _rr(c_res, rels)
        b_map = {r["d_id"]: r for r in b_res}
        c_map = {r["d_id"]: r for r in c_res}
        delta = c_rr - b_rr

        for did in rels & (set(b_map) | set(c_map)):
            br = b_map[did]["rank"] if did in b_map else None
            cr = c_map[did]["rank"] if did in c_map else None
            if br is not None and cr is not None:
                promotion_points.append((br, cr))

        if delta > 0:
            b_top10 = {r["d_id"] for r in b_res[:10]}
            c_top10 = {r["d_id"] for r in c_res[:10]}
            new_rel = (c_top10 & rels) - b_top10
            for did in new_rel:
                channel_attr_wins[_best_graph_channel(c_map[did]) or "bm25_only"] += 1

        per_query.append({
            "q_id": qid,
            "n_rel": len(rels),
            "delta_rr": delta,
            "base_rr": b_rr,
            "cand_rr": c_rr,
            "base_first_rank": b_rank,
            "cand_first_rank": c_rank,
        })

    wins = [r for r in per_query if r["delta_rr"] > 0]
    losses = [r for r in per_query if r["delta_rr"] < 0]
    ties = [r for r in per_query if r["delta_rr"] == 0]
    wins.sort(key=lambda r: r["delta_rr"], reverse=True)

    top_win_qids = [w["q_id"] for w in wins[:top_n]]
    needed_dids: set[str] = set()
    for qid in top_win_qids:
        needed_dids |= qrels[qid]
    snippets = _load_snippets(needed_dids)

    top_wins_detail: list[dict] = []
    for i, w in enumerate(wins[:top_n], 1):
        qid = w["q_id"]
        rels = qrels[qid]
        b_map = {r["d_id"]: r for r in base_run[qid]}
        c_map = {r["d_id"]: r for r in cand_run[qid]}
        rel_docs_detail = []
        for did in sorted(rels):
            slug, az = refmap.get(did, ("?", "?"))
            b_rec, c_rec = b_map.get(did), c_map.get(did)
            rel_docs_detail.append({
                "d_id": did,
                "case_slug": slug,
                "aktenzeichen": az,
                "base_rank": b_rec["rank"] if b_rec else None,
                "cand_rank": c_rec["rank"] if c_rec else None,
                "channels": c_rec.get("channels") if c_rec else None,
                "snippet": snippets.get(did, ""),
            })
        top_wins_detail.append({
            "rank": i,
            "q_id": qid,
            "query": queries.get(qid, ""),
            "n_rel": w["n_rel"],
            "base_rr": round(w["base_rr"], 4),
            "cand_rr": round(w["cand_rr"], 4),
            "delta_rr": round(w["delta_rr"], 4),
            "base_first_rank": w["base_first_rank"],
            "cand_first_rank": w["cand_first_rank"],
            "relevant_docs": rel_docs_detail,
        })

    mean_delta = sum(r["delta_rr"] for r in per_query) / len(per_query)

    report = {
        "split": split,
        "base": base,
        "candidate": cand,
        "metric": "rr",
        "summary": {
            "n_queries": len(per_query),
            "n_wins": len(wins),
            "n_ties": len(ties),
            "n_losses": len(losses),
            "mean_delta_rr": round(mean_delta, 4),
            "channel_attribution_in_wins": dict(channel_attr_wins.most_common()),
        },
        "top_wins": top_wins_detail,
        "_per_query_deltas": [r["delta_rr"] for r in per_query],
        "_promotion_points": promotion_points,
    }
    return report


def render_plot(report: dict, out_png: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    deltas = np.array(report["_per_query_deltas"], dtype="float64")
    promo = report["_promotion_points"]

    fig = plt.figure(figsize=(16, 5.5))

    #(A) Delta-RR Histogramm
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.hist(deltas, bins=41, color="#4c72b0", alpha=0.85)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_title(f"Δ RR pro Query  ({report['candidate']} − {report['base']})")
    ax1.set_xlabel("Δ Reciprocal Rank")
    ax1.set_ylabel("Queries")
    s = report["summary"]
    ax1.text(
        0.02, 0.97,
        f"Wins {s['n_wins']}\nTies {s['n_ties']}\nLosses {s['n_losses']}\n"
        f"Mean Δ {s['mean_delta_rr']:+.3f}",
        transform=ax1.transAxes, va="top", ha="left",
        fontsize=9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"),
    )

    #(B) Promotion-Scatter: base_rank vs cand_rank fuer relevante Docs
    ax2 = fig.add_subplot(1, 3, 2)
    if promo:
        xs = np.array([p[0] for p in promo])
        ys = np.array([p[1] for p in promo])
        #Farbkodierung: blau = Promotion (cand < base), rot = Demotion, grau = gleich
        improved = ys < xs
        demoted = ys > xs
        same = ys == xs
        ax2.scatter(xs[improved], ys[improved], s=10, alpha=0.45, c="#2ca02c", label=f"Promoted ({improved.sum()})")
        ax2.scatter(xs[demoted], ys[demoted], s=10, alpha=0.35, c="#d62728", label=f"Demoted ({demoted.sum()})")
        ax2.scatter(xs[same], ys[same], s=10, alpha=0.30, c="#888888", label=f"Unchanged ({same.sum()})")
        maxv = max(xs.max(), ys.max())
        ax2.plot([1, maxv], [1, maxv], "--", color="black", lw=0.8, alpha=0.5)
        ax2.axhline(10, color="black", lw=0.6, alpha=0.4)
        ax2.axvline(10, color="black", lw=0.6, alpha=0.4)
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(0.9, maxv * 1.1)
        ax2.set_ylim(0.9, maxv * 1.1)
    ax2.set_xlabel(f"Rank in {report['base']}")
    ax2.set_ylabel(f"Rank in {report['candidate']}")
    ax2.set_title("Rank relevanter Dokumente (log-log)")
    ax2.legend(loc="lower right", fontsize=8, frameon=False)

    #(C) Channel-Attribution in Wins
    ax3 = fig.add_subplot(1, 3, 3)
    attr = report["summary"]["channel_attribution_in_wins"]
    if attr:
        labels = list(attr.keys())
        vals = [attr[k] for k in labels]
        y = range(len(labels))
        ax3.barh(y, vals, color="#dd8452")
        ax3.set_yticks(list(y))
        ax3.set_yticklabels(labels, fontsize=9)
        ax3.invert_yaxis()
        for yi, v in zip(y, vals):
            ax3.text(v, yi, f" {v}", va="center", fontsize=9)
    ax3.set_title("Kanal-Attribution: neue rel. Docs\nin Candidate-Top10 bei Wins")
    ax3.set_xlabel("Anzahl neuer relevanter Docs")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"PNG -> {out_png}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="dev")
    p.add_argument("--base", default="bm25")
    p.add_argument("--candidate", default="lr3_full")
    p.add_argument("--top", type=int, default=30, help="Anzahl Top-Wins im JSON-Detail")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--out-png", type=str, default=None)
    p.add_argument("--no-plot", action="store_true", help="Kein PNG erzeugen")
    args = p.parse_args()

    out_json = Path(args.out_json) if args.out_json else EVAL_DIR / f"graph_wins_{args.split}.json"
    out_png = Path(args.out_png) if args.out_png else EVAL_DIR / f"graph_wins_{args.split}.png"

    print(f"Analysiere {args.split}: {args.base} vs. {args.candidate} ...", file=sys.stderr)
    report = build_report(args.split, args.base, args.candidate, args.top)

    #Aufraeumen: interne Felder nicht im JSON persistieren
    compact = {k: v for k, v in report.items() if not k.startswith("_")}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON -> {out_json}")

    s = report["summary"]
    print(
        f"  Queries: {s['n_queries']}  |  Wins: {s['n_wins']}  Ties: {s['n_ties']}  Losses: {s['n_losses']}"
    )
    print(f"  Mean Δ RR: {s['mean_delta_rr']:+.4f}")
    print(f"  Channel-Attribution (Wins): {s['channel_attribution_in_wins']}")

    if not args.no_plot:
        try:
            render_plot(report, out_png)
        except ImportError as e:
            print(f"(Plot uebersprungen: {e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
