"""Korpus-Dichte-Probe ("Scaling-Probe").

Misst, wie sich Recall/Precision von BM25, Graph und der RRF-Fusion
verhalten, wenn man den Such-Korpus deterministisch verkleinert. Es wird
**nichts neu indiziert**: Subsets sind reine Whitelists von ``case_id``s,
auf die zur Suchzeit gefiltert wird. Das isoliert sauber den Effekt der
Korpus-Dichte vom Effekt einer komplett neuen Pipeline.

Drei Schritte (CLI-Subcommands ``legalrag scaling-...``):

1. ``build-subsets`` — nested, jahresstratifizierte Whitelists 25/50/75/100 %
   des aktuellen ``data/refmap.tsv``.
2. ``run`` — pro Stage: BM25 + ein Augmentation-Modus (z. B. ``lr3_full``)
   gefiltert auf das Subset, joinen mit Qrels und dem bestehenden
   LLM-Judge-Cache (keine neuen LLM-Calls).
3. ``analyze`` — Aggregat-Metriken (Recall@10, Judge-Precision@10,
   Type-A/B-Beitrag) mit Bootstrap-95 %-CIs und einem Trend-Plot.

Datenfluss:

- Input:    ``data/refmap.tsv``, ``data/processed/judge/<split>_<mode>.jsonl``
            (typischerweise ``.limit100.jsonl``)
- Output:   ``data/processed/scaling/`` mit ``subset_s_NNN.json``,
            ``run_<mode>_s_NNN/per_query.csv``, ``trend_summary.json``,
            optional ``trend_plot.png``.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Iterable

from legalrag import config


SCALING_DIR: Path = config.PROCESSED_DIR / "scaling"
DEFAULT_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
DEFAULT_MODE: str = "lr3_full"
DEFAULT_BM25_POOL: int = 200
DEFAULT_GRAPH_POOL: int = 200
BOOTSTRAP_ITERS: int = 1000


# ---------------------------------------------------------------------------
# Subset construction
# ---------------------------------------------------------------------------


_YEAR_RE = re.compile(r"-(\d{4})-")


def _stratum_year(slug: str) -> str:
    """Stratifiziert nach Jahr aus dem ``slug`` (z. B. ``ag-dortmund-2020-...``)."""
    m = _YEAR_RE.search(slug)
    return m.group(1) if m else "0000"


def _load_refmap_rows(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"refmap fehlt: {path}")
    rows: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                rows.append((parts[0], parts[1]))
    return rows


def _nested_indices(
    rows: list[tuple[str, str]],
    fractions: Iterable[float],
    seed: int,
) -> list[tuple[float, list[int]]]:
    """Liefert pro Fraktion eine streng *geschachtelte* Indexliste.

    Sortiert global stratifiziert nach Jahr (deterministisch), shufflet
    pro Stratum mit ``seed`` und nimmt von vorne. So sind kleinere
    Subsets immer ``⊂`` größeren.
    """
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for i, (_, slug) in enumerate(rows):
        by_stratum[_stratum_year(slug)].append(i)

    rng = random.Random(seed)
    interleaved: list[int] = []
    strata = sorted(by_stratum.items())
    pools = []
    for s, idxs in strata:
        idxs_sorted = sorted(idxs)
        rng.shuffle(idxs_sorted)
        pools.append((s, idxs_sorted))

    cursors = [0] * len(pools)
    while True:
        added = False
        for k, (_, idxs) in enumerate(pools):
            if cursors[k] < len(idxs):
                interleaved.append(idxs[cursors[k]])
                cursors[k] += 1
                added = True
        if not added:
            break

    n_total = len(interleaved)
    out: list[tuple[float, list[int]]] = []
    for frac in sorted(set(fractions)):
        if not 0 < frac <= 1:
            raise ValueError(f"fraction muss in (0, 1] liegen, nicht {frac}")
        n = max(1, math.ceil(n_total * frac))
        out.append((frac, interleaved[:n]))
    return out


def build_subsets(
    fractions: Iterable[float] = DEFAULT_FRACTIONS,
    seed: int = 42,
    refmap_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Baut deterministische, nested, jahres-stratifizierte Subsets.

    Schreibt pro Fraktion eine JSON-Datei mit ``{"name", "fraction",
    "n_cases", "case_ids": [...]}`` und eine ``subsets_overview.json``.
    Liefert das Output-Verzeichnis.
    """
    refmap = refmap_path or config.REFMAP_TSV
    out_dir = output_dir or SCALING_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_refmap_rows(refmap)
    if not rows:
        raise RuntimeError(f"refmap leer: {refmap}")
    print(f"refmap: {len(rows):,} Cases ({refmap})")

    by_year: dict[str, int] = defaultdict(int)
    for _, slug in rows:
        by_year[_stratum_year(slug)] += 1
    print(
        f"  Strata (Jahr): {len(by_year)} "
        f"— Beispiel: {dict(sorted(by_year.items())[:5])} …"
    )

    nested = _nested_indices(rows, fractions, seed=seed)

    summary: list[dict] = []
    for frac, idxs in nested:
        name = f"s_{int(round(frac * 100)):03d}"
        case_ids = [rows[i][0] for i in idxs]
        payload = {
            "name": name,
            "fraction": frac,
            "n_cases": len(case_ids),
            "n_total_corpus": len(rows),
            "seed": seed,
            "stratification": "year-from-slug",
            "case_ids": case_ids,
        }
        out = out_dir / f"subset_{name}.json"
        out.write_text(json.dumps(payload), encoding="utf-8")
        print(f"  {name}: {len(case_ids):>6,} cases  → {out.name}")
        summary.append({"name": name, "fraction": frac, "n_cases": len(case_ids)})

    overview = {
        "seed": seed,
        "n_total_corpus": len(rows),
        "fractions": list(sorted(set(fractions))),
        "subsets": summary,
        "nested": True,
        "stratification": "year-from-slug",
    }
    (out_dir / "subsets_overview.json").write_text(
        json.dumps(overview, indent=2), encoding="utf-8"
    )
    print(f"\nÜbersicht: {out_dir / 'subsets_overview.json'}")
    return out_dir


# ---------------------------------------------------------------------------
# Probe execution
# ---------------------------------------------------------------------------


def _load_subset(path: Path) -> tuple[str, set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    name = payload.get("name") or path.stem
    case_ids = {str(x) for x in payload["case_ids"]}
    return name, case_ids


def _judge_path(split: str, mode: str, suffix: str | None) -> Path:
    fname = f"{split}_{mode}"
    if suffix:
        fname += f".{suffix}"
    return config.JUDGE_DIR / f"{fname}.jsonl"


def _load_judge_cache(path: Path) -> dict[tuple[str, str], dict]:
    """Liest den Judge-Cache → ``{(q_id, d_id): {relevance, scale_max, ...}}``."""
    if not path.exists():
        raise FileNotFoundError(
            f"Judge-Cache fehlt: {path}. Erst `legalrag judge --split ... "
            f"--mode ...` für den vollen Korpus laufen lassen."
        )
    out: dict[tuple[str, str], dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[(rec["q_id"], rec["d_id"])] = rec
    return out


def _judge_qids(judge_cache: dict[tuple[str, str], dict]) -> list[str]:
    seen: dict[str, None] = {}
    for (q_id, _) in judge_cache:
        seen.setdefault(q_id, None)
    return list(seen.keys())


def _load_qrels_filtered(split: str, q_ids: set[str]) -> dict[str, set[str]]:
    from legalrag import data

    out: dict[str, set[str]] = defaultdict(set)
    for qrel in data.load_qrels(split):
        if qrel.q_id in q_ids:
            out[qrel.q_id].add(qrel.case_id)
    return out


def _load_queries_filtered(split: str, q_ids: set[str]) -> dict[str, str]:
    from legalrag import data

    out: dict[str, str] = {}
    for q in data.load_queries(split):
        if q.q_id in q_ids:
            out[q.q_id] = q.text
    return out


@dataclass
class _StageStats:
    name: str
    fraction: float
    n_cases: int
    n_queries: int
    rows_written: int
    judge_hits: int
    judge_misses: int


def run_probe(
    split: str = "dev",
    mode: str = DEFAULT_MODE,
    judge_suffix: str | None = "limit100",
    judge_mode_for_cache: str | None = None,
    subsets_dir: Path | None = None,
    output_dir: Path | None = None,
    bm25_pool: int = DEFAULT_BM25_POOL,
    graph_pool: int = DEFAULT_GRAPH_POOL,
    top_k: int = 10,
    fuse_depth: int = 50,
    rrf_k: int = config.RRF_K,
    concept_top_k: int = 15,
    passage_hit_limit: int = 1200,
) -> Path:
    """Führt die Probe pro Stage aus.

    Joint pro Subset BM25-Top-K (gefiltert), Mode-Top-K (gefiltert) und
    Qrels mit dem **bestehenden** Judge-Cache. Es werden **keine** neuen
    LLM-Calls ausgelöst — Cache-Misses werden transparent gezählt.

    ``judge_mode_for_cache`` erlaubt, Urteile aus einem anderen Modus
    weiterzuverwenden (z. B. ``augmented`` als Pool, während wir
    ``lr3_full`` retrieven). Default = ``mode``.
    """
    from legalrag import bm25 as bm25_mod
    from legalrag import retrieval

    sub_dir = subsets_dir or SCALING_DIR
    out_dir = output_dir or SCALING_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_mode = judge_mode_for_cache or mode
    judge_path = _judge_path(split, cache_mode, judge_suffix)
    print(f"Judge-Cache: {judge_path}")
    judge = _load_judge_cache(judge_path)
    q_ids = _judge_qids(judge)
    print(f"  {len(judge):,} Urteile, {len(q_ids):,} Queries")

    queries = _load_queries_filtered(split, set(q_ids))
    qrels = _load_qrels_filtered(split, set(q_ids))
    if len(queries) != len(q_ids):
        missing = set(q_ids) - set(queries)
        print(f"  WARN: {len(missing)} Judge-Queries fehlen in queries.{split}.tsv")

    subset_files = sorted(sub_dir.glob("subset_s_*.json"))
    if not subset_files:
        raise FileNotFoundError(
            f"Keine Subsets unter {sub_dir}. Erst `legalrag scaling-build-subsets`."
        )

    ctx = retrieval.RetrievalContext.build(
        mode=mode,
        rrf_k=rrf_k,
        concept_top_k=concept_top_k,
        passage_hit_limit=passage_hit_limit,
        fuse_depth=fuse_depth,
    )
    spec = ctx.spec
    if not spec.use_bm25:
        ctx.close()
        raise ValueError(
            f"Modus '{mode}' nutzt kein BM25 — die Probe vergleicht Kanäle "
            f"explizit; bitte einen Modus mit BM25 wählen (z. B. 'lr3_full', "
            f"'augmented')."
        )

    # Lade BM25-Index direkt — wir brauchen den filtered Search zusätzlich
    # zum Mode-Run.
    if ctx.bm25_index is None:
        ctx.bm25_index = bm25_mod.load_or_build()

    summary: list[dict] = []
    try:
        for sf in subset_files:
            name, allowed = _load_subset(sf)
            frac = float(json.loads(sf.read_text(encoding="utf-8")).get("fraction", 0))
            stage_dir = out_dir / f"run_{mode}_{name}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            csv_path = stage_dir / "per_query.csv"

            print(
                f"\n=== Stage {name}: {len(allowed):,} cases "
                f"({frac:.0%}), Modus={mode} ==="
            )

            stats = _StageStats(
                name=name, fraction=frac, n_cases=len(allowed),
                n_queries=len(queries), rows_written=0,
                judge_hits=0, judge_misses=0,
            )

            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "q_id", "d_id",
                    "in_bm25_top_k", "bm25_rank",
                    "in_mode_top_k", "mode_rank",
                    "in_qrel", "judge_score", "judge_available",
                ])

                for q_id, q_text in queries.items():
                    bm25_hits = ctx.bm25_index.search_filtered(
                        q_text, allowed, top_k=top_k, pool=bm25_pool,
                    )
                    bm25_set = {h.case_id: h.rank for h in bm25_hits}

                    mode_hits = _filtered_mode_retrieval(
                        ctx, q_text, allowed,
                        top_k=top_k, pool=graph_pool,
                    )
                    mode_set = {h.d_id: h.rank for h in mode_hits}

                    rel_qrels = qrels.get(q_id, set()) & allowed

                    union = set(bm25_set) | set(mode_set) | rel_qrels
                    for d_id in sorted(union):
                        bm25_rank = bm25_set.get(d_id, "")
                        mode_rank = mode_set.get(d_id, "")
                        in_bm25 = bool(d_id in bm25_set)
                        in_mode = bool(d_id in mode_set)
                        in_qrel = bool(d_id in rel_qrels)

                        rec = judge.get((q_id, d_id))
                        if rec is None:
                            judge_score = ""
                            judge_avail = False
                            stats.judge_misses += 1
                        else:
                            rel = rec.get("relevance")
                            judge_score = "" if rel is None else int(rel)
                            judge_avail = rel is not None
                            stats.judge_hits += 1

                        w.writerow([
                            q_id, d_id,
                            int(in_bm25), bm25_rank,
                            int(in_mode), mode_rank,
                            int(in_qrel), judge_score, int(judge_avail),
                        ])
                        stats.rows_written += 1

            print(
                f"  {stats.rows_written:,} Zeilen → {csv_path}\n"
                f"  Judge-Cache: {stats.judge_hits} Hits, "
                f"{stats.judge_misses} Misses"
            )
            summary.append({
                "name": stats.name,
                "fraction": stats.fraction,
                "n_cases": stats.n_cases,
                "n_queries": stats.n_queries,
                "rows": stats.rows_written,
                "judge_hits": stats.judge_hits,
                "judge_misses": stats.judge_misses,
                "csv": str(csv_path),
            })
    finally:
        ctx.close()

    overview = {
        "split": split,
        "mode": mode,
        "judge_cache_mode": cache_mode,
        "judge_suffix": judge_suffix,
        "top_k": top_k,
        "bm25_pool": bm25_pool,
        "graph_pool": graph_pool,
        "stages": summary,
    }
    overview_path = out_dir / f"scaling_run_overview_{mode}.json"
    overview_path.write_text(json.dumps(overview, indent=2), encoding="utf-8")
    print(f"\nÜbersicht: {overview_path}")
    return overview_path


def _filtered_mode_retrieval(
    ctx,
    query_text: str,
    allowed: set[str],
    *,
    top_k: int,
    pool: int,
):
    """Holt einen größeren Pool für ``ctx.mode`` und re-ranked auf das Subset.

    Filtert post-hoc: alle Channels liefern global, RRF fusioniert wie immer,
    danach werden Cases außerhalb ``allowed`` verworfen und die Ränge
    1-basiert neu nummeriert.     Vermeidet Eingriffe in die produktiven
    Cypher-Queries.
    """
    from legalrag import retrieval

    candidates = retrieval.retrieve_one(ctx, query_text, top_k=pool)
    survivors: list[retrieval.RankedCandidate] = []
    for c in candidates:
        if c.d_id not in allowed:
            continue
        survivors.append(
            retrieval.RankedCandidate(
                d_id=c.d_id,
                score=c.score,
                rank=len(survivors) + 1,
                channels=c.channels,
            )
        )
        if len(survivors) >= top_k:
            break
    return survivors


# ---------------------------------------------------------------------------
# Trend analysis
# ---------------------------------------------------------------------------


@dataclass
class _Metrics:
    bm25_recall_qrel: float = 0.0
    mode_recall_qrel: float = 0.0
    union_recall_qrel: float = 0.0
    bm25_p_at_k: float = 0.0
    mode_p_at_k: float = 0.0
    mode_only_relevant: float = 0.0
    judge_coverage: float = 0.0


def _per_query_groups(csv_path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["q_id"]].append(row)
    return out


def _query_metrics(rows: list[dict], *, judge_threshold: int) -> dict[str, float]:
    bm25_top = {r["d_id"] for r in rows if r["in_bm25_top_k"] == "1"}
    mode_top = {r["d_id"] for r in rows if r["in_mode_top_k"] == "1"}
    qrel = {r["d_id"] for r in rows if r["in_qrel"] == "1"}

    def _recall(top: set[str]) -> float:
        if not qrel:
            return float("nan")
        return len(top & qrel) / len(qrel)

    bm25_rel_judge = sum(
        1 for r in rows
        if r["in_bm25_top_k"] == "1"
        and r["judge_available"] == "1"
        and int(r["judge_score"]) >= judge_threshold
    )
    bm25_judged = sum(
        1 for r in rows if r["in_bm25_top_k"] == "1" and r["judge_available"] == "1"
    )
    mode_rel_judge = sum(
        1 for r in rows
        if r["in_mode_top_k"] == "1"
        and r["judge_available"] == "1"
        and int(r["judge_score"]) >= judge_threshold
    )
    mode_judged = sum(
        1 for r in rows if r["in_mode_top_k"] == "1" and r["judge_available"] == "1"
    )

    mode_only = mode_top - bm25_top
    mode_only_rel = sum(
        1 for r in rows
        if r["d_id"] in mode_only
        and r["judge_available"] == "1"
        and int(r["judge_score"]) >= judge_threshold
    )

    return {
        "bm25_recall_qrel": _recall(bm25_top),
        "mode_recall_qrel": _recall(mode_top),
        "union_recall_qrel": _recall(bm25_top | mode_top),
        "bm25_judge_p": (bm25_rel_judge / bm25_judged) if bm25_judged else float("nan"),
        "mode_judge_p": (mode_rel_judge / mode_judged) if mode_judged else float("nan"),
        "mode_only_judge_relevant": float(mode_only_rel),
        "judge_coverage_top_k": (
            (bm25_judged + mode_judged) /
            max(1, len(bm25_top) + len(mode_top))
        ),
    }


def _bootstrap_ci(
    values: list[float], iters: int = BOOTSTRAP_ITERS, alpha: float = 0.05
) -> tuple[float, float, float]:
    finite = [v for v in values if isinstance(v, float) and not math.isnan(v)]
    if not finite:
        return float("nan"), float("nan"), float("nan")
    point = mean(finite)
    rng = random.Random(0)
    n = len(finite)
    boots: list[float] = []
    for _ in range(iters):
        sample = [finite[rng.randrange(n)] for _ in range(n)]
        boots.append(mean(sample))
    boots.sort()
    lo = boots[int(iters * alpha / 2)]
    hi = boots[int(iters * (1 - alpha / 2))]
    return point, lo, hi


def _aggregate(
    csv_path: Path, judge_threshold: int
) -> dict[str, tuple[float, float, float]]:
    groups = _per_query_groups(csv_path)
    keys = [
        "bm25_recall_qrel", "mode_recall_qrel", "union_recall_qrel",
        "bm25_judge_p", "mode_judge_p", "mode_only_judge_relevant",
        "judge_coverage_top_k",
    ]
    per_q = {k: [] for k in keys}
    for _, rows in groups.items():
        m = _query_metrics(rows, judge_threshold=judge_threshold)
        for k in keys:
            per_q[k].append(m[k])
    return {k: _bootstrap_ci(per_q[k]) for k in keys}


def analyze_trends(
    overview_path: Path,
    judge_threshold: int = 2,
    output_dir: Path | None = None,
    plot: bool = True,
) -> Path:
    """Aggregiert pro Stage Recall/Precision mit Bootstrap-95 %-CIs."""
    overview = json.loads(overview_path.read_text(encoding="utf-8"))
    out_dir = output_dir or SCALING_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stages_out: list[dict] = []
    for stage in overview["stages"]:
        csv_path = Path(stage["csv"])
        agg = _aggregate(csv_path, judge_threshold=judge_threshold)
        stages_out.append({
            "name": stage["name"],
            "fraction": stage["fraction"],
            "n_cases": stage["n_cases"],
            "n_queries": stage["n_queries"],
            "judge_hits": stage["judge_hits"],
            "judge_misses": stage["judge_misses"],
            "metrics": {
                k: {"point": v[0], "ci_lo": v[1], "ci_hi": v[2]}
                for k, v in agg.items()
            },
        })

    summary = {
        "split": overview["split"],
        "mode": overview["mode"],
        "judge_cache_mode": overview["judge_cache_mode"],
        "judge_suffix": overview["judge_suffix"],
        "judge_threshold": judge_threshold,
        "bootstrap_iters": BOOTSTRAP_ITERS,
        "stages": stages_out,
    }
    summary_path = out_dir / f"trend_summary_{overview['mode']}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Trend-Summary: {summary_path}")

    if plot:
        _maybe_plot(stages_out, summary_path.with_suffix(".png"), mode=overview["mode"])

    print("\nMetriken (point [lo, hi]):")
    for s in stages_out:
        print(f"  {s['name']} ({s['n_cases']:>6,} cases)")
        for k, v in s["metrics"].items():
            print(
                f"    {k:>26s}  "
                f"{v['point']:.3f}  [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}]"
            )
    return summary_path


def _maybe_plot(stages: list[dict], path: Path, mode: str) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        print(f"matplotlib nicht verfügbar — Plot übersprungen ({exc}).")
        return

    xs = [s["fraction"] * 100 for s in stages]
    keys = [
        ("bm25_recall_qrel", "BM25 Recall@10 (Qrel)"),
        ("mode_recall_qrel", f"{mode} Recall@10 (Qrel)"),
        ("union_recall_qrel", "Union Recall@10 (Qrel)"),
        ("bm25_judge_p", "BM25 Judge-Precision@10"),
        ("mode_judge_p", f"{mode} Judge-Precision@10"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for k, label in keys:
        pts = [s["metrics"][k]["point"] for s in stages]
        lo = [s["metrics"][k]["ci_lo"] for s in stages]
        hi = [s["metrics"][k]["ci_hi"] for s in stages]
        ax.plot(xs, pts, marker="o", label=label)
        ax.fill_between(xs, lo, hi, alpha=0.15)
    ax.set_xlabel("Korpus-Anteil [%]")
    ax.set_ylabel("Score")
    ax.set_title(f"Korpus-Dichte-Probe ({mode})")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Plot: {path}")
