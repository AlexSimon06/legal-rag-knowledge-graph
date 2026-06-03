"""Erzeugt die Abbildungen für Kapitel 5 (Analyse und Diskussion).

Alle Werte werden direkt aus den vorhandenen Daten berechnet:
  - data/processed/evaluation/dev_*.json        (MRR, Recall, Hit)
  - data/processed/judge/{dev,layperson}_*.jsonl (LLM-Judge Scores)
  - data/processed/retrieval_runs/dev_*.jsonl    (Ranglisten)
  - data/qrels/qrels.dev.tsv                      (Relevanzurteile)
  - data/processed/semantics/{concepts,parents_merged}.jsonl (Topics)

Output: figures/B7..B11 als PNG (200 dpi) + PDF.

Usage:
    python scripts/viz_kapitel5.py
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# Matplotlib-Cache in beschreibbares Verzeichnis legen (Sandbox-sicher)
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mplcache"))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data/processed/evaluation"
JUDGE = ROOT / "data/processed/judge"
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS = ROOT / "data/qrels/qrels.dev.tsv"
CONCEPTS = ROOT / "data/processed/semantics/concepts.jsonl"
PARENTS_MERGED = ROOT / "data/processed/semantics/parents_merged.jsonl"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Impl-Name -> Anzeigename, feste Reihenfolge (BM25 zuerst, dann steigende Graph-Intensität)
MODES = [
    ("bm25", "BM25"),
    ("schmaus", "TriFusion"),
    ("mokka", "SeedExpand"),
    ("matcha", "TopicFirst"),
    ("lr3_full", "GraphRRF"),
    ("sandor", "LLMPlan"),
]
NAME = dict(MODES)

# Farbpalette: BM25 = Anker (dunkelgrau), Graph-Modi = Blautöne, LLMPlan = Akzent
COLOR = {
    "BM25": "#444444",
    "TriFusion": "#4C72B0",
    "SeedExpand": "#5B8FB0",
    "TopicFirst": "#6BAED6",
    "GraphRRF": "#9ECAE1",
    "LLMPlan": "#C44E52",
}
# Relevanzstufen-Farben (0 = irrelevant, 1 = teilweise, 2 = relevant)
SCORE_COLOR = {0: "#C44E52", 1: "#DDAA33", 2: "#55A868"}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
})


# ── Datenlader ────────────────────────────────────────────────────────────

def load_eval(mode: str) -> dict:
    return json.loads((EVAL / f"dev_{mode}.json").read_text())


def load_judge_per_query(split: str, mode: str) -> dict[str, float]:
    """Pro Query: Mittel der Judge-Scores (Top-10)."""
    raw: dict[str, list[int]] = defaultdict(list)
    with (JUDGE / f"{split}_{mode}.limit100.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            if r["relevance"] is not None:
                raw[r["q_id"]].append(r["relevance"])
    return {q: float(np.mean(v)) for q, v in raw.items() if v}


def load_judge_dist(split: str, mode: str) -> Counter:
    c: Counter = Counter()
    with (JUDGE / f"{split}_{mode}.limit100.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            if r["relevance"] is not None:
                c[r["relevance"]] += 1
    return c


def load_qrels() -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with QRELS.open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                m[p[0]].add(p[1])
    return dict(m)


def load_run(mode: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with (RUNS / f"dev_{mode}.jsonl").open() as f:
        for ln in f:
            r = json.loads(ln)
            res = sorted(r["results"], key=lambda x: x["rank"])
            out[r["q_id"]] = [x["d_id"] for x in res]
    return out


def reciprocal_rank(ranked: list[str], rel: set[str], cutoff: int = 100) -> float:
    for i, d in enumerate(ranked[:cutoff]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def load_doc_topics() -> dict[str, set[str]]:
    """Dokument -> Menge der ParentMerged-Topic-IDs."""
    concept_to_pm: dict[str, str] = {}
    with PARENTS_MERGED.open() as f:
        for ln in f:
            pm = json.loads(ln)
            for cid in pm["all_member_concept_ids"]:
                concept_to_pm[cid] = pm["parent_merged_id"]
    doc_topics: dict[str, set[str]] = defaultdict(set)
    with CONCEPTS.open() as f:
        for ln in f:
            c = json.loads(ln)
            pmid = concept_to_pm.get(c["concept_id"])
            if pmid:
                doc_topics[c["d_id"]].add(pmid)
    return dict(doc_topics)


def save(fig, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}.png / .pdf")


# ── B7: MRR + Recall@10 ─────────────────────────────────────────────────────

def fig_b7():
    order = [m for m, _ in MODES]
    mrr = {m: load_eval(m)["mrr"] for m in order}
    rec = {m: load_eval(m)["recall_at_k"]["10"] for m in order}
    order = sorted(order, key=lambda m: mrr[m], reverse=True)
    labels = [NAME[m] for m in order]
    x = np.arange(len(order))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w / 2, [mrr[m] for m in order], w, label="MRR",
                color=[COLOR[NAME[m]] for m in order])
    b2 = ax.bar(x + w / 2, [rec[m] for m in order], w, label="Recall@10",
                color=[COLOR[NAME[m]] for m in order], alpha=0.5, hatch="//")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Wert")
    ax.set_ylim(0, max(rec.values()) * 1.15)
    ax.set_title("Klassische IR-Metriken auf GerDaLIR-Qrels (dev, N=2460)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "B7_mrr_recall")


# ── B8: Judge-Score-Verteilung (gestapelt) ──────────────────────────────────

def fig_b8():
    order = [m for m, _ in MODES]
    dist = {m: load_judge_dist("dev", m) for m in order}
    means = {m: np.mean(list(load_judge_per_query("dev", m).values())) for m in order}
    order = sorted(order, key=lambda m: means[m], reverse=True)
    labels = [NAME[m] for m in order]
    y = np.arange(len(order))[::-1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    left = np.zeros(len(order))
    for score in (2, 1, 0):
        pct = np.array([dist[m][score] / sum(dist[m].values()) * 100 for m in order])
        bars = ax.barh(y, pct, left=left, color=SCORE_COLOR[score],
                       label={0: "0 – irrelevant", 1: "1 – teilweise", 2: "2 – relevant"}[score])
        for yi, (p, l) in enumerate(zip(pct, left)):
            if p > 4:
                ax.text(l + p / 2, y[yi], f"{p:.0f}%", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
        left += pct
    ax.set_yticks(y, labels)
    ax.set_xlabel("Anteil der bewerteten Top-10-Dokumente (%)")
    ax.set_xlim(0, 100)
    ax.set_title("LLM-as-a-Judge: Verteilung der Relevanzstufen (dev, 1.000 Paare/Modus)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(False)
    for m, yi in zip(order, y):
        ax.text(101, yi, f"x̄={means[m]:.3f}", va="center", fontsize=8, color="#333")
    save(fig, "B8_judge_verteilung")


# ── B11: Fach- vs. Laien-Queries ────────────────────────────────────────────

def fig_b11():
    order = [m for m, _ in MODES]
    fach = {m: np.mean(list(load_judge_per_query("dev", m).values())) for m in order}
    laie = {m: np.mean(list(load_judge_per_query("layperson", m).values())) for m in order}
    labels = [NAME[m] for m in order]
    x = np.arange(len(order))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w / 2, [fach[m] for m in order], w, label="Fach-Queries (GerDaLIR)",
                color="#4C72B0")
    b2 = ax.bar(x + w / 2, [laie[m] for m in order], w, label="Laien-Queries (synthetisch)",
                color="#DD8452")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean Judge Score (0–2)")
    ax.set_title("Register-Mismatch: Fach- vs. Laien-Queries (LLM-as-a-Judge)")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "B11_fach_vs_laien")


# ── B9: Matthäus-Effekt (ehrliche Darstellung) ──────────────────────────────

def fig_b9():
    qrels = load_qrels()
    bm25 = load_run("bm25")
    graph = load_run("lr3_full")
    shared = sorted(set(bm25) & set(graph))
    rr_b = {q: reciprocal_rank(bm25[q], qrels.get(str(q), set())) for q in shared}
    rr_g = {q: reciprocal_rank(graph[q], qrels.get(str(q), set())) for q in shared}

    buckets = {
        "Rang 1": lambda rr: rr == 1.0,
        "Rang 2": lambda rr: rr == 0.5,
        "Rang 3–10": lambda rr: 0.1 <= rr < 0.5,
        "Rang 11+": lambda rr: 0 < rr < 0.1,
        "nicht\ngefunden": lambda rr: rr == 0.0,
    }
    names, ns, dwin, dloss, dtie, ddelta = [], [], [], [], [], []
    for name, cond in buckets.items():
        qs = [q for q in shared if cond(rr_b[q])]
        if not qs:
            continue
        delta = np.array([rr_g[q] - rr_b[q] for q in qs])
        n = len(qs)
        names.append(name)
        ns.append(n)
        dwin.append((delta > 0).sum() / n * 100)
        dloss.append((delta < 0).sum() / n * 100)
        dtie.append((delta == 0).sum() / n * 100)
        ddelta.append(delta.mean())

    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # links: Win/Loss/Tie gestapelt
    ax1.bar(x, dwin, color="#55A868", label="Verbesserung")
    ax1.bar(x, dtie, bottom=dwin, color="#BBBBBB", label="unverändert")
    ax1.bar(x, dloss, bottom=np.array(dwin) + np.array(dtie), color="#C44E52", label="Verschlechterung")
    for xi, (w_, n) in enumerate(zip(dwin, ns)):
        ax1.text(xi, 102, f"N={n}", ha="center", fontsize=8, color="#333")
        if w_ > 2:
            ax1.text(xi, w_ / 2, f"{w_:.0f}%", ha="center", va="center", fontsize=8, color="white")
    ax1.set_xticks(x, names, fontsize=9)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Anteil der Queries (%)")
    ax1.set_title("GraphRRF vs. BM25 je BM25-Rang-Bucket")
    ax1.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28))
    ax1.grid(False)

    # rechts: mittleres Δ RR
    colors = ["#C44E52" if d < 0 else "#55A868" for d in ddelta]
    bars = ax2.bar(x, ddelta, color=colors)
    ax2.bar_label(bars, fmt="%+.3f", padding=3, fontsize=8)
    ax2.axhline(0, color="#444", linewidth=0.8)
    ax2.set_xticks(x, names, fontsize=9)
    ax2.set_ylabel("Mittlere Veränderung Reciprocal Rank (Δ RR)")
    ax2.set_title("Mittlerer Δ RR je Bucket")

    fig.suptitle("Matthäus-Effekt: in Rang-1/2-Buckets ist Verbesserung konstruktionsbedingt "
                 "ausgeschlossen", fontsize=10, y=1.02)
    save(fig, "B9_matthaeus")


# ── B10: Pareto-Front MRR vs. Topic-Coverage ────────────────────────────────

def fig_b10():
    order = [m for m, _ in MODES]
    mrr = {m: load_eval(m)["mrr"] for m in order}
    doc_topics = load_doc_topics()
    runs = {m: load_run(m) for m in order}
    shared = sorted(set.intersection(*[set(runs[m]) for m in order]))

    cov = {}
    for m in order:
        vals = []
        for q in shared:
            top = runs[m][q][:10]
            topics: set[str] = set()
            for d in top:
                topics |= doc_topics.get(d, set())
            vals.append(len(topics))
        cov[m] = float(np.mean(vals))

    # manuelle Label-Offsets gegen Überlappung (dx, dy in Punkten)
    offsets = {
        "BM25": (8, 6), "TriFusion": (8, 8), "TopicFirst": (-10, 10),
        "SeedExpand": (8, -14), "GraphRRF": (8, 8), "LLMPlan": (10, 6),
    }
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for m in order:
        ax.scatter(cov[m], mrr[m], s=160, color=COLOR[NAME[m]],
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(NAME[m], (cov[m], mrr[m]), textcoords="offset points",
                    xytext=offsets[NAME[m]], fontsize=10)
    ax.set_xlabel("Topic Coverage @10 (Ø einzigartige Topics – mehr = diverser →)")
    ax.set_ylabel("MRR (Relevanz – höher = besser ↑)")
    ax.set_title("Pareto-Sicht: Relevanz vs. thematische Diversität")
    ax.margins(0.12)
    save(fig, "B10_pareto")


def main():
    print("Erzeuge Kapitel-5-Abbildungen ...")
    fig_b7()
    fig_b8()
    fig_b11()
    fig_b9()
    fig_b10()
    print("Fertig.")


if __name__ == "__main__":
    main()
