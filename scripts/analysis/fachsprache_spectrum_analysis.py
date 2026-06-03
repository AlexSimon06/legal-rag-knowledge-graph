"""Empirische Validierung des Fachsprache-Spektrum-Modells.

Drei Tests:
  1. Stratifikation nach Gerichtstyp: BM25 vs Graph-Modes pro Rechtsgebiet
  2. BM25-Score-Gap als Prädiktor für Graph-Nutzen
  3. Lexikalischer Overlap: Layperson- vs. Expert-Queries vs. Korpus

Usage:
    python scripts/fachsprache_spectrum_analysis.py
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data/processed/retrieval_runs"
QRELS_DIR = ROOT / "data/qrels"
QUERIES_DIR = ROOT / "data/queries"
JUDGE_DIR = ROOT / "data/processed/judge"
REFMAP = ROOT / "data/refmap.tsv"
COLLECTION = ROOT / "data/collection.tsv"

COURT_TYPE_MAP = {
    "bgh": "Zivilrecht (BGH)",
    "bag": "Arbeitsrecht (BAG)",
    "bsg": "Sozialrecht (BSG)",
    "bfh": "Steuerrecht (BFH)",
    "bverwg": "Verwaltungsrecht (BVerwG)",
    "bverfg": "Verfassungsrecht (BVerfG)",
    "bpatg": "Patentrecht (BPatG)",
    "ovg": "Verwaltungsrecht (OVG)",
    "vg": "Verwaltungsrecht (VG)",
    "vgh": "Verwaltungsrecht (VGH)",
    "lg": "Zivilrecht (LG)",
    "olg": "Zivilrecht (OLG)",
    "ag": "Zivilrecht (AG)",
    "lag": "Arbeitsrecht (LAG)",
    "lsg": "Sozialrecht (LSG)",
    "sg": "Sozialrecht (SG)",
    "fg": "Steuerrecht (FG)",
    "arbg": "Arbeitsrecht (ArbG)",
}

DOMAIN_GROUPS = {
    "Verwaltungsrecht": ["bverwg", "ovg", "vg", "vgh", "ovgnrw", "ovgni",
                         "ovgbe", "ovgbb", "ovghh", "ovgsh", "ovgsn",
                         "vgk", "vgd", "vgm", "vgb", "vgf"],
    "Zivilrecht": ["bgh", "olg", "lg", "ag"],
    "Arbeitsrecht": ["bag", "lag", "arbg"],
    "Sozialrecht": ["bsg", "lsg", "sg"],
    "Steuerrecht": ["bfh", "fg"],
}


def load_qrels(split: str) -> dict[str, set[str]]:
    m: dict[str, set[str]] = defaultdict(set)
    with (QRELS_DIR / f"qrels.{split}.tsv").open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                m[p[0]].add(p[1])
    return dict(m)


def load_run(split: str, mode: str) -> dict[str, list[dict]]:
    path = RUNS / f"{split}_{mode}.jsonl"
    if not path.exists():
        return {}
    out: dict[str, list[dict]] = {}
    with path.open() as f:
        for ln in f:
            r = json.loads(ln)
            out[r["q_id"]] = r["results"]
    return out


def load_queries(split: str) -> dict[str, str]:
    out: dict[str, str] = {}
    p = QUERIES_DIR / f"queries.{split}.tsv"
    if not p.exists():
        return out
    with p.open() as f:
        for ln in f:
            parts = ln.strip().split("\t", 1)
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def load_refmap() -> dict[str, str]:
    """d_id -> court slug prefix (e.g. 'ovgnrw', 'bgh', 'ag')."""
    m: dict[str, str] = {}
    with REFMAP.open() as f:
        for ln in f:
            p = ln.strip().split("\t")
            if len(p) >= 2:
                slug = p[1]
                court = slug.split("-")[0]
                m[p[0]] = court
    return m


def classify_court(slug: str) -> str:
    slug_lower = slug.lower()
    for domain, prefixes in DOMAIN_GROUPS.items():
        for prefix in prefixes:
            if slug_lower.startswith(prefix):
                return domain
    return "Sonstige"


def rr(results: list[dict], rels: set[str]) -> float:
    for r in results:
        if r["d_id"] in rels:
            return 1.0 / r["rank"]
    return 0.0


def bm25_gap(results: list[dict], k: int = 5) -> float:
    scores = []
    for r in results[:k]:
        s = r.get("channels", {}).get("bm25_score")
        if s is None:
            s = r.get("score", 0)
        scores.append(float(s))
    if len(scores) < 2:
        return 0.0
    return scores[0] - scores[-1]


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b[a-zäöüß]{3,}\b", text.lower()))


def _sep(title: str) -> None:
    print(f"\n{'=' * 100}")
    print(f"  {title}")
    print(f"{'=' * 100}\n")


# ── TEST 1: Stratifikation nach Rechtsgebiet ────────────────────────────

def test1_court_stratification() -> dict:
    _sep("TEST 1: Graph-Nutzen nach Rechtsgebiet (Gerichtstyp)")

    qrels = load_qrels("dev")
    refmap = load_refmap()
    bm25_run = load_run("dev", "bm25")
    mokka_run = load_run("dev", "mokka")
    adaptive_run = load_run("dev", "lr3_adaptive")

    qid_to_domain: dict[str, str] = {}
    for qid, rels in qrels.items():
        courts = Counter()
        for did in rels:
            court = refmap.get(did, "unknown")
            courts[classify_court(court)] += 1
        if courts:
            qid_to_domain[qid] = courts.most_common(1)[0][0]

    domain_results: dict[str, dict] = defaultdict(lambda: {
        "n": 0,
        "bm25_rrs": [], "mokka_rrs": [], "adaptive_rrs": [],
        "bm25_gaps": [],
        "delta_mokka": [], "delta_adaptive": [],
    })

    common = set(qrels) & set(bm25_run)
    for qid in common:
        domain = qid_to_domain.get(qid, "Sonstige")
        rels = qrels[qid]
        b_rr = rr(bm25_run[qid], rels)
        m_rr = rr(mokka_run[qid], rels) if qid in mokka_run else b_rr
        a_rr = rr(adaptive_run[qid], rels) if qid in adaptive_run else b_rr
        gap = bm25_gap(bm25_run[qid])

        d = domain_results[domain]
        d["n"] += 1
        d["bm25_rrs"].append(b_rr)
        d["mokka_rrs"].append(m_rr)
        d["adaptive_rrs"].append(a_rr)
        d["bm25_gaps"].append(gap)
        d["delta_mokka"].append(m_rr - b_rr)
        d["delta_adaptive"].append(a_rr - b_rr)

    print(f"{'Rechtsgebiet':<25s}  {'N':>5s}  {'BM25 MRR':>9s}  {'Mokka MRR':>10s}  "
          f"{'Δ Mokka':>8s}  {'Adapt MRR':>10s}  {'Δ Adapt':>8s}  {'Ø BM25-Gap':>11s}")
    print("-" * 100)

    sorted_domains = sorted(domain_results.items(),
                            key=lambda kv: statistics.mean(kv[1]["bm25_gaps"]))
    results_table = {}
    for domain, d in sorted_domains:
        if d["n"] < 20:
            continue
        b = statistics.mean(d["bm25_rrs"])
        m = statistics.mean(d["mokka_rrs"])
        a = statistics.mean(d["adaptive_rrs"])
        dm = statistics.mean(d["delta_mokka"])
        da = statistics.mean(d["delta_adaptive"])
        gap = statistics.mean(d["bm25_gaps"])
        print(f"  {domain:<23s}  {d['n']:>5d}  {b:>9.4f}  {m:>10.4f}  "
              f"{dm:>+8.4f}  {a:>10.4f}  {da:>+8.4f}  {gap:>11.2f}")
        results_table[domain] = {
            "n": d["n"], "bm25_mrr": b, "mokka_mrr": m,
            "delta_mokka": dm, "adaptive_mrr": a, "delta_adaptive": da,
            "mean_gap": gap,
        }

    print()
    print("Lesehinweis: Sortiert nach Ø BM25-Score-Gap (aufsteigend).")
    print("Niedriger Gap = formelhaftere Sprache = Graph sollte stärker helfen.")
    return results_table


# ── TEST 2: BM25-Score-Gap als Prädiktor (verfeinert) ───────────────────

def test2_gap_predictor() -> dict:
    _sep("TEST 2: BM25-Score-Gap als Prädiktor für Graph-Nutzen")

    qrels = load_qrels("dev")
    bm25_run = load_run("dev", "bm25")
    mokka_run = load_run("dev", "mokka")
    adaptive_run = load_run("dev", "lr3_adaptive")

    rows = []
    common = set(qrels) & set(bm25_run) & set(mokka_run) & set(adaptive_run)

    for qid in common:
        rels = qrels[qid]
        g = bm25_gap(bm25_run[qid])
        top1_score = bm25_run[qid][0]["score"] if bm25_run[qid] else 0.0
        b_rr = rr(bm25_run[qid], rels)
        m_rr = rr(mokka_run[qid], rels)
        a_rr = rr(adaptive_run[qid], rels)
        rows.append({
            "gap": g, "top1": top1_score, "b_rr": b_rr,
            "delta_m": m_rr - b_rr, "delta_a": a_rr - b_rr,
        })

    # 2a: Gap-Quintile (wie bisher)
    print("2a) Gap-Quintile (alle Queries):\n")
    print(f"{'Quintil':<20s}  {'N':>5s}  {'Ø Gap':>8s}  {'Ø Top1':>8s}  "
          f"{'Ø Δ Mokka':>10s}  {'Ø Δ Adapt':>10s}  {'Win% Adapt':>11s}")
    print("-" * 85)

    sorted_rows = sorted(rows, key=lambda r: r["gap"])
    chunk = len(sorted_rows) // 5
    results = {}

    for q_num in range(5):
        start = q_num * chunk
        end = start + chunk if q_num < 4 else len(sorted_rows)
        items = sorted_rows[start:end]
        n = len(items)
        mg = statistics.mean([r["gap"] for r in items])
        mt = statistics.mean([r["top1"] for r in items])
        dm = statistics.mean([r["delta_m"] for r in items])
        da = statistics.mean([r["delta_a"] for r in items])
        aw = 100 * sum(1 for r in items if r["delta_a"] > 0) / n
        label = f"Q{q_num+1} ({'flach' if q_num == 0 else 'steil' if q_num == 4 else ''})"
        print(f"  {label:<18s}  {n:>5d}  {mg:>8.2f}  {mt:>8.1f}  "
              f"{dm:>+10.4f}  {da:>+10.4f}  {aw:>10.1f}%")
        results[f"Q{q_num+1}"] = {
            "n": n, "mean_gap": mg, "mean_top1": mt,
            "delta_mokka": dm, "delta_adapt": da, "win_adapt": aw,
        }

    # 2b: 2D-Stratifikation: Gap × Top1-Score
    # Trennt "flach weil alles schlecht" von "flach weil formelhaft"
    print("\n2b) 2D-Stratifikation: Gap (flach/steil) × BM25-Confidence (schwach/stark):\n")
    median_gap = statistics.median([r["gap"] for r in rows])
    median_top1 = statistics.median([r["top1"] for r in rows])

    buckets = {
        "Flach + Schwach (BM25 unsicher)": [r for r in rows if r["gap"] <= median_gap and r["top1"] <= median_top1],
        "Flach + Stark (formelhaft)":       [r for r in rows if r["gap"] <= median_gap and r["top1"] > median_top1],
        "Steil + Schwach":                  [r for r in rows if r["gap"] > median_gap and r["top1"] <= median_top1],
        "Steil + Stark (BM25 sicher)":      [r for r in rows if r["gap"] > median_gap and r["top1"] > median_top1],
    }

    print(f"  Median-Splits: Gap = {median_gap:.1f}, Top-1 Score = {median_top1:.1f}\n")
    print(f"{'Bucket':<35s}  {'N':>5s}  {'Ø BM25 MRR':>11s}  {'Ø Δ Mokka':>10s}  "
          f"{'Ø Δ Adapt':>10s}  {'Win% Adapt':>11s}")
    print("-" * 95)

    for label, items in buckets.items():
        if not items:
            continue
        n = len(items)
        bm = statistics.mean([r["b_rr"] for r in items])
        dm = statistics.mean([r["delta_m"] for r in items])
        da = statistics.mean([r["delta_a"] for r in items])
        aw = 100 * sum(1 for r in items if r["delta_a"] > 0) / n
        print(f"  {label:<33s}  {n:>5d}  {bm:>11.4f}  {dm:>+10.4f}  "
              f"{da:>+10.4f}  {aw:>10.1f}%")
        results[label] = {"n": n, "bm25_mrr": bm, "delta_mokka": dm,
                          "delta_adapt": da, "win_adapt": aw}

    print("\n  Interpretation:")
    fb = buckets["Flach + Stark (formelhaft)"]
    ss = buckets["Steil + Stark (BM25 sicher)"]
    if fb and ss:
        da_fb = statistics.mean([r["delta_a"] for r in fb])
        da_ss = statistics.mean([r["delta_a"] for r in ss])
        print(f"    'Flach+Stark' (formelhaft): Δ Adapt = {da_fb:+.4f}")
        print(f"    'Steil+Stark' (BM25 sicher): Δ Adapt = {da_ss:+.4f}")
        if da_fb > da_ss:
            print("    → Graph hilft mehr bei formelhafter Sprache ✓")
        else:
            print("    → Kein Vorteil bei formelhafter Sprache ✗")

    return results


# ── TEST 3: Lexikalischer Overlap (IDF-gewichtet) ────────────────────────

def test3_vocabulary_overlap() -> dict:
    _sep("TEST 3: Vocabulary-Analyse (Token-IDF + Fachsprache-Anteil)")

    print("Berechne Korpus-IDF (collection.tsv, max 5000 Docs)...")
    doc_freq: Counter = Counter()
    n_docs = 0
    with COLLECTION.open() as f:
        for ln in f:
            tab = ln.find("\t")
            if tab <= 0:
                continue
            text = ln[tab + 1:].rstrip()
            tokens = tokenize(text)
            for t in tokens:
                doc_freq[t] += 1
            n_docs += 1
            if n_docs >= 5000:
                break

    def idf(token: str) -> float:
        df = doc_freq.get(token, 0)
        if df == 0:
            return math.log(n_docs + 1)
        return math.log(n_docs / df)

    # Juristische Fachbegriffe (Stichprobe typischer Fachterminologie)
    LEGAL_TERMS = {
        "anfechtung", "verjährung", "kündigungsschutz", "eigenbedarfskündigung",
        "amtshaftung", "verwaltungsakt", "widerspruchsbescheid", "klagebefugnis",
        "bestandskraft", "ermessensfehler", "verhältnismäßigkeit",
        "prozesskostenhilfe", "streitwert", "vollstreckung", "unterlassungsanspruch",
        "schadenersatz", "gewährleistung", "mängelrüge", "rücktritt",
        "bereicherungsrecht", "deliktsrecht", "zuständigkeit", "rechtshängigkeit",
        "beweislast", "mitverschulden", "konkurrentenklage", "beurteilungsspielraum",
        "besoldung", "beförderung", "alimentationsprinzip", "dienstherr",
        "planfeststellung", "baugenehmigung", "immissionsschutz",
        "aufenthaltserlaubnis", "abschiebung", "duldung", "asyl",
        "betriebsrat", "sozialplan", "tarifvertrag", "abmahnung",
    }

    print(f"  {n_docs} Docs, {len(doc_freq)} unique tokens.\n")

    dev_queries = load_queries("dev")
    lay_queries = load_queries("layperson")

    def analyze_queries(queries: dict[str, str], label: str) -> dict:
        idf_scores = []
        legal_fractions = []
        unique_token_counts = []
        high_idf_fracs = []

        idf_threshold = math.log(n_docs / 50)  # Token in <1% der Docs

        for qid, text in queries.items():
            tokens = tokenize(text)
            if not tokens:
                continue

            idfs = [idf(t) for t in tokens]
            mean_idf = statistics.mean(idfs)
            idf_scores.append(mean_idf)
            unique_token_counts.append(len(tokens))

            legal_count = sum(1 for t in tokens if t in LEGAL_TERMS)
            legal_fractions.append(legal_count / len(tokens))

            high_idf_count = sum(1 for i in idfs if i > idf_threshold)
            high_idf_fracs.append(high_idf_count / len(tokens))

        return {
            "label": label,
            "n": len(idf_scores),
            "mean_idf": statistics.mean(idf_scores),
            "median_idf": statistics.median(idf_scores),
            "mean_legal_frac": statistics.mean(legal_fractions),
            "mean_high_idf_frac": statistics.mean(high_idf_fracs),
            "mean_tokens": statistics.mean(unique_token_counts),
        }

    dev_stats = analyze_queries(dev_queries, "Expert (dev)")
    lay_stats = analyze_queries(lay_queries, "Layperson")

    print(f"{'Query-Typ':<18s}  {'N':>5s}  {'Ø Tokens':>9s}  {'Ø IDF':>7s}  "
          f"{'% High-IDF':>11s}  {'% Fachbegriffe':>15s}")
    print("-" * 75)
    for s in [dev_stats, lay_stats]:
        print(f"  {s['label']:<16s}  {s['n']:>5d}  {s['mean_tokens']:>9.1f}  "
              f"{s['mean_idf']:>7.3f}  {s['mean_high_idf_frac']:>10.1%}  "
              f"{s['mean_legal_frac']:>14.2%}")

    idf_delta = dev_stats["mean_idf"] - lay_stats["mean_idf"]
    legal_delta = dev_stats["mean_legal_frac"] - lay_stats["mean_legal_frac"]

    print(f"\n  Δ Mean IDF (Expert − Layperson): {idf_delta:+.3f}")
    print(f"  Δ Fachbegriff-Anteil: {legal_delta:+.2%}")
    print()
    if idf_delta > 0.1:
        print("  → Expert-Queries verwenden spezifischere (seltenere) Begriffe.")
        print("    Der Vocabulary-Gap liegt nicht im Vokabular-Overlap,")
        print("    sondern in der DISKRIMINIERUNGSKRAFT der verwendeten Wörter.")
    elif idf_delta > 0:
        print("  → Leichter IDF-Unterschied. Expert-Queries etwas spezifischer.")
    else:
        print("  → Kein IDF-Unterschied (unerwartet).")

    return {"expert": dev_stats, "layperson": lay_stats,
            "idf_delta": idf_delta, "legal_delta": legal_delta}


# ── TEST 4 (Bonus): Judge-Scores nach Rechtsgebiet ─────────────────────

def test4_judge_by_domain() -> dict:
    _sep("TEST 4 (Bonus): LLM-Judge-Scores nach Rechtsgebiet")

    refmap = load_refmap()

    def load_judge(path: Path) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = defaultdict(list)
        with path.open() as f:
            for ln in f:
                r = json.loads(ln)
                out[r["q_id"]].append(r)
        return dict(out)

    bm25_judge = load_judge(JUDGE_DIR / "dev_bm25.limit100.jsonl")
    mokka_judge_path = JUDGE_DIR / "dev_mokka.limit100.jsonl"
    mokka_judge = load_judge(mokka_judge_path) if mokka_judge_path.exists() else {}

    domain_scores: dict[str, dict] = defaultdict(lambda: {
        "bm25_scores": [], "mokka_scores": []
    })

    for qid, entries in bm25_judge.items():
        domains = Counter()
        for e in entries:
            court = refmap.get(e["d_id"], "unknown")
            domains[classify_court(court)] += 1
        primary = domains.most_common(1)[0][0] if domains else "Sonstige"

        bm25_mean = statistics.mean([e["relevance"] for e in entries])
        domain_scores[primary]["bm25_scores"].append(bm25_mean)

        if qid in mokka_judge:
            mokka_mean = statistics.mean([e["relevance"] for e in mokka_judge[qid]])
            domain_scores[primary]["mokka_scores"].append(mokka_mean)

    print(f"{'Rechtsgebiet':<25s}  {'N':>4s}  {'BM25 Judge':>11s}  {'Mokka Judge':>12s}  {'Δ':>7s}")
    print("-" * 70)

    results = {}
    for domain in sorted(domain_scores, key=lambda d: statistics.mean(domain_scores[d]["bm25_scores"])):
        d = domain_scores[domain]
        if len(d["bm25_scores"]) < 5:
            continue
        bm = statistics.mean(d["bm25_scores"])
        n = len(d["bm25_scores"])
        if d["mokka_scores"]:
            mm = statistics.mean(d["mokka_scores"])
            delta = mm - bm
            print(f"  {domain:<23s}  {n:>4d}  {bm:>11.3f}  {mm:>12.3f}  {delta:>+7.3f}")
            results[domain] = {"n": n, "bm25": bm, "mokka": mm, "delta": delta}
        else:
            print(f"  {domain:<23s}  {n:>4d}  {bm:>11.3f}  {'—':>12s}  {'—':>7s}")
            results[domain] = {"n": n, "bm25": bm}

    return results


def main() -> int:
    print("=" * 100)
    print("  FACHSPRACHE-SPEKTRUM: Empirische Validierung")
    print("=" * 100)

    r1 = test1_court_stratification()
    r2 = test2_gap_predictor()
    r3 = test3_vocabulary_overlap()
    r4 = test4_judge_by_domain()

    _sep("ZUSAMMENFASSUNG")
    print("Test 1 (Rechtsgebiet-Stratifikation):")
    print("  → Zeigt, ob Verwaltungsrecht flachere BM25-Gaps und mehr Graph-Nutzen hat")
    print()
    print("Test 2 (Gap als Prädiktor):")
    r_val = r2.get("pearson_r", 0)
    print(f"  → Pearson r = {r_val:.4f}: "
          f"{'Bestätigt' if r_val < -0.03 else 'Widerspricht'} der Hypothese "
          f"(flacher Gap → Graph hilft)")
    print()
    print("Test 3 (Vocabulary-Analyse):")
    idf_delta = r3.get("idf_delta", 0)
    print(f"  → IDF-Delta: {idf_delta:+.3f}, "
          f"Fachbegriff-Delta: {r3.get('legal_delta', 0):+.2%}")
    print(f"  → {'Bestätigt' if idf_delta > 0.05 else 'Schwacher'} Unterschied "
          f"in Wort-Spezifität")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
