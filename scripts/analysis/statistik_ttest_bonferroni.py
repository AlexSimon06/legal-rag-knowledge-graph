"""
Neuberechnung aller Signifikanztests: paired t-test + Bonferroni-Korrektur.
Anlass: Feedback Prof. Schaer (Sanderson & Zobel, 2005; Fuhr, 2017).

Gibt alle Tabellen für Kapitel 5 aus.
"""

import json
import numpy as np
from scipy.stats import ttest_rel
from pathlib import Path
from collections import defaultdict

JUDGE_DIR = Path(__file__).parent.parent / "data" / "processed" / "judge"

# --- Mapping: Impl-Name → Anzeigename ---
MODE_MAP = {
    "bm25": "BM25",
    "lr3_full": "GraphRRF",
    "matcha": "TopicFirst",
    "mokka": "SeedExpand",
    "schmaus": "TriFusion",
    "sandor": "LLMPlan",
}

BASELINE = "bm25"


def load_judge_scores(split: str, mode: str) -> dict[str, list[int]]:
    """Load judge scores, return {q_id: [relevance scores sorted by rank]}."""
    filename = f"{split}_{mode}.limit100.jsonl"
    path = JUDGE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path}")

    raw = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row["relevance"] is not None:
                raw[row["q_id"]].append((row["rank"], row["relevance"]))

    return {qid: [r for _, r in sorted(entries)] for qid, entries in raw.items() if entries}


def query_mean_scores(scores: dict[str, list[int]]) -> dict[str, float]:
    """Per-query mean judge score."""
    return {qid: np.mean(vals) for qid, vals in scores.items()}


def aligned_arrays(a: dict[str, float], b: dict[str, float]):
    """Return aligned numpy arrays for shared query IDs."""
    shared = sorted(set(a.keys()) & set(b.keys()))
    return np.array([a[q] for q in shared]), np.array([b[q] for q in shared]), shared


def cohens_d(x, y):
    diff = x - y
    return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0


def print_header(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def aufgabe_1_und_2(split: str = "dev"):
    """Kap 5.2: Modi vs. BM25 + Inter-Modi-Vergleich."""
    print_header(f"AUFGABE 1: {split.upper()} Judge — Modi vs. BM25 (paired t-test)")

    baseline_scores = query_mean_scores(load_judge_scores(split, BASELINE))
    graph_modes = [m for m in MODE_MAP if m != BASELINE]
    m = len(graph_modes)
    alpha_bonf = 0.05 / m

    print(f"\n  Bonferroni: m={m}, α'=0.05/{m} = {alpha_bonf:.4f}\n")
    print(f"  {'Modus':<14} {'Mean':>7} {'Δ BM25':>8} {'p (t-test)':>14} {'Bonf.sig?':>10} {'Cohen d':>9}")
    print(f"  {'-'*62}")

    mode_means = {}
    for mode in graph_modes:
        scores = query_mean_scores(load_judge_scores(split, mode))
        bl_arr, mode_arr, shared = aligned_arrays(baseline_scores, scores)
        t_stat, p_val = ttest_rel(bl_arr, mode_arr)
        d = cohens_d(bl_arr, mode_arr)
        delta = mode_arr.mean() - bl_arr.mean()
        sig = "ja" if p_val < alpha_bonf else "nein"
        print(f"  {MODE_MAP[mode]:<14} {mode_arr.mean():>7.3f} {delta:>+8.3f} {p_val:>14.2e} {sig:>10} {-d:>+9.2f}")
        mode_means[mode] = (mode_arr, shared)

    # Inter-Modi-Vergleich
    print_header(f"AUFGABE 2: {split.upper()} Judge — Inter-Modi-Vergleich (paired t-test)")
    pairs = []
    for i, m1 in enumerate(graph_modes):
        for m2 in graph_modes[i+1:]:
            pairs.append((m1, m2))
    m_pairs = len(pairs)
    alpha_bonf_pairs = 0.05 / m_pairs

    print(f"\n  Bonferroni: m={m_pairs}, α'=0.05/{m_pairs} = {alpha_bonf_pairs:.4f}\n")
    print(f"  {'Vergleich':<30} {'Δ Judge':>8} {'p (t-test)':>14} {'Bonf.sig?':>10}")
    print(f"  {'-'*62}")

    for m1, m2 in pairs:
        s1 = query_mean_scores(load_judge_scores(split, m1))
        s2 = query_mean_scores(load_judge_scores(split, m2))
        a1, a2, _ = aligned_arrays(s1, s2)
        t_stat, p_val = ttest_rel(a1, a2)
        delta = a1.mean() - a2.mean()
        sig = "ja" if p_val < alpha_bonf_pairs else "nein"
        label = f"{MODE_MAP[m1]} vs. {MODE_MAP[m2]}"
        print(f"  {label:<30} {delta:>+8.3f} {p_val:>14.2e} {sig:>10}")


def aufgabe_3():
    """Kap 5.3: Matthäus-Effekt — GraphRRF vs. BM25 per Bucket."""
    print_header("AUFGABE 3: Matthäus-Effekt — GraphRRF vs. BM25 per BM25-Rang-Bucket")

    bm25_scores = load_judge_scores("dev", "bm25")
    graph_scores = load_judge_scores("dev", "lr3_full")

    bm25_means = query_mean_scores(bm25_scores)
    graph_means = query_mean_scores(graph_scores)

    bl_arr, gr_arr, shared = aligned_arrays(bm25_means, graph_means)
    diffs = gr_arr - bl_arr

    # We need BM25 qrel ranks for bucketing - approximate with mean score
    # Actually, the Matthäus-Effekt is about BM25 *qrel* rank, not judge score.
    # Without qrel data we can only report the overall t-test here.
    print("\n  Hinweis: Für die Bucket-Analyse (Rang 1, 2, 3-10, 11+, nicht gefunden)")
    print("  werden die Qrel-Ränge benötigt, nicht die Judge-Scores.")
    print("  Die Neuberechnung der t-Tests pro Bucket muss über die Qrel-Daten")
    print("  und die Run-Dateien erfolgen. Hier der Gesamt-t-Test:\n")

    t_stat, p_val = ttest_rel(bl_arr, gr_arr)
    d = cohens_d(bl_arr, gr_arr)
    print(f"  GraphRRF vs. BM25 (gesamt): t={t_stat:.3f}, p={p_val:.2e}, Cohen's d={-d:+.2f}")
    print(f"  N={len(shared)} Queries")


def aufgabe_4():
    """Kap 5.5: Laien-Queries — Modi vs. BM25."""
    print_header("AUFGABE 4: Laien-Queries — Modi vs. BM25 (paired t-test)")

    baseline_scores = query_mean_scores(load_judge_scores("layperson", BASELINE))
    graph_modes = [m for m in MODE_MAP if m != BASELINE]

    available = []
    for mode in graph_modes:
        try:
            load_judge_scores("layperson", mode)
            available.append(mode)
        except FileNotFoundError:
            pass

    m = len(available)
    alpha_bonf = 0.05 / m if m > 0 else 0.05

    print(f"\n  Verfügbare Modi: {', '.join(MODE_MAP[m] for m in available)}")
    print(f"  Bonferroni: m={m}, α'=0.05/{m} = {alpha_bonf:.4f}\n")
    print(f"  {'Modus':<14} {'Mean':>7} {'Δ BM25':>8} {'p (t-test)':>14} {'Bonf.sig?':>10} {'Cohen d':>9}")
    print(f"  {'-'*62}")

    for mode in available:
        scores = query_mean_scores(load_judge_scores("layperson", mode))
        bl_arr, mode_arr, shared = aligned_arrays(baseline_scores, scores)
        t_stat, p_val = ttest_rel(bl_arr, mode_arr)
        d = cohens_d(bl_arr, mode_arr)
        delta = mode_arr.mean() - bl_arr.mean()
        sig = "ja" if p_val < alpha_bonf else "nein"
        print(f"  {MODE_MAP[mode]:<14} {mode_arr.mean():>7.3f} {delta:>+8.3f} {p_val:>14.2e} {sig:>10} {-d:>+9.2f}")


if __name__ == "__main__":
    print("Statistik-Neuberechnung: paired t-test + Bonferroni")
    print(f"Referenzen: Sanderson & Zobel (2005), Fuhr (2017)")

    aufgabe_1_und_2("dev")
    aufgabe_3()
    aufgabe_4()

    print(f"\n{'='*70}")
    print("  Fertig. Neue p-Werte in STATISTIK_AUFGABEN.md eintragen.")
    print(f"{'='*70}")
