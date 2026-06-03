"""Cluster-Visualisierung fuer S7/S8/S9-Artefakte.

Unterstuetzt vier Sub-Modi:

    python scripts/visualize_clusters.py stats   [--out cluster_stats.png]
    python scripts/visualize_clusters.py top     [--n 20] [--out top_clusters.png]
    python scripts/visualize_clusters.py scatter [--n 15] [--sample 5000] [--out scatter.png]
    python scripts/visualize_clusters.py docscatter [--method tsne] [--n 15] [--sample 5000]
    python scripts/visualize_clusters.py inspect --id cl_xxx | parentm_xxx | parent_xxx

Quellen:
- Concept-Cluster (S7):      data/processed/semantics/concept_clusters.jsonl
- Parent-Topics    (S8):     data/processed/semantics/parents.jsonl
- Parent-Merged    (S9):     data/processed/semantics/parents_merged.jsonl
- Concept-Embeddings (S6):   data/processed/semantics/concept_embeddings.npz

matplotlib wird nur in den Plot-Modi importiert (optional-Dependency).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEM = ROOT / "data" / "processed" / "semantics"
CONCEPT_CLUSTERS = SEM / "concept_clusters.jsonl"
CONCEPTS = SEM / "concepts.jsonl"
PARENTS = SEM / "parents.jsonl"
PARENTS_MERGED = SEM / "parents_merged.jsonl"
CONCEPT_EMBEDDINGS = SEM / "concept_embeddings.npz"


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_parents_merged() -> list[dict]:
    return list(_iter_jsonl(PARENTS_MERGED))


def _load_parents() -> list[dict]:
    return list(_iter_jsonl(PARENTS))


def _load_concept_clusters() -> list[dict]:
    return list(_iter_jsonl(CONCEPT_CLUSTERS))


def _size_distribution(sizes: list[int]) -> dict:
    if not sizes:
        return {"n": 0}
    c = Counter(sizes)
    return {
        "n": len(sizes),
        "min": min(sizes),
        "max": max(sizes),
        "mean": sum(sizes) / len(sizes),
        "median": statistics.median(sizes),
        "singletons": c.get(1, 0),
        "multi": sum(v for k, v in c.items() if k > 1),
        "buckets": {
            "1": c.get(1, 0),
            "2-5": sum(v for k, v in c.items() if 2 <= k <= 5),
            "6-10": sum(v for k, v in c.items() if 6 <= k <= 10),
            "11-20": sum(v for k, v in c.items() if 11 <= k <= 20),
            "21-50": sum(v for k, v in c.items() if 21 <= k <= 50),
            "51+": sum(v for k, v in c.items() if k >= 51),
        },
    }


def _print_dist(name: str, dist: dict) -> None:
    print(f"\n== {name} ==")
    if not dist.get("n"):
        print("  (leer)")
        return
    print(f"  Anzahl:       {dist['n']}")
    print(f"  Singletons:   {dist['singletons']}  ({dist['singletons'] / dist['n']:.1%})")
    print(f"  Multi:        {dist['multi']}  ({dist['multi'] / dist['n']:.1%})")
    print(f"  Groessen:     min={dist['min']}  median={dist['median']}  mean={dist['mean']:.2f}  max={dist['max']}")
    print("  Buckets:")
    for k, v in dist["buckets"].items():
        print(f"    {k:<6} {v}")


def cmd_stats(args: argparse.Namespace) -> int:
    """Groessenverteilung von Concept-Cluster (S7) und Parent-Merged (S9)."""
    clusters = _load_concept_clusters()
    parents_m = _load_parents_merged()

    cluster_sizes = [int(c.get("size") or len(c.get("concept_ids", []))) for c in clusters]
    parentm_sizes = [len(p.get("all_member_concept_ids", [])) for p in parents_m]

    dist_c = _size_distribution(cluster_sizes)
    dist_p = _size_distribution(parentm_sizes)
    _print_dist("Concept-Cluster (S7)", dist_c)
    _print_dist("Parent-Merged (S9)", dist_p)

    if args.out:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, sizes, title in (
            (axes[0], cluster_sizes, f"S7 Concept-Cluster (n={len(cluster_sizes)})"),
            (axes[1], parentm_sizes, f"S9 Parent-Merged (n={len(parentm_sizes)})"),
        ):
            if not sizes:
                ax.set_title(title + " — leer")
                continue
            bins = [0.5, 1.5, 2.5, 5.5, 10.5, 20.5, 50.5, max(100.5, max(sizes) + 0.5)]
            ax.hist(sizes, bins=bins, edgecolor="black", color="#4C78A8")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Cluster-Groesse (log)")
            ax.set_ylabel("Anzahl Cluster (log)")
            ax.set_title(title)
        fig.tight_layout()
        out = Path(args.out)
        fig.savefig(out, dpi=150)
        print(f"\nPNG -> {out}")
    return 0


def cmd_top(args: argparse.Namespace) -> int:
    """Top-N groesste ParentMerged-Topics (canonical_label + Member-Count)."""
    parents_m = _load_parents_merged()
    parents = {p["parent_id"]: p for p in _load_parents()}
    ranked = sorted(
        parents_m, key=lambda p: len(p.get("all_member_concept_ids", [])), reverse=True
    )[: args.n]

    print(f"\n== Top-{args.n} ParentMerged-Topics ==")
    for i, pm in enumerate(ranked, 1):
        n_c = len(pm.get("all_member_concept_ids", []))
        n_parents = len(pm.get("source_parent_ids", []))
        label = pm.get("canonical_label", "?")
        sample_labels: list[str] = []
        for pid in pm.get("source_parent_ids", [])[:5]:
            sample_labels.append(parents.get(pid, {}).get("parent_label", pid))
        sample = ", ".join(sample_labels)
        print(f"{i:>3}. {label!r:<45}  concepts={n_c:<4}  parents={n_parents:<3}  e.g. [{sample}]")

    if args.out:
        import matplotlib.pyplot as plt

        labels = [p.get("canonical_label", "?") for p in ranked][::-1]
        sizes = [len(p.get("all_member_concept_ids", [])) for p in ranked][::-1]
        fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(labels))))
        ax.barh(range(len(labels)), sizes, color="#4C78A8")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Anzahl Member-Concepts")
        ax.set_title(f"Top-{args.n} ParentMerged-Topics")
        fig.tight_layout()
        fig.savefig(args.out, dpi=150)
        print(f"\nPNG -> {args.out}")
    return 0


def _reduce_2d(emb, method: str, seed: int):
    """Reduziert N x D auf N x 2. method in {pca, tsne, umap}."""
    if method == "pca":
        from sklearn.decomposition import PCA

        red = PCA(n_components=2, random_state=seed)
        xy = red.fit_transform(emb)
        var = red.explained_variance_ratio_ * 100
        axis_labels = (f"PC1 ({var[0]:.1f}%)", f"PC2 ({var[1]:.1f}%)")
        return xy, axis_labels
    if method == "tsne":
        from sklearn.manifold import TSNE

        red = TSNE(
            n_components=2,
            random_state=seed,
            perplexity=30,
            init="pca",
            learning_rate="auto",
        )
        xy = red.fit_transform(emb)
        return xy, ("t-SNE 1", "t-SNE 2")
    if method == "umap":
        try:
            import umap  # type: ignore
        except ImportError as e:
            raise SystemExit(
                "umap-learn ist nicht installiert. `pip install umap-learn` oder --method tsne."
            ) from e
        red = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15, min_dist=0.1)
        xy = red.fit_transform(emb)
        return xy, ("UMAP 1", "UMAP 2")
    raise SystemExit(f"Unbekannte --method {method!r} (erlaubt: pca, tsne, umap)")


def cmd_scatter(args: argparse.Namespace) -> int:
    """2D-Scatter der Concept-Embeddings, farbig nach ParentMerged-Topics.

    --method {pca, tsne, umap}: Projektionsverfahren.
    --color-mode {topN, all-multi}: Top-N hervorheben ODER alle Multi-Cluster faerben.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if not CONCEPT_EMBEDDINGS.exists():
        print(
            f"{CONCEPT_EMBEDDINGS} fehlt. Erst `legalrag embed-concepts` ausfuehren.",
            file=sys.stderr,
        )
        return 1
    #concept_ids sind als Object-Array (Strings) gespeichert -> allow_pickle=True
    z = np.load(CONCEPT_EMBEDDINGS, allow_pickle=True)
    ids = [str(x) for x in z["concept_ids"]]
    emb = z["embeddings"].astype("float32")
    id_to_idx = {cid: i for i, cid in enumerate(ids)}
    parents_m = _load_parents_merged()
    parents_m_sorted = sorted(
        parents_m, key=lambda p: len(p.get("all_member_concept_ids", [])), reverse=True
    )
    top_ranked = parents_m_sorted[: args.n]

    rng = np.random.default_rng(args.seed)
    n_total = emb.shape[0]
    if args.sample and args.sample < n_total:
        sample_idx = rng.choice(n_total, size=args.sample, replace=False)
    else:
        sample_idx = np.arange(n_total)
    idx_to_pos = {int(g): i for i, g in enumerate(sample_idx)}

    print(f"Reduziere {len(sample_idx)}/{n_total} Embeddings via {args.method} ...")
    xy, axis_labels = _reduce_2d(emb[sample_idx], args.method, args.seed)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter(
        xy[:, 0], xy[:, 1], s=4, c="#d8d8d8", alpha=0.35, linewidths=0, label=None
    )

    cmap = plt.get_cmap("tab20")
    legend_entries: list[tuple] = []

    if args.color_mode == "all-multi":
        #Alle Multi-Member-Topics farbig, Singletons bleiben grau
        multi = [p for p in parents_m_sorted if len(p.get("all_member_concept_ids", [])) > 1]
        for rank, pm in enumerate(multi):
            cids = pm.get("all_member_concept_ids", [])
            positions = [idx_to_pos[id_to_idx[cid]] for cid in cids
                         if cid in id_to_idx and id_to_idx[cid] in idx_to_pos]
            if not positions:
                continue
            color = cmap(rank % 20)
            ax.scatter(
                xy[positions, 0], xy[positions, 1], s=12,
                color=color, alpha=0.8, linewidths=0, label=None,
            )
        #Beschrifte die Top-N Topics direkt am Zentrum ihres Clusters
        for rank, pm in enumerate(top_ranked):
            cids = pm.get("all_member_concept_ids", [])
            positions = [idx_to_pos[id_to_idx[cid]] for cid in cids
                         if cid in id_to_idx and id_to_idx[cid] in idx_to_pos]
            if not positions:
                continue
            cx, cy = xy[positions, 0].mean(), xy[positions, 1].mean()
            ax.annotate(
                f"{pm.get('canonical_label', '?')} ({len(cids)})",
                xy=(cx, cy), xytext=(cx, cy),
                fontsize=9, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.5, alpha=0.85),
            )
    else:  # topN
        for rank, pm in enumerate(top_ranked):
            cids = pm.get("all_member_concept_ids", [])
            positions = [idx_to_pos[id_to_idx[cid]] for cid in cids
                         if cid in id_to_idx and id_to_idx[cid] in idx_to_pos]
            if not positions:
                continue
            color = cmap(rank % 20)
            ax.scatter(
                xy[positions, 0], xy[positions, 1], s=18,
                color=color, alpha=0.85, linewidths=0,
                label=f"{pm.get('canonical_label', '?')} ({len(cids)})",
            )
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(
        f"Concept-Embeddings ({args.method.upper()}, {args.color_mode}) — "
        f"sample={len(sample_idx)}/{n_total}"
    )
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=150)
    print(f"PNG -> {out}")
    return 0


def cmd_docscatter(args: argparse.Namespace) -> int:
    """2D-Scatter der Dokument-Embeddings, farbig nach dominantem ParentMerged.

    - Dokument-Embedding = Mittelwert der Concept-Embeddings aller im Dokument erwaehnten Concepts.
    - Label (Farbe) = dominantes ParentMerged-Topic (per Majority-Vote ueber die Concepts des Docs).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if not CONCEPT_EMBEDDINGS.exists():
        print(f"{CONCEPT_EMBEDDINGS} fehlt.", file=sys.stderr)
        return 1
    if not CONCEPTS.exists():
        print(f"{CONCEPTS} fehlt.", file=sys.stderr)
        return 1

    print("Lade Concept-Embeddings ...")
    z = np.load(CONCEPT_EMBEDDINGS, allow_pickle=True)
    ids = [str(x) for x in z["concept_ids"]]
    emb = z["embeddings"].astype("float32")
    cid_to_idx = {cid: i for i, cid in enumerate(ids)}

    print("Lade ParentMerged-Map ...")
    parents_m = _load_parents_merged()
    cid_to_pmid: dict[str, str] = {}
    pmid_to_label: dict[str, str] = {}
    pmid_to_size: dict[str, int] = {}
    for pm in parents_m:
        pmid = pm["parent_merged_id"]
        pmid_to_label[pmid] = pm.get("canonical_label", "?")
        members = pm.get("all_member_concept_ids", [])
        pmid_to_size[pmid] = len(members)
        for cid in members:
            cid_to_pmid[cid] = pmid

    print(f"Aggregiere Concepts zu Dokumenten aus {CONCEPTS.name} ...")
    doc_to_cids: dict[str, list[str]] = {}
    for rec in _iter_jsonl(CONCEPTS):
        d_id = rec.get("d_id")
        cid = rec.get("concept_id")
        if d_id and cid and cid in cid_to_idx:
            doc_to_cids.setdefault(d_id, []).append(cid)
    print(f"  {len(doc_to_cids)} Dokumente mit mind. 1 Concept")

    #Dokument-Embedding = Mean der Concept-Embeddings + dominantes Topic per Majority
    d_ids = sorted(doc_to_cids.keys())
    doc_emb = np.zeros((len(d_ids), emb.shape[1]), dtype="float32")
    doc_labels: list[str | None] = []
    for i, d_id in enumerate(d_ids):
        cids = doc_to_cids[d_id]
        idxs = [cid_to_idx[c] for c in cids]
        doc_emb[i] = emb[idxs].mean(axis=0)
        pmids = [cid_to_pmid.get(c) for c in cids if c in cid_to_pmid]
        if pmids:
            doc_labels.append(Counter(pmids).most_common(1)[0][0])
        else:
            doc_labels.append(None)

    rng = np.random.default_rng(args.seed)
    n_total = len(d_ids)
    if args.sample and args.sample < n_total:
        pick = rng.choice(n_total, size=args.sample, replace=False)
        doc_emb = doc_emb[pick]
        d_ids = [d_ids[i] for i in pick]
        doc_labels = [doc_labels[i] for i in pick]

    print(f"Reduziere {len(d_ids)}/{n_total} Dokumente via {args.method} ...")
    xy, axis_labels = _reduce_2d(doc_emb, args.method, args.seed)

    #Gruppiere Dokumente nach dominantem Topic und zeichne jede Gruppe in eigener Farbe
    topic_to_positions: dict[str, list[int]] = {}
    for i, pmid in enumerate(doc_labels):
        if pmid is None:
            continue
        topic_to_positions.setdefault(pmid, []).append(i)

    #Top-N nach (Doc-Haeufigkeit in dieser Visualisierung) fuer Farbe/Beschriftung
    ranked_pmids = sorted(
        topic_to_positions.keys(), key=lambda p: len(topic_to_positions[p]), reverse=True
    )
    top_pmids = ranked_pmids[: args.n]
    top_set = set(top_pmids)

    fig, ax = plt.subplots(figsize=(12, 8))
    #Hintergrund: Docs ohne Topic oder nicht in Top-N
    bg_pos = [i for i, p in enumerate(doc_labels) if p is None or p not in top_set]
    if bg_pos:
        ax.scatter(
            xy[bg_pos, 0], xy[bg_pos, 1], s=10, c="#d8d8d8",
            alpha=0.45, linewidths=0, label=None,
        )

    cmap = plt.get_cmap("tab20")
    for rank, pmid in enumerate(top_pmids):
        positions = topic_to_positions[pmid]
        color = cmap(rank % 20)
        ax.scatter(
            xy[positions, 0], xy[positions, 1], s=22,
            color=color, alpha=0.85, linewidths=0,
            label=f"{pmid_to_label.get(pmid, '?')} ({len(positions)})",
        )

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(
        f"Dokument-Embeddings ({args.method.upper()}) — "
        f"Farbe = dominantes Topic (Top-{args.n}) — "
        f"{len(d_ids)}/{n_total} Docs"
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=150)
    print(f"PNG -> {out}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Zeigt die Mitglieder eines Cluster / Parent / ParentMerged."""
    target = args.id
    concepts_by_id: dict[str, str] = {}
    # Concept-Label-Map einmal laden (aus concept_clusters reicht)
    for c in _load_concept_clusters():
        for cid, lab in zip(c.get("concept_ids", []), c.get("labels", [])):
            concepts_by_id.setdefault(cid, lab)

    if target.startswith("cl_"):
        hit = next((c for c in _load_concept_clusters() if c["cluster_id"] == target), None)
        if not hit:
            print(f"Cluster {target} nicht gefunden.", file=sys.stderr)
            return 1
        print(f"Cluster {target} (size={hit.get('size')})")
        for lab in hit.get("labels", []):
            print(f"  - {lab}")
        return 0

    if target.startswith("parent_"):
        hit = next((p for p in _load_parents() if p["parent_id"] == target), None)
        if not hit:
            print(f"Parent {target} nicht gefunden.", file=sys.stderr)
            return 1
        print(
            f"Parent {target}: label={hit['parent_label']!r}  "
            f"source={hit.get('source')}  cluster={hit.get('cluster_id')}"
        )
        for lab in hit.get("member_labels", []):
            print(f"  - {lab}")
        return 0

    if target.startswith("parentm_"):
        hit = next(
            (p for p in _load_parents_merged() if p["parent_merged_id"] == target), None
        )
        if not hit:
            print(f"ParentMerged {target} nicht gefunden.", file=sys.stderr)
            return 1
        print(
            f"ParentMerged {target}: label={hit['canonical_label']!r}  "
            f"concepts={len(hit.get('all_member_concept_ids', []))}"
        )
        for cid in hit.get("all_member_concept_ids", [])[: args.limit]:
            print(f"  - {cid}  {concepts_by_id.get(cid, '?')}")
        rest = len(hit.get("all_member_concept_ids", [])) - args.limit
        if rest > 0:
            print(f"  ... (+{rest} weitere)")
        return 0

    print(
        f"Unbekanntes Praefix in --id '{target}'. Erwartet: cl_*, parent_*, parentm_*",
        file=sys.stderr,
    )
    return 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats", help="Groessenverteilung S7/S9")
    p_stats.add_argument("--out", type=str, default=None, help="optional PNG-Pfad")
    p_stats.set_defaults(func=cmd_stats)

    p_top = sub.add_parser("top", help="Top-N groesste ParentMerged-Topics")
    p_top.add_argument("--n", type=int, default=20)
    p_top.add_argument("--out", type=str, default=None, help="optional PNG-Pfad")
    p_top.set_defaults(func=cmd_top)

    p_sc = sub.add_parser("scatter", help="2D-Scatter der Concept-Embeddings")
    p_sc.add_argument("--method", choices=["pca", "tsne", "umap"], default="pca",
                      help="Projektionsverfahren (default pca)")
    p_sc.add_argument("--color-mode", choices=["topN", "all-multi"], default="all-multi",
                      help="Faerbung (default all-multi)")
    p_sc.add_argument("--n", type=int, default=15, help="Top-N zum Beschriften/Hervorheben")
    p_sc.add_argument("--sample", type=int, default=5000, help="Concepts fuer Projektion (0=alle)")
    p_sc.add_argument("--seed", type=int, default=42)
    p_sc.add_argument("--out", type=str, default="cluster_scatter.png")
    p_sc.set_defaults(func=cmd_scatter)

    p_ds = sub.add_parser("docscatter", help="2D-Scatter der Dokument-Embeddings")
    p_ds.add_argument("--method", choices=["pca", "tsne", "umap"], default="tsne",
                      help="Projektionsverfahren (default tsne)")
    p_ds.add_argument("--n", type=int, default=15, help="Top-N Topics fuer Farbe/Legende")
    p_ds.add_argument("--sample", type=int, default=5000, help="Anzahl Docs (0=alle)")
    p_ds.add_argument("--seed", type=int, default=42)
    p_ds.add_argument("--out", type=str, default="doc_scatter.png")
    p_ds.set_defaults(func=cmd_docscatter)

    p_in = sub.add_parser("inspect", help="Members eines Cluster/Parent/ParentMerged")
    p_in.add_argument("--id", type=str, required=True)
    p_in.add_argument("--limit", type=int, default=50)
    p_in.set_defaults(func=cmd_inspect)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
