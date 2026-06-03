"""2D scatter of individual concept embeddings, coloured by their Parent Concept.

Each dot is one concept embedding from the NPZ file.  Concepts belonging to
the top-N largest Parent-Merged groups are coloured by parent; all remaining
concepts are shown in light grey ("Sonstige").

The parent centroid is marked with a large outlined marker + label.

Usage:
    python scripts/visualize_parent_concepts.py [--method umap|tsne] [--top 30]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PARENTS_MERGED = ROOT / "data/processed/semantics/parents_merged.jsonl"
CONCEPT_EMBEDDINGS = ROOT / "data/processed/semantics/concept_embeddings.npz"


def load_data(top_n: int):
    """Load concept embeddings and map each to its parent group.

    Returns
    -------
    emb_matrix : (N, D) float32
    parent_label_per_concept : list[str]   – label or "" for non-top
    top_labels : list[str]                 – ordered by member count desc
    top_counts : list[int]
    """
    npz = np.load(str(CONCEPT_EMBEDDINGS), allow_pickle=True)
    cid_list = [str(x) for x in npz["concept_ids"]]
    emb_matrix = npz["embeddings"].astype(np.float32)
    cid_to_idx = {c: i for i, c in enumerate(cid_list)}

    parents: list[dict] = []
    with PARENTS_MERGED.open() as f:
        for ln in f:
            pm = json.loads(ln)
            members = [c for c in pm["all_member_concept_ids"] if c in cid_to_idx]
            if members:
                parents.append({
                    "label": pm["canonical_label"],
                    "members": members,
                })

    parents.sort(key=lambda p: -len(p["members"]))
    top_parents = parents[:top_n]

    concept_to_parent: dict[str, str] = {}
    for p in top_parents:
        for cid in p["members"]:
            concept_to_parent[cid] = p["label"]

    parent_label_per_concept = [
        concept_to_parent.get(cid, "") for cid in cid_list
    ]
    top_labels = [p["label"] for p in top_parents]
    top_counts = [len(p["members"]) for p in top_parents]

    return emb_matrix, parent_label_per_concept, top_labels, top_counts, cid_to_idx


def project_2d(matrix: np.ndarray, method: str) -> np.ndarray:
    if method == "umap":
        import umap
        reducer = umap.UMAP(n_components=2, metric="cosine",
                            n_neighbors=30, min_dist=0.25, random_state=42)
        return reducer.fit_transform(matrix)
    else:
        from sklearn.manifold import TSNE
        return TSNE(n_components=2, metric="cosine", perplexity=40,
                    random_state=42, init="pca").fit_transform(matrix)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["umap", "tsne"], default="umap")
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--out", default="parent_concepts_scatter.png")
    args = parser.parse_args()

    print("Loading data …")
    emb, plabels, top_labels, top_counts, cid_to_idx = load_data(args.top)
    print(f"  {emb.shape[0]} concepts,  {len(top_labels)} parent groups")

    print(f"Projecting all {emb.shape[0]} concepts to 2D ({args.method.upper()}) …")
    coords = project_2d(emb, args.method)

    n_top = len(top_labels)
    cmap = plt.colormaps["tab20"]
    cmap_b = plt.colormaps["tab20b"]
    color_list = []
    for i in range(n_top):
        if i < 20:
            color_list.append(cmap(i / 20))
        else:
            color_list.append(cmap_b((i - 20) / 20))
    label_to_color = {lbl: color_list[i] for i, lbl in enumerate(top_labels)}

    bg_mask = [i for i, lbl in enumerate(plabels) if lbl == ""]
    fg_groups: dict[str, list[int]] = {lbl: [] for lbl in top_labels}
    for i, lbl in enumerate(plabels):
        if lbl:
            fg_groups[lbl].append(i)

    fig, ax = plt.subplots(figsize=(20, 14))
    ax.set_facecolor("#fdfdfd")
    fig.set_facecolor("white")

    ax.scatter(coords[bg_mask, 0], coords[bg_mask, 1],
               c="#d9d9d9", s=4, alpha=0.25, linewidths=0, rasterized=True,
               label=f"Sonstige  ({len(bg_mask)})", zorder=1)

    for lbl in top_labels:
        idxs = fg_groups[lbl]
        c = label_to_color[lbl]
        ax.scatter(coords[idxs, 0], coords[idxs, 1],
                   c=[c], s=14, alpha=0.6, edgecolors="white", linewidths=0.2,
                   rasterized=True, zorder=2,
                   label=f"{lbl}  ({len(idxs)})")

        cx, cy = coords[idxs, 0].mean(), coords[idxs, 1].mean()
        ax.scatter(cx, cy, c=[c], s=90, marker="D",
                   edgecolors="black", linewidths=0.8, zorder=4)
        ax.annotate(lbl, (cx, cy), fontsize=7, fontweight="bold",
                    textcoords="offset points", xytext=(7, 7),
                    bbox=dict(boxstyle="round,pad=0.2",
                              fc="white", ec=c, alpha=0.88, lw=1.0),
                    zorder=5)

    ax.set_xlabel(f"{args.method.upper()} dim 1", fontsize=12)
    ax.set_ylabel(f"{args.method.upper()} dim 2", fontsize=12)
    ax.set_title(
        f"Concept Embeddings nach Parent Concept — Top-{n_top}  "
        f"({args.method.upper()})",
        fontsize=14, fontweight="bold", pad=15)

    ax.legend(title="Parent Concept  (# Concepts)", fontsize=7,
              title_fontsize=9, markerscale=1.8, framealpha=0.92,
              loc="upper left", bbox_to_anchor=(1.01, 1.0),
              borderaxespad=0, ncol=1)
    ax.grid(True, alpha=0.12)
    fig.tight_layout()
    fig.subplots_adjust(right=0.72)

    out_path = ROOT / args.out
    fig.savefig(str(out_path), dpi=200, bbox_inches="tight")
    print(f"Saved → {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
