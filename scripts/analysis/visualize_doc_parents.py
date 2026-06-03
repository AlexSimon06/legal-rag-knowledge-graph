"""2D scatter of document embeddings, coloured by dominant Parent Concept.

Each dot is one document.  Its embedding is the mean-pool of all its concept
embeddings.  The dominant parent is the top-30 parent that contributes the
most concepts to that document; documents without any top-30 parent are grey.

Usage:
    python scripts/visualize_doc_parents.py [--method umap|tsne] [--top 30]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONCEPTS = ROOT / "data/processed/semantics/concepts.jsonl"
PARENTS_MERGED = ROOT / "data/processed/semantics/parents_merged.jsonl"
CONCEPT_EMBEDDINGS = ROOT / "data/processed/semantics/concept_embeddings.npz"


def load_data(top_n: int):
    npz = np.load(str(CONCEPT_EMBEDDINGS), allow_pickle=True)
    cid_list = [str(x) for x in npz["concept_ids"]]
    emb_matrix = npz["embeddings"].astype(np.float32)
    cid_to_idx = {c: i for i, c in enumerate(cid_list)}

    # concept -> parent label mapping (all parents, sorted by size)
    parents: list[dict] = []
    with PARENTS_MERGED.open() as f:
        for ln in f:
            pm = json.loads(ln)
            members = [c for c in pm["all_member_concept_ids"] if c in cid_to_idx]
            if members:
                parents.append({"label": pm["canonical_label"], "members": members})
    parents.sort(key=lambda p: -len(p["members"]))
    top_parents = parents[:top_n]
    top_label_set = {p["label"] for p in top_parents}

    concept_to_parent: dict[str, str] = {}
    for p in top_parents:
        for cid in p["members"]:
            concept_to_parent[cid] = p["label"]

    # doc -> list of concept ids
    doc_concepts: dict[str, list[str]] = defaultdict(list)
    with CONCEPTS.open() as f:
        for ln in f:
            c = json.loads(ln)
            doc_concepts[c["d_id"]].append(c["concept_id"])

    # build doc embeddings + dominant parent
    doc_ids, doc_vecs, doc_parent_labels = [], [], []
    for did, cids in doc_concepts.items():
        idxs = [cid_to_idx[c] for c in cids if c in cid_to_idx]
        if not idxs:
            continue
        vec = emb_matrix[idxs].mean(axis=0)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm

        parent_counts = Counter(
            concept_to_parent[c] for c in cids if c in concept_to_parent
        )
        dominant = parent_counts.most_common(1)[0][0] if parent_counts else ""

        doc_ids.append(did)
        doc_vecs.append(vec)
        doc_parent_labels.append(dominant)

    top_labels = [p["label"] for p in top_parents]
    top_member_counts = [len(p["members"]) for p in top_parents]
    return (np.array(doc_vecs), doc_parent_labels, doc_ids,
            top_labels, top_member_counts)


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
    parser.add_argument("--out", default="doc_parents_scatter.png")
    args = parser.parse_args()

    print("Loading data …")
    doc_matrix, doc_plabels, doc_ids, top_labels, top_counts = load_data(args.top)
    print(f"  {doc_matrix.shape[0]} documents,  {len(top_labels)} parent groups")

    print(f"Projecting {doc_matrix.shape[0]} documents to 2D ({args.method.upper()}) …")
    coords = project_2d(doc_matrix, args.method)

    # colours — same palette as concept-level plot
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

    bg_mask = [i for i, lbl in enumerate(doc_plabels) if lbl == ""]
    fg_groups: dict[str, list[int]] = {lbl: [] for lbl in top_labels}
    for i, lbl in enumerate(doc_plabels):
        if lbl:
            fg_groups[lbl].append(i)

    fig, ax = plt.subplots(figsize=(20, 14))
    ax.set_facecolor("#fdfdfd")
    fig.set_facecolor("white")

    ax.scatter(coords[bg_mask, 0], coords[bg_mask, 1],
               c="#d9d9d9", s=4, alpha=0.2, linewidths=0, rasterized=True,
               label=f"Sonstige  ({len(bg_mask)})", zorder=1)

    for lbl in top_labels:
        idxs = fg_groups[lbl]
        if not idxs:
            continue
        c = label_to_color[lbl]
        ax.scatter(coords[idxs, 0], coords[idxs, 1],
                   c=[c], s=10, alpha=0.55, edgecolors="white", linewidths=0.15,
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

    # centre view on the coloured (foreground) points
    fg_all = [i for i, lbl in enumerate(doc_plabels) if lbl != ""]
    if fg_all:
        fg_coords = coords[fg_all]
        pad_x = (fg_coords[:, 0].max() - fg_coords[:, 0].min()) * 0.12
        pad_y = (fg_coords[:, 1].max() - fg_coords[:, 1].min()) * 0.12
        ax.set_xlim(fg_coords[:, 0].min() - pad_x, fg_coords[:, 0].max() + pad_x)
        ax.set_ylim(fg_coords[:, 1].min() - pad_y, fg_coords[:, 1].max() + pad_y)

    ax.set_xlabel(f"{args.method.upper()} dim 1", fontsize=12)
    ax.set_ylabel(f"{args.method.upper()} dim 2", fontsize=12)
    ax.set_title(
        f"Dokument-Embeddings nach dominantem Parent Concept — Top-{n_top}  "
        f"({args.method.upper()})",
        fontsize=14, fontweight="bold", pad=15)

    ax.legend(title="Dominanter Parent  (# Dokumente)", fontsize=7,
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
