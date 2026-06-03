"""
Visualisiert die dreistufige Taxonomie (Concepts -> Parents -> ParentMerged)
als sauberes horizontales Baumdiagramm.

Usage:
    python scripts/viz_taxonomy_example.py
    python scripts/viz_taxonomy_example.py --topic "Streitwert"
    python scripts/viz_taxonomy_example.py --topic "Baurecht" --max-concepts 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DATA = Path("data/processed/semantics")
PARENTS_MERGED = DATA / "parents_merged.jsonl"
PARENTS = DATA / "parents.jsonl"
CONCEPTS_JSONL = DATA / "concepts.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def find_topic(merged: list[dict], label: str) -> dict:
    for rec in merged:
        if rec["canonical_label"].lower() == label.lower():
            return rec
    available = [r["canonical_label"] for r in merged if len(r["source_parent_ids"]) >= 3]
    raise ValueError(
        f"Topic '{label}' nicht gefunden. Beispiele mit >=3 Parents:\n"
        + "\n".join(f"  - {a}" for a in sorted(available)[:20])
    )


def build_tree(topic: dict, parents_all: list[dict], max_concepts: int):
    parent_idx = {p["parent_id"]: p for p in parents_all}

    concept_cases: dict[str, int] = {}
    if CONCEPTS_JSONL.exists():
        with CONCEPTS_JSONL.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec["concept_id"]
                concept_cases[cid] = concept_cases.get(cid, 0) + 1

    children = []
    for pid in topic["source_parent_ids"]:
        p = parent_idx.get(pid)
        if not p:
            continue
        concepts = []
        for i, (cid, clabel) in enumerate(zip(p["member_concept_ids"], p["member_labels"])):
            if i >= max_concepts:
                remaining = len(p["member_concept_ids"]) - max_concepts
                concepts.append({"label": f"+{remaining} weitere", "cases": 0, "overflow": True})
                break
            concepts.append({
                "label": clabel,
                "cases": concept_cases.get(cid, 0),
                "overflow": False,
            })
        children.append({
            "label": p["parent_label"],
            "source": p["source"],
            "concepts": concepts,
        })

    children.sort(key=lambda c: len(c["concepts"]), reverse=True)
    return children


def rounded_box(ax, cx, cy, w, h, color, text, fontsize=8, text_color="white",
                fontweight="normal", alpha=1.0, edge_color=None, linewidth=0):
    rect = mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=mpatches.BoxStyle("Round", pad=0.06),
        facecolor=color, edgecolor=edge_color or color,
        linewidth=linewidth, alpha=alpha,
    )
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, color=text_color, fontweight=fontweight,
            clip_on=True)
    return cx, cy


def draw_curve(ax, x0, y0, x1, y1, color="#B0BEC5", lw=1.0):
    mid_x = (x0 + x1) / 2
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-",
            connectionstyle=f"arc3,rad=0.0",
            color=color, lw=lw,
        ),
    )


def draw_tree(topic_label: str, children: list[dict], out_path: str):
    ROW_H = 0.42
    CONCEPT_W = 3.2
    CONCEPT_H = 0.30
    PARENT_W = 2.8
    PARENT_H = 0.34
    TOPIC_W = 2.6
    TOPIC_H = 0.50

    X_TOPIC = 1.5
    X_PARENT = 5.2
    X_CONCEPT = 9.2

    COL_TOPIC = "#1A237E"
    COL_PARENT_LLM = "#1565C0"
    COL_PARENT_SING = "#42A5F5"
    COL_CONCEPT = "#E3F2FD"
    COL_OVERFLOW = "#F5F5F5"
    COL_LINE_MAIN = "#64B5F6"
    COL_LINE_SUB = "#BBDEFB"
    TXT_DARK = "#212121"

    blocks = []
    y_cursor = 0
    for p in children:
        n = len(p["concepts"])
        block_h = n * ROW_H
        blocks.append({
            "parent": p,
            "y_start": y_cursor,
            "y_end": y_cursor + block_h,
            "y_mid": y_cursor + block_h / 2,
        })
        y_cursor += block_h + 0.25

    total_h = y_cursor
    fig_h = max(5, total_h * 0.85 + 1.5)
    fig_w = 13

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(-0.3, 11.5)
    ax.set_ylim(-total_h - 0.5, 1.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    topic_y = -total_h / 2
    rounded_box(ax, X_TOPIC, topic_y, TOPIC_W, TOPIC_H,
                COL_TOPIC, topic_label.title(),
                fontsize=11, text_color="white", fontweight="bold")

    for blk in blocks:
        p = blk["parent"]
        py = -blk["y_mid"]

        pcol = COL_PARENT_LLM if p["source"] == "llm" else COL_PARENT_SING
        tag = ""
        if p["source"] == "llm":
            tag = " *"

        rounded_box(ax, X_PARENT, py, PARENT_W, PARENT_H,
                    pcol, p["label"] + tag,
                    fontsize=7.5, text_color="white", fontweight="bold")

        draw_curve(ax, X_TOPIC + TOPIC_W / 2, topic_y,
                   X_PARENT - PARENT_W / 2, py,
                   color=COL_LINE_MAIN, lw=1.2)

        for i, c in enumerate(p["concepts"]):
            cy = -(blk["y_start"] + i * ROW_H + ROW_H / 2)

            if c["overflow"]:
                rounded_box(ax, X_CONCEPT, cy, CONCEPT_W, CONCEPT_H,
                            COL_OVERFLOW, f"... {c['label']}",
                            fontsize=7, text_color="#9E9E9E", fontweight="normal",
                            edge_color="#E0E0E0", linewidth=0.5)
            else:
                case_str = f"  [{c['cases']}]" if c["cases"] > 0 else ""
                rounded_box(ax, X_CONCEPT, cy, CONCEPT_W, CONCEPT_H,
                            COL_CONCEPT, c["label"] + case_str,
                            fontsize=7, text_color=TXT_DARK, fontweight="normal",
                            edge_color="#90CAF9", linewidth=0.5)

            draw_curve(ax, X_PARENT + PARENT_W / 2, py,
                       X_CONCEPT - CONCEPT_W / 2, cy,
                       color=COL_LINE_SUB, lw=0.7)

    leg_y = 1.3
    for x, col, lab in [
        (1.0, COL_TOPIC, "ParentMerged-Topic (S9)"),
        (4.5, COL_PARENT_LLM, "Parent-Label (S8)  * = LLM-generiert"),
        (8.8, COL_CONCEPT, "Concept (S5-S7)  [n] = Cases"),
    ]:
        rect = mpatches.FancyBboxPatch(
            (x - 0.2, leg_y - 0.1), 0.4, 0.2,
            boxstyle="round,pad=0.03", facecolor=col, edgecolor="none",
        )
        ax.add_patch(rect)
        ax.text(x + 0.35, leg_y, lab, va="center", fontsize=7.5, color=TXT_DARK)

    n_parents = len(children)
    n_concepts = sum(len(p["concepts"]) for p in children)
    ax.text(5.5, 0.7,
            f"{topic_label.title()}:  {n_parents} Parents  |  {n_concepts} Concepts",
            ha="center", fontsize=9, color="#757575", style="italic")

    plt.tight_layout(pad=0.5)
    plt.savefig(out_path, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Gespeichert: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="Kündigungsrecht")
    parser.add_argument("--max-concepts", type=int, default=6)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    merged = load_jsonl(PARENTS_MERGED)
    parents = load_jsonl(PARENTS)
    topic = find_topic(merged, args.topic)

    children = build_tree(topic, parents, max_concepts=args.max_concepts)

    out = args.out or f"taxonomie_{args.topic.lower().replace(' ', '_')}.png"
    draw_tree(topic["canonical_label"], children, out)


if __name__ == "__main__":
    main()
