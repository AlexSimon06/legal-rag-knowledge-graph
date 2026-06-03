#!/usr/bin/env python3
"""
Graph-Augmented Bi-Encoder Fine-Tuning für Dense Legal Retrieval.

Trainiert ein SentenceTransformer-Modell auf GerDaLIR-Qrels, Graph-augmentierten
Soft-Positives und LLM-Judge-Daten:
  1a. Contrastive (MultipleNegativesRankingLoss) auf Train-Qrels
  1b. Hard-Negative Triplets aus Judge-Daten (TripletLoss)
  1c. Graph Soft-Positives (CosineSimilarityLoss, Jaccard-gewichtet)
  1d. Graph Hard-Negative Triplets (TripletLoss)
  2.  Graded (CosineSimilarityLoss) auf LLM-Judge-Paare (optional)

Concept-Enrichment: Case-Texte werden mit Graph-Konzepten angereichert,
z.B. "Rechtsbegriffe: Eigenbedarf, Mietrecht, ...\n\n<Fall-Text>"

Nutzung:
    python scripts/train_dense_retriever.py \
        --data-dir data \
        --output-dir models/dense_legal \
        --epochs 3 \
        --batch-size 16
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ── Data Loading ─────────────────────────────────────────────────────────
# Unterstützt zwei Layouts:
#   A) Konsolidiert (colab_data):  queries.tsv, qrels.tsv, judge.jsonl, concepts.jsonl
#   B) Original (data/):           queries/<split>.tsv, qrels/<split>.tsv, processed/judge/dev_*.jsonl

def load_queries(data_dir: Path, split: str) -> dict[str, str]:
    """Lädt Queries für einen Split. Unterstützt konsolidierte und Original-TSVs."""
    consolidated = data_dir / "queries.tsv"
    if consolidated.exists():
        out: dict[str, str] = {}
        with consolidated.open(encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[2] == split:
                    out[parts[0]] = parts[1]
        return out
    path = data_dir / "queries" / f"queries.{split}.tsv"
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                out[parts[0]] = parts[1]
    return out


def load_qrels(data_dir: Path, split: str) -> list[tuple[str, str]]:
    """Lädt Qrels für einen Split. Unterstützt konsolidierte und Original-TSVs."""
    consolidated = data_dir / "qrels.tsv"
    if consolidated.exists():
        rows: list[tuple[str, str]] = []
        with consolidated.open(encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3 and parts[2] == split:
                    rows.append((parts[0], parts[1]))
        return rows
    path = data_dir / "qrels" / f"qrels.{split}.tsv"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                rows.append((parts[0], parts[1]))
    return rows


def load_case_texts(data_dir: Path, max_chars: int = 3000) -> dict[str, str]:
    """Lädt Cases aus collection.tsv, truncated auf max_chars."""
    path = data_dir / "collection.tsv"
    cases: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                cases[parts[0]].append(parts[1])
    return {
        cid: "\n".join(passages)[:max_chars]
        for cid, passages in cases.items()
    }


def load_judge_data(data_dir: Path, prefix: str = "dev_") -> dict[tuple[str, str], int]:
    """Lädt LLM-Judge-Paare. Unterstützt konsolidierte und Original-JSONLs."""
    consolidated = data_dir / "judge.jsonl"
    if consolidated.exists():
        judged: dict[tuple[str, str], int] = {}
        with consolidated.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                judged[(rec["q_id"], rec["d_id"])] = int(rec["relevance"])
        return judged
    judge_dir = data_dir / "processed" / "judge"
    if not judge_dir.exists():
        return {}
    judged = {}
    for fpath in sorted(judge_dir.glob(f"{prefix}*.jsonl")):
        with fpath.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("relevance") is None:
                    continue
                pair = (rec["q_id"], rec["d_id"])
                if pair not in judged:
                    judged[pair] = int(rec["relevance"])
    return judged


# ── Knowledge Graph ──────────────────────────────────────────────────────

def load_graph_concepts(data_dir: Path) -> tuple[
    dict[str, set[str]],  # concepts_per_case
    dict[str, set[str]],  # concept_to_cases
    dict[str, str],       # concept_labels
]:
    """Lädt concept_id→case und concept_id→label aus concepts.jsonl."""
    concepts_per_case: dict[str, set[str]] = defaultdict(set)
    concept_to_cases: dict[str, set[str]] = defaultdict(set)
    concept_labels: dict[str, str] = {}

    path = data_dir / "concepts.jsonl"
    if not path.exists():
        path = data_dir / "processed" / "semantics" / "concepts.jsonl"
    if not path.exists():
        print("  WARNUNG: concepts.jsonl nicht gefunden — Graph-Augmentierung deaktiviert")
        return concepts_per_case, concept_to_cases, concept_labels

    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            d_id = rec["d_id"]
            cid = rec["concept_id"]
            concepts_per_case[d_id].add(cid)
            concept_to_cases[cid].add(d_id)
            if cid not in concept_labels:
                concept_labels[cid] = rec.get("normalized_label") or rec.get("label", "")

    print(f"  Graph: {len(concept_labels)} Concepts, {len(concepts_per_case)} Cases")
    return concepts_per_case, concept_to_cases, concept_labels


def enrich_case_texts(
    case_texts: dict[str, str],
    concepts_per_case: dict[str, set[str]],
    concept_labels: dict[str, str],
    max_concepts: int = 10,
    max_chars: int = 3000,
) -> dict[str, str]:
    """Reichert Case-Texte mit Concept-Labels als Prefix an."""
    enriched = {}
    for cid, text in case_texts.items():
        cids = concepts_per_case.get(cid, set())
        if cids:
            labels = [concept_labels.get(c, "") for c in list(cids)[:max_concepts]]
            labels = [l for l in labels if l]
            if labels:
                text = "Rechtsbegriffe: " + ", ".join(labels) + "\n\n" + text
        enriched[cid] = text[:max_chars]
    return enriched


def build_graph_soft_positives(
    queries: dict[str, str],
    qrels: list[tuple[str, str]],
    case_texts: dict[str, str],
    concepts_per_case: dict[str, set[str]],
    concept_to_cases: dict[str, set[str]],
    jaccard_min: float = 0.15,
    max_siblings: int = 20,
) -> list:
    """Erzeugt Soft-Positive-Paare über Concept-Jaccard-Ähnlichkeit."""
    from sentence_transformers import InputExample

    examples = []
    for q_id, case_id in tqdm(qrels, desc="Graph Soft-Positives"):
        if q_id not in queries:
            continue
        case_concepts = concepts_per_case.get(case_id, set())
        if not case_concepts:
            continue

        candidate_cases: set[str] = set()
        for cid in case_concepts:
            candidate_cases.update(concept_to_cases.get(cid, set()))
        candidate_cases.discard(case_id)

        sibling_scores: list[tuple[str, float]] = []
        for sib_id in candidate_cases:
            sib_concepts = concepts_per_case.get(sib_id, set())
            if not sib_concepts:
                continue
            jaccard = len(case_concepts & sib_concepts) / len(case_concepts | sib_concepts)
            if jaccard >= jaccard_min:
                sibling_scores.append((sib_id, jaccard))

        sibling_scores.sort(key=lambda x: -x[1])
        for sib_id, jaccard in sibling_scores[:max_siblings]:
            if sib_id not in case_texts:
                continue
            examples.append(InputExample(
                texts=[queries[q_id], case_texts[sib_id]],
                label=jaccard,
            ))

    return examples


def build_graph_hard_negatives(
    queries: dict[str, str],
    qrels: list[tuple[str, str]],
    case_texts: dict[str, str],
    concepts_per_case: dict[str, set[str]],
    concept_to_cases: dict[str, set[str]],
    max_negatives: int = 5,
    max_qrels: int = 5000,
) -> list:
    """Erzeugt Hard-Negative-Triplets: Cases mit minimalem Concept-Overlap."""
    from sentence_transformers import InputExample

    triplets = []
    for q_id, case_id in tqdm(qrels[:max_qrels], desc="Graph Hard-Negatives"):
        if q_id not in queries:
            continue
        case_concepts = concepts_per_case.get(case_id, set())
        if not case_concepts:
            continue

        candidate_cases: set[str] = set()
        for cid in case_concepts:
            candidate_cases.update(concept_to_cases.get(cid, set()))
        candidate_cases.discard(case_id)

        hard_negs: list[tuple[str, float]] = []
        for sib_id in candidate_cases:
            sib_concepts = concepts_per_case.get(sib_id, set())
            if not sib_concepts:
                continue
            jaccard = len(case_concepts & sib_concepts) / len(case_concepts | sib_concepts)
            if 0.01 < jaccard < 0.10:
                hard_negs.append((sib_id, jaccard))

        random.shuffle(hard_negs)
        for neg_id, _ in hard_negs[:max_negatives]:
            if neg_id not in case_texts or case_id not in case_texts:
                continue
            triplets.append(InputExample(
                texts=[queries[q_id], case_texts[case_id], case_texts[neg_id]],
            ))

    return triplets


# ── Training ─────────────────────────────────────────────────────────────

def build_contrastive_examples(
    queries: dict[str, str],
    qrels: list[tuple[str, str]],
    case_texts: dict[str, str],
) -> list:
    """Positive Paare (query, case) für MultipleNegativesRankingLoss."""
    from sentence_transformers import InputExample

    examples = []
    skipped = 0
    for q_id, case_id in qrels:
        if q_id not in queries or case_id not in case_texts:
            skipped += 1
            continue
        examples.append(InputExample(
            texts=[queries[q_id], case_texts[case_id]],
        ))
    if skipped:
        print(f"  Übersprungen: {skipped} Paare (Query oder Case fehlt)")
    return examples


def build_graded_examples(
    queries: dict[str, str],
    case_texts: dict[str, str],
    judge_data: dict[tuple[str, str], int],
    scale_max: int = 2,
) -> list:
    """Graded Paare (query, case, label) für CosineSimilarityLoss."""
    from sentence_transformers import InputExample

    examples = []
    for (q_id, d_id), relevance in judge_data.items():
        if q_id not in queries or d_id not in case_texts:
            continue
        label = float(relevance) / float(scale_max)
        examples.append(InputExample(
            texts=[queries[q_id], case_texts[d_id]],
            label=label,
        ))
    return examples


def build_hard_negative_triplets(
    queries: dict[str, str],
    case_texts: dict[str, str],
    qrels_set: set[tuple[str, str]],
    judge_data: dict[tuple[str, str], int],
) -> list:
    """Triplets (query, positive, hard_negative) aus Judge-Daten.

    Positive: Qrel-Dokument. Negative: Judge=0 Dokument für dieselbe Query.
    """
    from sentence_transformers import InputExample

    positives_by_q: dict[str, list[str]] = defaultdict(list)
    for q_id, d_id in qrels_set:
        positives_by_q[q_id].append(d_id)

    negatives_by_q: dict[str, list[str]] = defaultdict(list)
    for (q_id, d_id), rel in judge_data.items():
        if rel == 0 and (q_id, d_id) not in qrels_set:
            negatives_by_q[q_id].append(d_id)

    triplets = []
    for q_id in positives_by_q:
        if q_id not in queries or q_id not in negatives_by_q:
            continue
        for pos_id in positives_by_q[q_id]:
            if pos_id not in case_texts:
                continue
            for neg_id in negatives_by_q[q_id]:
                if neg_id not in case_texts:
                    continue
                triplets.append(InputExample(
                    texts=[queries[q_id], case_texts[pos_id], case_texts[neg_id]],
                ))
    return triplets


def train(
    model_name: str,
    output_dir: Path,
    contrastive_examples: list,
    graded_examples: list | None = None,
    triplet_examples: list | None = None,
    graph_soft_examples: list | None = None,
    graph_hard_negatives: list | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    warmup_ratio: float = 0.1,
    lr: float = 2e-5,
    use_graded_stage: bool = True,
) -> None:
    from sentence_transformers import SentenceTransformer, losses
    from torch.utils.data import DataLoader

    print(f"\nLade Modell: {model_name}")
    model = SentenceTransformer(model_name)

    # Stufe 1: Contrastive + Graph
    print(f"\n{'='*60}")
    print(f"  Stufe 1: Contrastive + Graph")
    print(f"  Epochs: {epochs}, Batch: {batch_size}, LR: {lr}")
    print(f"{'='*60}")

    train_objectives = []

    # 1a) Contrastive (Qrels)
    loader_contrastive = DataLoader(
        contrastive_examples, shuffle=True, batch_size=batch_size,
    )
    loss_contrastive = losses.MultipleNegativesRankingLoss(model)
    train_objectives.append((loader_contrastive, loss_contrastive))
    print(f"  1a) MNRL: {len(contrastive_examples)} Paare")

    # 1b) Judge Hard-Negative Triplets
    if triplet_examples:
        loader_triplet = DataLoader(
            triplet_examples, shuffle=True, batch_size=batch_size,
        )
        loss_triplet = losses.TripletLoss(model)
        train_objectives.append((loader_triplet, loss_triplet))
        print(f"  1b) TripletLoss (Judge): {len(triplet_examples)}")

    # 1c) Graph Soft-Positives
    if graph_soft_examples:
        loader_graph_soft = DataLoader(
            graph_soft_examples, shuffle=True, batch_size=batch_size,
        )
        loss_graph_soft = losses.CosineSimilarityLoss(model)
        train_objectives.append((loader_graph_soft, loss_graph_soft))
        print(f"  1c) CosineSim (Graph Soft): {len(graph_soft_examples)}")

    # 1d) Graph Hard-Negative Triplets
    if graph_hard_negatives:
        loader_graph_neg = DataLoader(
            graph_hard_negatives, shuffle=True, batch_size=batch_size,
        )
        loss_graph_neg = losses.TripletLoss(model)
        train_objectives.append((loader_graph_neg, loss_graph_neg))
        print(f"  1d) TripletLoss (Graph Neg): {len(graph_hard_negatives)}")

    total_steps = max(
        len(loader) for loader, _ in train_objectives
    ) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    print(f"\n  Total steps: {total_steps}, Warmup: {warmup_steps}")
    print(f"  Train objectives: {len(train_objectives)}")

    model.fit(
        train_objectives=train_objectives,
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        output_path=str(output_dir / "stage1_contrastive"),
        show_progress_bar=True,
    )
    print(f"  Stufe 1 gespeichert: {output_dir / 'stage1_contrastive'}")

    # Stufe 2: Graded Fine-Tuning (optional)
    if use_graded_stage and graded_examples and len(graded_examples) > 100:
        print(f"\n{'='*60}")
        print(f"  Stufe 2: Graded (CosineSimilarityLoss) — {len(graded_examples)} Paare")
        print(f"{'='*60}")

        loader_graded = DataLoader(
            graded_examples, shuffle=True, batch_size=batch_size,
        )
        loss_graded = losses.CosineSimilarityLoss(model)
        graded_steps = len(loader_graded) * 1
        model.fit(
            train_objectives=[(loader_graded, loss_graded)],
            epochs=1,
            warmup_steps=int(graded_steps * 0.1),
            optimizer_params={"lr": lr * 0.5},
            output_path=str(output_dir / "stage2_graded"),
            show_progress_bar=True,
        )
        print(f"  Stufe 2 gespeichert: {output_dir / 'stage2_graded'}")

    # Finales Modell speichern
    model.save(str(output_dir / "final"))
    print(f"\nFinales Modell: {output_dir / 'final'}")


# ── Case Embedding ───────────────────────────────────────────────────────

def embed_all_cases(
    model_path: str,
    case_texts: dict[str, str],
    output_path: Path,
    batch_size: int = 32,
    max_chars: int = 3000,
) -> None:
    """Encodiert alle Cases und speichert als .npz."""
    from sentence_transformers import SentenceTransformer

    print(f"\nLade trainiertes Modell: {model_path}")
    model = SentenceTransformer(model_path)

    case_ids = list(case_texts.keys())
    texts = [case_texts[cid][:max_chars] for cid in case_ids]

    print(f"Embedde {len(texts)} Cases (batch={batch_size}) ...")
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vecs = np.asarray(vecs, dtype=np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        case_ids=np.asarray(case_ids, dtype=object),
        embeddings=vecs,
    )
    print(f"Case-Embeddings gespeichert: {output_path}")
    print(f"  {len(case_ids)} Cases × {vecs.shape[1]} Dim")


# ── Evaluation (Quick MRR auf dev) ──────────────────────────────────────

def evaluate_dense(
    model_path: str,
    data_dir: Path,
    case_texts: dict[str, str],
    split: str = "dev",
    top_k: int = 100,
    batch_size: int = 64,
) -> dict:
    """Quick-Eval: MRR, Recall@k des Dense Retrievers auf einem Split."""
    from sentence_transformers import SentenceTransformer

    queries = load_queries(data_dir, split)
    qrels = load_qrels(data_dir, split)
    if not queries or not qrels:
        print(f"Keine Daten für Split '{split}'")
        return {}

    qrels_set: dict[str, set[str]] = defaultdict(set)
    for q_id, d_id in qrels:
        qrels_set[q_id].add(d_id)

    print(f"\nEvaluiere Dense Retriever auf {split} ({len(queries)} Queries)")
    model = SentenceTransformer(model_path)

    case_ids = list(case_texts.keys())
    case_matrix = model.encode(
        [case_texts[cid] for cid in case_ids],
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    case_matrix = np.asarray(case_matrix, dtype=np.float32)
    cid_to_idx = {cid: i for i, cid in enumerate(case_ids)}

    q_ids = list(queries.keys())
    q_texts = [queries[qid] for qid in q_ids]
    q_vecs = model.encode(
        q_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    q_vecs = np.asarray(q_vecs, dtype=np.float32)

    sims = q_vecs @ case_matrix.T

    mrrs = []
    recalls_10, recalls_50, recalls_100 = [], [], []
    hits_10 = []

    for i, q_id in enumerate(q_ids):
        if q_id not in qrels_set:
            continue
        relevant = qrels_set[q_id]
        ranking = np.argsort(-sims[i])[:top_k]
        ranked_ids = [case_ids[idx] for idx in ranking]

        rr = 0.0
        for rank, d_id in enumerate(ranked_ids, 1):
            if d_id in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        found_10 = sum(1 for d in ranked_ids[:10] if d in relevant)
        found_50 = sum(1 for d in ranked_ids[:50] if d in relevant)
        found_100 = sum(1 for d in ranked_ids[:100] if d in relevant)
        total_rel = len(relevant)

        recalls_10.append(found_10 / total_rel)
        recalls_50.append(found_50 / total_rel)
        recalls_100.append(found_100 / total_rel)
        hits_10.append(1.0 if found_10 > 0 else 0.0)

    metrics = {
        "MRR": np.mean(mrrs),
        "Recall@10": np.mean(recalls_10),
        "Recall@50": np.mean(recalls_50),
        "Recall@100": np.mean(recalls_100),
        "Hit@10": np.mean(hits_10),
        "n_queries": len(mrrs),
    }

    print(f"\n{'='*50}")
    print(f"  Dense Retriever — {split}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:>12s}: {v:.4f}" if isinstance(v, float) else f"  {k:>12s}: {v}")
    print()

    return metrics


# ── Main ─────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data"),
        help="Pfad zum data/ Verzeichnis (Default: data)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("models/dense_legal"),
        help="Zielverzeichnis für das trainierte Modell",
    )
    parser.add_argument(
        "--model", default="deutsche-telekom/gbert-large-paraphrase-cosine",
        help="Base-Modell (HuggingFace-Name oder lokaler Pfad)",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--max-chars", type=int, default=3000,
        help="Max. Zeichen pro Case-Text (≈ 512 Tokens für gBERT)",
    )
    parser.add_argument(
        "--skip-graded", action="store_true",
        help="Stufe 2 (Graded Fine-Tuning auf Judge-Daten) überspringen",
    )
    parser.add_argument(
        "--skip-triplets", action="store_true",
        help="Hard-Negative Triplets aus Judge-Daten überspringen",
    )
    parser.add_argument(
        "--skip-graph", action="store_true",
        help="Graph-Augmentierung (Soft-Positives + Hard-Negatives) überspringen",
    )
    parser.add_argument(
        "--jaccard-min", type=float, default=0.15,
        help="Mindest-Jaccard für Graph-Soft-Positives (Default: 0.15)",
    )
    parser.add_argument(
        "--max-siblings", type=int, default=20,
        help="Max Siblings pro Qrel-Paar (Default: 20)",
    )
    parser.add_argument(
        "--skip-embed", action="store_true",
        help="Case-Embedding-Vorberechnung nach dem Training überspringen",
    )
    parser.add_argument(
        "--skip-eval", action="store_true",
        help="Quick-Evaluation auf dev-Split überspringen",
    )
    parser.add_argument(
        "--embed-batch-size", type=int, default=32,
        help="Batch-Size für Case-Embedding-Vorberechnung",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = args.data_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Daten laden
    print("Lade Daten ...")
    queries_train = load_queries(data_dir, "train")
    queries_dev = load_queries(data_dir, "dev")
    all_queries = {**queries_train, **queries_dev}
    print(f"  Queries: {len(queries_train)} train, {len(queries_dev)} dev")

    qrels_train = load_qrels(data_dir, "train")
    qrels_dev = load_qrels(data_dir, "dev")
    print(f"  Qrels: {len(qrels_train)} train, {len(qrels_dev)} dev")

    case_texts_raw = load_case_texts(data_dir, max_chars=args.max_chars)
    print(f"  Cases: {len(case_texts_raw)} (truncated auf {args.max_chars} Zeichen)")

    judge_data = load_judge_data(data_dir, prefix="dev_")
    print(f"  Judge-Paare (dev): {len(judge_data)}")

    # Knowledge Graph laden + Concept-Enrichment
    concepts_per_case, concept_to_cases, concept_labels = load_graph_concepts(data_dir)
    case_texts = enrich_case_texts(
        case_texts_raw, concepts_per_case, concept_labels,
        max_chars=args.max_chars,
    )
    n_enriched = sum(1 for cid in case_texts if case_texts[cid] != case_texts_raw.get(cid, ""))
    print(f"  Concept-enriched: {n_enriched}/{len(case_texts)} Cases")

    # Trainingsbeispiele bauen
    print("\nBaue Trainingsbeispiele ...")
    contrastive = build_contrastive_examples(queries_train, qrels_train, case_texts)
    print(f"  Contrastive (MNRL): {len(contrastive)} Paare")

    graded = None
    if not args.skip_graded:
        graded = build_graded_examples(all_queries, case_texts, judge_data)
        print(f"  Graded (CosSim): {len(graded)} Paare")

    triplets = None
    if not args.skip_triplets:
        qrels_set = set(qrels_train) | set(qrels_dev)
        triplets = build_hard_negative_triplets(
            all_queries, case_texts, qrels_set, judge_data,
        )
        print(f"  Judge Hard-Negative Triplets: {len(triplets)}")

    # Graph-augmentierte Daten
    graph_soft = None
    graph_hard = None
    if not args.skip_graph and concept_labels:
        graph_soft = build_graph_soft_positives(
            queries_train, qrels_train, case_texts,
            concepts_per_case, concept_to_cases,
            jaccard_min=args.jaccard_min,
            max_siblings=args.max_siblings,
        )
        print(f"  Graph Soft-Positives: {len(graph_soft)}")

        graph_hard = build_graph_hard_negatives(
            queries_train, qrels_train, case_texts,
            concepts_per_case, concept_to_cases,
        )
        print(f"  Graph Hard-Negatives: {len(graph_hard)}")

    # Training
    train(
        model_name=args.model,
        output_dir=output_dir,
        contrastive_examples=contrastive,
        graded_examples=graded,
        triplet_examples=triplets,
        graph_soft_examples=graph_soft,
        graph_hard_negatives=graph_hard,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        use_graded_stage=not args.skip_graded,
    )

    # Case Embeddings (enriched texts)
    final_model = str(output_dir / "final")
    embeddings_path = data_dir / "processed" / "semantics" / "case_embeddings.npz"

    if not args.skip_embed:
        embed_all_cases(
            model_path=final_model,
            case_texts=case_texts,
            output_path=embeddings_path,
            batch_size=args.embed_batch_size,
            max_chars=args.max_chars,
        )

    # Quick Evaluation
    if not args.skip_eval:
        evaluate_dense(
            model_path=final_model,
            data_dir=data_dir,
            case_texts=case_texts,
            split="dev",
        )

    print("\nFertig!")
    print(f"  Modell:     {final_model}")
    if not args.skip_embed:
        print(f"  Embeddings: {embeddings_path}")
    print(f"\nNächster Schritt: `legalrag retrieve --split dev --mode dense`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
