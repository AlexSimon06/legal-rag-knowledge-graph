"""
Definiert die Metriken für die Evaluierung der Retrieval-Ranglisten
und schreibt einen Report in die evaluation-Datei.
"""

#Imports
from __future__ import annotations
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from legalrag import config, data

#Definiert die SplitMetrics-Klasse
@dataclass
class SplitMetrics:
    split: str
    mode: str
    num_queries: int
    num_queries_with_qrels: int
    ks: list[int]
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    hit_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0

    #Definiert die to_dict-Methode
    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "mode": self.mode,
            "num_queries": self.num_queries,
            "num_queries_with_qrels": self.num_queries_with_qrels,
            "ks": self.ks,
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "hit_at_k": self.hit_at_k,
            "mrr": self.mrr,
        }


#Definiert die recall_at_k-Funktion
def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(top & relevant_ids) / len(relevant_ids)


#Definiert die precision_at_k-Funktion
def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for d in top if d in relevant_ids)
    return hits / min(k, len(top)) if top else 0.0


#Definiert die hit_at_k-Funktion
def hit_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    return 1.0 if any(d in relevant_ids for d in retrieved_ids[:k]) else 0.0


#Definiert die reciprocal_rank-Funktion
def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, d in enumerate(retrieved_ids, start=1):
        if d in relevant_ids:
            return 1.0 / i
    return 0.0


#Definiert die _load_run-Funktion
def _load_run(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


#Definiert die _build_qrels_index-Funktion
def _build_qrels_index(split: str) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for qrel in data.load_qrels(split):
        index[qrel.q_id].add(qrel.case_id)
    return dict(index)


#Definiert die evaluate_run-Funktion
def evaluate_run(
    run_path: Path,
    split: str,
    ks: Iterable[int] = config.EVAL_KS,
) -> SplitMetrics:
    ks_list = sorted(set(ks))
    qrels = _build_qrels_index(split)

    total_recall = {k: 0.0 for k in ks_list}
    total_precision = {k: 0.0 for k in ks_list}
    total_hit = {k: 0.0 for k in ks_list}
    total_mrr = 0.0
    n_with_qrels = 0
    n_total = 0
    detected_mode = "unknown"

    for rec in _load_run(run_path):
        n_total += 1
        detected_mode = rec.get("mode", detected_mode)
        q_id = rec["q_id"]
        relevant = qrels.get(q_id, set())
        if not relevant:
            continue
        n_with_qrels += 1
        retrieved = [r["d_id"] for r in rec.get("results", [])]

        for k in ks_list:
            total_recall[k] += recall_at_k(retrieved, relevant, k)
            total_precision[k] += precision_at_k(retrieved, relevant, k)
            total_hit[k] += hit_at_k(retrieved, relevant, k)
        total_mrr += reciprocal_rank(retrieved, relevant)

    if n_with_qrels == 0:
        metrics = SplitMetrics(
            split=split, mode=detected_mode,
            num_queries=n_total, num_queries_with_qrels=0, ks=ks_list,
        )
    else:
        metrics = SplitMetrics(
            split=split,
            mode=detected_mode,
            num_queries=n_total,
            num_queries_with_qrels=n_with_qrels,
            ks=ks_list,
            recall_at_k={k: round(total_recall[k] / n_with_qrels, 4) for k in ks_list},
            precision_at_k={k: round(total_precision[k] / n_with_qrels, 4) for k in ks_list},
            hit_at_k={k: round(total_hit[k] / n_with_qrels, 4) for k in ks_list},
            mrr=round(total_mrr / n_with_qrels, 4),
        )

    return metrics


#Definiert die write_report-Funktion
def write_report(
    metrics: SplitMetrics,
    out_path: Path | None = None,
    metadata: dict | None = None,
) -> Path:
    """Schreibt JSON-Report nach ``evaluation/<split>_<mode>.json``."""
    config.EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    dst = out_path or config.EVALUATION_DIR / f"{metrics.split}_{metrics.mode}.json"
    payload = metrics.to_dict()
    payload["metadata"] = {
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        **(metadata or {}),
    }
    dst.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dst


#Definiert die pretty_print-Funktion
def pretty_print(metrics: SplitMetrics) -> None:
    print(
        f"Split={metrics.split}  Mode={metrics.mode}  "
        f"Queries={metrics.num_queries_with_qrels}/{metrics.num_queries}"
    )
    print(f"  MRR      : {metrics.mrr:.4f}")
    for k in metrics.ks:
        r = metrics.recall_at_k.get(k, 0.0)
        p = metrics.precision_at_k.get(k, 0.0)
        h = metrics.hit_at_k.get(k, 0.0)
        print(f"  @ k={k:<4} Recall={r:.4f}  Precision={p:.4f}  Hit={h:.4f}")
