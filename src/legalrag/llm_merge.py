"""
Pipeline-Schritt S9: parents.jsonl -> parents_merged.jsonl.

Architektur (analog zu S7/S8):
- S7 clustert Concept-Labels  -> Cluster  (FAISS + Union-Find, sim=0.85)
- S8 gibt jedem Cluster       -> Parent   (LLM findet Oberbegriff)
- S9 clustert Parent-Labels   -> Topic    (FAISS + Union-Find, sim=0.60)
- S9 gibt jedem Topic-Cluster -> Topic-Label (LLM findet Oberbegriff)

Dadurch entsteht die zweite Taxonomie-Ebene thematisch kohaerent. Die
frueher hier verwendete Synonym-Partitionierung (mit Split-Ladder und
Fallback-Chunker) ist entfallen, weil sie fuer Deduplikation optimiert
war und fuer thematische Oberbegriffe nur marginale Merges lieferte.

Output-Schema (unveraendert gegenueber Legacy, damit graph_export,
graph_import und Retrieval nicht beruehrt sind):

    {
      "parent_merged_id":     "parentm_<16hex>",
      "canonical_label":      "...",
      "canonical_type":       "legal_concept" | "procedural_concept",
      "source_parent_ids":    ["parent_...", ...],
      "all_member_concept_ids": ["concept_...", ...],
    }
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from legalrag import config
from legalrag.embeddings import embed_labels
from legalrag.llm_client import LLMError, OpenAIClient
from legalrag.llm_prompts import (
    TOPIC_GENERATION_SYSTEM,
    TOPIC_GENERATION_USER_TEMPLATE,
)
from legalrag.llm_schemas import TOPIC_GENERATION_SCHEMA


#Definiert die Klasse für das Union-Find
class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


#Stabile parent_merged_id: Hash ueber Topic-Label + sortierte source_parent_ids.
#Damit zwei Topic-Cluster mit demselben Label aber unterschiedlicher
#Zusammensetzung trotzdem unterscheidbar bleiben und die ID reproduzierbar ist.
def _parent_merged_id(label: str, source_parent_ids: list[str]) -> str:
    base = label.strip().lower()
    ids_blob = "|".join(sorted(source_parent_ids))
    digest = hashlib.sha1(f"{base}::{ids_blob}".encode("utf-8")).hexdigest()[:16]
    return f"parentm_{digest}"


#Definiert die Funktion für das Laden der Parents
def _load_parents(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} fehlt. Zuerst `legalrag generate-parents` ausführen."
        )
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


#Definiert die Funktion für das FAISS+Union-Find-Clustering der Parent-Labels
def _cluster_parents(
    parents: list[dict],
    model_name: str,
    sim_threshold: float,
    neighbor_k: int,
    show_progress: bool = True,
) -> list[list[int]]:
    """Gruppiert Parent-Indizes nach Embedding-Aehnlichkeit.

    Liefert Cluster als Liste von Parent-Index-Listen (inkl. Singletons).
    """
    import faiss

    labels = [p["parent_label"] for p in parents]
    print(f"Embedde {len(labels)} Parent-Labels fuer Topic-Clustering ...")
    embs = embed_labels(labels, model_name=model_name, show_progress=show_progress)
    embs = np.ascontiguousarray(embs)

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    k = min(neighbor_k, len(parents))
    print(f"KNN-Suche (k={k}, sim>={sim_threshold:.2f}) ...")
    sims, idxs = index.search(embs, k)

    uf = _UnionFind(len(parents))
    for i in range(len(parents)):
        for rank in range(k):
            j = int(idxs[i, rank])
            if j == i or j < 0:
                continue
            if float(sims[i, rank]) >= sim_threshold:
                uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(parents)):
        groups.setdefault(uf.find(i), []).append(i)
    return [sorted(v) for v in groups.values()]


#Definiert die Funktion für die LLM-Abfrage eines Topic-Labels
def _render_user(labels: list[str], max_members: int) -> str:
    if len(labels) > max_members:
        labels = labels[:max_members]
    block = "\n".join(f"- {lab}" for lab in labels)
    return TOPIC_GENERATION_USER_TEMPLATE.format(labels_block=block)


def _llm_topic_label(
    member_labels: list[str],
    client: OpenAIClient,
    max_members: int,
) -> tuple[str, str]:
    """Ein LLM-Call -> (topic_label, topic_type). Nutzt Cache via OpenAIClient."""
    resp = client.chat_json(
        system=TOPIC_GENERATION_SYSTEM,
        user=_render_user(member_labels, max_members),
        schema=TOPIC_GENERATION_SCHEMA,
        schema_name="TopicGeneration",
    )
    label = resp.data["topic_label"].strip()
    typ = resp.data["topic_type"]
    return label, typ


#Definiert die Haupt-Funktion fuer den Pipeline-Schritt S9
def merge_parents(
    parents_path: Path | None = None,
    out_path: Path | None = None,
    sim_threshold: float | None = None,
    neighbor_k: int | None = None,
    max_members_in_prompt: int | None = None,
    max_workers: int = 4,
    embedding_model: str | None = None,
) -> dict:
    """Pipeline-Schritt S9: clustere Parents per FAISS + LLM-Oberbegriff.

    Analog zu S7/S8: FAISS-Union-Find -> Cluster; pro Cluster ein LLM-Call,
    der ein gemeinsames Topic-Label liefert. Singletons gehen als
    pass-through-Klasse mit canonical_label == parent_label durch.
    """
    src = parents_path or config.PARENTS_JSONL
    dst = out_path or config.PARENTS_MERGED_JSONL
    dst.parent.mkdir(parents=True, exist_ok=True)

    sim_threshold = (
        sim_threshold if sim_threshold is not None else config.TOPIC_SIM_THRESHOLD
    )
    neighbor_k = neighbor_k if neighbor_k is not None else config.TOPIC_NEIGHBOR_K
    max_members_in_prompt = (
        max_members_in_prompt
        if max_members_in_prompt is not None
        else config.TOPIC_MAX_MEMBERS_IN_PROMPT
    )

    parents = _load_parents(src)
    if not parents:
        print(f"Keine Parents in {src}.")
        return {"num_parents": 0, "num_topics": 0}

    clusters = _cluster_parents(
        parents,
        model_name=embedding_model or config.EMBEDDING_MODEL,
        sim_threshold=sim_threshold,
        neighbor_k=neighbor_k,
    )
    singletons = [g for g in clusters if len(g) == 1]
    multi = [g for g in clusters if len(g) > 1]
    sizes = sorted((len(g) for g in multi), reverse=True)
    print(
        f"Topic-Cluster: {len(clusters)} gesamt "
        f"| {len(multi)} Multi | {len(singletons)} Singletons"
    )
    if sizes:
        print(
            f"  Groessenverteilung Multi-Cluster: "
            f"max={sizes[0]}, median={sizes[len(sizes) // 2]}, "
            f"top10={sizes[:10]}"
        )

    client = OpenAIClient(model=config.OPENAI_NORMALIZATION_MODEL)
    print(
        f"Generiere Topic-Labels fuer {len(multi)} Multi-Cluster "
        f"(model={client.model}, max_members_in_prompt={max_members_in_prompt})"
    )

    stats = {
        "num_parents": len(parents),
        "num_topics": 0,
        "num_llm_calls": 0,
        "num_errors": 0,
    }
    write_lock = threading.Lock()

    def _record_for_cluster(member_idxs: list[int], topic_label: str, topic_type: str) -> dict:
        members = [parents[i] for i in member_idxs]
        source_parent_ids = [m["parent_id"] for m in members]
        all_concept_ids: list[str] = []
        seen: set[str] = set()
        for m in members:
            for cid in m.get("member_concept_ids", []):
                if cid not in seen:
                    seen.add(cid)
                    all_concept_ids.append(cid)
        return {
            "parent_merged_id": _parent_merged_id(topic_label, source_parent_ids),
            "canonical_label": topic_label,
            "canonical_type": topic_type,
            "source_parent_ids": source_parent_ids,
            "all_member_concept_ids": all_concept_ids,
        }

    with dst.open("w", encoding="utf-8") as fout:
        # Singletons sofort schreiben (kein LLM-Call)
        for g in singletons:
            p = parents[g[0]]
            rec = _record_for_cluster(g, p["parent_label"], p["parent_type"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["num_topics"] += 1

        # Multi-Cluster parallel: LLM holt Topic-Label, dann Record schreiben
        def _worker(member_idxs: list[int]):
            member_labels = [parents[i]["parent_label"] for i in member_idxs]
            try:
                label, typ = _llm_topic_label(
                    member_labels, client, max_members_in_prompt
                )
                return member_idxs, label, typ, None
            except LLMError as exc:
                return member_idxs, None, None, exc

        if multi:
            # Groesste Cluster zuerst: teurer und risikoreicher, fruehe Sichtbarkeit.
            multi_sorted = sorted(multi, key=len, reverse=True)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_worker, g) for g in multi_sorted]
                pbar = tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc="LLM topics",
                    dynamic_ncols=True,
                )
                for fut in pbar:
                    member_idxs, label, typ, err = fut.result()
                    if err is not None:
                        stats["num_errors"] += 1
                        tqdm.write(
                            f"[Fehler] cluster_size={len(member_idxs)}: {err}"
                        )
                        continue
                    stats["num_llm_calls"] += 1
                    rec = _record_for_cluster(member_idxs, label, typ)
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        stats["num_topics"] += 1
                    pbar.set_postfix(
                        topics=stats["num_topics"],
                        calls=stats["num_llm_calls"],
                        err=stats["num_errors"],
                    )

    print(
        f"Fertig: {stats['num_topics']} Topics geschrieben nach {dst} "
        f"({stats['num_llm_calls']} LLM-Calls, {stats['num_errors']} Fehler)."
    )
    return stats
