"""
Definiert die Funktionen für das Generieren der Parents für die Cluster.
Es generiert die Parents für die Cluster und speichert die Ergebnisse in einer JSONL-Datei.
Es verwendet den LLM-Client um die Parents zu generieren und speichert die Ergebnisse in einer JSONL-Datei.
"""

#Imports
from __future__ import annotations
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm
from legalrag import config
from legalrag.llm_client import LLMError, OpenAIClient
from legalrag.llm_prompts import (
    PARENT_GENERATION_SYSTEM,
    PARENT_GENERATION_USER_TEMPLATE,
)
from legalrag.llm_schemas import PARENT_GENERATION_SCHEMA

#Definiert die Standard-Maximale Anzahl der Mitglieder in der Prompt
DEFAULT_MAX_MEMBERS_IN_PROMPT = 30

#Definiert die Funktion für das Generieren des Parent-Identifiers
def _parent_id_for(label: str, cluster_id: str | None = None) -> str:
    """Stabiler Parent-Identifier.

    Wenn ``cluster_id`` angegeben ist, fliesst sie als Salt in den Hash ein.
    Damit verschmelzen unabhaengige Concept-Cluster mit dem *gleichen* generischen
    LLM-Label (z.B. mehrere Cluster, die das LLM 'Rechtsbegriff' nennt) NICHT
    mehr zu einem einzigen Mega-Parent — jeder Cluster behaelt seine eigene
    parent_id, das spaetere ``merge_parents``-Verfahren entscheidet bewusst,
    welche zusammengelegt werden duerfen.
    """
    base = label.strip().lower()
    if cluster_id:
        base = f"{base}|{cluster_id}"
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]
    return f"parent_{digest}"


def _load_clusters(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} fehlt. Zuerst `legalrag cluster-concepts` ausführen."
        )
    out: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _render_user(labels: list[str], max_members: int) -> str:
    if len(labels) > max_members:
        labels = labels[:max_members]
    block = "\n".join(f"- {lab}" for lab in labels)
    return PARENT_GENERATION_USER_TEMPLATE.format(labels_block=block)


def _generate_for_cluster(
    cluster: dict,
    client: OpenAIClient,
    max_members: int,
) -> dict:
    """Liefert den kompletten Parent-Record für ein Cluster."""
    labels: list[str] = cluster["labels"]
    concept_ids: list[str] = cluster["concept_ids"]

    if len(labels) <= 1:
        label = labels[0] if labels else "(leer)"
        return {
            "parent_id": _parent_id_for(label, cluster["cluster_id"]),
            "cluster_id": cluster["cluster_id"],
            "parent_label": label,
            "parent_type": "legal_concept",
            "member_concept_ids": concept_ids,
            "member_labels": labels,
            "source": "singleton",
        }

    resp = client.chat_json(
        system=PARENT_GENERATION_SYSTEM,
        user=_render_user(labels, max_members),
        schema=PARENT_GENERATION_SCHEMA,
        schema_name="ParentGeneration",
    )
    parent_label = resp.data["parent_label"].strip()
    parent_type = resp.data["parent_type"]

    return {
        "parent_id": _parent_id_for(parent_label, cluster["cluster_id"]),
        "cluster_id": cluster["cluster_id"],
        "parent_label": parent_label,
        "parent_type": parent_type,
        "member_concept_ids": concept_ids,
        "member_labels": labels,
        "source": "llm",
    }


def generate_parents(
    clusters_path: Path | None = None,
    out_path: Path | None = None,
    max_workers: int = 4,
    max_members_in_prompt: int = DEFAULT_MAX_MEMBERS_IN_PROMPT,
) -> dict:
    """Pipeline-Schritt S8: clusters.jsonl → parents.jsonl."""
    src = clusters_path or config.CONCEPT_CLUSTERS_JSONL
    dst = out_path or config.PARENTS_JSONL
    dst.parent.mkdir(parents=True, exist_ok=True)

    clusters = _load_clusters(src)
    if not clusters:
        print(f"Keine Cluster in {src}.")
        return {"num_clusters": 0, "num_parents": 0}

    client = OpenAIClient(model=config.OPENAI_NORMALIZATION_MODEL)
    singletons = [c for c in clusters if len(c["labels"]) <= 1]
    multi = [c for c in clusters if len(c["labels"]) > 1]
    print(
        f"Generiere Parents für {len(clusters)} Cluster "
        f"(davon {len(multi)} LLM-Calls, {len(singletons)} Singletons, model={client.model})"
    )

    write_lock = threading.Lock()
    stats = {"num_clusters": 0, "num_parents": 0, "num_errors": 0, "num_llm_calls": 0}

    with dst.open("w", encoding="utf-8") as fout:
        # Singletons sofort schreiben
        for c in singletons:
            rec = _generate_for_cluster(c, client, max_members_in_prompt)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["num_clusters"] += 1
            stats["num_parents"] += 1

        # LLM parallel
        def _worker(c):
            try:
                return c, _generate_for_cluster(c, client, max_members_in_prompt), None
            except LLMError as exc:
                return c, None, exc

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, c) for c in multi]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM parents"):
                cluster, rec, err = fut.result()
                stats["num_clusters"] += 1
                if err is not None:
                    stats["num_errors"] += 1
                    tqdm.write(f"[Fehler] cluster={cluster['cluster_id']}: {err}")
                    continue
                stats["num_llm_calls"] += 1
                stats["num_parents"] += 1
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Fertig: {stats['num_parents']} Parents geschrieben nach {dst} "
        f"({stats['num_llm_calls']} LLM-Calls, {stats['num_errors']} Fehler)."
    )
    return stats
