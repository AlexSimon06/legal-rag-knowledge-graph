"""
Concept-Extraktion pro Fall. Bei gleichen Concepts wird die gleiche ID verwendet.
Concept-IDs werden deterministisch aus dem normalisierten Label abgeleitet.
"""

#Imports
from __future__ import annotations
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator
from tqdm import tqdm
from legalrag import config, data
from legalrag.llm_client import LLMError, OpenAIClient
from legalrag.llm_prompts import (
    CONCEPT_EXTRACTION_SYSTEM,
    CONCEPT_EXTRACTION_USER_TEMPLATE,
)
from legalrag.llm_schemas import CONCEPT_EXTRACTION_SCHEMA
from legalrag.models import Case


#Definiert die maximale Anzahl der Zeichen für die Extraktion
DEFAULT_MAX_CHARS = 200_000

#Definiert die Funktion für das Normalisieren des Labels
def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())

#Definiert die Funktion für das Generieren der Concept-ID
def _concept_id_for(normalized_label: str) -> str:
    digest = hashlib.sha1(normalized_label.encode("utf-8")).hexdigest()[:16]
    return f"concept_{digest}"

#Definiert die Funktion für das Überprüfen, ob die Case-ID bereits in der Datei vorhanden ist
def _existing_d_ids(path: Path) -> set[str]:
    """
    Welche d_id sind bereits in concepts.jsonl vertreten?
    """
    if not path.exists():
        return set()
    found: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                found.add(json.loads(line)["d_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return found

#Definiert die Funktion für das Iterieren der Pending-Cases
def _iter_pending_cases(
    only_missing: bool,
    limit: int | None,
) -> Iterator[Case]:
    existing = _existing_d_ids(config.CONCEPTS_JSONL) if only_missing else set()
    emitted = 0
    for case in data.load_cases():
        if only_missing and case.case_id in existing:
            continue
        yield case
        emitted += 1
        if limit is not None and emitted >= limit:
            return

#Definiert die Funktion für das Rendern des User-Messages
def _render_user_message(case: Case, max_chars: int) -> tuple[str, bool]:
    text = case.text
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    msg = CONCEPT_EXTRACTION_USER_TEMPLATE.format(case_id=case.case_id, text=text)
    return msg, truncated

#Definiert die Funktion für das Extrahieren der Concepts für einen Fall
def _extract_for_case(
    case: Case,
    client: OpenAIClient,
    max_chars: int,
) -> tuple[list[dict], bool]:
    """
    Extrahiert Concepts für einen Fall und gibt die Ergebnisse zurück.
    """
    user, truncated = _render_user_message(case, max_chars)
    resp = client.chat_json(
        system=CONCEPT_EXTRACTION_SYSTEM,
        user=user,
        schema=CONCEPT_EXTRACTION_SCHEMA,
        schema_name="ConceptExtraction",
    )
    records: list[dict] = []
    for item in resp.data.get("concepts", []):
        label = item["label"].strip()
        if not label:
            continue
        normalized = _normalize_label(label)
        records.append({
            "d_id": case.case_id,
            "case_slug": case.slug or "",
            "concept_id": _concept_id_for(normalized),
            "label": label,
            "normalized_label": normalized,
            "concept_type": item["concept_type"],
            "relation": item["relation"],
            "confidence": float(item["confidence"]),
            "evidence": item.get("evidence", "")[:500],
        })
    return records, truncated

#Definiert die Funktion für das Extrahieren der Concepts für alle Fälle
def extract_concepts(
    only_missing: bool = True,
    limit: int | None = None,
    max_workers: int = 4,
    max_chars: int = DEFAULT_MAX_CHARS,
    out_path: Path | None = None,
) -> dict:
    """
    Überspringt bereits vorhandene Cases und extrahiert Concepts für die restlichen Cases.
    """
    dst = out_path or config.CONCEPTS_JSONL
    dst.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAIClient(model=config.OPENAI_EXTRACTION_MODEL)

    pending = list(_iter_pending_cases(only_missing=only_missing, limit=limit))
    if not pending:
        print("Keine Fälle zu bearbeiten.")
        return {"num_cases": 0, "num_records": 0}

    print(
        f"Starte Extraktion: {len(pending)} Cases "
        f"(only_missing={only_missing}, workers={max_workers}, model={client.model})"
    )

    write_lock = threading.Lock()
    stats = {
        "num_cases": 0,
        "num_records": 0,
        "num_truncated": 0,
        "num_errors": 0,
    }

    def _worker(case: Case):
        try:
            records, truncated = _extract_for_case(case, client, max_chars)
            return case, records, truncated, None
        except LLMError as exc:
            return case, [], False, exc

    with (
        dst.open("a", encoding="utf-8") as fout,
        ThreadPoolExecutor(max_workers=max_workers) as pool,
    ):
        futures = [pool.submit(_worker, c) for c in pending]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM extract"):
            case, records, truncated, err = fut.result()
            if err is not None:
                stats["num_errors"] += 1
                tqdm.write(f"[Fehler] d_id={case.case_id}: {err}")
                continue
            stats["num_cases"] += 1
            stats["num_records"] += len(records)
            if truncated:
                stats["num_truncated"] += 1
            with write_lock:
                for rec in records:
                    fout.write(json.dumps(rec, ensure_ascii=False))
                    fout.write("\n")

    print(
        f"Fertig: {stats['num_cases']} Cases, {stats['num_records']} Concept-Edges, "
        f"{stats['num_truncated']} truncated, {stats['num_errors']} Fehler."
    )
    return stats
