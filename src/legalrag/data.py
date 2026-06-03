"""
Bereitet die Daten für die Pipeline vor. 
Erwartetes Format (TSV, UTF-8)
"""

#Imports
from __future__ import annotations
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path 
from legalrag import config
from legalrag.models import Case, Qrel, Query

#Helper Functions
def _read_two_columns(path: Path) -> Iterator[tuple[str, str]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                yield parts[0], parts[1]

#Helper Functions
def _load_refmap(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                mapping[parts[0]] = parts[1]
    return mapping

#Main Function für das Laden der Cases
def load_cases() -> Iterator[Case]:
    """
    Fügt die Passagen der Cases zusammen und gibt sie komplett zurück

    Prüft ob die Refmap existiert und gibt nur die Cases zurück, die in der Refmap enthalten sind
    """
    if not config.COLLECTION_TSV.exists():
        raise FileNotFoundError(
            f"{config.COLLECTION_TSV} fehlt. Siehe README → Daten."
        )
    refmap = _load_refmap(config.REFMAP_TSV)
    allow_ids: set[str] | None = set(refmap) if refmap else None
    rows = _read_two_columns(config.COLLECTION_TSV)
    for case_id, group in groupby(rows, key=lambda r: r[0]):
        if allow_ids is not None and case_id not in allow_ids:
            continue
        passages = [passage for _, passage in group]
        yield Case(
            case_id=case_id,
            text="\n".join(passages),
            slug=refmap.get(case_id),
        )

#Definiert die Splits
ALL_SPLITS = ("train", "dev", "test")

#Main Function für das Laden der Queries
def load_queries(split: str) -> Iterator[Query]:
    if split == "all":
        for sub in ALL_SPLITS:
            yield from load_queries(sub)
        return
    path = config.QUERIES_DIR / f"queries.{split}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"{path} fehlt.")
    for q_id, text in _read_two_columns(path):
        yield Query(q_id=q_id, text=text, split=split)

#Main Function für das Laden der Qrels
def load_qrels(split: str) -> Iterator[Qrel]:
    if split == "all":
        for sub in ALL_SPLITS:
            yield from load_qrels(sub)
        return
    path = config.QRELS_DIR / f"qrels.{split}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"{path} fehlt.")
    for q_id, case_id in _read_two_columns(path):
        yield Qrel(q_id=q_id, case_id=case_id, split=split)

#Main Function für das Zählen der Cases
def count_cases() -> int:
    return sum(1 for _ in load_cases())

#Main Function für das Zählen der Queries
def count_queries(split: str) -> int:
    return sum(1 for _ in load_queries(split))

#Main Function für das Zählen der Qrels
def count_qrels(split: str) -> int:
    return sum(1 for _ in load_qrels(split))
