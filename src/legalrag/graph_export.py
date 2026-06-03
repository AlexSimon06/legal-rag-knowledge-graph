"""
Exportiert die Graph-CSVs für den Neo4j-Import.
Schreibt Node- und Edge-Listen nach data/processed/graph_csv/.
"""
#Imports
from __future__ import annotations
import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
from tqdm import tqdm
from legalrag import config

#Setzt die maximale Größe der Felder
csv.field_size_limit(1 << 24)

#Definiert die Klasse für die Export-Statistiken
@dataclass
class ExportStats:
    num_cases: int = 0
    num_passages: int = 0
    num_concepts: int = 0
    num_parents_merged: int = 0
    num_mentions: int = 0
    num_defines: int = 0
    num_has_parent: int = 0

#Definiert die Funktion für das Iterieren der Collection-Zeilen
def _iter_collection_rows(path: Path) -> Iterator[tuple[str, int, str]]:
    """Yields ``(d_id, position, text)``. ``position`` ist 0-indexiert je Fall."""
    with path.open(encoding="utf-8") as f:
        for d_id, group in itertools.groupby(
            (ln.rstrip("\n") for ln in f if "\t" in ln),
            key=lambda ln: ln.split("\t", 1)[0],
        ):
            for pos, line in enumerate(group):
                _, text = line.split("\t", 1)
                yield d_id, pos, text

#Definiert die Funktion für das Laden der Refmap-Slugs
def _load_refmap_slugs(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out

#Definiert die Funktion für das Iterieren der JSONL-Dateien
def _iter_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)

#Definiert die Funktion für das Exportieren der Cases und Passages
def _export_cases_and_passages(
    collection_tsv: Path,
    refmap_tsv: Path,
    cases_out: Path,
    passages_out: Path,
    case_passage_out: Path,
    show_progress: bool,
) -> tuple[int, int, set[str]]:
    """
    Exportiert Cases/Passages, gefiltert auf  die in refmap_tsv gelisteten d_ids.
    Schreibt Cases/Passages, gefiltert auf die in refmap_tsv gelisteten d_ids.

    Rueckgabe: (num_cases, num_passages, allowed_case_ids). Wenn keine
    Refmap vorhanden ist, werden alle Cases exportiert (Fallback auf das alte
    Verhalten). allowed_case_ids ist dann leer und die Nachbarstufen
    filtern nicht.
    """
    slugs = _load_refmap_slugs(refmap_tsv)
    allow_ids: set[str] = set(slugs)
    cases_seen: set[str] = set()
    n_pass = 0

    cases_fp = cases_out.open("w", encoding="utf-8", newline="")
    passages_fp = passages_out.open("w", encoding="utf-8", newline="")
    edges_fp = case_passage_out.open("w", encoding="utf-8", newline="")
    try:
        w_case = csv.writer(cases_fp)
        w_pass = csv.writer(passages_fp)
        w_edge = csv.writer(edges_fp)
        w_case.writerow(["d_id", "slug"])
        w_pass.writerow(["passage_id", "d_id", "position", "text"])
        w_edge.writerow(["d_id", "passage_id", "position"])

        iterator = _iter_collection_rows(collection_tsv)
        if show_progress:
            iterator = tqdm(iterator, desc="cases+passages")

        for d_id, pos, text in iterator:
            if allow_ids and d_id not in allow_ids:
                continue
            if d_id not in cases_seen:
                cases_seen.add(d_id)
                w_case.writerow([d_id, slugs.get(d_id, "")])
            passage_id = f"{d_id}:{pos}"
            w_pass.writerow([passage_id, d_id, pos, text])
            w_edge.writerow([d_id, passage_id, pos])
            n_pass += 1
    finally:
        cases_fp.close()
        passages_fp.close()
        edges_fp.close()

    return len(cases_seen), n_pass, cases_seen

#Definiert die Funktion für das Exportieren der Concepts und Mentions
def _export_concepts_and_mentions(
    concepts_jsonl: Path,
    concepts_out: Path,
    mentions_out: Path,
    show_progress: bool,
    total_cases: int,
    allowed_case_ids: set[str] | None = None,
) -> tuple[int, int, int]:
    """
    Concept-Nodes (dedupliziert auf concept_id) + Case-[MENTIONS|DEFINES]->Concept.
    Es speichert die Ergebnisse in CSV-Dateien.
    allowed_case_ids begrenzt die MENTIONS/DEFINES-Edges auf Cases, die im
    vorherigen Export tatsaechlich als Node geschrieben wurden. Das verhindert
    haengende Edges im Neo4j-Import. None oder leere Menge = kein Filter.

    Schreibt zusaetzlich pro Concept eine smoothed-IDF in die CSV
    (idf = ln((N+1)/(df+1)) + 1), die der Graph-Retriever fuer die
    Concept-Gewichtung nutzt. ``total_cases`` = N (Anzahl Cases im Subset).
    """
    seen_concepts: dict[str, dict] = {}
    df_per_concept: dict[str, set[str]] = {}
    n_mentions = 0
    n_defines = 0
    n_skipped = 0
    #Öffnet die CSV-Dateien
    concepts_fp = concepts_out.open("w", encoding="utf-8", newline="")
    mentions_fp = mentions_out.open("w", encoding="utf-8", newline="")
    try:
        w_con = csv.writer(concepts_fp)
        w_men = csv.writer(mentions_fp)
        w_con.writerow(["concept_id", "label", "normalized_label", "concept_type", "idf"])
        w_men.writerow(["d_id", "concept_id", "relation", "confidence", "evidence"])
        #Iteriert über die JSONL-Dateien
        iterator: Iterable[dict] = _iter_jsonl(concepts_jsonl)
        if show_progress:
            iterator = tqdm(iterator, desc="concepts")
        #Schreibt die Ergebnisse in die CSV-Dateien, wenn die Concept-ID noch nicht vorhanden ist und die Case-ID im Filter ist
        for rec in iterator:
            cid = rec["concept_id"]
            if cid not in seen_concepts:
                seen_concepts[cid] = {
                    "label": rec["label"],
                    "normalized_label": rec.get("normalized_label", rec["label"].lower()),
                    "concept_type": rec.get("concept_type", "legal_concept"),
                }
            #Holt die Case-ID aus der JSONL-Datei
            d_id = rec["d_id"]
            #Wenn die Case-ID nicht im Filter ist, skippt die Zeile
            if allowed_case_ids and d_id not in allowed_case_ids:
                n_skipped += 1
                continue
            #df pro concept_id zaehlen (distinct cases) — Basis fuer IDF
            df_per_concept.setdefault(cid, set()).add(d_id)
            #Holt die Relation aus der JSONL-Datei
            rel = rec.get("relation", "MENTIONS")
            #Wenn die Relation nicht in {"MENTIONS", "DEFINES"} ist, setzt sie auf "MENTIONS"
            if rel not in {"MENTIONS", "DEFINES"}:
                rel = "MENTIONS"
            #Schreibt die Ergebnisse in die CSV-Dateien
            w_men.writerow([
                d_id,
                cid,
                rel,
                float(rec.get("confidence", 1.0)),
                (rec.get("evidence") or "")[:500],
            ])
            #Wenn die Relation "DEFINES" ist, erhöht die Anzahl der DEFINES
            if rel == "DEFINES":
                n_defines += 1
            #Wenn die Relation "MENTIONS" ist, erhöht die Anzahl der MENTIONS
            else:
                n_mentions += 1

        #Smoothed IDF: ln((N+1)/(df+1)) + 1 — vermeidet 0er fuer Concepts ohne Mentions
        n_for_idf = max(total_cases, 1)
        #Schreibt die Ergebnisse in die CSV-Dateien
        for cid, meta in seen_concepts.items():
            df = len(df_per_concept.get(cid, ()))
            idf = math.log((n_for_idf + 1.0) / (df + 1.0)) + 1.0
            w_con.writerow([
                cid,
                meta["label"],
                meta["normalized_label"],
                meta["concept_type"],
                f"{idf:.6f}",
            ])
    finally:
        #Schließt die CSV-Dateien
        concepts_fp.close()
        mentions_fp.close()

    #Wenn es Zeilen gibt, die übersprungen wurden, gibt es eine Warnung
    if n_skipped:
        print(
            f"  (concept mentions uebersprungen, weil d_id nicht im Subset: {n_skipped})"
        )

    return len(seen_concepts), n_mentions, n_defines

#Definiert die Funktion für das Exportieren der Parents und der Has-Parent-Edges
def _export_parents_and_has_parent(
    parents_merged_jsonl: Path,
    parents_out: Path,
    has_parent_out: Path,
    show_progress: bool,
) -> tuple[int, int]:
    """
    Exportiert Parents und Has-Parent-Edges.
    Es speichert die Ergebnisse in CSV-Dateien.
    """
    n_parents = 0
    n_has_parent = 0

    #Öffnet die CSV-Dateien
    parents_fp = parents_out.open("w", encoding="utf-8", newline="")
    edges_fp = has_parent_out.open("w", encoding="utf-8", newline="")
    try:
        #Erstellt die CSV-Writer
        w_par = csv.writer(parents_fp)
        w_edge = csv.writer(edges_fp)
        w_par.writerow(["parent_merged_id", "canonical_label", "canonical_type", "member_count"])
        w_edge.writerow(["concept_id", "parent_merged_id"])

        #Iteriert über die JSONL-Dateien
        iterator: Iterable[dict] = _iter_jsonl(parents_merged_jsonl)
        if show_progress:
            iterator = tqdm(iterator, desc="parents_merged")
        #Schreibt die Ergebnisse in die CSV-Dateien
        for rec in iterator:
            pmid = rec["parent_merged_id"]
            members = rec.get("all_member_concept_ids", [])
            #member_count = Anzahl Concepts unter diesem ParentMerged (Hub-Indikator)
            w_par.writerow([
                pmid,
                rec.get("canonical_label", ""),
                rec.get("canonical_type", "legal_concept"),
                len(members),
            ])
            #Erhöht die Anzahl der Parents
            n_parents += 1
            #Iteriert über die Concept-IDs
            for cid in members:
                w_edge.writerow([cid, pmid])
                #Erhöht die Anzahl der Has-Parent-Edges
                n_has_parent += 1
    finally:
        #Schließt die CSV-Dateien
        parents_fp.close()
        edges_fp.close()

    return n_parents, n_has_parent

#Definiert die Funktion für das Exportieren aller Graph-CSVs
def export_all(
    out_dir: Path | None = None,
    show_progress: bool = True,
) -> ExportStats:
    """
    Exportiert alle Graph-CSVs nach out_dir (default: GRAPH_CSV_DIR).
    Es speichert die Ergebnisse in CSV-Dateien.
    """
    target = out_dir or config.GRAPH_CSV_DIR
    target.mkdir(parents=True, exist_ok=True)
    #Erstellt die CSV-Dateien
    cases_out = target / "nodes_case.csv"
    passages_out = target / "nodes_passage.csv"
    concepts_out = target / "nodes_concept.csv"
    parents_out = target / "nodes_parent_merged.csv"
    case_passage_out = target / "edges_case_has_passage.csv"
    mentions_out = target / "edges_case_mentions_concept.csv"
    has_parent_out = target / "edges_concept_has_parent.csv"
    #Erstellt die Export-Statistiken
    stats = ExportStats()

    #Exportiert die Cases und Passages
    (
        stats.num_cases,
        stats.num_passages,
        allowed_case_ids,
    ) = _export_cases_and_passages(
        collection_tsv=config.COLLECTION_TSV,
        refmap_tsv=config.REFMAP_TSV,
        cases_out=cases_out,
        passages_out=passages_out,
        case_passage_out=case_passage_out,
        show_progress=show_progress,
    )

    #Exportiert die Concepts und Mentions (mit IDF, basierend auf N=num_cases)
    (stats.num_concepts, stats.num_mentions, stats.num_defines) = _export_concepts_and_mentions(
        concepts_jsonl=config.CONCEPTS_JSONL,
        concepts_out=concepts_out,
        mentions_out=mentions_out,
        show_progress=show_progress,
        total_cases=stats.num_cases,
        allowed_case_ids=allowed_case_ids,
    )
    #Exportiert die Parents und die Has-Parent-Edges
    (stats.num_parents_merged, stats.num_has_parent) = _export_parents_and_has_parent(
        parents_merged_jsonl=config.PARENTS_MERGED_JSONL,
        parents_out=parents_out,
        has_parent_out=has_parent_out,
        show_progress=show_progress
    )
    #Gibt die Export-Statistiken aus

    print(f"Export fertig -> {target}\n"
        f"  Cases:          {stats.num_cases}\n"
        f"  Passages:       {stats.num_passages}\n"
        f"  Concepts:       {stats.num_concepts}\n"
        f"  ParentsMerged:  {stats.num_parents_merged}\n"
        f"  MENTIONS:       {stats.num_mentions}\n"
        f"  DEFINES:        {stats.num_defines}\n"
        f"  HAS_PARENT:     {stats.num_has_parent}"
    )   
    return stats
