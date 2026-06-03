"""

Baut das Subset der GerDaLIR-Rohdaten

1. Mit dem Seed wird deterministisch zufällig eine Teilmenge der Queries ausgewählt.
2. Alle Qrels zu diesen Queries werden genutzt um die relevanten Dokumente zu finden.
3. Der Dokumentenkorpus wird aufgefüllt mit den restlichen Dokumenten.
4. Refmap + Queries + Qrels werden geschrieben.
"""

#Imports
from __future__ import annotations
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from legalrag import config

#Helper Functions
def _read_tsv(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                rows.append((parts[0], parts[1]))
    return rows

#Helper Functions
def _load_queries(raw_queries_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Liest alle drei Splits → {split: [(q_id, text), ...]}."""
    out: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "dev", "test"):
        path = raw_queries_dir / f"queries.{split}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"{path} fehlt — bitte vorher `legalrag download`.")
        out[split] = _read_tsv(path)
    return out

#Helper Functions
def _load_qrels(raw_qrels_dir: Path) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for split in ("train", "dev", "test"):
        path = raw_qrels_dir / f"qrels.{split}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"{path} fehlt — bitte vorher `legalrag download`.")
        out[split] = _read_tsv(path)
    return out

#Helper Functions
def _load_refmap_all(path: Path) -> dict[str, tuple[str, str]]:
    """{d_id: (slug, file_nr)} — liest die volle filemap (131k Einträge, ~6 MB)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} fehlt — bitte vorher `legalrag download`.")
    out: dict[str, tuple[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                slug = parts[1]
                file_nr = parts[2] if len(parts) >= 3 else ""
                out[parts[0]] = (slug, file_nr)
    return out

#Main Function für das Bauen des Subsets
def build_subset(
    seed: int = config.SUBSET_SEED,
    query_fraction: float = config.SUBSET_QUERY_FRACTION,
    doc_fraction: float = config.SUBSET_DOC_FRACTION,
) -> dict:
    """Baut das Subset und schreibt es nach ``config.DATA_DIR``. Liefert ein Manifest."""
    if not (0 < query_fraction <= 1):
        raise ValueError("query_fraction muss in (0, 1] liegen")
    if not (0 < doc_fraction <= 1):
        raise ValueError("doc_fraction muss in (0, 1] liegen")

    config.ensure_dirs()
    rng = random.Random(seed)

    print("Lade Queries, Qrels, Refmap ...")
    queries_by_split = _load_queries(config.RAW_QUERIES_DIR)
    qrels_by_split = _load_qrels(config.RAW_QRELS_DIR)
    refmap = _load_refmap_all(config.RAW_REFMAP_TSV)
    all_doc_ids = set(refmap.keys())
    print(f"  queries: {sum(len(v) for v in queries_by_split.values())}")
    print(f"  qrels:   {sum(len(v) for v in qrels_by_split.values())}")
    print(f"  docs:    {len(all_doc_ids)}")

    print(f"\nSample {query_fraction:.0%} Queries pro Split (seed={seed}) ...")
    selected_queries: dict[str, list[tuple[str, str]]] = {}
    selected_query_ids: set[str] = set()
    for split, rows in queries_by_split.items():
        rows_sorted = sorted(rows, key=lambda r: int(r[0]))
        n = max(1, math.ceil(len(rows_sorted) * query_fraction))
        sampled = rng.sample(rows_sorted, n)
        sampled = sorted(sampled, key=lambda r: int(r[0]))
        selected_queries[split] = sampled
        selected_query_ids.update(q for q, _ in sampled)
        print(f"  {split}: {n} / {len(rows_sorted)}")

    print("\nFiltere Qrels ...")
    selected_qrels: dict[str, list[tuple[str, str]]] = defaultdict(list)
    relevant_doc_ids: set[str] = set()
    for split, rows in qrels_by_split.items():
        for q_id, d_id in rows:
            if q_id in selected_query_ids:
                selected_qrels[split].append((q_id, d_id))
                relevant_doc_ids.add(d_id)
        print(f"  {split}: {len(selected_qrels[split])} qrels")

    target_num_docs = max(
        len(relevant_doc_ids),
        math.ceil(len(all_doc_ids) * doc_fraction),
    )
    candidate_distractors = sorted(all_doc_ids - relevant_doc_ids, key=int)
    num_distractors = max(0, target_num_docs - len(relevant_doc_ids))
    if num_distractors > len(candidate_distractors):
        raise ValueError(
            f"Nicht genug Distraktoren: benötigt={num_distractors}, "
            f"verfügbar={len(candidate_distractors)}"
        )
    distractor_doc_ids = set(rng.sample(candidate_distractors, num_distractors))
    selected_doc_ids = relevant_doc_ids | distractor_doc_ids
    print(f"\nDokumentkorpus: {len(selected_doc_ids)} "
          f"({len(relevant_doc_ids)} relevant + {len(distractor_doc_ids)} Distraktoren)")

    print(f"\nStreame collection.tsv → {config.COLLECTION_TSV} ...")
    num_passages_kept = 0
    num_passages_total = 0
    kept_doc_ids: set[str] = set()
    with (
        config.RAW_COLLECTION_TSV.open(encoding="utf-8") as fin,
        config.COLLECTION_TSV.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            num_passages_total += 1
            d_id = line.split("\t", 1)[0]
            if d_id in selected_doc_ids:
                fout.write(line)
                kept_doc_ids.add(d_id)
                num_passages_kept += 1
            if num_passages_total % 500_000 == 0:
                print(f"  {num_passages_total:,} Passagen gelesen, "
                      f"{num_passages_kept:,} behalten")
    print(f"  Total: {num_passages_total:,} Passagen, "
          f"{num_passages_kept:,} behalten, "
          f"{len(kept_doc_ids):,} Dokumente")

    missing = selected_doc_ids - kept_doc_ids
    if missing:
        print(f"  WARNUNG: {len(missing)} ausgewählte d_ids fehlen in collection.tsv")

    print(f"\nSchreibe refmap.tsv → {config.REFMAP_TSV}")
    with config.REFMAP_TSV.open("w", encoding="utf-8") as f:
        for d_id in sorted(selected_doc_ids, key=int):
            slug, file_nr = refmap.get(d_id, ("", ""))
            f.write(f"{d_id}\t{slug}\t{file_nr}\n")

    for split, rows in selected_queries.items():
        path = config.QUERIES_DIR / f"queries.{split}.tsv"
        print(f"Schreibe {path.name}")
        with path.open("w", encoding="utf-8") as f:
            for q_id, text in rows:
                f.write(f"{q_id}\t{text}\n")

    for split, rows in selected_qrels.items():
        path = config.QRELS_DIR / f"qrels.{split}.tsv"
        print(f"Schreibe {path.name}")
        with path.open("w", encoding="utf-8") as f:
            for q_id, d_id in sorted(rows, key=lambda r: (int(r[0]), int(r[1]))):
                f.write(f"{q_id}\t{d_id}\n")

    manifest = {
        "seed": seed,
        "query_fraction": query_fraction,
        "doc_fraction": doc_fraction,
        "num_cases": len(kept_doc_ids),
        "num_queries": {s: len(v) for s, v in selected_queries.items()},
        "num_qrels": {s: len(v) for s, v in selected_qrels.items()},
        "num_relevant_doc_ids": len(relevant_doc_ids),
        "num_distractor_doc_ids": len(distractor_doc_ids),
        "num_passages_total": num_passages_total,
        "num_passages_kept": num_passages_kept,
        "source": "https://lavis.cs.hs-rm.de/storage/gerdalir/data",
    }
    manifest_path = config.MANIFESTS_DIR / "subset_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"\nManifest: {manifest_path}")
    print(f"Subset unter {config.DATA_DIR}")
    return manifest
