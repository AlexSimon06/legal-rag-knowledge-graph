"""Dataset-Adapter — eigene Korpora ins Projekt-Format überführen.

Das Projekt arbeitet ab Schritt S3 (``check-data``) auf einem stabilen
TSV-Layout unter ``data/``. Sobald diese Dateien existieren, sind alle
nachgelagerten Schritte (BM25, Concepts, Graph, Retrieval, Evaluation,
Judge) **datensatz-agnostisch** — sie kennen nur ``case_id`` als String,
``q_id`` als String und Freitext.

Dieses Modul stellt zwei Adapter bereit, mit denen sich beliebige Korpora
einspielen lassen, ohne den Pipeline-Code zu ändern:

- :func:`load_trec` — generischer TREC-Loader für die drei klassischen
  IR-Dateien (Topics, Qrels, Collection). Akzeptiert pragmatisch sowohl
  reine TSV-/JSONL-Varianten als auch Standard-TREC-Formate.
- :func:`prepare_from_files` — schreibt das Projekt-Layout direkt aus
  bereits existierenden Eingabedateien (z. B. eines anderen IR-Benchmarks
  wie GerLerb).

Vertrag — was am Ende unter ``data/`` liegen muss:

::

    data/collection.tsv              case_id<TAB>passage   (Zeilen mit gleichem
                                                            case_id müssen
                                                            aufeinanderfolgen)
    data/refmap.tsv      (optional)  case_id<TAB>slug
    data/queries/queries.<split>.tsv q_id<TAB>text
    data/qrels/qrels.<split>.tsv     q_id<TAB>case_id

Splits sind frei wählbar; üblich sind ``train``/``dev``/``test``. Jeder
Split braucht passende Queries- und Qrels-Dateien.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from legalrag import config


@dataclass(frozen=True)
class TRECSplit:
    """Pfade zu den TREC-Eingaben eines Splits."""

    name: str
    queries: Path
    qrels: Path


@dataclass(frozen=True)
class DatasetSpec:
    """Komplette Beschreibung eines einzuspielenden Korpus."""

    name: str
    collection: Path
    splits: list[TRECSplit]
    refmap: Path | None = None


# ---------------------------------------------------------------------------
# Reader: tolerante TREC-Eingabe-Parser
# ---------------------------------------------------------------------------


_TREC_QREL_LINE = re.compile(r"\s+")


def _looks_like_header(parts: list[str]) -> bool:
    """Heuristik: Eine Zeile ist eine TSV-Header-Zeile, wenn die erste Spalte
    einer der bekannten Spaltennamen aus TREC/PyTerrier-Dumps ist
    (``qid``, ``query``, ``docno``, …). GerLeRB liefert genau solche Header.
    """
    if not parts:
        return False
    return parts[0].strip().lower() in {"qid", "query", "docno", "topic", "id", "case_id"}


def _read_qrels(path: Path) -> Iterator[tuple[str, str]]:
    """Liest TREC-Qrels (``q_id iter d_id rel``) **oder** kompaktes 2-Spalten-TSV.

    - 4-spaltig (TREC): nimmt nur Zeilen mit ``rel > 0`` (Standard-TREC-Konvention,
      ``rel == 0`` markiert geprüft-und-irrelevant).
    - 2-spaltig: nimmt jede Zeile (entspricht GerDaLIR, ``q_id<TAB>case_id``).
    - TSV-Header-Zeilen (``qid<TAB>iteration<TAB>docno<TAB>label`` o.ä.) werden
      übersprungen.
    """
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = _TREC_QREL_LINE.split(line)
            if _looks_like_header(parts):
                continue
            if len(parts) == 2:
                yield parts[0], parts[1]
            elif len(parts) >= 4:
                q_id, _iter, d_id, rel = parts[0], parts[1], parts[2], parts[3]
                try:
                    if int(rel) > 0:
                        yield q_id, d_id
                except ValueError:
                    yield q_id, d_id


_TREC_TOPIC_NUM = re.compile(r"<num>\s*(?:Number:\s*)?([^\s<]+)", re.IGNORECASE)
_TREC_TOPIC_TITLE = re.compile(r"<title>\s*(.*?)\s*(?:</title>|<)", re.IGNORECASE | re.DOTALL)
_TREC_TOPIC_TOP = re.compile(r"<top>(.*?)</top>", re.IGNORECASE | re.DOTALL)


def _read_queries(path: Path) -> Iterator[tuple[str, str]]:
    """Liest Topics als TSV (``q_id<TAB>text``) **oder** TREC-XML-Topics."""
    raw = path.read_text(encoding="utf-8")
    if "<top>" in raw.lower():
        for block in _TREC_TOPIC_TOP.findall(raw):
            num_match = _TREC_TOPIC_NUM.search(block)
            title_match = _TREC_TOPIC_TITLE.search(block)
            if num_match and title_match:
                q_id = num_match.group(1).strip()
                text = " ".join(title_match.group(1).split())
                if q_id and text:
                    yield q_id, text
        return

    for line in raw.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t", 1)
        if len(parts) == 2 and parts[0]:
            if _looks_like_header(parts):
                continue
            yield parts[0], parts[1]


_TREC_DOC_BLOCK = re.compile(r"<DOC>(.*?)</DOC>", re.IGNORECASE | re.DOTALL)
_TREC_DOCNO = re.compile(r"<DOCNO>\s*(.*?)\s*</DOCNO>", re.IGNORECASE | re.DOTALL)
_TREC_TEXT = re.compile(r"<TEXT>\s*(.*?)\s*</TEXT>", re.IGNORECASE | re.DOTALL)


def _open_text_maybe_gz(path: Path) -> io.TextIOBase:
    """Öffnet ``path`` als UTF-8-Textstrom; transparent gzip-aware."""
    if path.suffix.lower() == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return path.open(encoding="utf-8")


def _read_trec_docs(path: Path) -> Iterator[tuple[str, str]]:
    """Iteriert ``<DOC><DOCNO>id</DOCNO><TEXT>…</TEXT></DOC>``-Blöcke.

    Streamt blockweise, um auch große Korpora (z. B. GerLeRB ~28 MB gz,
    ~90 k Paragraphen) ohne Vollladen zu verarbeiten.
    """
    with _open_text_maybe_gz(path) as f:
        raw = f.read()
    for block in _TREC_DOC_BLOCK.findall(raw):
        docno_m = _TREC_DOCNO.search(block)
        text_m = _TREC_TEXT.search(block)
        if not docno_m or not text_m:
            continue
        docno = docno_m.group(1).strip()
        text = " ".join(text_m.group(1).split())
        if docno and text:
            yield docno, text


def _read_collection(path: Path) -> Iterator[tuple[str, str]]:
    """Liest die Collection als TSV (``case_id<TAB>passage``), JSONL oder TREC.

    Erkannte Formate (anhand der Dateiendung):
    - ``.jsonl``/``.ndjson``: JSONL mit ``id``/``case_id``/``d_id``/``docno``
      + ``text``/``passage``/``contents``/``body``.
    - ``.trec``/``.trec.gz``: klassische TREC-``<DOC>``-Blöcke (GerLeRB-Format).
    - sonst: TSV (``case_id<TAB>passage``); Header-Zeilen werden übersprungen.

    Ein Doc darf mehrere Passages haben (mehrere Zeilen/Blöcke mit gleicher ID)
    — die werden in der Reihenfolge der Eingabe übernommen, was dem TSV-Layout
    des Projekts entspricht.
    """
    suffix = path.suffix.lower()
    suffixes = {s.lower() for s in path.suffixes}

    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                case_id = (
                    rec.get("case_id")
                    or rec.get("d_id")
                    or rec.get("id")
                    or rec.get("docno")
                )
                text = (
                    rec.get("passage")
                    or rec.get("text")
                    or rec.get("contents")
                    or rec.get("body")
                )
                if case_id and text:
                    yield str(case_id), str(text).replace("\n", " ").replace("\t", " ")
        return

    if ".trec" in suffixes:
        for docno, text in _read_trec_docs(path):
            yield docno, text.replace("\n", " ").replace("\t", " ")
        return

    with _open_text_maybe_gz(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0]:
                if _looks_like_header(parts):
                    continue
                yield parts[0], parts[1]


# ---------------------------------------------------------------------------
# Writer: schreibt das Projekt-Layout
# ---------------------------------------------------------------------------


def _write_two_columns(rows: Iterable[tuple[str, str]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for a, b in rows:
            f.write(f"{a}\t{b}\n")
            n += 1
    return n


def _ensure_grouped_collection(
    rows: Iterable[tuple[str, str]],
) -> Iterator[tuple[str, str]]:
    """Stabilisiert die Doc-Reihenfolge: alle Zeilen pro ``case_id`` zusammenhängend.

    Das Projekt verlässt sich darauf (siehe ``data.load_cases`` mit
    ``itertools.groupby``). Wenn die Eingabe schon korrekt sortiert ist,
    ist das ein No-Op.
    """
    buckets: dict[str, list[str]] = {}
    order: list[str] = []
    for case_id, passage in rows:
        if case_id not in buckets:
            buckets[case_id] = []
            order.append(case_id)
        buckets[case_id].append(passage)
    for case_id in order:
        for passage in buckets[case_id]:
            yield case_id, passage


def prepare_from_files(spec: DatasetSpec) -> dict:
    """Schreibt einen Korpus ins Projekt-Layout unter ``data/``.

    Idempotent: vorhandene Dateien werden überschrieben.
    Schreibt anschließend ein Manifest unter
    ``data/manifests/dataset_manifest.json``.
    """
    config.ensure_dirs()

    counts: dict = {"name": spec.name, "splits": {}}

    n_cases_rows = _write_two_columns(
        _ensure_grouped_collection(_read_collection(spec.collection)),
        config.COLLECTION_TSV,
    )
    counts["collection_rows"] = n_cases_rows
    counts["collection_unique_cases"] = _count_unique_first_col(config.COLLECTION_TSV)

    if spec.refmap is not None:
        n_ref = _write_two_columns(
            ((cid, slug) for cid, slug in _read_refmap(spec.refmap)),
            config.REFMAP_TSV,
        )
        counts["refmap_rows"] = n_ref

    for sp in spec.splits:
        n_q = _write_two_columns(
            _read_queries(sp.queries),
            config.QUERIES_DIR / f"queries.{sp.name}.tsv",
        )
        n_r = _write_two_columns(
            _read_qrels(sp.qrels),
            config.QRELS_DIR / f"qrels.{sp.name}.tsv",
        )
        counts["splits"][sp.name] = {"queries": n_q, "qrels": n_r}

    manifest = {
        "source": "prepare_from_files",
        "dataset": spec.name,
        "collection_path": str(spec.collection),
        "refmap_path": str(spec.refmap) if spec.refmap else None,
        "splits": [
            {"name": s.name, "queries": str(s.queries), "qrels": str(s.qrels)}
            for s in spec.splits
        ],
        "counts": counts,
    }
    config.MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MANIFESTS_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _count_unique_first_col(path: Path) -> int:
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            cid, _, _ = line.partition("\t")
            if cid:
                seen.add(cid)
    return len(seen)


def _read_refmap(path: Path) -> Iterator[tuple[str, str]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                yield parts[0], parts[1]


# ---------------------------------------------------------------------------
# High-level: TREC-Loader (Convenience)
# ---------------------------------------------------------------------------


def load_trec(
    name: str,
    collection: Path,
    splits: dict[str, tuple[Path, Path]],
    refmap: Path | None = None,
) -> dict:
    """Bequeme Variante von :func:`prepare_from_files` für TREC-typische Layouts.

    Beispiel
    --------

    >>> load_trec(
    ...     name="gerlerb",
    ...     collection=Path("/data/gerlerb/collection.tsv"),
    ...     splits={
    ...         "train": (Path("topics.train.xml"), Path("qrels.train")),
    ...         "dev":   (Path("topics.dev.xml"),   Path("qrels.dev")),
    ...     },
    ... )
    """
    spec = DatasetSpec(
        name=name,
        collection=collection,
        refmap=refmap,
        splits=[
            TRECSplit(name=split, queries=q_path, qrels=r_path)
            for split, (q_path, r_path) in splits.items()
        ],
    )
    return prepare_from_files(spec)
