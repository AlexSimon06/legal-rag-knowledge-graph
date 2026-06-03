"""
Definiert die Funktionen für die Erstellung der Concept-Label-Embeddings
Es nimmt alle gefundenen Rechtsbegriffe, entfernt Dubletten und gibt jedem Begriff eine eindeutiges Embedding.

Zusätzlich: CaseEmbeddingStore für Dense Retrieval (Bi-Encoder).
"""

#Imports
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from legalrag import config


@dataclass
class CaseEmbeddingStore:
    """Vorberechnete Dokument-Embeddings für Dense Retrieval.

    Unterstützt zwei Layouts:
    - Document-Level: case_ids[i] ist unique, embeddings sind pro Case
    - Passage-Level:  case_ids[i] kann sich wiederholen (mehrere Passagen/Case),
                      ``rank_dense`` aggregiert per max-score
    """
    case_ids: list[str]
    embeddings: np.ndarray  # (N, D), float32, L2-normalisiert

    def __post_init__(self) -> None:
        if self.embeddings.dtype != np.float32:
            self.embeddings = self.embeddings.astype(np.float32)
        if len(self.case_ids) != self.embeddings.shape[0]:
            raise ValueError(
                f"case_ids ({len(self.case_ids)}) und embeddings "
                f"({self.embeddings.shape[0]}) müssen gleich viele Zeilen haben."
            )

    @property
    def is_passage_level(self) -> bool:
        return len(self.case_ids) != len(set(self.case_ids))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            case_ids=np.asarray(self.case_ids, dtype=object),
            embeddings=self.embeddings,
        )

    @classmethod
    def load(cls, path: Path) -> CaseEmbeddingStore:
        npz = np.load(str(path), allow_pickle=True)
        key = "passage_case_ids" if "passage_case_ids" in npz else "case_ids"
        return cls(
            case_ids=[str(x) for x in npz[key]],
            embeddings=np.asarray(npz["embeddings"], dtype=np.float32),
        )


#Definiert die Klasse für die Speicherung der Concept-Label-Embeddings
@dataclass
class ConceptEmbeddingStore:
    concept_ids: list[str]
    concept_labels: list[str]
    embeddings: np.ndarray  # (N, D), float32, L2-normalisiert

    def __post_init__(self) -> None:
        if self.embeddings.dtype != np.float32:
            self.embeddings = self.embeddings.astype(np.float32)
        n = self.embeddings.shape[0]
        if not (len(self.concept_ids) == len(self.concept_labels) == n):
            raise ValueError(
                "concept_ids, concept_labels und embeddings müssen gleich viele Zeilen haben."
            )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            concept_ids=np.asarray(self.concept_ids, dtype=object),
            concept_labels=np.asarray(self.concept_labels, dtype=object),
            embeddings=self.embeddings,
        )

    @classmethod
    def load(cls, path: Path) -> ConceptEmbeddingStore:
        npz = np.load(str(path), allow_pickle=True)
        return cls(
            concept_ids=[str(x) for x in npz["concept_ids"]],
            concept_labels=[str(x) for x in npz["concept_labels"]],
            embeddings=np.asarray(npz["embeddings"], dtype=np.float32),
        )

#Definiert die Funktion für das Iterieren der Concept-Labels
def _iter_concepts(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

#Definiert die Funktion für das Sammeln der eindeutigen Concept-Labels
def collect_unique_concepts(path: Path) -> tuple[list[str], list[str]]:
    """Liefert ``(concept_ids, labels)`` — dedupliziert auf ``concept_id``."""
    seen: dict[str, str] = {}
    for rec in _iter_concepts(path):
        cid = rec["concept_id"]
        if cid not in seen:
            seen[cid] = rec.get("normalized_label") or rec["label"]
    return list(seen.keys()), list(seen.values())

#Definiert die Funktion für das Embedden der Concept-Labels
def embed_labels(
    labels: list[str],
    model_name: str,
    batch_size: int = 128,
    show_progress: bool = True,
) -> np.ndarray:
    """Liefert L2-normalisierte Embeddings für die Label-Liste."""
    from sentence_transformers import SentenceTransformer

    print(f"Lade Embedding-Modell: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"Embedde {len(labels)} Concept-Labels (batch={batch_size}) ...")
    vecs = model.encode(
        labels,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)

#Definiert die Funktion für das Embedden der Concept-Labels für alle Fälle
def embed_concepts(
    concepts_path: Path | None = None,
    out_path: Path | None = None,
    model_name: str | None = None,
    batch_size: int = 128,
) -> ConceptEmbeddingStore:
    """
    Embeddet die Concept-Labels für alle Fälle und speichert die Ergebnisse.
    """
    src = concepts_path or config.CONCEPTS_JSONL
    dst = out_path or config.CONCEPT_EMBEDDINGS
    model = model_name or config.EMBEDDING_MODEL
    #Überprüft, ob die Datei existiert
    if not src.exists():
        raise FileNotFoundError(
            f"{src} fehlt. Entweder die mitgelieferte Datei aus dem Repo, "
            f"oder zuerst `legalrag extract-concepts` ausführen."
        )
    #Sammelt die eindeutigen Concept-Labels
    cids, labels = collect_unique_concepts(src)
    if not cids:
        raise RuntimeError(f"{src} enthält keine Concepts.")
    #Embeddet die Concept-Labels
    embs = embed_labels(labels, model_name=model, batch_size=batch_size)
    store = ConceptEmbeddingStore(concept_ids=cids, concept_labels=labels, embeddings=embs)
    store.save(dst)
    print(f"Concept-Embeddings gespeichert: {dst}  ({len(cids)} × {embs.shape[1]})")
    return store


def _load_concept_labels() -> dict[str, dict[str, str]]:
    """Lädt concept_id→label pro Case aus concepts.jsonl (für Enrichment)."""
    concepts_per_case: dict[str, list[str]] = {}
    if not config.CONCEPTS_JSONL.exists():
        return {}
    for rec in _iter_concepts(config.CONCEPTS_JSONL):
        d_id = rec["d_id"]
        label = rec.get("normalized_label") or rec.get("label", "")
        if d_id not in concepts_per_case:
            concepts_per_case[d_id] = []
        if len(concepts_per_case[d_id]) < 10:
            concepts_per_case[d_id].append(label)
    return concepts_per_case


def _enrich_text(raw_text: str, labels: list[str]) -> str:
    """Stellt Concept-Labels als Prefix voran."""
    labels = [l for l in labels if l]
    if not labels:
        return raw_text
    return "Rechtsbegriffe: " + ", ".join(labels) + "\n\n" + raw_text


def embed_cases(
    model_path: str | None = None,
    out_path: Path | None = None,
    batch_size: int = 32,
    max_chars: int = 3000,
    enrich: bool = True,
) -> CaseEmbeddingStore:
    """Embeddet alle Case-Texte mit einem (ggf. fine-getunten) SentenceTransformer.

    Nutzt ``DENSE_MODEL`` aus config (oder ``model_path``), truncated auf
    ``max_chars`` Zeichen (~512 Tokens für gBERT) und speichert L2-normalisierte
    Vektoren als ``case_embeddings.npz``.

    Wenn ``enrich=True``, werden Concept-Labels aus dem Graph als Prefix
    vorangestellt ("Rechtsbegriffe: X, Y, Z\\n\\n<Text>").
    """
    from sentence_transformers import SentenceTransformer
    from legalrag import data

    model_name = model_path or config.DENSE_MODEL
    dst = out_path or config.CASE_EMBEDDINGS
    print(f"Lade Modell: {model_name}")
    model = SentenceTransformer(model_name)

    print("Lade Cases aus collection.tsv ...")
    cases = list(data.load_cases())
    case_ids = [c.case_id for c in cases]
    texts = [c.text for c in cases]

    if enrich:
        concept_map = _load_concept_labels()
        n_enriched = 0
        for i, cid in enumerate(case_ids):
            labels = concept_map.get(cid, [])
            if labels:
                texts[i] = _enrich_text(texts[i], labels)
                n_enriched += 1
        print(f"  Concept-enriched: {n_enriched}/{len(cases)} Cases")

    texts = [t[:max_chars] for t in texts]
    print(f"  {len(cases)} Cases (truncated auf {max_chars} Zeichen)")

    print(f"Embedde Cases (batch={batch_size}) ...")
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vecs = np.asarray(vecs, dtype=np.float32)

    store = CaseEmbeddingStore(case_ids=case_ids, embeddings=vecs)
    store.save(dst)
    print(f"Case-Embeddings gespeichert: {dst}  ({len(case_ids)} × {vecs.shape[1]})")
    return store
