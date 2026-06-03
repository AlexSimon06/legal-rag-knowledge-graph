"""
Bereitet die BM25 Baseline vor
Austauschbar mit der vorherigen rank_bm25-basierten Variante:

Okapi-BM25-Formel (method="robertson", k1=1.5, b=0.75) wird verwendet.
Unicode-Word-Tokenizer (\w+, lowercased) wird verwendet.
Scoring ist vektorisiert über eine CSC-Sparse-Matrix, für eine schnellere Ausführung.
"""

#Imports
from __future__ import annotations
import json
import re
from dataclasses import dataclass
from pathlib import Path
import bm25s
from tqdm import tqdm
from legalrag import config, data
from legalrag.models import RankedResult

#Definiert den Tokenizer
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
def tokenize(text: str) -> list[str]:
    """Unicode-Word-Tokenizer lowercased."""
    return _TOKEN_RE.findall(text.lower())

#Main Function für das Tokenisieren des Textes
#Definiert die BM25Index-Klasse
@dataclass
class BM25Index:
    doc_ids: list[str] 
    retriever: bm25s.BM25

    #Main Function für das Speichern des Indexes
    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(path))
        (path / "doc_ids.json").write_text(
            json.dumps(self.doc_ids, ensure_ascii=False), encoding="utf-8"
        )

    #Main Function für das Laden des Indexes
    @classmethod
    def load(cls, path: Path) -> BM25Index:
        retriever = bm25s.BM25.load(str(path), load_corpus=False)
        ids = json.loads((path / "doc_ids.json").read_text(encoding="utf-8"))
        return cls(doc_ids=ids, retriever=retriever)

    #Main Function für das Suchen des Indexes
    def search(self, query_text: str, top_k: int = 10) -> list[RankedResult]:
        tokens = tokenize(query_text)
        if not tokens or top_k <= 0:
            return []
        k = min(top_k, len(self.doc_ids))
        results = self.retriever.retrieve(
            [tokens], k=k, show_progress=False, return_as="tuple"
        )
        doc_idx = results.documents[0]
        doc_scores = results.scores[0]
        return [
            RankedResult(case_id=self.doc_ids[int(idx)], score=float(score), rank=r + 1)
            for r, (idx, score) in enumerate(zip(doc_idx, doc_scores))
        ]
    
    #Main Function für das Suchen des Indexes mit einem Subset-Filter
    def search_filtered(
        self,
        query_text: str,
        allowed_ids: set[str] | None,
        top_k: int = 10,
        pool: int = 200,
    ) -> list[RankedResult]:
        """
        Zieht eine große Menge Treffer aus dem Index (pool=200) und filtert diese stufenweise, 
        bis nur noch Dokumente übrig sind, die zum erlaubten Subset gehören.
        Der Pool ist dabei so groß gewählt, dass wir selbst bei sehr kleinen Subsets garantiert genug Überlebende finden,
        um unsere Top-Ergebnisse (top_k) voll zu bekommen.
        """
        if allowed_ids is None:
            return self.search(query_text, top_k=top_k)
        if top_k <= 0:
            return []

        candidates = self.search(query_text, top_k=pool)
        survivors: list[RankedResult] = []
        for c in candidates:
            if c.case_id in allowed_ids:
                survivors.append(
                    RankedResult(
                        case_id=c.case_id,
                        score=c.score,
                        rank=len(survivors) + 1,
                    )
                )
                if len(survivors) >= top_k:
                    break
        return survivors

    #Main Function für das Berechnen des Rangs der Dokumente
    def rank_of_docs(
        self,
        query_text: str,
        doc_ids: list[str],
        max_k: int | None = None,
    ) -> dict[str, int]:
        """
        Berechnet den Rang der Dokumente in den Top-max_k des BM25-Scorings.
        Liegt ein Dokument in den Top-max_k des BM25-Scorings, wird der exakte Rang zurückgegeben.
        Liegt es außerhalb (oder ist nicht im Index), wird max_k + 1 als Sentinel zurückgegeben.
        """
        if not doc_ids:
            return {}
        n = len(self.doc_ids)
        cap = n if max_k is None else min(max_k, n)
        sentinel = cap + 1

        tokens = tokenize(query_text)
        if not tokens:
            return {did: sentinel for did in doc_ids}

        results = self.retriever.retrieve(
            [tokens], k=cap, show_progress=False, return_as="tuple"
        )
        doc_idx = results.documents[0]

        target = set(doc_ids)
        rank_map: dict[str, int] = {}
        for r, idx in enumerate(doc_idx, start=1):
            did = self.doc_ids[int(idx)]
            if did in target:
                rank_map[did] = r
                if len(rank_map) == len(target):
                    break
        for did in doc_ids:
            rank_map.setdefault(did, sentinel)
        return rank_map

#Main Function für das Bauen des Indexes
def build_index(show_progress: bool = True) -> BM25Index:
    doc_ids: list[str] = []
    tokenized: list[list[str]] = []

    cases = data.load_cases()
    if show_progress:
        cases = tqdm(cases, desc="Tokenisiere", unit="case")

    for case in cases:
        doc_ids.append(case.case_id)
        tokenized.append(tokenize(case.text))

    if not doc_ids:
        raise RuntimeError(
            f"Keine Cases in {config.COLLECTION_TSV}. "
            f"Zuerst `legalrag download` + `legalrag build-subset` ausführen."
        )

    print(f"Erstelle BM25-Index über {len(doc_ids)} Cases ...")
    retriever = bm25s.BM25(method="robertson", k1=1.5, b=0.75)
    retriever.index(tokenized, show_progress=show_progress)
    return BM25Index(doc_ids=doc_ids, retriever=retriever)

#Main Function für das Bauen und Speichern des Indexes
def build_and_save(path: Path | None = None) -> BM25Index:
    target = path or config.BM25_INDEX_DIR
    index = build_index()
    index.save(target)
    print(f"BM25-Index gespeichert: {target}")
    return index

#Main Function für das Laden oder Bauen des Indexes
def load_or_build(path: Path | None = None) -> BM25Index:
    target = path or config.BM25_INDEX_DIR
    if (target / "doc_ids.json").exists():
        return BM25Index.load(target)
    return build_and_save(target)
