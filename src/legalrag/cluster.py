"""
Definiert die Funktionen für das Clustern der Concept-Labels
Es verwendet FAISS und Union-Find über Cosine-KNN um ähnliche Concept-Labels zu finden und zu clustern.
Es gibt die größten Cluster und Singletons aus.
"""

#Imports
from __future__ import annotations
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from legalrag import config
from legalrag.embeddings import ConceptEmbeddingStore


#Stabile, content-basierte cluster_id: Hash über die sortierten concept_ids
#der Mitglieder. Ersetzt die frühere positionelle Vergabe "cl_NNNNNN", die
#zwischen Läufen nicht reproduzierbar war (FAISS-Tie-Break-Reihenfolge).
#Die Unterscheidung zwischen verschiedenen Clustern bleibt garantiert, weil
#Union-Find disjunkte Partitionen liefert -> verschiedene Membership -> verschiedener Hash.
def _cluster_id_for(concept_ids: list[str]) -> str:
    content_key = "|".join(sorted(concept_ids))
    digest = hashlib.sha1(content_key.encode("utf-8")).hexdigest()[:12]
    return f"cl_{digest}"

#Definiert die Klasse für das Union-Find
class _UnionFind:
    __slots__ = ("parent",)

    #Definiert die Initialisierung der Union-Find
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    #Definiert die Funktion für das Finden des Repräsentanten
    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    #Definiert die Funktion für das Vereinigen von zwei Elementen
    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

#Definiert die Klasse für das Cluster
@dataclass(frozen=True)
class Cluster:
    cluster_id: str
    concept_ids: list[str]
    labels: list[str]

    #Definiert die Funktion für das Berechnen der Größe des Clusters
    @property
    def size(self) -> int:
        return len(self.concept_ids)

    #Definiert die Funktion für das Konvertieren des Clusters in ein Dictionary
    def to_dict(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "size": self.size,
            "concept_ids": self.concept_ids,
            "labels": self.labels,
        }


#Definiert die Funktion für das Clustern der Embeddings
def cluster_embeddings(
    store: ConceptEmbeddingStore,
    sim_threshold: float = config.CLUSTER_SIM_THRESHOLD,
    neighbor_k: int = config.CLUSTER_NEIGHBOR_K,
) -> list[Cluster]:
    """
    Clustert die Embeddings und gibt die Ergebnisse zurück.
    """
    import faiss

    embs = store.embeddings
    n, dim = embs.shape
    if n == 0:
        return []
    #Erstellt den FAISS Index
    print(f"FAISS IndexFlatIP ({n} × {dim}) ...")
    index = faiss.IndexFlatIP(dim)
    index.add(embs)
    #Berechnet die Anzahl der Nachbarn
    k = min(neighbor_k, n)
    print(f"KNN-Suche (k={k}, sim≥{sim_threshold:.2f}) ...")
    sims, idxs = index.search(embs, k)
    #Erstellt die Union-Find Struktur
    uf = _UnionFind(n)
    for i in range(n):
        for rank in range(k):
            j = int(idxs[i, rank])
            if j == i or j < 0:
                continue
            if float(sims[i, rank]) >= sim_threshold:
                uf.union(i, j)
    #Erstellt die Gruppen
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    #Erstellt die Cluster und gibt die Ergebnisse zurück
    #Sortierung der Cluster nach cluster_id, damit die JSONL-Zeilenreihenfolge
    #ebenfalls deterministisch ist (reine Kosmetik, Membership ist entscheidend).
    clusters: list[Cluster] = []
    for _, members in groups.items():
        members_sorted = sorted(members, key=lambda idx: store.concept_labels[idx])
        concept_ids = [store.concept_ids[i] for i in members_sorted]
        clusters.append(
            Cluster(
                cluster_id=_cluster_id_for(concept_ids),
                concept_ids=concept_ids,
                labels=[store.concept_labels[i] for i in members_sorted],
            )
        )
    clusters.sort(key=lambda c: c.cluster_id)
    return clusters

#Definiert die Funktion für das Schreiben der Cluster in eine JSONL-Datei
def write_clusters_jsonl(clusters: list[Cluster], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in clusters:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False))
            f.write("\n")

#Definiert die Funktion für das Clustern der Concept-Labels
def cluster_concepts(
    embeddings_path: Path | None = None,
    out_path: Path | None = None,
    sim_threshold: float = config.CLUSTER_SIM_THRESHOLD,
    neighbor_k: int = config.CLUSTER_NEIGHBOR_K,
    min_size: int = config.CLUSTER_MIN_SIZE,
) -> list[Cluster]:
    """
    Clustert die Concept-Labels und gibt die Ergebnisse zurück.
    """
    src = embeddings_path or config.CONCEPT_EMBEDDINGS
    dst = out_path or config.CONCEPT_CLUSTERS_JSONL

    #Überprüft, ob die Datei existiert
    if not src.exists():
        raise FileNotFoundError(
            f"{src} fehlt. Zuerst `legalrag embed-concepts` ausführen."
        )
    #Lädt die Concept-Label-Embeddings
    store = ConceptEmbeddingStore.load(src)
    clusters = cluster_embeddings(store, sim_threshold=sim_threshold, neighbor_k=neighbor_k)
    #Erstellt die Cluster und gibt die Ergebnisse zurück
    multi = [c for c in clusters if c.size >= min_size]
    singletons = [c for c in clusters if c.size < min_size]
    #Gibt die Ergebnisse aus
    print(
        f"  {len(clusters)} Cluster insgesamt "
        f"| {len(multi)} mit ≥{min_size} Mitgliedern "
        f"| {len(singletons)} Singletons"
    )
    #Gibt die größten Cluster aus
    if multi:
        sizes = sorted((c.size for c in multi), reverse=True)
        print(f"  größte Cluster: {sizes[:10]}")

    #Schreibt die Cluster in eine JSONL-Datei
    write_clusters_jsonl(clusters, dst)
    #Gibt die Ergebnisse aus
    print(f"Cluster gespeichert: {dst}")
    return clusters
