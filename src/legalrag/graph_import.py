"""
Erstellt das Schema (Constraints + Fulltext-Indexe) und lädt Nodes/Edges per
UNWIND $rows MERGE. Die CSVs liegen unter data/processed/graph_csv/.
"""
#imports
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from legalrag import config
from legalrag.neo4j_client import Neo4jClient, stream_csv_rows

#Definiert die Constraints
CONSTRAINTS: list[str] = [
    "CREATE CONSTRAINT case_d_id IF NOT EXISTS FOR (c:Case) REQUIRE c.d_id IS UNIQUE",
    "CREATE CONSTRAINT passage_id IF NOT EXISTS FOR (p:Passage) REQUIRE p.passage_id IS UNIQUE",
    "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.concept_id IS UNIQUE",
    "CREATE CONSTRAINT parent_merged_id IF NOT EXISTS FOR (p:ParentMerged) REQUIRE p.parent_merged_id IS UNIQUE",
]

#Definiert die Fulltext-Indexe
FULLTEXT_INDEXES: list[str] = [
    "CREATE FULLTEXT INDEX passage_text IF NOT EXISTS FOR (p:Passage) ON EACH [p.text]",
    "CREATE FULLTEXT INDEX concept_label IF NOT EXISTS FOR (c:Concept) ON EACH [c.label, c.normalized_label]",
]

#Definiert die create_schema-Methode
    #Erstellt das Schema (Constraints + Fulltext-Indexe)
def create_schema(client: Neo4jClient) -> None:
    """
    Erstellt das Schema (Constraints + Fulltext-Indexe).
    """
    for stmt in CONSTRAINTS:
        client.run_write(stmt)
    for stmt in FULLTEXT_INDEXES:
        client.run_write(stmt)

#Definiert die IMPORT_CASES-Methode
    #Importiert die Cases
IMPORT_CASES = """
UNWIND $rows AS row
MERGE (c:Case {d_id: row.d_id})
SET c.slug = row.slug
"""

#Definiert die IMPORT_PASSAGES-Methode
    #Importiert die Passages
IMPORT_PASSAGES = """
UNWIND $rows AS row
MERGE (p:Passage {passage_id: row.passage_id})
SET p.d_id = row.d_id,
    p.position = toInteger(row.position),
    p.text = row.text
"""

#Definiert die IMPORT_CONCEPTS-Methode
    #Importiert die Concepts
IMPORT_CONCEPTS = """
UNWIND $rows AS row
MERGE (c:Concept {concept_id: row.concept_id})
SET c.label = row.label,
    c.normalized_label = row.normalized_label,
    c.concept_type = row.concept_type,
    c.idf = toFloat(row.idf)
"""

#Definiert die IMPORT_PARENTS_MERGED-Methode
    #Importiert die ParentsMerged
IMPORT_PARENTS_MERGED = """
UNWIND $rows AS row
MERGE (p:ParentMerged {parent_merged_id: row.parent_merged_id})
SET p.canonical_label = row.canonical_label,
    p.canonical_type = row.canonical_type,
    p.member_count = toInteger(row.member_count)
"""

#Definiert die IMPORT_CASE_HAS_PASSAGE-Methode
    #Importiert die CaseHasPassage
IMPORT_CASE_HAS_PASSAGE = """
UNWIND $rows AS row
MATCH (c:Case {d_id: row.d_id})
MATCH (p:Passage {passage_id: row.passage_id})
MERGE (c)-[r:HAS_PASSAGE]->(p)
SET r.position = toInteger(row.position)
"""

#Definiert die IMPORT_CASE_MENTIONS_CONCEPT-Methode
    #Importiert die CaseMentionsConcept
IMPORT_CASE_MENTIONS_CONCEPT = """
UNWIND $rows AS row
MATCH (c:Case {d_id: row.d_id})
MATCH (co:Concept {concept_id: row.concept_id})
FOREACH (_ IN CASE row.relation WHEN 'MENTIONS' THEN [1] ELSE [] END |
  MERGE (c)-[r:MENTIONS]->(co)
  SET r.confidence = toFloat(row.confidence), r.evidence = row.evidence
)
FOREACH (_ IN CASE row.relation WHEN 'DEFINES' THEN [1] ELSE [] END |
  MERGE (c)-[r:DEFINES]->(co)
  SET r.confidence = toFloat(row.confidence), r.evidence = row.evidence
)
"""

#Definiert die IMPORT_CONCEPT_HAS_PARENT-Methode
    #Importiert die ConceptHasParent
IMPORT_CONCEPT_HAS_PARENT = """
UNWIND $rows AS row
MATCH (co:Concept {concept_id: row.concept_id})
MATCH (pm:ParentMerged {parent_merged_id: row.parent_merged_id})
MERGE (co)-[:HAS_PARENT]->(pm)
"""

#Definiert die ImportStats-Klasse
    #Importiert die Stats für die Import-Statistiken    
@dataclass
class ImportStats:
    """
    Importiert die Stats für die Import-Statistiken.
    """
    cases: int = 0
    passages: int = 0
    concepts: int = 0
    parents_merged: int = 0
    case_has_passage: int = 0
    mentions_edges: int = 0
    has_parent_edges: int = 0


#Definiert die import_all-Methode
    #Importiert alle Nodes und Edges
def import_all(
    client: Neo4jClient | None = None,
    csv_dir: Path | None = None,
    batch_size: int = 5000,
    skip_schema: bool = False,
) -> ImportStats:
    """
    Vollständiger Graph-Import. Ohne client wird Neo4jClient.from_env() genutzt.
    """
    src = csv_dir or config.GRAPH_CSV_DIR
    owns_client = client is None
    #Wenn client nicht gesetzt ist, wird Neo4jClient.from_env() genutzt
    client = client or Neo4jClient.from_env()
    stats = ImportStats()
    #Erstellt die Import-Statistiken

    try:
        #Wenn skip_schema nicht gesetzt ist, wird das Schema erstellt
        if not skip_schema:
            #Wird das Schema erstellt
            print("Schema (Constraints + Fulltext-Index) ...")
            create_schema(client)

        #Wird die Anzahl der Cases importiert
        stats.cases = client.batched_write(
            IMPORT_CASES,
            stream_csv_rows(src / "nodes_case.csv"),
            batch_size=batch_size,
            description="Cases",
        ).total_rows
        #Wird die Anzahl der Passages importiert
        stats.passages = client.batched_write(
            IMPORT_PASSAGES,
            stream_csv_rows(src / "nodes_passage.csv"),
            batch_size=batch_size,
            description="Passages",
        ).total_rows
        #Wird die Anzahl der Concepts importiert
        stats.concepts = client.batched_write(
            IMPORT_CONCEPTS,
            stream_csv_rows(src / "nodes_concept.csv"),
            batch_size=batch_size,
            description="Concepts",
        ).total_rows
        #Wird die Anzahl der ParentsMerged importiert
        stats.parents_merged = client.batched_write(
            IMPORT_PARENTS_MERGED,
            stream_csv_rows(src / "nodes_parent_merged.csv"),
            batch_size=batch_size,
            description="ParentsMerged",
        ).total_rows
        #Wird die Anzahl der CaseHasPassage importiert
        stats.case_has_passage = client.batched_write(
            IMPORT_CASE_HAS_PASSAGE,
            stream_csv_rows(src / "edges_case_has_passage.csv"),
            batch_size=batch_size,
            description="HAS_PASSAGE",
        ).total_rows
        #Wird die Anzahl der CaseMentionsConcept importiert
        stats.mentions_edges = client.batched_write(
            IMPORT_CASE_MENTIONS_CONCEPT,
            stream_csv_rows(src / "edges_case_mentions_concept.csv"),
            batch_size=batch_size,
            description="MENTIONS/DEFINES",
        ).total_rows
        #Wird die Anzahl der ConceptHasParent importiert
        stats.has_parent_edges = client.batched_write(
            IMPORT_CONCEPT_HAS_PARENT,
            stream_csv_rows(src / "edges_concept_has_parent.csv"),
            batch_size=batch_size,
            description="HAS_PARENT",
        ).total_rows

    finally:
        #Wenn der Client gehört, wird er geschlossen
        if owns_client:
            client.close()

    #Wird die Import-Statistiken ausgegeben
    print(
        "Import fertig:\n"
        + "\n".join(f"  {k:<20}{v}" for k, v in asdict(stats).items())
    )
    return stats


#Batched DETACH DELETE (Neo4j 5+): laeuft in Sub-Transaktionen a
#`DROP_BATCH_SIZE` Zeilen, damit der Heap bei grossen Graphen nicht
#kollabiert. `MATCH (n) DETACH DELETE n` in EINER Transaktion sprengt bei
#>500k Nodes den 1 GB Default-Heap von Neo4j Desktop und haengt den Import.
DROP_BATCH_SIZE = 10_000
DROP_ALL_BATCHED = (
    "MATCH (n) "
    "CALL { WITH n DETACH DELETE n } "
    f"IN TRANSACTIONS OF {DROP_BATCH_SIZE} ROWS"
)


def reset_graph(client: Neo4jClient | None = None) -> None:
    """
    Löscht alle Nodes + Beziehungen. Constraints bleiben erhalten.
    """
    #Wenn client nicht gesetzt ist, wird Neo4jClient.from_env() genutzt
    owns_client = client is None
    client = client or Neo4jClient.from_env()
    try:
        #Wird der Graph in Batches geloescht
        print(f"Lösche bestehenden Graph (Batch={DROP_BATCH_SIZE}) ...")
        client.run_write_implicit(DROP_ALL_BATCHED)
    finally:
        #Wenn der Client gehört, wird er geschlossen
        if owns_client:
            client.close()
