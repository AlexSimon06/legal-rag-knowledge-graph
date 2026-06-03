"""
Neo4j-Client für run_write, run_read, batched_write.
import-graph liest die CSV-Dateien per UNWIND-Batch in den Graph.
"""

#imports
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable, Iterator
from legalrag import config

#Definiert die Neo4jClientError
class Neo4jClientError(RuntimeError):
    """
    Fehlerklasse für Neo4j-Client.
    """
    pass    #Leer lassen          
#Definiert die BatchResult
@dataclass
class BatchResult:
    """
    Ergebnis einer Batch-Operation.
    """
    total_rows: int
    num_batches: int
#Definiert die Neo4jClient
class Neo4jClient:
    """
    Neo4j-Client für run_write, run_read, batched_write.
    """
    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        """
        Initialisiert den Neo4j-Client.
        """
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            #Wenn das Paket 'neo4j' fehlt, wird eine Neo4jClientError geworfen
            raise Neo4jClientError(
                "Paket 'neo4j' fehlt (pip install neo4j)."
            ) from exc
        #Wenn das Passwort nicht gesetzt ist, wird eine Neo4jClientError geworfen
        if not password:
            #Wenn das Passwort nicht gesetzt ist, wird eine Neo4jClientError geworfen
            raise Neo4jClientError(
                "NEO4J_PASSWORD ist nicht gesetzt. Bitte .env anlegen "
                "(siehe .env.example)."
            )
        #Setzt die URI, den Benutzer und die Datenbank
        self.uri = uri
        self.user = user
        self.database = database
        #Erstellt den Neo4j-Driver
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
#Definiert die from_env-Methode aus der config
    #Gibt den Neo4j-Client zurück aus der config
    @classmethod
    def from_env(cls) -> Neo4jClient:
        """
        Gibt den Neo4j-Client zurück.
        """
        return cls(
            uri=config.NEO4J_URI,
            user=config.NEO4J_USER,
            password=config.NEO4J_PASSWORD or "",    #Wenn das Passwort nicht gesetzt ist, wird eine leere Zeichenkette verwendet
            database=config.NEO4J_DATABASE,
        )
#Definiert die close-Methode
    #Schließt den Neo4j-Driver
    def close(self) -> None:
        """
        Schließt den Neo4j-Driver.
        """
        self._driver.close()

#Definiert die __enter__-Methode
    #Gibt den Neo4j-Client zurück
    def __enter__(self) -> Neo4jClient:
        """
        Gibt den Neo4j-Client zurück.
        """
        return self

#Definiert die __exit__-Methode
    #Schließt den Neo4j-Driver
    def __exit__(self, *exc) -> None:
        """
        Schließt den Neo4j-Driver.
        """
        self.close()

#Definiert die run_write-Methode
    #Führt eine Write-Operation aus
    def run_write(self, cypher: str, **params: Any) -> None:
        """
        Führt eine Write-Operation aus.
        """
        with self._driver.session(database=self.database) as session:
            session.execute_write(lambda tx: tx.run(cypher, **params).consume())

#Definiert die run_write_implicit-Methode
    #Fuer Cypher, das NUR in einer impliziten Auto-Commit-Transaktion laufen
    #darf (z. B. `CALL { ... } IN TRANSACTIONS`). session.run() ist Auto-Commit;
    #session.execute_write() oeffnet eine explizite Transaktion, in der
    #IN TRANSACTIONS nicht erlaubt ist.
    def run_write_implicit(self, cypher: str, **params: Any) -> None:
        """
        Führt einen Write-Call als impliziten Auto-Commit aus.
        """
        with self._driver.session(database=self.database) as session:
            session.run(cypher, **params).consume()

#Definiert die run_read-Methode
    #Führt eine Read-Operation aus
    def run_read(self, cypher: str, **params: Any) -> list[dict]:
        """
        Führt eine Read-Operation aus.
        """
        with self._driver.session(database=self.database) as session:
            result = session.execute_read(lambda tx: tx.run(cypher, **params).data())
        return result

#Definiert die run_system-Methode
    #Führt ein Kommando gegen die system-Datenbank aus (z. B. CREATE DATABASE)
    def run_system(self, cypher: str, **params: Any) -> list[dict]:
        """
        Führt ein Kommando gegen die system-Datenbank aus (z. B. CREATE DATABASE).
        """
        """Führt ein Kommando gegen die ``system``-Datenbank aus (z. B. CREATE DATABASE)."""
        with self._driver.session(database="system") as session:
            return session.run(cypher, **params).data()

#Definiert die batched_write-Methode
    #Batcht rows und führt pro Batch UNWIND $rows ... aus
    def batched_write(
        self,
        cypher: str,
        rows: Iterable[dict],
        batch_size: int = 5000,
        description: str | None = None,
    ) -> BatchResult:
        """
        Batcht rows und führt pro Batch UNWIND $rows ... aus.
        """
        from tqdm import tqdm

        total = 0
        num_batches = 0
        iterator = _chunked(rows, batch_size)
        if description:
            iterator = tqdm(iterator, desc=description)
        for chunk in iterator:
            self.run_write(cypher, rows=chunk)
            total += len(chunk)
            num_batches += 1
        return BatchResult(total_rows=total, num_batches=num_batches)


def _chunked(iterable: Iterable[dict], size: int) -> Iterator[list[dict]]:
    """
    Chunkt ein Iterable in Listen der Größe size.
    """
    buf: list[dict] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


#Definiert die stream_csv_rows-Methode
    #Liest ein CSV zeilenweise als dict (lazy)      
def stream_csv_rows(path) -> Iterator[dict]:
    """
    Liest ein CSV zeilenweise als dict (lazy).
    """
    import csv

    csv.field_size_limit(1 << 24)
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)
