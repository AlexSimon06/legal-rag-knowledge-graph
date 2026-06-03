# Lokale Ausführung ohne Docker-App

Für die Abgabe ist Docker der vorgesehene Reproduktionsweg. Die
Python-Anwendung kann auch lokal ausgeführt werden. Eine mögliche Variante ist:
Neo4j läuft über Docker, die CLI in einer lokalen Python-Umgebung.

## Voraussetzungen

- Python 3.10
- Installierte Python-Abhängigkeiten aus `requirements.txt`
- Neo4j 5.x, entweder lokal installiert oder als Docker-Service

## Python-Umgebung

```bash
cd legal-rag-knowledge-graph
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Prüfen:

```bash
legalrag --help
legalrag show-config
```

## Neo4j aus Docker nutzen

```bash
docker compose up -d neo4j
```

In `.env` muss für lokale Ausführung stehen:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=<passwort-aus-.env>
NEO4J_DATABASE=neo4j
```

Der Hostname `neo4j` funktioniert nur innerhalb des Docker-Compose-Netzwerks.
Lokal ist `localhost` richtig.

## Pipeline lokal ausführen

```bash
legalrag download
legalrag build-subset
legalrag check-data
legalrag build-bm25
legalrag embed-concepts
legalrag cluster-concepts
legalrag export-graph-csv
legalrag import-graph --reset
```

Danach z. B.:

```bash
legalrag retrieve --split dev --mode bm25
legalrag evaluate --split dev --mode bm25
```

Alle in der Bachelorarbeit evaluierten Modi:

```bash
./scripts/run_thesis_modes.sh
```

## Apple Silicon

Auf macOS kann die lokale Python-Ausführung schneller sein als Docker. Docker
Desktop reicht Apple MPS/Metal nicht an Linux-Container durch; im Container
läuft PyTorch daher auf CPU.

