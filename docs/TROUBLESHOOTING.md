# Troubleshooting

Diese Datei sammelt Fehlerfälle, die beim lokalen oder Docker-basierten
Ausführen auftreten können.

## `Cannot resolve address neo4j:7687`

Ursache: Die Anwendung wird lokal ausgeführt, aber `.env` enthält noch den
Docker-internen Hostnamen:

```env
NEO4J_URI=bolt://neo4j:7687
```

`neo4j` ist nur innerhalb des Docker-Compose-Netzwerks auflösbar. Bei lokaler
Ausführung muss die URI auf den gemappten Bolt-Port zeigen:

```env
NEO4J_URI=bolt://localhost:7687
```

Docker bleibt trotzdem lauffähig, weil `docker-compose.yml` die URI im
App-Container wieder auf `bolt://neo4j:7687` setzt.

## Neo4j ist `unhealthy`

Prüfen:

```bash
docker compose ps
docker logs legalrag-neo4j --tail 100
```

Häufige Ursachen:

- `.env` fehlt oder `NEO4J_PASSWORD` ist nicht gesetzt.
- Der Neo4j-Container wurde mit einem alten Passwort initialisiert. Dann hilft
  ein Reset des Neo4j-Volumes, z. B. über `scripts/reset_generated.sh`.

## Docker auf macOS ist langsam

Docker Desktop auf macOS reicht Apple MPS/Metal nicht in Linux-Container durch.
PyTorch läuft im Container daher auf CPU, auch wenn der Mac eine Apple-GPU hat.
Das betrifft vor allem Modi mit Query-Embeddings (`lr3_full`, `matcha`,
`mokka`, `schmaus`, `sandor`).

Für lokale Auswertungen kann die Python-Anwendung außerhalb des Containers
laufen, während Neo4j weiter per Docker bereitgestellt wird. Siehe
[`RUNNING_WITHOUT_DOCKER.md`](RUNNING_WITHOUT_DOCKER.md).

## `TooManyClauses: maxClauseCount is set to 1024`

Diese Warnung kann bei sehr langen Queries aus Neo4j/Lucene-Fulltext entstehen.
Der Retriever fängt den Fehler in den betroffenen Kanälen ab und führt den Lauf
weiter. Einzelne Graph-Fulltext-Signale fehlen dann für diese Query. In den
geprüften Läufen lagen die Abweichungen gegenüber den Werten der
Bachelorarbeit bei höchstens etwa 0,001.

## `collection.tsv FEHLT`

Nach einem frischen Clone ist das normal. Die großen GerDaLIR-Daten werden
nicht versioniert. Erzeugen:

```bash
docker compose run --rm app download
docker compose run --rm app build-subset
docker compose run --rm app check-data
```

oder vollständig:

```bash
./scripts/run_pipeline.sh
```

## OpenAI API Key fehlt

Die Standard-Reproduktion nutzt mitgelieferte Semantik-Artefakte. Ein
OpenAI-Key ist nur nötig für neue LLM-Calls, insbesondere:

- `extract-concepts`
- `generate-parents`
- `merge-parents`
- `judge`
- nicht gecachte `sandor`-Pläne

Wenn `.env` nur einen Platzhalter enthält, funktionieren diese Schritte nur für
Anfragen, die bereits im mitgelieferten LLM-Cache (`data/cache/llm/`) vorhanden
sind.

