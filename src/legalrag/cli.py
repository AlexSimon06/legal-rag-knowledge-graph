"""
Definiert den CLI-Entrypoint für das LEGALRAGFINAL-Projekt.
"""

#Imports
from __future__ import annotations
from pathlib import Path
import typer
from legalrag import __version__, config

#Definiert die app-Variable mit dem Typer-Objekt für die CLI
app = typer.Typer(help="LEGALRAGFINAL — BM25 + Graph-Augmentation für Legal Retrieval.")
analyze_app = typer.Typer(help="Post-Hoc-Analysen auf Retrieval-Runs + Judge-Urteilen (S15).")
app.add_typer(analyze_app, name="analyze")
#Definiert die scaling_app-Variable mit dem Typer-Objekt für die CLI
scaling_app = typer.Typer(help="Korpus-Dichte-Probe: Subsample-Whitelists + filtered Retrieval-Runs.")
app.add_typer(scaling_app, name="scaling")

#Definiert die main-Funktion
@app.callback()
def main() -> None:
    pass


#Definiert die version-Funktion
@app.command()
def version() -> None:
    """Zeigt die installierte Paket-Version."""
    typer.echo(f"legalrag {__version__}")


#Definiert die show_config-Funktion
@app.command("show-config")
def show_config() -> None:
    """Zeigt die aktive Konfiguration. Secrets werden nur als ``set``/``NOT SET`` ausgegeben."""
    typer.echo(f"PROJECT_ROOT     {config.PROJECT_ROOT}")
    typer.echo(f"DATA_DIR         {config.DATA_DIR}")
    typer.echo(f"EMBEDDING_MODEL  {config.EMBEDDING_MODEL}")
    typer.echo(f"NEO4J_URI        {config.NEO4J_URI}")
    typer.echo(f"NEO4J_DATABASE   {config.NEO4J_DATABASE}")
    typer.echo(f"NEO4J_PASSWORD   {'set' if config.NEO4J_PASSWORD else 'NOT SET'}")
    typer.echo(f"OPENAI_API_KEY   {'set' if config.OPENAI_API_KEY else 'NOT SET'}")
    typer.echo(f"RETRIEVE_TOP_K   {config.RETRIEVE_TOP_K}")
    typer.echo(f"RRF_K            {config.RRF_K}")


#Definiert die download-Funktion
@app.command()
def download(
    keep_archives: bool = typer.Option(
        False, "--keep-archives", help="Komprimierte Archive nach dem Entpacken behalten."
    ),
) -> None:
    """Lädt die GerDaLIR-Rohdaten (≈ 2 GB) von lavis.cs.hs-rm.de nach ``data/raw/``."""
    from legalrag import download as dl

    dl.download_gerdalir(keep_archives=keep_archives)


#Definiert die build_subset-Funktion
@app.command("build-subset")
def build_subset(
    seed: int = typer.Option(config.SUBSET_SEED, help="Seed für das Query-/Distraktor-Sampling."),
    query_fraction: float = typer.Option(
        config.SUBSET_QUERY_FRACTION, help="Anteil der Queries pro Split."
    ),
    doc_fraction: float = typer.Option(
        config.SUBSET_DOC_FRACTION, help="Anteil des gesamten Dokumentkorpus."
    ),
) -> None:
    """Schneidet ``data/raw/`` deterministisch auf ein Subset und schreibt es nach ``data/``."""
    from legalrag import subset

    subset.build_subset(seed=seed, query_fraction=query_fraction, doc_fraction=doc_fraction)


#Definiert die prepare_dataset-Funktion
@app.command("prepare-dataset")
def prepare_dataset_cmd(
    name: str = typer.Option(..., "--name", help="Frei wählbarer Korpus-Name (Manifest-Tag)."),
    collection: Path = typer.Option(
        ...,
        "--collection",
        exists=True,
        readable=True,
        help="Collection-Datei: TSV (case_id<TAB>passage) oder JSONL.",
    ),
    queries: list[str] = typer.Option(
        ...,
        "--queries",
        help=(
            "Pro Split einmal angeben — Format: ``split=PFAD``. "
            "Akzeptiert TSV (q_id<TAB>text) oder TREC-XML-Topics. "
            "Beispiel: --queries dev=topics.dev.xml --queries test=topics.test.xml"
        ),
    ),
    qrels: list[str] = typer.Option(
        ...,
        "--qrels",
        help=(
            "Pro Split einmal angeben — Format: ``split=PFAD``. "
            "Akzeptiert TREC-Qrels (q_id iter d_id rel) oder kompaktes "
            "2-Spalten-TSV (q_id<TAB>case_id)."
        ),
    ),
    refmap: Path | None = typer.Option(
        None,
        "--refmap",
        exists=True,
        readable=True,
        help="Optionale Slug-Map (case_id<TAB>slug).",
    ),
) -> None:
    """Spielt einen eigenen Korpus (z. B. GerLerb, beliebiges TREC-Dataset)
    ins Projekt-Layout unter ``data/`` ein.

    Damit wird die GerDaLIR-spezifische Kette ``download`` → ``build-subset``
    ersetzt; alle nachgelagerten Schritte (BM25, Concepts, Graph, Retrieval,
    Evaluation, Judge) sind unverändert nutzbar.
    """
    from legalrag import datasets as ds

    def _parse(items: list[str], label: str) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for item in items:
            if "=" not in item:
                raise typer.BadParameter(
                    f"--{label} erwartet 'split=PFAD', bekommen: {item!r}"
                )
            split, path_str = item.split("=", 1)
            split = split.strip()
            p = Path(path_str.strip())
            if not p.exists():
                raise typer.BadParameter(f"{label}-Datei fehlt: {p}")
            out[split] = p
        return out

    q_map = _parse(queries, "queries")
    r_map = _parse(qrels, "qrels")
    if set(q_map) != set(r_map):
        raise typer.BadParameter(
            f"Splits in --queries ({sorted(q_map)}) und --qrels "
            f"({sorted(r_map)}) müssen übereinstimmen."
        )

    splits = {s: (q_map[s], r_map[s]) for s in q_map}
    manifest = ds.load_trec(
        name=name,
        collection=collection,
        splits=splits,
        refmap=refmap,
    )
    counts = manifest["counts"]
    typer.echo(f"Dataset '{name}' eingespielt nach {config.DATA_DIR}")
    typer.echo(f"  collection: {counts['collection_unique_cases']} Cases "
               f"({counts['collection_rows']} Passagen)")
    for split, c in counts["splits"].items():
        typer.echo(f"  {split:>6s}: {c['queries']} Queries, {c['qrels']} Qrels")
    typer.echo(
        "\nNächste Schritte: `legalrag check-data`, dann `legalrag build-bm25` "
        "und der Rest der Pipeline (siehe docs/ablaufplan.md)."
    )


#Definiert die build_bm25-Funktion
@app.command("build-bm25")
def build_bm25_cmd() -> None:
    """Baut den BM25-Index über ``data/collection.tsv`` (S4)."""
    from legalrag import bm25

    bm25.build_and_save()


#Definiert die search-Funktion
@app.command()
def search(
    query: str = typer.Argument(..., help="Freitext-Query für BM25-Test."),
    top_k: int = typer.Option(10, "--top-k", "-k"),
) -> None:
    """Quick-Sanity: lädt BM25-Index und zeigt Top-``k`` Treffer."""
    from legalrag import bm25

    if not (config.BM25_INDEX_DIR / "doc_ids.json").exists():
        typer.echo(
            f"Kein Index unter {config.BM25_INDEX_DIR}. "
            f"Erst `legalrag build-bm25` laufen lassen."
        )
        raise typer.Exit(code=1)
    index = bm25.BM25Index.load(config.BM25_INDEX_DIR)
    hits = index.search(query, top_k=top_k)
    if not hits:
        typer.echo("Keine Treffer.")
        return
    typer.echo(f"Top-{len(hits)} für '{query}':")
    for h in hits:
        typer.echo(f"  {h.rank:>3}  {h.score:7.3f}  d_id={h.case_id}")


#Definiert die embed_concepts-Funktion
@app.command("embed-concepts")
def embed_concepts_cmd(
    batch_size: int = typer.Option(128, "--batch-size"),
    model: str = typer.Option(config.EMBEDDING_MODEL, "--model"),
) -> None:
    """Embeddet Concept-Labels → ``concept_embeddings.npz`` (S6)."""
    from legalrag import embeddings

    embeddings.embed_concepts(model_name=model, batch_size=batch_size)


@app.command("embed-cases")
def embed_cases_cmd(
    batch_size: int = typer.Option(32, "--batch-size"),
    model: str = typer.Option(config.DENSE_MODEL, "--model"),
    max_chars: int = typer.Option(3000, "--max-chars"),
    no_enrich: bool = typer.Option(False, "--no-enrich", help="Concept-Enrichment deaktivieren"),
) -> None:
    """Embeddet Case-Texte für Dense Retrieval → ``case_embeddings.npz``."""
    from legalrag import embeddings

    embeddings.embed_cases(
        model_path=model, batch_size=batch_size, max_chars=max_chars,
        enrich=not no_enrich,
    )


#Definiert die cluster_concepts-Funktion
@app.command("cluster-concepts")
def cluster_concepts_cmd(
    sim_threshold: float = typer.Option(config.CLUSTER_SIM_THRESHOLD, "--sim-threshold"),
    neighbor_k: int = typer.Option(config.CLUSTER_NEIGHBOR_K, "--neighbor-k"),
    min_size: int = typer.Option(config.CLUSTER_MIN_SIZE, "--min-size"),
) -> None:
    """Clustert Concept-Embeddings (FAISS + Union-Find) (S7)."""
    from legalrag import cluster

    cluster.cluster_concepts(
        sim_threshold=sim_threshold,
        neighbor_k=neighbor_k,
        min_size=min_size,
    )


#Definiert die extract_concepts-Funktion
@app.command("extract-concepts")
def extract_concepts_cmd(
    only_missing: bool = typer.Option(
        True,
        "--only-missing/--all",
        help="Nur fehlende d_ids nachziehen (Default) oder den gesamten Korpus neu extrahieren.",
    ),
    limit: int | None = typer.Option(None, "--limit", help="Maximale Anzahl Cases (Dry-Run)."),
    max_workers: int = typer.Option(4, "--workers"),
    max_chars: int = typer.Option(
        200_000, "--max-chars", help="Harter Zeichen-Cap pro Case vor dem LLM-Call."
    ),
) -> None:
    """Extrahiert Concepts per LLM und appended an ``concepts.jsonl`` (S5)."""
    from legalrag import llm_extract

    llm_extract.extract_concepts(
        only_missing=only_missing,
        limit=limit,
        max_workers=max_workers,
        max_chars=max_chars,
    )


#Definiert die generate_parents-Funktion
@app.command("generate-parents")
def generate_parents_cmd(
    max_workers: int = typer.Option(4, "--workers"),
    max_members: int = typer.Option(30, "--max-members-in-prompt"),
) -> None:
    """Generiert Parent-Labels pro Cluster via LLM (S8)."""
    from legalrag import llm_parents

    llm_parents.generate_parents(max_workers=max_workers, max_members_in_prompt=max_members)


#Definiert die merge_parents-Funktion
@app.command("merge-parents")
def merge_parents_cmd(
    sim_threshold: float = typer.Option(
        config.TOPIC_SIM_THRESHOLD,
        "--sim-threshold",
        help="FAISS-Kosinus-Threshold fuer das Topic-Clustering der Parent-Labels.",
    ),
    neighbor_k: int = typer.Option(
        config.TOPIC_NEIGHBOR_K,
        "--neighbor-k",
        help="k fuer die KNN-Suche beim Topic-Clustering.",
    ),
    max_members_in_prompt: int = typer.Option(
        config.TOPIC_MAX_MEMBERS_IN_PROMPT,
        "--max-members-in-prompt",
        help="Maximalzahl an Parent-Labels, die dem LLM pro Topic-Cluster gezeigt werden.",
    ),
    max_workers: int = typer.Option(4, "--max-workers"),
) -> None:
    """Clustert Parents thematisch und laesst das LLM ein Topic-Label finden (S9).

    Analog zu S8 (Parent-Generierung): FAISS + Union-Find clustern die
    Parent-Label-Embeddings; jeder Multi-Cluster bekommt genau einen
    LLM-Call, der ein gemeinsames Topic-Label liefert. Singletons gehen
    ohne LLM-Call durch (canonical_label == parent_label).
    """
    from legalrag import llm_merge

    llm_merge.merge_parents(
        sim_threshold=sim_threshold,
        neighbor_k=neighbor_k,
        max_members_in_prompt=max_members_in_prompt,
        max_workers=max_workers,
    )


#Definiert die export_graph_csv-Funktion
@app.command("export-graph-csv")
def export_graph_csv_cmd() -> None:
    """Schreibt Node-/Edge-CSVs nach ``data/processed/graph_csv/`` (S10)."""
    from legalrag import graph_export

    graph_export.export_all()


#Definiert die create_database-Funktion
@app.command("create-database")
def create_database_cmd(
    name: str = typer.Argument(..., help="Name der neuen Neo4j-Datenbank (nur Enterprise/Desktop)."),
    switch: bool = typer.Option(
        False, "--switch", help="Nach Erstellung NEO4J_DATABASE in der aktuellen Shell setzen (Hinweis)."
    ),
) -> None:
    """Legt eine neue Neo4j-Datenbank im laufenden DBMS an (Enterprise/Desktop).

    Danach ``NEO4J_DATABASE=<name>`` in der ``.env`` setzen, damit der Import
    die neue DB verwendet.
    """
    from legalrag.neo4j_client import Neo4jClient

    with Neo4jClient.from_env() as client:
        try:
            client.run_system(f"CREATE DATABASE `{name}` IF NOT EXISTS")
        except Exception as exc:
            typer.echo(f"Fehler: {exc}", err=True)
            typer.echo(
                "Hinweis: CREATE DATABASE funktioniert nur in Neo4j Enterprise/Desktop.\n"
                "         Neo4j Community kennt nur die Default-Datenbank 'neo4j'.",
                err=True,
            )
            raise typer.Exit(code=1)
        rows = client.run_system("SHOW DATABASES YIELD name, currentStatus WHERE name = $n RETURN name, currentStatus", n=name)
    typer.echo(f"Datenbank angelegt: {rows or name}")
    if switch:
        typer.echo(f"Setze jetzt in .env:  NEO4J_DATABASE={name}")
    else:
        typer.echo(f"Nächster Schritt: NEO4J_DATABASE={name} in .env eintragen, dann `legalrag import-graph`.")


#Definiert die import_graph-Funktion
@app.command("import-graph")
def import_graph_cmd(
    batch_size: int = typer.Option(5000, "--batch-size"),
    skip_schema: bool = typer.Option(
        False, "--skip-schema", help="Constraints/Indexe nicht neu anlegen."
    ),
    reset: bool = typer.Option(
        False, "--reset", help="Vor dem Import alle Nodes + Edges löschen (DETACH DELETE)."
    ),
) -> None:
    """Lädt die CSVs aus S10 nach Neo4j (S11)."""
    from legalrag import graph_import
    from legalrag.neo4j_client import Neo4jClient

    with Neo4jClient.from_env() as client:
        if reset:
            graph_import.reset_graph(client=client)
        graph_import.import_all(
            client=client,
            batch_size=batch_size,
            skip_schema=skip_schema,
        )


#Definiert die retrieve-Funktion
@app.command("retrieve")
def retrieve_cmd(
    split: str = typer.Option("dev", "--split"),
    mode: str = typer.Option(
        "lr3_full",
        "--mode",
        help=(
            "bm25 | graph | augmented | graph_ftemb | augmented_ftemb "
            "| graph_passage | lr3_replica | lr3_full | lr3_adaptive "
            "| mokka | matcha | schmaus | sandor | dense | dense_bm25 "
            "(Default: lr3_full)"
        ),
    ),
    top_k: int = typer.Option(config.RETRIEVE_TOP_K, "--top-k", "-k"),
    rrf_k: int = typer.Option(config.RRF_K, "--rrf-k"),
    concept_top_k: int = typer.Option(
        15,
        "--concept-top-k",
        help="Top-K Concepts pro Query im Embedding-Kanal (nur _ftemb-Modi).",
    ),
    passage_hit_limit: int = typer.Option(
        1200,
        "--passage-hit-limit",
        help="Max. Passagen pro Query im Passage-Fulltext-Kanal (lr3_replica).",
    ),
    fuse_depth: int = typer.Option(
        50,
        "--fuse-depth",
        help=(
            "Mindest-Tiefe pro Channel im RRF-Pool (LR3-Default 50). "
            "Höhere Werte geben graph-exklusiven Treffern mehr Chance, "
            "den BM25-Anker zu schlagen."
        ),
    ),
    fusion: str = typer.Option(
        "rrf",
        "--fusion",
        help="Fusionsmethode: 'rrf' (Standard, rangbasiert) oder 'score' (CombSUM mit normalisierten Channel-Scores).",
    ),
    fusion_norm: str = typer.Option(
        "minmax",
        "--fusion-norm",
        help="Normalisierung für --fusion score: minmax | zscore | sigmoid.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Pfad zur Run-JSONL (default: retrieval_runs/<split>_<mode>.jsonl).",
    ),
    limit: int | None = typer.Option(None, "--limit", help="Nur die ersten N Queries."),
) -> None:
    """Lässt die Queries eines Splits retrieven — S12.

    ``lr3_replica`` repliziert LEGALRAG3s Production-Augmented:
    BM25 + Passage-Fulltext per Weighted-RRF (BM25 zählt 2×).

    Die ``_ftemb``-Modi kombinieren den Concept-Fulltext-Kanal mit dem
    gBERT-Concept-Embedding-Kanal (LRFINAL-eigene Variante).
    """
    from legalrag import retrieval

    allowed = {
        "bm25", "graph", "augmented", "graph_ftemb", "augmented_ftemb",
        "graph_passage", "lr3_replica", "lr3_full", "lr3_adaptive",
        "mokka", "matcha", "schmaus", "sandor", "dense", "dense_bm25",
    }
    if mode not in allowed:
        raise typer.BadParameter(
            f"mode muss eines von {sorted(allowed)} sein."
        )
    if fusion not in {"rrf", "score"}:
        raise typer.BadParameter("fusion muss 'rrf' oder 'score' sein.")
    if fusion_norm not in {"minmax", "zscore", "sigmoid"}:
        raise typer.BadParameter("fusion-norm muss minmax | zscore | sigmoid sein.")
    retrieval.retrieve_split(
        split=split,
        mode=mode,
        top_k=top_k,
        out_path=out,
        rrf_k=rrf_k,
        concept_top_k=concept_top_k,
        passage_hit_limit=passage_hit_limit,
        fuse_depth=fuse_depth,
        fusion=fusion,
        fusion_norm=fusion_norm,
        limit=limit,
    )


#Definiert die evaluate-Funktion
@app.command("evaluate")
def evaluate_cmd(
    split: str = typer.Option("dev", "--split"),
    mode: str = typer.Option("lr3_full", "--mode"),
    run: Path | None = typer.Option(
        None, "--run", help="Pfad zur Run-JSONL (default: retrieval_runs/<split>_<mode>.jsonl)."
    ),
    ks: str = typer.Option(
        "10,50,100", "--ks", help="Kommaliste k-Werte."
    ),
) -> None:
    """Berechnet Recall@k, Precision@k, MRR aus einer Run-Datei — S13."""
    from legalrag import evaluation

    run_path = run or (config.RETRIEVAL_RUNS_DIR / f"{split}_{mode}.jsonl")
    if not run_path.exists():
        raise typer.BadParameter(f"{run_path} existiert nicht. Zuerst `legalrag retrieve` ausführen.")
    k_list = [int(x) for x in ks.split(",") if x.strip()]
    metrics = evaluation.evaluate_run(run_path=run_path, split=split, ks=k_list)
    evaluation.pretty_print(metrics)
    dst = evaluation.write_report(
        metrics,
        metadata={
            "run_path": str(run_path),
            "split": split,
            "requested_mode": mode,
            "ks": k_list,
        },
    )
    print(f"Report: {dst}")


#Definiert die judge-Funktion
@app.command("judge")
def judge_cmd(
    split: str = typer.Option("dev", "--split"),
    mode: str = typer.Option("lr3_full", "--mode"),
    run: Path | None = typer.Option(None, "--run"),
    top_k: int = typer.Option(10, "--top-k", "-k"),
    max_chars: int = typer.Option(12_000, "--max-chars"),
    workers: int = typer.Option(4, "--workers"),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help=(
            "Nur die ersten N Queries bewerten (Pilot-Run). Output-Datei "
            "bekommt automatisch das Suffix '.limit{N}.jsonl', um die "
            "vollständige Run-Datei nicht zu überschreiben."
        ),
    ),
) -> None:
    """Bewertet Top-K pro Query mit LLM-as-a-Judge — S14."""
    from legalrag import judge as judge_mod

    run_path = run or (config.RETRIEVAL_RUNS_DIR / f"{split}_{mode}.jsonl")
    if not run_path.exists():
        raise typer.BadParameter(f"{run_path} existiert nicht.")
    judge_mod.judge_run(
        run_path=run_path, split=split, top_k=top_k,
        max_chars=max_chars, max_workers=workers, limit=limit,
    )


def _parse_suffix(suffix: str | None) -> str | None:
    if suffix is None or suffix == "":
        return None
    return suffix.lstrip(".")


#Definiert die analyze_judge_summary-Funktion
@analyze_app.command("judge-summary")
def analyze_judge_summary_cmd(
    split: str = typer.Option("dev", "--split"),
    modes: str = typer.Option("bm25,lr3_full", "--modes", help="Kommaliste von Modi."),
    suffix: str | None = typer.Option(
        "limit100", "--suffix", help="Judge-Datei-Suffix; leer für Voll-Run."
    ),
    top_ks: str = typer.Option("1,3,5,10", "--top-ks"),
) -> None:
    """Aggregiert Judge-Urteile (Verteilung, Mean, Precision@k). 6.2."""
    from legalrag import analyze

    suf = _parse_suffix(suffix)
    mode_list = [m.strip() for m in modes.split(",") if m.strip()]
    ks = tuple(int(x) for x in top_ks.split(",") if x.strip())

    per_mode: dict[str, dict] = {}
    for mode in mode_list:
        judgments = analyze.load_judgments(split, mode, suffix=suf)
        per_mode[mode] = analyze.judge_summary(judgments, top_ks=ks)

    meta = analyze.metadata(split, suf)
    obj = {**meta, "modes": per_mode}

    extra_modes = [m for m in mode_list if m not in {"bm25", "lr3_full"}]
    mode_tag = "." + "_".join(
        m.removeprefix("augmented_") for m in extra_modes
    ) if extra_modes else ""
    suffix_tag = f".{suf}" if suf else ""
    out_path = (
        config.ANALYSIS_DIR / f"judge_summary_{split}{suffix_tag}{mode_tag}.json"
    )
    analyze.write_json(obj, out_path)
    typer.echo(f"Geschrieben: {out_path}")
    for mode, s in per_mode.items():
        thr = s.get("thresholds", {})
        weak = thr.get("weak", 1)
        strong = thr.get("strong", 2)
        p10 = s["precision_at_k"].get("10", {})
        typer.echo(
            f"  {mode:>16s}  n_queries={s['n_queries']:>4d}  "
            f"n_pairs={s['n_pairs']:>5d}  mean_rel={s['mean_relevance']:.3f}  "
            f"P@10(>={weak})={p10.get(f'>={weak}', 0.0):.3f}  "
            f"P@10(>={strong})={p10.get(f'>={strong}', 0.0):.3f}"
        )


def _analysis_tag(suf: str | None, aug_mode: str) -> str:
    """Dateinamens-Tag für Analyse-Outputs.

    Beispiele:
    - ``("limit100", "lr3_full")``         → ``".limit100"``
    - ``("limit100", "augmented_ftemb")``  → ``".limit100.ftemb"``
    - ``("limit100", "augmented")``        → ``".limit100.augmented"``
    - ``(None,       "lr3_full")``         → ``""``
    """
    parts = []
    if suf:
        parts.append(suf)
    if aug_mode != "lr3_full":
        parts.append(aug_mode.removeprefix("augmented_"))
    return "".join(f".{p}" for p in parts)


#Definiert die analyze_typ_ab-Funktion
@analyze_app.command("typ-ab")
def analyze_typ_ab_cmd(
    split: str = typer.Option("dev", "--split"),
    suffix: str | None = typer.Option("limit100", "--suffix"),
    aug_mode: str = typer.Option(
        "lr3_full",
        "--aug-mode",
        help="Augmentierter Retrieval-Modus (lr3_full | lr3_replica | augmented | augmented_ftemb).",
    ),
    top_k: int = typer.Option(10, "--top-k"),
    bm25_top: int = typer.Option(10, "--bm25-top"),
    typ_a_ceiling: int = typer.Option(50, "--typ-a-ceiling"),
) -> None:
    """Typ-A/B-Klassifikation graph-exklusiver Docs. 6.4."""
    from legalrag import analyze

    suf = _parse_suffix(suffix)
    aug_run = analyze.load_retrieval_run(split, aug_mode)
    bm25_run = analyze.load_retrieval_run(split, "bm25")
    judgments_aug = analyze.load_judgments(split, aug_mode, suffix=suf)

    result = analyze.classify_graph_discoveries(
        aug_run, bm25_run, judgments_aug,
        top_k=top_k, bm25_top=bm25_top, typ_a_ceiling=typ_a_ceiling,
    )
    meta = analyze.metadata(split, suf)
    obj = {**meta, "aug_mode": aug_mode, **result}

    tag = _analysis_tag(suf, aug_mode)
    out_path = config.ANALYSIS_DIR / f"graph_discovery_{split}{tag}.json"
    analyze.write_json(obj, out_path)

    csv_path = out_path.with_suffix(".csv")
    _write_typ_ab_csv(result["per_query"], csv_path)
    typer.echo(f"Geschrieben: {out_path}")
    typer.echo(f"Geschrieben: {csv_path}")
    s = result["summary"]
    typer.echo(
        f"  counts: both={s['counts']['both']}  "
        f"type_a={s['counts']['type_a']}  type_b={s['counts']['type_b']}"
    )
    typer.echo(
        f"  rel>=2: both={s['relevance_rate_strong']['both']:.3f}  "
        f"type_a={s['relevance_rate_strong']['type_a']:.3f}  "
        f"type_b={s['relevance_rate_strong']['type_b']:.3f}"
    )


#Definiert die analyze_recall_ceiling-Funktion
@analyze_app.command("recall-ceiling")
def analyze_recall_ceiling_cmd(
    split: str = typer.Option("dev", "--split"),
    suffix: str | None = typer.Option("limit100", "--suffix"),
    aug_mode: str = typer.Option("lr3_full", "--aug-mode"),
    top_k: int = typer.Option(10, "--top-k"),
    bm25_top: int = typer.Option(10, "--bm25-top"),
    threshold: int | None = typer.Option(
        None,
        "--threshold",
        help="Relevanz-Schwelle. Default: weak-Threshold der Skala (0..3→2, 0..2→1).",
    ),
    ks: str = typer.Option("10,50,100,500,1000", "--ks"),
) -> None:
    """Vollkorpus-BM25-Rang für graph-exklusive relevante Docs. 6.6."""
    from legalrag import analyze, bm25, data

    suf = _parse_suffix(suffix)
    if not (config.BM25_INDEX_DIR / "doc_ids.json").exists():
        raise typer.BadParameter(
            f"Kein BM25-Index unter {config.BM25_INDEX_DIR}. Erst `legalrag build-bm25`."
        )
    index = bm25.BM25Index.load(config.BM25_INDEX_DIR)

    aug_run = analyze.load_retrieval_run(split, aug_mode)
    bm25_run = analyze.load_retrieval_run(split, "bm25")
    judgments_aug = analyze.load_judgments(split, aug_mode, suffix=suf)
    queries_by_qid = {q.q_id: q.text for q in data.load_queries(split)}

    k_list = tuple(int(x) for x in ks.split(",") if x.strip())
    result = analyze.recall_ceiling(
        aug_run, bm25_run, judgments_aug, index, queries_by_qid,
        top_k=top_k, bm25_top=bm25_top, ks=k_list, threshold=threshold,
    )
    meta = analyze.metadata(split, suf)
    obj = {**meta, "aug_mode": aug_mode, **result}

    tag = _analysis_tag(suf, aug_mode)
    out_path = config.ANALYSIS_DIR / f"bm25_recall_ceiling_{split}{tag}.json"
    analyze.write_json(obj, out_path)

    csv_path = out_path.with_suffix(".csv")
    _write_recall_ceiling_csv(result["per_doc"], csv_path)
    typer.echo(f"Geschrieben: {out_path}")
    typer.echo(f"Geschrieben: {csv_path}")
    typer.echo(
        f"  n_docs={result['n_graph_exclusive_relevant_docs']}  "
        f"median_rank={result['median_bm25_rank']}"
    )
    for k, c in result["coverage"].items():
        typer.echo(f"    @ {k}: {c['count']:>4d}  ({c['share']*100:5.1f} %)")


#Definiert die analyze_displacement-Funktion
@analyze_app.command("displacement")
def analyze_displacement_cmd(
    split: str = typer.Option("dev", "--split"),
    suffix: str | None = typer.Option("limit100", "--suffix"),
    aug_mode: str = typer.Option("lr3_full", "--aug-mode"),
    top_k: int = typer.Option(10, "--top-k"),
) -> None:
    """Displacement + Intruder-Profil der RRF-Fusion. 6.8 D1/D3."""
    from legalrag import analyze

    suf = _parse_suffix(suffix)
    aug_run = analyze.load_retrieval_run(split, aug_mode)
    bm25_run = analyze.load_retrieval_run(split, "bm25")
    judgments_bm25 = analyze.load_judgments(split, "bm25", suffix=suf)
    judgments_aug = analyze.load_judgments(split, aug_mode, suffix=suf)

    result = analyze.displacement(
        aug_run, bm25_run, judgments_bm25, judgments_aug, top_k=top_k,
    )
    meta = analyze.metadata(split, suf)
    obj = {**meta, "aug_mode": aug_mode, **result}

    tag = _analysis_tag(suf, aug_mode)
    out_path = config.ANALYSIS_DIR / f"displacement_{split}{tag}.json"
    analyze.write_json(obj, out_path)
    typer.echo(f"Geschrieben: {out_path}")
    typer.echo(
        f"  events={result['n_displacement_events']}  "
        f"Δrel/event={result['delta_relevance_per_event_mean']:+.3f}"
    )
    typer.echo(
        f"  mean_displaced_rel={result['mean_displaced_relevance']:.3f}  "
        f"mean_intruder_rel={result['mean_intruder_relevance']:.3f}"
    )
    typer.echo("  Intruder BM25-Rang-Profil:")
    for bucket, info in result["intruder_bm25_rank_profile"].items():
        typer.echo(f"    {bucket:>7s}: {info['count']:>4d} ({info['share']*100:5.1f} %)")


#Definiert die analyze_all-Funktion
@analyze_app.command("all")
def analyze_all_cmd(
    split: str = typer.Option("dev", "--split"),
    suffix: str | None = typer.Option("limit100", "--suffix"),
    aug_mode: str = typer.Option("lr3_full", "--aug-mode"),
    top_k: int = typer.Option(10, "--top-k"),
) -> None:
    """Führt alle vier Post-Hoc-Analysen hintereinander aus."""
    analyze_judge_summary_cmd(
        split=split,
        modes=f"bm25,{aug_mode}",
        suffix=suffix,
        top_ks="1,3,5,10",
    )
    analyze_typ_ab_cmd(
        split=split, suffix=suffix, aug_mode=aug_mode,
        top_k=top_k, bm25_top=10, typ_a_ceiling=50,
    )
    analyze_displacement_cmd(
        split=split, suffix=suffix, aug_mode=aug_mode, top_k=top_k,
    )
    analyze_recall_ceiling_cmd(
        split=split, suffix=suffix, aug_mode=aug_mode, top_k=top_k,
        bm25_top=10, threshold=None, ks="10,50,100,500,1000",
    )


#Definiert die _write_typ_ab_csv-Funktion
def _write_typ_ab_csv(per_query: list[dict], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q_id", "d_id", "type", "aug_rank", "bm25_rank", "relevance"])
        for qrec in per_query:
            for cls in ("both", "type_a", "type_b"):
                for e in qrec[cls]:
                    w.writerow([
                        qrec["q_id"], e["d_id"], cls,
                        e["aug_rank"], e["bm25_rank"], e["relevance"],
                    ])


#Definiert die _write_recall_ceiling_csv-Funktion
def _write_recall_ceiling_csv(per_doc: list[dict], path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q_id", "d_id", "bm25_full_rank"])
        for e in per_doc:
            w.writerow([e["q_id"], e["d_id"], e["bm25_full_rank"]])


#Definiert die check_concepts-Funktion
@app.command("check-concepts")
def check_concepts_cmd() -> None:
    """Prüft Konsistenz der mitgelieferten ``concepts.jsonl`` ggü. ``data/collection.tsv``."""
    import json

    if not config.CONCEPTS_JSONL.exists():
        typer.echo(f"{config.CONCEPTS_JSONL} fehlt.")
        raise typer.Exit(code=1)
    if not config.COLLECTION_TSV.exists():
        typer.echo(f"{config.COLLECTION_TSV} fehlt — erst `legalrag build-subset` ausführen.")
        raise typer.Exit(code=1)

    subset_ids: set[str] = set()
    with config.COLLECTION_TSV.open(encoding="utf-8") as f:
        for line in f:
            did, _, _ = line.partition("\t")
            if did:
                subset_ids.add(did)

    seen_d: set[str] = set()
    seen_c: set[str] = set()
    n_rows = 0
    with config.CONCEPTS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_rows += 1
            seen_d.add(rec["d_id"])
            seen_c.add(rec["concept_id"])

    missing = subset_ids - seen_d
    extra = seen_d - subset_ids
    typer.echo(f"concepts.jsonl      {n_rows} rows, {len(seen_c)} unique concepts")
    typer.echo(f"  covered d_ids     {len(seen_d & subset_ids)} / {len(subset_ids)}")
    typer.echo(f"  missing in concepts {len(missing)}  (Subset-Fälle ohne Concepts)")
    typer.echo(f"  extra in concepts   {len(extra)}  (Concepts für Nicht-Subset-Fälle)")
    if missing:
        sample = list(sorted(missing))[:5]
        typer.echo(f"  Beispiele missing:  {sample}")


#Definiert die check_data-Funktion
@app.command("check-data")
def check_data() -> None:
    """Prüft, ob die Benchmark-Dateien unter ``data/`` vorhanden sind."""
    from legalrag import data

    typer.echo(f"collection.tsv   {'OK' if config.COLLECTION_TSV.exists() else 'FEHLT'}")
    if config.COLLECTION_TSV.exists():
        typer.echo(f"  cases          {data.count_cases()}")

    for split in ("train", "dev", "test"):
        qpath = config.QUERIES_DIR / f"queries.{split}.tsv"
        rpath = config.QRELS_DIR / f"qrels.{split}.tsv"
        q_ok = qpath.exists()
        r_ok = rpath.exists()
        typer.echo(f"{split:6s}           queries {'OK' if q_ok else 'FEHLT'}  qrels {'OK' if r_ok else 'FEHLT'}")
        if q_ok:
            typer.echo(f"  queries        {data.count_queries(split)}")
        if r_ok:
            typer.echo(f"  qrels          {data.count_qrels(split)}")


#Definiert die scaling_build_subsets-Funktion
@scaling_app.command("build-subsets")
def scaling_build_subsets_cmd(
    fractions: str = typer.Option(
        "0.25,0.5,0.75,1.0", "--fractions",
        help="Komma-separierte Korpus-Anteile (nested, jahresstratifiziert).",
    ),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Erzeugt nested, jahresstratifizierte Subset-Whitelists in ``data/processed/scaling/``."""
    from legalrag import scaling

    fr = tuple(float(x) for x in fractions.split(",") if x.strip())
    scaling.build_subsets(fractions=fr, seed=seed)


#Definiert die scaling_run-Funktion
@scaling_app.command("run")
def scaling_run_cmd(
    split: str = typer.Option("dev", "--split"),
    mode: str = typer.Option(scaling_default_mode := "lr3_full", "--mode"),
    judge_suffix: str | None = typer.Option(
        "limit100", "--judge-suffix",
        help="Judge-Cache-Suffix (None = Vollrun ohne Suffix).",
    ),
    judge_mode_for_cache: str | None = typer.Option(
        None, "--judge-cache-mode",
        help="Falls die Judge-Datei unter einem anderen Modus liegt.",
    ),
    top_k: int = typer.Option(10, "--top-k"),
    bm25_pool: int = typer.Option(200, "--bm25-pool"),
    graph_pool: int = typer.Option(200, "--graph-pool"),
) -> None:
    """Führt für jedes Subset BM25 + Mode (gefiltert) gegen den Judge-Cache aus."""
    from legalrag import scaling

    if judge_suffix in ("", "none", "None"):
        judge_suffix = None
    scaling.run_probe(
        split=split,
        mode=mode,
        judge_suffix=judge_suffix,
        judge_mode_for_cache=judge_mode_for_cache,
        top_k=top_k,
        bm25_pool=bm25_pool,
        graph_pool=graph_pool,
    )


#Definiert die scaling_analyze-Funktion
@scaling_app.command("analyze")
def scaling_analyze_cmd(
    overview: Path = typer.Option(
        None, "--overview",
        help="Pfad zur scaling_run_overview_<mode>.json (Default: scaling/-Verzeichnis nach Modus).",
    ),
    mode: str = typer.Option("lr3_full", "--mode",
        help="Wird genutzt, wenn --overview nicht gegeben."),
    judge_threshold: int = typer.Option(2, "--judge-threshold"),
    no_plot: bool = typer.Option(False, "--no-plot"),
) -> None:
    """Bootstrap-95 %-CIs pro Stage + Trend-Plot (matplotlib optional)."""
    from legalrag import scaling

    src = overview or (scaling.SCALING_DIR / f"scaling_run_overview_{mode}.json")
    if not src.exists():
        typer.echo(f"Overview fehlt: {src}. Erst `legalrag scaling run` ausführen.")
        raise typer.Exit(code=1)
    scaling.analyze_trends(src, judge_threshold=judge_threshold, plot=not no_plot)


if __name__ == "__main__":
    app()
