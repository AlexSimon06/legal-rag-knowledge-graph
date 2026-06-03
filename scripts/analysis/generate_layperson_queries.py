"""Generiert 100 juristische Laien-Queries per LLM und speichert sie als TSV.

Die Queries sollen juristische Sachverhalte beschreiben, aber KEINE
juristischen Fachbegriffe verwenden — so wie ein normaler Bürger eine
Rechtsfrage formulieren würde.

Anschließend können Retrieval + Judge über die bestehende Pipeline laufen:

    python scripts/generate_layperson_queries.py generate
    legalrag retrieve --split layperson --mode bm25
    legalrag retrieve --split layperson --mode lr3_full
    legalrag judge    --split layperson --mode bm25    --limit 100
    legalrag judge    --split layperson --mode lr3_full --limit 100
    python scripts/generate_layperson_queries.py analyze

Das Analyse-Subcommand vergleicht die Judge-Verteilungen zwischen den Modi.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from legalrag import config

QUERIES_OUT = config.QUERIES_DIR / "queries.layperson.tsv"
JUDGE_DIR = config.JUDGE_DIR

SYSTEM_PROMPT = """\
Du bist ein Experte für verständliche Rechtssprache. Du generierst
realistische Sachverhalts-Schilderungen, wie ein Bürger sie in einem
Rechtsforum posten oder einem Anwalt schildern würde.

Regeln:
- Jede Query beschreibt einen KONKRETEN Streitfall mit Details:
  Wer, Was, Wann, Wo und was das Problem ist.
- Verwende Alltagssprache, aber mit genug Substanz, damit ein Gericht
  den Sachverhalt einordnen könnte. Allgemeinverständliche Begriffe wie
  "Mietvertrag", "Kündigung", "Vertrag", "Genehmigung", "Bescheid",
  "Widerspruch", "Frist" oder "Versicherung" sind erlaubt.
- KEINE schweren Fachbegriffe (kein "Anfechtung", "Verjährung",
  "Schadensersatz", "Kündigungsschutz", "Unterlassungsanspruch",
  "einstweilige Verfügung", "Räumungsklage", "Amtshaftung" etc.).
- Jede Query soll 3–5 Sätze lang sein und einen spezifischen
  Sachverhalt schildern (mit konkreten Umständen, Zeiträumen oder
  Beträgen).
- Beschreibe KONFLIKTE und STREITFÄLLE, nicht bloß "Was soll ich tun?"-
  Fragen. Der Leser muss verstehen, was genau passiert ist.
- Die Queries sollen Situationen beschreiben, die typischerweise vor
  deutschen Gerichten landen (Verwaltungsrecht, Arbeitsrecht, Mietrecht,
  Familienrecht, Verkehrsrecht, Baurecht, Sozialrecht, Strafrecht).
- Keine Duplikate oder zu ähnliche Queries.
- Antworte ausschließlich im vorgegebenen JSON-Schema.
"""

USER_PROMPT_TEMPLATE = """\
Generiere genau {n} juristische Laien-Queries auf Deutsch.

Batch {batch}/{total_batches} — Themenblock: {topic_block}

WICHTIG: Jede Query muss einen konkreten Sachverhalt schildern (3–5 Sätze),
nicht nur eine vage Frage stellen. Beschreibe die Situation so detailliert,
dass man das Problem klar versteht.

Gute Beispiele:
- "Ich arbeite seit 8 Jahren bei einer Firma mit unbefristetem Vertrag. Jetzt will mein Arbeitgeber, dass ich einen neuen Vertrag unterschreibe, der auf 2 Jahre befristet ist. Er sagt, sonst werde die Stelle gestrichen. Mein Betriebsrat meint, das darf er nicht einfach so machen."
- "Ich habe vor 3 Monaten ein gebrauchtes Auto von einem Händler gekauft. Nach 6 Wochen ist der Motor kaputt gegangen. Der Händler sagt, das sei normaler Verschleiß und er müsse nichts machen. Im Kaufvertrag steht aber nichts von Verschleiß."
- "Mein Nachbar hat ohne Baugenehmigung direkt an der Grenze zu meinem Grundstück einen Carport gebaut. Der steht jetzt 50 cm von meiner Hauswand entfernt und nimmt mir das Licht. Ich habe mich bei der Stadt beschwert, aber die sagen, sie können nichts machen."
- "Meine Ex-Frau und ich haben uns vor einem Jahr getrennt. Wir haben zwei Kinder zusammen und ich zahle jeden Monat 600 Euro. Jetzt hat sie einen neuen Job angefangen und verdient deutlich mehr als vorher. Trotzdem verlangt sie den gleichen Betrag."

Schlechte Beispiele (zu vage — NICHT so):
- "Mein Vermieter will mich rauswerfen. Was kann ich tun?"
- "Kann mein Chef mich einfach kündigen?"
- "Mein Kollege hat mir etwas gestohlen."
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["queries"],
    "properties": {
        "queries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["text"],
                "properties": {
                    "text": {
                        "type": "string",
                        "description": (
                            "Konkreter Sachverhalt in Alltagsdeutsch, "
                            "3–5 Sätze mit spezifischen Details."
                        ),
                    }
                },
            },
        }
    },
}

TOPIC_BLOCKS = [
    "Mietrecht (Mieterhöhung über Mietspiegel, Kündigung wegen Eigenbedarf, "
    "Kaution nicht zurück nach Auszug, Schimmel-Mängel, Nebenkostenabrechnung zu hoch, "
    "Untervermietung verweigert, Modernisierung und Mietanpassung)",
    "Arbeitsrecht (Kündigung nach langer Krankheit, unbefristeter vs. befristeter Vertrag, "
    "Abmahnung wegen Kleinigkeit, Überstunden nicht bezahlt, Zeugnis zu schlecht, "
    "Mobbing durch Vorgesetzten, Betriebsrat-Streitigkeiten)",
    "Familienrecht (Sorgerecht nach Trennung, Umgangsrecht verweigert, "
    "Unterhalt zu hoch oder zu niedrig, Zugewinn bei Scheidung, "
    "Ehewohnung bei Trennung, Vaterschaftsfrage, Adoption durch Stiefeltern)",
    "Verkehrs- und Versicherungsrecht (Auffahrunfall Schuldfrage, Fahrerflucht auf Parkplatz, "
    "Führerscheinentzug wegen Alkohol, Blitzer-Messung angezweifelt, "
    "Versicherung zahlt nicht nach Unfall, Mietwagen nach Totalschaden, "
    "Punkte in Flensburg und Nachschulung)",
    "Verbraucherrecht & Online-Handel (Defekte Ware zurückschicken, Garantie abgelehnt, "
    "Abo-Falle im Internet, Widerruf bei Online-Kauf, Gebrauchtwagen-Mängel vom Händler, "
    "Handwerker-Rechnung zu hoch, Reiserücktritt und Erstattung)",
    "Nachbarrecht & Baurecht (Baugenehmigung für Anbau verweigert, Nachbar baut ohne Genehmigung, "
    "Grenzabstand nicht eingehalten, Lärmbelästigung durch Gewerbe nebenan, "
    "Baumfällung an Grundstücksgrenze, Einfriedungspflicht, "
    "Bebauungsplan ändert sich und schadet Anwohnern)",
    "Erbrecht (gesetzliche Erbfolge ohne Testament, Pflichtteil trotz Enterbung, "
    "Erbe ausschlagen wegen Schulden, Testament angefochten wegen Demenz, "
    "Erbengemeinschaft streitet über Hausverkauf, Erbschaftssteuer, "
    "Vermächtnis vs. Erbe, Vorsorgevollmacht und Betreuung)",
    "Verwaltungsrecht & Öffentliches Recht (Bußgeld-Bescheid falsch, Widerspruch gegen "
    "Behördenentscheidung, Baugenehmigung abgelehnt, Versammlungsfreiheit bei Demo, "
    "Gaststätten-Erlaubnis entzogen, Beamtenrecht Versetzung, "
    "Asyl-Bescheid angefochten, Gewerbeuntersagung)",
    "Sozialrecht & Versicherung (Krankenkasse lehnt Behandlung ab, Rente zu niedrig berechnet, "
    "Arbeitslosengeld gesperrt, Hartz-IV-Bescheid falsch, Pflegegrad abgelehnt, "
    "Unfallversicherung zahlt nicht, Berufsunfähigkeit anerkannt bekommen)",
    "Strafrecht & Ordnungswidrigkeiten (Hausdurchsuchung ohne Vorwarnung, "
    "Anzeige wegen Körperverletzung nach Streit, Bewährungsstrafe und Auflagen, "
    "Ladendiebstahl-Folgen, Polizeikontrolle und Beschlagnahme, "
    "Nachbarn zeigen sich gegenseitig an, falsche Beschuldigung, "
    "Nötigung im Straßenverkehr)",
]


def _generate_queries(model: str = "gpt-4o-mini", per_batch: int = 10) -> list[str]:
    """Generiert 100 Queries in 10 Batches à 10 über den OpenAI-Client."""
    from legalrag.llm_client import OpenAIClient

    client = OpenAIClient(model=model, temperature=0.9)
    all_queries: list[str] = []

    for i, topic in enumerate(TOPIC_BLOCKS, start=1):
        print(f"[{i}/{len(TOPIC_BLOCKS)}] Generiere Batch: {topic}")
        user = USER_PROMPT_TEMPLATE.format(
            n=per_batch,
            batch=i,
            total_batches=len(TOPIC_BLOCKS),
            topic_block=topic,
        )
        resp = client.chat_json(
            system=SYSTEM_PROMPT,
            user=user,
            schema=RESPONSE_SCHEMA,
            schema_name="LaypersonQueries",
            temperature=0.9,
        )
        queries = resp.data.get("queries", [])
        texts = [q["text"].strip() for q in queries if q.get("text", "").strip()]
        print(f"  → {len(texts)} Queries erhalten (cached={resp.cached})")
        for t in texts[:3]:
            print(f"    • {t[:80]}{'…' if len(t) > 80 else ''}")
        all_queries.extend(texts)

    print(f"\nGesamt: {len(all_queries)} Queries generiert.")
    return all_queries


def _write_tsv(queries: list[str], path: Path) -> None:
    """Schreibt die Queries als TSV (LP001\\ttext) nach path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(queries, start=1):
            q_id = f"LP{i:03d}"
            clean = text.replace("\t", " ").replace("\n", " ").strip()
            f.write(f"{q_id}\t{clean}\n")
    print(f"Geschrieben: {path}  ({len(queries)} Queries)")


def cmd_generate(args: argparse.Namespace) -> None:
    """Generiert die Laien-Queries und speichert sie als TSV."""
    queries = _generate_queries(model=args.model, per_batch=args.per_batch)
    _write_tsv(queries, QUERIES_OUT)
    print(f"\nNächste Schritte:")
    print(f"  legalrag retrieve --split layperson --mode bm25")
    print(f"  legalrag retrieve --split layperson --mode lr3_full")
    print(f"  legalrag judge    --split layperson --mode bm25    --limit 100")
    print(f"  legalrag judge    --split layperson --mode lr3_full --limit 100")
    print(f"  python scripts/generate_layperson_queries.py analyze")


def cmd_show(args: argparse.Namespace) -> None:
    """Zeigt die generierten Queries an."""
    if not QUERIES_OUT.exists():
        print(f"Datei fehlt: {QUERIES_OUT}")
        print("Erst `python scripts/generate_layperson_queries.py generate` ausführen.")
        sys.exit(1)
    with QUERIES_OUT.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t", 1)
            if len(parts) == 2:
                print(f"  {parts[0]:>5s}  {parts[1]}")


def cmd_analyze(args: argparse.Namespace) -> None:
    """Vergleicht Judge-Verteilungen für Layperson-Queries über mehrere Modi."""
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    suffix = args.suffix

    print("=" * 72)
    print("LAYPERSON-QUERY JUDGE-ANALYSE")
    print("=" * 72)

    for mode in modes:
        pattern = f"layperson_{mode}"
        if suffix:
            pattern += f".{suffix}"
        candidates = sorted(JUDGE_DIR.glob(f"{pattern}*"))
        if not candidates:
            print(f"\n[{mode}] Keine Judge-Datei gefunden ({JUDGE_DIR / pattern}*)")
            continue

        judge_path = candidates[0]
        print(f"\n{'─' * 72}")
        print(f"Mode: {mode}  |  Datei: {judge_path.name}")
        print(f"{'─' * 72}")

        verdicts: list[dict] = []
        with judge_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    verdicts.append(json.loads(line))

        if not verdicts:
            print("  Keine Urteile gefunden.")
            continue

        scale_max = verdicts[0].get("scale_max", 2)
        hist = {s: 0 for s in range(scale_max + 1)}
        errors = 0
        q_ids = set()

        for v in verdicts:
            q_ids.add(v["q_id"])
            rel = v.get("relevance")
            if rel is None:
                errors += 1
            else:
                rel = max(0, min(int(rel), scale_max))
                hist[rel] = hist.get(rel, 0) + 1

        n_pairs = len(verdicts)
        n_scored = n_pairs - errors
        mean_rel = sum(s * c for s, c in hist.items()) / n_scored if n_scored else 0.0

        print(f"  Queries: {len(q_ids)}  |  Paare: {n_pairs}  |  Fehler: {errors}")
        print(f"  Skala: 0..{scale_max}  |  Mean Relevanz: {mean_rel:.3f}")
        print(f"  Verteilung:")
        for s in range(scale_max + 1):
            count = hist[s]
            pct = count / n_scored * 100 if n_scored else 0
            bar = "█" * int(pct / 2)
            print(f"    {s}: {count:>5d}  ({pct:5.1f} %)  {bar}")

        if scale_max >= 2:
            rel_ge2 = sum(c for s, c in hist.items() if s >= 2)
            pct_ge2 = rel_ge2 / n_scored * 100 if n_scored else 0
            print(f"  Relevanz >= 2: {rel_ge2}/{n_scored} ({pct_ge2:.1f} %)")

        per_query: dict[str, list[int]] = {}
        for v in verdicts:
            rel = v.get("relevance")
            if rel is not None:
                per_query.setdefault(v["q_id"], []).append(int(rel))

        means = [sum(rs) / len(rs) for rs in per_query.values() if rs]
        zero_queries = sum(1 for rs in per_query.values() if all(r == 0 for r in rs))
        print(f"  Queries mit NUR 0-Bewertungen: {zero_queries}/{len(per_query)}"
              f" ({zero_queries / len(per_query) * 100:.0f} %)" if per_query else "")
        if means:
            print(f"  Mean Relevanz pro Query: min={min(means):.2f}  "
                  f"median={sorted(means)[len(means)//2]:.2f}  max={max(means):.2f}")

        print(f"\n  Beispiel-Urteile (erste 5):")
        shown = 0
        for v in verdicts:
            if shown >= 5:
                break
            rel = v.get("relevance", "?")
            reason = v.get("reason", "")[:80]
            print(f"    q={v['q_id']}  d={v['d_id']}  rel={rel}  | {reason}")
            shown += 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layperson-Query-Generator für das LEGALRAG-Experiment."
    )
    sub = parser.add_subparsers(dest="cmd")

    gen_p = sub.add_parser("generate", help="Generiert 100 Laien-Queries per LLM.")
    gen_p.add_argument("--model", default="gpt-4o-mini", help="OpenAI-Modell (Default: gpt-4o-mini).")
    gen_p.add_argument("--per-batch", type=int, default=10, help="Queries pro Batch (Default: 10).")

    sub.add_parser("show", help="Zeigt die generierten Queries an.")

    ana_p = sub.add_parser("analyze", help="Analysiert Judge-Ergebnisse für Layperson-Queries.")
    ana_p.add_argument("--modes", default="bm25,lr3_full",
                       help="Komma-separierte Modi (Default: bm25,lr3_full).")
    ana_p.add_argument("--suffix", default="limit100",
                       help="Judge-Datei-Suffix (Default: limit100).")

    args = parser.parse_args()
    if args.cmd == "generate":
        cmd_generate(args)
    elif args.cmd == "show":
        cmd_show(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
