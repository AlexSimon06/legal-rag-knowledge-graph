"""
LLM-as-a-Judge wird definiert, um die Retrieval-Ranglisten zu bewerten.
"""

#Imports
from __future__ import annotations
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
from tqdm import tqdm
from legalrag import config, data
from legalrag.llm_client import LLMError, OpenAIClient

#Definiert die _JUDGE_SYSTEM_0_3-Variable mit dem System-Prompt für die Bewertung
_JUDGE_SYSTEM_0_3 = """\
Du bist ein erfahrener Rechtsgelehrter und bewertest, wie relevant ein
Urteil oder Beschluss für eine gegebene juristische Suchanfrage ist.

Skala:
- 3 (hoch relevant):  Entscheidet die Rechtsfrage der Query unmittelbar
                      oder ist klar einschlägig für genau diese Frage.
- 2 (relevant):       Behandelt das Rechtsproblem inhaltlich, beantwortet
                      die Query aber nicht erschöpfend.
- 1 (teilweise):      Berührt das Rechtsgebiet oder einzelne Aspekte,
                      ohne die Query direkt zu beantworten.
- 0 (nicht relevant): Thematisch unpassend.

Antworte ausschließlich im vorgegebenen JSON-Schema.
"""

#Definiert die _JUDGE_SYSTEM_0_2-Variable mit dem System-Prompt für die Bewertung
_JUDGE_SYSTEM_0_2 = """\
Du bist ein erfahrener Rechtsgelehrter und bewertest, wie relevant ein
Urteil oder Beschluss für eine gegebene juristische Suchanfrage ist.

Skala:
- 2 (relevant):       Entscheidet die Frage der Query direkt oder ist
                      einschlägig für genau diese Rechtsfrage.
- 1 (partial):        Berührt das Rechtsgebiet, beantwortet die Query
                      aber nicht unmittelbar.
- 0 (not_relevant):   Thematisch nicht passend.

Antworte ausschließlich im vorgegebenen JSON-Schema.
"""


#Definiert die JUDGE_USER_TEMPLATE-Variable mit dem User-Prompt für die Bewertung
JUDGE_USER_TEMPLATE = """\
Query:
{query}

Fall-Text (gekürzt):
{case_text}

Wie relevant ist dieser Fall für die Query?\
"""


#Definiert die _judge_system-Funktion
def _judge_system(scale_max: int) -> str:
    if scale_max == 3:
        return _JUDGE_SYSTEM_0_3
    if scale_max == 2:
        return _JUDGE_SYSTEM_0_2
    raise ValueError(f"JUDGE_SCALE_MAX={scale_max} wird nicht unterstützt (2 oder 3).")


#Definiert die _judge_schema-Funktion
def _judge_schema(scale_max: int) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["relevance", "reason"],
        "properties": {
            "relevance": {"type": "integer", "minimum": 0, "maximum": scale_max},
            "reason": {
                "type": "string",
                "description": "Kurzbegründung (max. 200 Zeichen).",
            },
        },
    }


#Definiert die JudgeStats-Klasse
@dataclass
class JudgeStats:
    scale_max: int = 3
    num_queries: int = 0
    num_pairs: int = 0
    num_errors: int = 0
    hist: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.hist:
            self.hist = {s: 0 for s in range(self.scale_max + 1)}

    @property
    def mean_relevance(self) -> float:
        if self.num_pairs == 0:
            return 0.0
        total = sum(score * count for score, count in self.hist.items())
        return total / self.num_pairs

    def pct_at_least(self, threshold: int) -> float:
        if self.num_pairs == 0:
            return 0.0
        hit = sum(c for s, c in self.hist.items() if s >= threshold)
        return hit / self.num_pairs


#Definiert die _load_case_texts-Funktion
def _load_case_texts(d_ids: set[str], max_chars: int) -> dict[str, str]:
    """Lädt die Fall-Texte einmalig und kürzt sie."""
    texts: dict[str, str] = {}
    for case in data.load_cases():
        if case.case_id in d_ids:
            text = case.text
            if len(text) > max_chars:
                text = text[:max_chars]
            texts[case.case_id] = text
            if len(texts) == len(d_ids):
                break
    return texts


#Definiert die _iter_run_pairs-Funktion
def _iter_run_pairs(
    run_path: Path, top_k: int
) -> Iterator[tuple[str, str, list[tuple[str, int]]]]:
    """Yields ``(q_id, query_text, [(d_id, rank), ...])`` pro Query."""
    with run_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            results = rec.get("results", [])[:top_k]
            pairs = [(r["d_id"], r.get("rank", 0)) for r in results]
            yield rec["q_id"], rec.get("query", ""), pairs


#Definiert die _judge_one-Funktion
def _judge_one(
    client: OpenAIClient,
    query_text: str,
    case_text: str,
    system_prompt: str,
    schema: dict,
) -> dict:
    resp = client.chat_json(
        system=system_prompt,
        user=JUDGE_USER_TEMPLATE.format(query=query_text, case_text=case_text),
        schema=schema,
        schema_name="JudgeVerdict",
    )
    return resp.data


#Definiert die judge_run-Funktion
def judge_run(
    run_path: Path,
    split: str,
    top_k: int = 10,
    max_chars: int = 12_000,
    max_workers: int = 4,
    out_path: Path | None = None,
    limit: int | None = None,
    scale_max: int | None = None,
) -> JudgeStats:
    """Bewertet Top-K pro Query aus ``run_path``.

    ``scale_max`` gibt die Judge-Skala an (2 oder 3, Default aus
    ``config.JUDGE_SCALE_MAX``).
    ``limit`` beschränkt die Anzahl bewerteter Queries auf die ersten N der
    Run-Datei — praktisch für Pilot-Runs, z. B. ``limit=100`` × ``top_k=10``
    = 1 000 Paare für eine qualitative Stichprobe.
    """
    config.JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    scale_max = scale_max if scale_max is not None else config.JUDGE_SCALE_MAX
    system_prompt = _judge_system(scale_max)
    schema = _judge_schema(scale_max)

    mode = "unknown"
    with run_path.open(encoding="utf-8") as f:
        first = f.readline().strip()
        if first:
            mode = json.loads(first).get("mode", mode)

    all_pairs = list(_iter_run_pairs(run_path, top_k=top_k))
    if limit is not None:
        all_pairs = all_pairs[:limit]
    needed_ids = {d_id for _, _, pairs in all_pairs for d_id, _ in pairs}
    print(f"Lade Fall-Texte für {len(needed_ids)} eindeutige d_ids ...")
    case_texts = _load_case_texts(needed_ids, max_chars=max_chars)

    suffix = f".limit{limit}" if limit is not None else ""
    dst = out_path or config.JUDGE_DIR / f"{split}_{mode}{suffix}.jsonl"
    client = OpenAIClient(model=config.OPENAI_JUDGE_MODEL)
    stats = JudgeStats(scale_max=scale_max)
    write_lock = threading.Lock()

    def _task(q_id: str, q_text: str, d_id: str, rank: int):
        case_text = case_texts.get(d_id, "")
        if not case_text:
            return q_id, d_id, rank, None, "no_text"
        try:
            verdict = _judge_one(client, q_text, case_text, system_prompt, schema)
            return q_id, d_id, rank, verdict, None
        except LLMError as exc:
            return q_id, d_id, rank, None, str(exc)

    print(
        f"Bewerte {sum(len(pairs) for _, _, pairs in all_pairs)} Query-Doc-Paare "
        f"(top_k={top_k}, workers={max_workers}, model={client.model}, "
        f"scale=0..{scale_max})"
    )

    with dst.open("w", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for q_id, q_text, pairs in all_pairs:
            stats.num_queries += 1
            for d_id, rank in pairs:
                futures.append(pool.submit(_task, q_id, q_text, d_id, rank))

        for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM judge"):
            q_id, d_id, rank, verdict, err = fut.result()
            stats.num_pairs += 1
            if err is not None or verdict is None:
                stats.num_errors += 1
                rec = {
                    "q_id": q_id, "d_id": d_id, "rank": rank,
                    "relevance": None, "reason": err or "no verdict",
                    "scale_max": scale_max,
                }
            else:
                score = int(verdict.get("relevance", 0))
                score = max(0, min(score, scale_max))
                stats.hist[score] = stats.hist.get(score, 0) + 1
                rec = {
                    "q_id": q_id, "d_id": d_id, "rank": rank,
                    "relevance": score,
                    "reason": verdict.get("reason", "")[:200],
                    "scale_max": scale_max,
                }
            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    rel2 = stats.pct_at_least(2)
    rel3 = stats.pct_at_least(scale_max) if scale_max >= 2 else 0.0
    print(
        f"Judge fertig: {stats.num_queries} Queries, {stats.num_pairs} Paare, "
        f"{stats.num_errors} Fehler. Skala 0..{scale_max}. "
        f"Verteilung: {stats.hist}. "
        f"Mean={stats.mean_relevance:.3f}  rel>=2={rel2:.3f}  rel={scale_max}: {rel3:.3f}"
    )
    return stats
