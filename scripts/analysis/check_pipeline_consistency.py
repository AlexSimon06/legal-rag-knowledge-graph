"""One-shot-Check: ist die Pipeline nach dem Reset reproduktionsfaehig?

Validiert:
1. ``concept_clusters.jsonl``: cluster_id stimmt mit _cluster_id_for(concept_ids) ueberein
   (= cluster.py-Fix ist propagiert).
2. ``parents.jsonl``: parent_id stimmt mit _parent_id_for(parent_label, cluster_id) ueberein
   (= Daten-Migration war korrekt).
3. Die im parents.jsonl referenzierten cluster_ids existieren vollstaendig in
   concept_clusters.jsonl (Referenzintegritaet).
4. Keine fremden Artefakt-Dateien im semantics-Ordner, die von der Pipeline
   versehentlich gelesen werden (die Pipeline nutzt feste Pfade aus config.py,
   kein glob).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEM = ROOT / "data" / "processed" / "semantics"


def _cluster_id_for(concept_ids: list[str]) -> str:
    content_key = "|".join(sorted(concept_ids))
    digest = hashlib.sha1(content_key.encode("utf-8")).hexdigest()[:12]
    return f"cl_{digest}"


def _parent_id_for(label: str, cluster_id: str | None = None) -> str:
    base = label.strip().lower()
    if cluster_id:
        base = f"{base}|{cluster_id}"
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]
    return f"parent_{digest}"


def main() -> int:
    print("=" * 60)
    print("  Pipeline-Konsistenz-Check (LEGALRAG_COMMENTED)")
    print("=" * 60)

    errors = 0

    # 1) concept_clusters.jsonl
    cc_path = SEM / "concept_clusters.jsonl"
    clusters: list[dict] = []
    for line in cc_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            clusters.append(json.loads(line))
    bad_cluster_ids = []
    for c in clusters:
        expected = _cluster_id_for(c["concept_ids"])
        if expected != c["cluster_id"]:
            bad_cluster_ids.append((c["cluster_id"], expected))
    print(f"\n[1] concept_clusters.jsonl:  {len(clusters)} Cluster")
    if bad_cluster_ids:
        errors += len(bad_cluster_ids)
        print(f"    ERROR: {len(bad_cluster_ids)} cluster_id stimmen nicht mit content-Hash ueberein")
        for orig, exp in bad_cluster_ids[:3]:
            print(f"      datei:{orig}  erwartet:{exp}")
    else:
        print("    OK: alle cluster_id matchen _cluster_id_for(concept_ids)")

    # 2) parents.jsonl
    p_path = SEM / "parents.jsonl"
    parents: list[dict] = []
    for line in p_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parents.append(json.loads(line))
    bad_parent_ids = []
    for p in parents:
        expected = _parent_id_for(p["parent_label"], p["cluster_id"])
        if expected != p["parent_id"]:
            bad_parent_ids.append((p["parent_id"], expected, p["cluster_id"], p["parent_label"]))
    print(f"\n[2] parents.jsonl:            {len(parents)} Parents")
    if bad_parent_ids:
        errors += len(bad_parent_ids)
        print(f"    ERROR: {len(bad_parent_ids)} parent_id stimmen nicht mit _parent_id_for(label, cluster_id) ueberein")
        for orig, exp, cid, lab in bad_parent_ids[:3]:
            print(f"      datei:{orig}  erwartet:{exp}  cluster_id:{cid}  label:{lab!r}")
    else:
        print("    OK: alle parent_id matchen _parent_id_for(label, cluster_id)")

    # 3) Referenzintegritaet cluster_id
    cluster_ids = {c["cluster_id"] for c in clusters}
    parent_cluster_ids = {p["cluster_id"] for p in parents}
    orphans = parent_cluster_ids - cluster_ids
    missing = cluster_ids - parent_cluster_ids
    print(f"\n[3] Referenzintegritaet cluster_id:")
    print(f"    cluster_ids in clusters:  {len(cluster_ids)}")
    print(f"    cluster_ids in parents:   {len(parent_cluster_ids)}")
    if orphans:
        errors += len(orphans)
        print(f"    ERROR: {len(orphans)} parents verweisen auf nicht existente cluster_id")
        for cid in list(orphans)[:3]:
            print(f"      {cid}")
    else:
        print("    OK: jede in parents referenzierte cluster_id existiert")
    if missing:
        print(f"    HINWEIS: {len(missing)} Cluster haben (noch) keinen parent-Eintrag")
        print("             (z.B. wenn generate-parents mit Fehlern abgebrochen war)")

    # 4) Fremde Artefakte im semantics-Ordner
    expected = {
        "concept_clusters.jsonl",
        "parents.jsonl",
        "concept_embeddings.npz",
        "concepts.jsonl",
        "README.md",
        "_migration",
    }
    extras = []
    for p in SEM.iterdir():
        if p.name in expected:
            continue
        extras.append(p.name)
    print(f"\n[4] Fremde Dateien im semantics-Ordner:")
    if extras:
        print("    (stoeren den Lauf nicht, weil die Pipeline feste Pfade nutzt,")
        print("     koennen aber Verwirrung stiften):")
        for x in sorted(extras):
            p = SEM / x
            size = p.stat().st_size if p.is_file() else 0
            print(f"      {x}  ({size/1024:.0f} KB)")
    else:
        print("    OK: nur erwartete Dateien vorhanden")

    # 5) parents_merged.jsonl darf NICHT existieren (wurde fuer Reset entfernt)
    pm_path = SEM / "parents_merged.jsonl"
    print(f"\n[5] parents_merged.jsonl:")
    if pm_path.exists():
        print(f"    HINWEIS: existiert ({pm_path.stat().st_size/1024:.0f} KB) "
              "und wird beim naechsten merge-parents-Lauf ueberschrieben")
    else:
        print("    OK: nicht vorhanden, wird von merge-parents frisch erzeugt")

    print("\n" + "=" * 60)
    print(f"  Fehler insgesamt: {errors}")
    print("=" * 60)
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
