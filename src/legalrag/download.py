"""
Download der GerDaLIR-Rohdaten von lavis.cs.hs-rm.de
und speichert sie in data/raw/
Quelle: https://github.com/lavis-nlp/GerDaLIR
"""
#Imports
from __future__ import annotations
import gzip
import shutil
import tarfile
import urllib.request
from pathlib import Path
from tqdm import tqdm
from legalrag import config

#Helper Functions
def _download(url: str, dest: Path) -> None:
    """Streaming-Download mit Fortschrittsbalken. Idempotent (skip wenn vorhanden)."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  schon vorhanden: {dest.name}")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "legalrag/0.1"})
    with urllib.request.urlopen(req) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with (
            open(tmp, "wb") as out,
            tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
            ) as bar,
        ):
            while chunk := resp.read(1024 * 256):
                out.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)

#Helper Functions
def _gunzip(src: Path, dest: Path) -> None:
    """Entpackt ``src.gz`` nach ``dest``. Idempotent."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  schon entpackt: {dest.name}")
        return
    print(f"  entpacke {src.name} → {dest.name}")
    with gzip.open(src, "rb") as fin, open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)

#Helper Functions
def _extract_tar(src: Path, dest_dir: Path) -> None:
    """Entpackt ein ``.tar.gz`` nach ``dest_dir``. Flacht Unterordner ab."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  entpacke {src.name} → {dest_dir}/")
    with tarfile.open(src, mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            target = dest_dir / name
            if target.exists() and target.stat().st_size > 0:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with open(target, "wb") as fout:
                shutil.copyfileobj(extracted, fout, length=1024 * 1024)

#Main Function für das Downloaden der GerDaLIR-Rohdaten
def download_gerdalir(keep_archives: bool = False) -> None:
    """Lädt alle GerDaLIR-Rohdateien und entpackt sie nach ``data/raw/``."""
    config.ensure_dirs()
    archive_dir = config.RAW_DIR / "_archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    print(f"Lade GerDaLIR-Rohdaten nach {config.RAW_DIR} ...")
    for filename in config.GERDALIR_FILES.values():
        url = f"{config.GERDALIR_BASE_URL}/{filename}"
        dest = archive_dir / filename
        _download(url, dest)

    print("\nEntpacke collection.tsv ...")
    _gunzip(archive_dir / "collection.tsv.gz", config.RAW_COLLECTION_TSV)

    print("Entpacke refmap.tsv (filemap) ...")
    _gunzip(archive_dir / "filemap.tsv.gz", config.RAW_REFMAP_TSV)

    print("Entpacke Queries ...")
    _extract_tar(archive_dir / "queries.tar.gz", config.RAW_QUERIES_DIR)

    print("Entpacke Qrels ...")
    _extract_tar(archive_dir / "qrels.tar.gz", config.RAW_QRELS_DIR)

    if not keep_archives:
        print("\nLösche komprimierte Archive ...")
        shutil.rmtree(archive_dir, ignore_errors=True)

    print(f"\nFertig. Rohdaten liegen unter {config.RAW_DIR}")
