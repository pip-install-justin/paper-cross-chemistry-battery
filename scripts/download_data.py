"""Idempotent, checksummed dataset downloader.

`data/` is not version-controlled; this script fetches each file from its OFFICIAL source and
verifies a checksum; it is safe to re-run (already-complete files are skipped).

First run for a dataset records the observed sha256 into scripts/checksums.json with a
`"provisional": true` flag. Once you have independently confirmed a file is correct, set
the flag to false to freeze it -- after that, a mismatch is a hard error. This two-phase
approach never asserts a checksum that has not been computed, but once frozen the file is
pinned for everyone.

Usage:
    python scripts/download_data.py --dataset matr
    python scripts/download_data.py --dataset matr --include-clo   # + validation batch
    python scripts/download_data.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CHECKSUM_FILE = Path(__file__).resolve().parent / "checksums.json"

_MATR_BASE = "https://data.matr.io/1/api/v1/file"


@dataclass(frozen=True)
class RemoteFile:
    dataset: str
    filename: str
    url: str
    approx_mb: float   # for the progress bar / sanity only; NOT a checksum
    optional: bool = False


# Provenance: see docs/DATASETS.md. Sizes are approximate and must not be treated as
# integrity checks -- the sha256 in checksums.json is authoritative.
REGISTRY: dict[str, list[RemoteFile]] = {
    "matr": [
        RemoteFile("matr", "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
                   f"{_MATR_BASE}/5c86c0b5fa2ede00015ddf66/download", 2885.2),
        RemoteFile("matr", "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
                   f"{_MATR_BASE}/5c86bf13fa2ede00015ddd82/download", 1914.3),
        RemoteFile("matr", "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
                   f"{_MATR_BASE}/5c86bd64fa2ede00015ddbb2/download", 3086.7),
        RemoteFile("matr", "2019-01-24_batchdata_updated_struct_errorcorrect.mat",
                   f"{_MATR_BASE}/5dcef152110002c7215b2c90/download", 2480.8, optional=True),
    ],
    # The other datasets (HUST, Tongji, XJTU, SNL, SDU, MICH, ISU) are fetched from the
    # BatteryLife-processed release instead (BATTERYLIFE below, --batterylife KEY).
}

# BatteryLife-processed datasets (Zenodo 19688272, CC-BY-4.0). One uniform pickle format,
# parsed by src/xchem/data/batterylife.py. MD5s are AUTHORITATIVE (published by the Zenodo
# API), so these are verified against MD5, not a provisional sha256.
_BL_BASE = "https://zenodo.org/api/records/19688272/files"
BATTERYLIFE = {
    "snl": ("SNL.zip", 115.2, "900a5bb283ffb0b3255da618118510b7"),
    "hust": ("HUST.zip", 1393.2, "de6b6d1b0b20616fbb96c72f3231c082"),
    "tongji": ("Tongji.zip", 1440.0, "432b52d30d655c4c45c6fc6a414dd443"),
    "xjtu": ("XJTU.zip", 396.9, "ec68d223209b9ddac6c7f5592b2463cd"),
    "sdu": ("SDU.zip", 2013.8, "6d557d6e74e7b7cf13f54a9cedd7b38b"),
    # The Univ. Michigan (MICH) and Iowa State (ISU-ILCC) NMC datasets. MICH_EXP is not used
    # (temperature stress matrix, poor label parity) -- see src/xchem/data/corpus.py.
    "mich": ("MICH.zip", 120.3, "cc34ea7ed8edc6419cb30757548ca3da"),
    "isu": ("ISU_ILCC.zip", 10063.8, "98c0561ff25eb68538572c54aeb279ea"),
}


def _md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch_batterylife(key: str) -> None:
    """Download and MD5-verify one BatteryLife-processed dataset zip."""
    if key not in BATTERYLIFE:
        raise SystemExit(f"unknown BatteryLife key {key!r}. Known: {sorted(BATTERYLIFE)}")
    fn, approx_mb, expected_md5 = BATTERYLIFE[key]
    dest = DATA_DIR / "_batterylife" / fn
    if dest.exists():
        print(f"[bl:{key}] {fn} present, verifying MD5 ...")
    else:
        print(f"[bl:{key}] downloading {fn} (~{approx_mb:.0f} MB) ...")
        rf = RemoteFile("_batterylife", fn, f"{_BL_BASE}/{fn}/content", approx_mb)
        _download(rf, dest)
    got = _md5(dest)
    if got == expected_md5:
        print(f"[bl:{key}] MD5 OK ({got})")
    else:
        raise SystemExit(f"[bl:{key}] MD5 MISMATCH: expected {expected_md5}, got {got}")


def _load_checksums() -> dict:
    if CHECKSUM_FILE.exists():
        return json.loads(CHECKSUM_FILE.read_text(encoding="utf-8"))
    return {}


def _save_checksums(cs: dict) -> None:
    CHECKSUM_FILE.write_text(json.dumps(cs, indent=2, sort_keys=True), encoding="utf-8")


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _download(rf: RemoteFile, dest: Path, *, max_retries: int = 6) -> None:
    """Download with retry + backoff and, where the server allows it, HTTP-Range resume.

    Zenodo returns transient 502/504s under load, so a single attempt is unreliable for the
    multi-GB files. We retry with exponential backoff, and resume from the partial .part file
    via a Range request when the server honours it (falling back to a fresh download if not).
    """
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    ua = {"User-Agent": "xchem-benchmark/1.0 (research)"}

    for attempt in range(1, max_retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = dict(ua)
        mode = "wb"
        if have > 0:
            headers["Range"] = f"bytes={have}-"
            mode = "ab"
        try:
            with requests.get(rf.url, stream=True, headers=headers, timeout=120) as r:
                if have > 0 and r.status_code == 200:
                    # Server ignored Range -> restart cleanly to avoid a corrupt append.
                    have, mode = 0, "wb"
                elif have > 0 and r.status_code != 206:
                    r.raise_for_status()
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0)) + have
                with tmp.open(mode) as f, tqdm(
                    total=total or None, initial=have, unit="B", unit_scale=True,
                    desc=rf.filename[:40]
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            tmp.replace(dest)
            return
        except (requests.exceptions.RequestException, OSError) as e:
            wait = min(60, 2 ** attempt)
            print(f"\n  attempt {attempt}/{max_retries} failed ({type(e).__name__}: "
                  f"{str(e)[:80]}); retrying in {wait}s ...")
            time.sleep(wait)

    raise SystemExit(f"failed to download {rf.filename} after {max_retries} attempts")


def _verify(rf: RemoteFile, dest: Path, checksums: dict) -> bool:
    """Return True if `dest` matches its recorded checksum (or records a provisional one).
    Raise on a mismatch against a FROZEN checksum."""
    observed = _sha256(dest)
    key = f"{rf.dataset}/{rf.filename}"
    record = checksums.get(key)

    if record is None:
        checksums[key] = {"sha256": observed, "provisional": True,
                          "bytes": dest.stat().st_size}
        _save_checksums(checksums)
        print(f"  recorded PROVISIONAL sha256 for {key}: {observed[:16]}... "
              f"(freeze it in checksums.json once independently confirmed)")
        return True

    if record["sha256"] == observed:
        status = "provisional" if record.get("provisional") else "FROZEN"
        print(f"  sha256 OK ({status}) for {key}")
        return True

    if record.get("provisional"):
        print(f"  WARNING: provisional sha256 changed for {key}; updating "
              f"({record['sha256'][:12]}... -> {observed[:12]}...)")
        checksums[key] = {"sha256": observed, "provisional": True,
                          "bytes": dest.stat().st_size}
        _save_checksums(checksums)
        return True

    raise SystemExit(
        f"CHECKSUM MISMATCH for {key} against a FROZEN value.\n"
        f"  expected {record['sha256']}\n  observed {observed}\n"
        "Refusing to proceed -- the downloaded file differs from the pinned one."
    )


def fetch_dataset(name: str, *, include_optional: bool) -> None:
    if name not in REGISTRY:
        raise SystemExit(f"unknown dataset {name!r}. Known: {sorted(REGISTRY)}")
    checksums = _load_checksums()
    files = [f for f in REGISTRY[name] if include_optional or not f.optional]
    print(f"[{name}] {len(files)} file(s) -> {DATA_DIR / name}")
    for rf in files:
        dest = DATA_DIR / rf.dataset / rf.filename
        if dest.exists():
            print(f"- {rf.filename}: present, verifying...")
        else:
            print(f"- {rf.filename}: downloading (~{rf.approx_mb:.0f} MB)...")
            _download(rf, dest)
        _verify(rf, dest, checksums)
    print(f"[{name}] done.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", help="raw dataset key to fetch (e.g. matr)")
    ap.add_argument("--batterylife", help="BatteryLife-processed key: " + ", ".join(BATTERYLIFE))
    ap.add_argument("--include-clo", action="store_true",
                    help="also fetch optional files (e.g. MATR CLO validation batch)")
    ap.add_argument("--list", action="store_true", help="list known datasets and exit")
    args = ap.parse_args()

    if args.list or (not args.dataset and not args.batterylife):
        print("Raw datasets:")
        for name, files in REGISTRY.items():
            req = sum(1 for f in files if not f.optional)
            opt = sum(1 for f in files if f.optional)
            print(f"  {name}: {req} required file(s)" + (f" + {opt} optional" if opt else ""))
        print("BatteryLife-processed (--batterylife KEY):")
        for k, (fn, mb, _) in BATTERYLIFE.items():
            print(f"  {k}: {fn} (~{mb:.0f} MB)")
        if not args.dataset and not args.batterylife:
            sys.exit(0)

    if args.batterylife:
        fetch_batterylife(args.batterylife)
    if args.dataset:
        fetch_dataset(args.dataset, include_optional=args.include_clo)


if __name__ == "__main__":
    main()
