"""Download the PHM Society 2016 Data Challenge CMP data into data/raw/.

The links in the original call for participation (Dropbox, phmsociety.org) no longer
work, so the files are fetched from Wayback Machine snapshots of phmsociety.org.
The 2019 / 2021 snapshots of the two large zips are truncated, so the 2018 ones
are used. Checksums are those of the files this project was run on.

Usage:  python src/download.py
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "zips"
RAW = ROOT / "data" / "raw"
BASE = "https://www.phmsociety.org/sites/phmsociety.org/files/"
FILES = {
    "cmp_train_test.zip": (
        "https://web.archive.org/web/20180413091420id_/" + BASE
        + "2016%20PHM%20DATA%20CHALLENGE%20CMP%20DATA%20SET.zip",
        "3d504c5051c9d84a17b4f1e84c740b8261d4e2820048533547afa7809cd85922"),
    "cmp_validation.zip": (
        "https://web.archive.org/web/20180413091303id_/" + BASE
        + "2016%20PHM%20DATA%20CHALLENGE%20CMP%20VALIDATION%20DATA%20SET.zip",
        "60847f7a2022500302200cf9e1de8e046d5644d842799db3a956e1059645fe86"),
    "cmp_answers.zip": (
        "https://web.archive.org/web/20210224234745id_/" + BASE + "PHM16TestValidationAnswers.zip",
        "38375303c98d6b8a01516719abbef7d51903f64986c930b521cb91c8755352ee"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ZIPS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in FILES.items():
        dst = ZIPS / name
        if not dst.exists() or sha256(dst) != digest:
            print(f"downloading {name} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
                f.write(r.read())
        if sha256(dst) != digest:
            sys.exit(f"{name}: checksum mismatch (snapshot changed or download truncated)")
        with zipfile.ZipFile(dst) as z:
            z.extractall(RAW, members=[m for m in z.namelist() if not m.startswith("__MACOSX")])
        print(f"{name}: ok", flush=True)
    print(f"data extracted to {RAW}")


if __name__ == "__main__":
    main()
