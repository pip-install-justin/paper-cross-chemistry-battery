"""Label-parity analysis.

Recomputing cycle-life labels (to a common 80%-of-initial rule) for the non-MATR datasets could
inject noise or bias into the target. We check this directly by comparing OUR recomputed labels
against an INDEPENDENT, published reference: the per-cell life labels shipped with BatteryLife
(Tan et al., KDD 2025), which use their own 80%-of-nominal rule (with a small extrapolation for
cells in (80%, 82.5%]).

We deliberately do NOT use BatteryLife's labels anywhere in the benchmark; this is purely a
validation cross-check. High agreement shows our target variable is not an artefact of the
recomputation. Systematic differences are expected and explainable (nominal vs initial
reference), and we report them.

Writes results/label_parity.csv.

Usage: python scripts/run_label_parity.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.batterylife import load_batterylife_zip  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402

BL_DIR = REPO / "data" / "_batterylife"
LABELS_ZIP = BL_DIR / "Life labels.zip"
LABELS_URL = "https://zenodo.org/api/records/19688272/files/Life%20labels.zip/content"
LABELS_MD5 = "cd0cc01a7211972be45e8e38d86cdeca"  # as published on the Zenodo record

# datasets we recompute labels for (MATR uses Severson's authoritative label, excluded here)
SPECS = [
    ("HUST.zip", "HUST", ("LFP",), "HUST_labels.json"),
    ("Tongji.zip", "TJU", ("NCA", "NMC"), "Tongji_labels.json"),
    ("XJTU.zip", "XJTU", ("NMC",), "XJTU_labels.json"),
    ("SNL.zip", "SNL", ("NCA", "NMC"), "SNL_labels.json"),
    ("SDU.zip", "SDU", ("NMC",), "SDU_labels.json"),
    # the Michigan (MICH) and Iowa State (ISU) NMC groups. MICH_EXP is excluded from the corpus on
    # parity + temperature-confound grounds (see src/xchem/data/corpus.py).
    ("MICH.zip", "MICH", ("NMC",), "MICH_labels.json"),
    ("ISU_ILCC.zip", "ISU", ("NMC",), "ISU-ILCC_labels.json"),
]


def _fetch_labels() -> None:
    if not LABELS_ZIP.exists():
        r = requests.get(LABELS_URL, headers={"User-Agent": "xchem/1.0"}, timeout=60)
        r.raise_for_status()
        LABELS_ZIP.write_bytes(r.content)
        print(f"downloaded Life labels.zip ({len(r.content)} bytes)")
    got = hashlib.md5(LABELS_ZIP.read_bytes()).hexdigest()
    if got != LABELS_MD5:
        raise SystemExit(f"Life labels.zip MD5 mismatch: expected {LABELS_MD5}, got {got}")


def _load_ref_labels(json_name: str) -> dict:
    with zipfile.ZipFile(LABELS_ZIP) as z:
        return json.loads(z.read(f"Life labels/{json_name}"))


def main() -> None:
    _fetch_labels()
    rows = ["cell_id,chemistry,lab,computed_life,reference_life"]
    ours, theirs = [], []

    for zip_name, lab, keep, json_name in SPECS:
        zpath = BL_DIR / zip_name
        if not zpath.exists():
            print(f"skip {lab}: {zip_name} not present")
            continue
        ref = _load_ref_labels(json_name)
        cells = load_batterylife_zip(zpath, lab, keep_chemistries=keep)
        matched = 0
        for c in cells:
            if not c.eol_observed:
                continue
            base = c.cell_id.split("/", 1)[1]
            key = base if base in ref else f"{base}.pkl"
            if key not in ref:
                continue
            cl = compute_cycle_life(c)
            if not cl.observed:
                continue
            ours.append(cl.cycles); theirs.append(float(ref[key]))
            rows.append(f"{c.cell_id},{c.chemistry},{lab},{cl.cycles:.0f},{float(ref[key]):.0f}")
            matched += 1
        print(f"{lab}: matched {matched} cells to reference labels")

    ours, theirs = np.array(ours), np.array(theirs)
    if ours.size == 0:
        raise SystemExit("no cells matched reference labels")

    r = float(np.corrcoef(ours, theirs)[0, 1])
    mape = float(np.mean(np.abs((ours - theirs) / theirs)) * 100)
    medape = float(np.median(np.abs((ours - theirs) / theirs)) * 100)
    bias = float(np.median(ours - theirs))
    print(f"\nPARITY (n={ours.size}): corr={r:.4f}, median |diff|={medape:.1f}%, "
          f"mean |diff|={mape:.1f}%, median(ours-theirs)={bias:+.0f} cycles")

    (REPO / "results" / "label_parity.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print("wrote results/label_parity.csv")


if __name__ == "__main__":
    main()
