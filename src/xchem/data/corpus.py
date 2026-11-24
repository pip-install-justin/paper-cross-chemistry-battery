"""Assemble the unified cross-chemistry corpus and its feature matrix.

This is the one place that knows which datasets make up the benchmark, what lab each is,
and which chemistries each contributes. Everything downstream (LOCO/LOLO splits, baselines,
DG methods) consumes the matrix this module builds.

Registry design
---------------
LFP is anchored on MATR (raw, Severson-validated) + HUST. NMC and NCA come from the
BatteryLife-processed datasets. SNL contributes NCA + NMC only -- it is the within-lab
control (one lab cycled NCA and NMC under one DOE), and its LFP cells are right-censored /
partial-SOC, so they are excluded to keep that control clean.

Every cell's cycle-life label is recomputed here from capacity (labels.py); we never use a
dataset's own label except MATR's, which is Severson's authoritative value.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xchem.data.batterylife import load_batterylife_zip
from xchem.data.labels import compute_cycle_life
from xchem.data.matr import load_matr
from xchem.data.schema import CellRecord
from xchem.features.severson import FeatureConfig, extract_features

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
BL_DIR = DATA_DIR / "_batterylife"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    lab: str
    loader: str                 # "matr" | "batterylife"
    path: Path
    keep_chemistries: tuple[str, ...] | None = None


# The benchmark corpus. Order is fixed for determinism. The seven laboratories give 9
# (chemistry, lab) groups. MICH is the University of Michigan NMC pouch-cell set (Weng et al. 2021);
# ISU is the Iowa State ISU-ILCC set, which is NMC per its BatteryLife cathode metadata.
#
# Other public sources are kept off the registry deliberately:
#   * XJTU  -- its NMC cells are right-censored (never fall to 80% of initial capacity within the
#     recorded cycles), so the observed-EOL rule (labels.py) excludes them.
#   * MICH_EXP -- a 5.0 Ah temperature/C-rate STRESS matrix (-5..45 C), which (a) injects a
#     temperature confound orthogonal to the chemistry-vs-lab axis this benchmark isolates,
#     (b) is small, and (c) has poor independent-label parity: BatteryLife's 80%-of-nominal rule
#     labels its -5 C cells "dead at cycle 1" because cold depresses initial capacity below 80%
#     of nameplate, whereas the 80%-of-initial rule used here does not.
#   * HNEI (blended LCO+NMC cathode, near-degenerate life spread) and CALB (almost all cells
#     right-censored).
REGISTRY: tuple[DatasetSpec, ...] = (
    DatasetSpec("matr", "MATR", "matr", DATA_DIR / "matr"),                       # LFP
    DatasetSpec("hust", "HUST", "batterylife", BL_DIR / "HUST.zip", ("LFP",)),    # LFP
    DatasetSpec("tongji", "TJU", "batterylife", BL_DIR / "Tongji.zip", ("NCA", "NMC")),
    DatasetSpec("snl", "SNL", "batterylife", BL_DIR / "SNL.zip", ("NCA", "NMC")),  # within-lab control
    DatasetSpec("sdu", "SDU", "batterylife", BL_DIR / "SDU.zip", ("NMC",)),
    DatasetSpec("mich", "MICH", "batterylife", BL_DIR / "MICH.zip", ("NMC",)),     # NMC
    DatasetSpec("isu", "ISU", "batterylife", BL_DIR / "ISU_ILCC.zip", ("NMC",)),   # NMC
)


def available_specs() -> list[DatasetSpec]:
    """Only the datasets whose files are present (others may still be downloading)."""
    out = []
    for s in REGISTRY:
        present = s.path.exists() if s.loader == "batterylife" else (s.path / (
            "2017-05-12_batchdata_updated_struct_errorcorrect.mat")).exists()
        if present:
            out.append(s)
    return out


def load_spec(spec: DatasetSpec, *, retain_cycles: tuple[int, ...]) -> list[CellRecord]:
    if spec.loader == "matr":
        return load_matr(spec.path, retain_cycles=retain_cycles)
    if spec.loader == "batterylife":
        return load_batterylife_zip(spec.path, spec.lab, retain_cycles=retain_cycles,
                                    keep_chemistries=spec.keep_chemistries)
    raise ValueError(f"unknown loader {spec.loader!r}")


def load_corpus(
    *, retain_cycles: tuple[int, ...] = (10, 100), specs: list[DatasetSpec] | None = None
) -> list[CellRecord]:
    """Load all available datasets into one list of CellRecords (unfiltered)."""
    specs = specs if specs is not None else available_specs()
    cells: list[CellRecord] = []
    for s in specs:
        cells.extend(load_spec(s, retain_cycles=retain_cycles))
    return cells


@dataclass
class Corpus:
    """A built feature matrix with aligned metadata. Rows are benchmark-eligible cells that
    have the required Q(V) curves and a valid feature vector."""

    X: np.ndarray            # (n, n_features)
    y: np.ndarray            # (n,) cycle life in cycles
    chemistry: np.ndarray    # (n,) str
    lab: np.ndarray          # (n,) str
    cell_ids: np.ndarray     # (n,) str
    feature_names: tuple[str, ...]
    label_source: np.ndarray  # (n,) "reported" | "computed"

    def __len__(self) -> int:
        return self.X.shape[0]

    def mask(self, *, chemistry=None, lab=None) -> np.ndarray:
        m = np.ones(len(self), dtype=bool)
        if chemistry is not None:
            m &= np.isin(self.chemistry, np.atleast_1d(chemistry))
        if lab is not None:
            m &= np.isin(self.lab, np.atleast_1d(lab))
        return m


def build_corpus(
    cells: list[CellRecord],
    cfg: FeatureConfig | None = None,
    *,
    min_cycles: int = 100,
) -> Corpus:
    """Filter to benchmark-eligible cells and build the feature matrix.

    A cell is included iff: benchmark chemistry, observed EOL, >= min_cycles cycles, has the
    early and late Q(V) curves, and produces a finite feature vector and positive life.
    """
    cfg = cfg or FeatureConfig()
    X, y, chem, lab, ids, src = [], [], [], [], [], []
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=min_cycles):
            continue
        if cfg.early_cycle not in c.qv_curves or cfg.late_cycle not in c.qv_curves:
            continue
        try:
            feats = extract_features(c, cfg)
            cl = compute_cycle_life(c)
        except (ValueError, KeyError):
            continue
        if not cl.observed or cl.cycles <= 0 or not np.all(np.isfinite(feats)):
            continue
        X.append(feats); y.append(cl.cycles); chem.append(c.chemistry)
        lab.append(c.lab); ids.append(c.cell_id); src.append(cl.source)

    from xchem.features.severson import FEATURE_NAMES
    return Corpus(
        X=np.asarray(X, dtype=float),
        y=np.asarray(y, dtype=float),
        chemistry=np.asarray(chem, dtype=object).astype(str),
        lab=np.asarray(lab, dtype=object).astype(str),
        cell_ids=np.asarray(ids, dtype=object).astype(str),
        feature_names=FEATURE_NAMES,
        label_source=np.asarray(src, dtype=object).astype(str),
    )
