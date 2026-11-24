"""Emit the per-group cycling-conditions / provenance table from the PARSED corpus.

The table shows how heterogeneous the corpus is: ``laboratory'' bundles cycler, thermal
set-point, C-rate, depth-of-discharge and form factor. The QUANTITATIVE columns (cell count,
nominal capacity, voltage window, observed-life range) are computed here from the same parsed
CellRecords the benchmark trains on -- every number traces to the data.
The qualitative columns (cell format, temperature, charge/discharge protocol) are NOT stored in
the processed records, so they come from each source's own publication and are recorded in
LAB_META below with a citation; for the BatteryLife-processed sets whose per-cell protocol is
not separately published we cite the release rather than invent conditions.

Writes results/conditions.csv (data columns) and results/conditions_table.tex (the full LaTeX
table). Usage: python scripts/run_conditions.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xchem.data.corpus import load_corpus  # noqa: E402
from xchem.data.labels import compute_cycle_life  # noqa: E402

# Display name for each lab code, matching the paper's corpus table.
LAB_DISPLAY = {"MATR": "MATR", "HUST": "HUST", "ISU": "ISU-ILCC", "SDU": "SDU",
               "MICH": "Michigan", "TJU": "Tongji", "SNL": "SNL"}

# Cell format + conditions descriptor, from each source's OWN publication (not re-derived per
# cell). Kept here, next to the citation, so the table is regenerable and auditable.
LAB_META = {
    "MATR": ("18650", r"$\sim$30\,\textdegree{}C; fast-charge policies, 4C discharge~\citep{severson2019}"),
    "HUST": ("18650", r"30\,\textdegree{}C; one fast-charge protocol, multi-stage discharge protocols~\citep{ma2022hust}"),
    "ISU":  ("pouch",  r"30\,\textdegree{}C; charge and discharge 0.5--3C, depth of discharge 25--100\%~\citep{li2024isuilcc}"),
    "SDU":  ("18650",  r"16 charge--discharge protocols, first-life phase; 25\,\textdegree{}C per the processed release~\citep{wang2025sdu, tan2025batterylife}"),
    "MICH": ("pouch",  r"lab-built; two formation protocols, cycled at about 25 and 45\,\textdegree{}C, 1C/1C~\citep{weng2021formation}"),
    "TJU":  ("18650",  r"25/35/45\,\textdegree{}C; charge 0.25C or 0.5C, discharge 1C (from recorded currents)~\citep{zhu2022tongji}"),
    "SNL":  ("18650",  r"15--35\,\textdegree{}C; 0.5C charge, 0.5--3C discharge, full depth of discharge~\citep{preger2020sandia}"),
}

# Row order: LFP then NMC then NCA, by descending group size within chemistry.
ROW_ORDER = [("LFP", "MATR"), ("LFP", "HUST"),
             ("NMC", "ISU"), ("NMC", "SDU"), ("NMC", "MICH"), ("NMC", "TJU"), ("NMC", "SNL"),
             ("NCA", "TJU"), ("NCA", "SNL")]


def _rng(vals, nd=2):
    u = sorted(set(round(float(v), nd) for v in vals))
    if len(u) == 1:
        s = f"{u[0]:g}"
        return s, s
    return f"{u[0]:g}", f"{u[-1]:g}"


def main() -> None:
    cells = load_corpus()
    groups = defaultdict(list)
    for c in cells:
        if not c.is_benchmark_eligible(min_cycles=100):
            continue
        if 10 not in c.qv_curves or 100 not in c.qv_curves:
            continue
        try:
            cl = compute_cycle_life(c)
        except Exception:
            continue
        if not cl.observed or cl.cycles <= 0:
            continue
        groups[(c.chemistry, c.lab)].append((c, cl.cycles))

    csv_rows = ["chemistry,lab,cells,cap_lo_ah,cap_hi_ah,v_min,v_max,life_min,life_max"]
    tex_rows = []
    for chem, lab in ROW_ORDER:
        cs = groups.get((chem, lab))
        if not cs:
            continue
        recs = [c for c, _ in cs]
        lives = [L for _, L in cs]
        cap_lo, cap_hi = _rng([r.nominal_capacity_ah for r in recs])
        vmin_v = min(r.v_min_v for r in recs)
        vmax_v = max(r.v_max_v for r in recs)
        life_min, life_max = int(min(lives)), int(max(lives))
        cap_disp = cap_lo if cap_lo == cap_hi else f"{cap_lo}--{cap_hi}"
        v_disp = f"{vmin_v:.1f}--{vmax_v:.1f}"
        fmt, cond = LAB_META[lab]
        disp = LAB_DISPLAY[lab]
        csv_rows.append(f"{chem},{disp},{len(cs)},{cap_lo},{cap_hi},{vmin_v:.2f},{vmax_v:.2f},"
                        f"{life_min},{life_max}")
        tex_rows.append(f"{chem} & {disp} & {len(cs)} & {cap_disp} & {v_disp} & {fmt} & {cond} \\\\")

    (REPO / "results" / "conditions.csv").write_text("\n".join(csv_rows) + "\n", encoding="utf-8")

    tex = [r"\begin{tabular}{llrccl p{4.3cm}}", r"\toprule",
           r"Chem. & Lab & Cells & Cap.\ (Ah) & Window (V) & Format & Conditions (source) \\",
           r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}"]
    (REPO / "results" / "conditions_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    print("wrote results/conditions.csv and results/conditions_table.tex")
    for r in tex_rows:
        print("  " + r)


if __name__ == "__main__":
    main()
