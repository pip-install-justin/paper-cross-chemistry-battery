"""Compare regenerated result files against a reference copy (for example the released results/).

Every .csv, .json and .tex file present in both directories is compared field by field: text
fields must match exactly, numeric fields within the tolerance |a - b| <= atol + rtol * |b|.
Reports, per file, whether it is identical, within tolerance (with the largest difference), or
different, and lists files present in only one directory.

Usage:
  python scripts/compare_results.py REFERENCE_DIR results/               # exact
  python scripts/compare_results.py REFERENCE_DIR results/ --rtol 0.05   # 5% relative
  python scripts/compare_results.py REFERENCE_DIR results/ --only loco_results.csv,ica_zoo.csv

Exits with status 1 if any compared file differs beyond the tolerance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
TOKEN = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[^\d+-.]+|.")


def as_number(s: str):
    s = s.strip()
    if s.lower() in ("nan", "inf", "-inf", "+inf"):
        return float(s)
    return float(s) if NUM.match(s) else None


def fields(path: Path) -> list[str]:
    """Flatten a file into a list of comparable string fields."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".csv":
        return [c for row in csv.reader(text.splitlines()) for c in row]
    if path.suffix == ".json":
        out: list[str] = []

        def walk(v):
            if isinstance(v, dict):
                for k in sorted(v):
                    out.append(str(k)); walk(v[k])
            elif isinstance(v, list):
                for x in v:
                    walk(x)
            else:
                out.append(json.dumps(v))
        walk(json.loads(text))
        return out
    return TOKEN.findall(text)  # .tex: numbers and the text between them


def compare(a: Path, b: Path, rtol: float, atol: float):
    fa, fb = fields(a), fields(b)
    if len(fa) != len(fb):
        return "different", f"{len(fa)} vs {len(fb)} fields"
    worst, worst_at = 0.0, ""
    for x, y in zip(fa, fb):
        if x == y:
            continue
        nx, ny = as_number(x), as_number(y)
        if nx is None or ny is None:
            return "different", f"text {x!r} vs {y!r}"
        if math.isnan(nx) and math.isnan(ny):
            continue
        d = abs(nx - ny)
        if not d <= atol + rtol * abs(nx):
            return "different", f"{x} vs {y}"
        if d > worst:
            worst, worst_at = d, f"{x} vs {y}"
    return ("identical", "") if worst == 0.0 else ("within tolerance", f"max |diff| {worst:.4g} ({worst_at})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--only", help="comma-separated file names to compare")
    args = ap.parse_args()

    def listing(d: Path) -> set[str]:
        return {p.name for p in d.iterdir() if p.suffix in (".csv", ".json", ".tex")}

    ref, cand = listing(args.reference), listing(args.candidate)
    names = sorted(ref & cand)
    if args.only:
        names = [n for n in args.only.split(",") if n in ref & cand]
    else:
        for n in sorted(ref - cand):
            print(f"  only in reference: {n}")
        for n in sorted(cand - ref):
            print(f"  only in candidate: {n}")

    failed = 0
    for n in names:
        status, detail = compare(args.reference / n, args.candidate / n, args.rtol, args.atol)
        failed += status == "different"
        print(f"  {status:17s} {n}" + (f"  [{detail}]" if detail else ""))
    print(f"\n{len(names)} files compared, {failed} different beyond tolerance")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
