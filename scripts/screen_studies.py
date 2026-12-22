"""Rank the authors' studies by how much the persona helps their twins.

Reads the authors' scored results (GPT-4.1) for three persona variants per
study: empty, demographics only, and summary. For every outcome variable it
computes how much the summary persona improves the human-twin correlation
over the empty and demographics-only personas, then ranks studies and
variables. No model runs; reads files only.

Usage (from the repo root):
    python scripts/screen_studies.py [--top 15]

Writes results/screening/{variables,studies}.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("external/twin-mega-study/results")
OUT_DIR = Path("results/screening")
VARIANTS = {"empty": "empty_persona", "demo": "demographics_only", "summary": "persona_summary"}
R_COL = "correlation between the responses from humans vs. their twins"


def find_spec(study_dir: Path, spec_type: str) -> Path | None:
    """Return the folder '<spec_type>_YYYY-MM-DD' in a study, or None."""
    pattern = re.compile(rf"{spec_type}_\d{{4}}-\d{{2}}-\d{{2}}")
    matches = sorted(p for p in study_dir.iterdir() if pattern.fullmatch(p.name))
    return matches[-1] if matches else None


def load_variant(study_dir: Path, spec_type: str) -> pd.DataFrame | None:
    """Return per-variable r and std for one variant, or None if missing."""
    spec = find_spec(study_dir, spec_type)
    if spec is None or not (spec / "meta analysis.csv.gz").exists():
        return None
    table = pd.read_csv(spec / "meta analysis.csv.gz")
    return table.set_index("variable name")[[R_COL, "std_human", "std_twin", "sample size"]]


def screen_study(study_dir: Path) -> pd.DataFrame | None:
    """Return one row per outcome variable with r for each variant and the gains."""
    tables = {name: load_variant(study_dir, spec) for name, spec in VARIANTS.items()}
    if any(t is None for t in tables.values()):
        return None
    out = pd.DataFrame({f"r_{name}": t[R_COL] for name, t in tables.items()})
    out["gain_vs_empty"] = out["r_summary"] - out["r_empty"]
    out["gain_vs_demo"] = out["r_summary"] - out["r_demo"]
    out["sd_ratio_summary"] = tables["summary"]["std_twin"] / tables["summary"]["std_human"]
    out["sd_ratio_empty"] = tables["empty"]["std_twin"] / tables["empty"]["std_human"]
    out["n"] = tables["summary"]["sample size"]
    out.insert(0, "study", study_dir.name)
    return out.reset_index().rename(columns={"variable name": "variable"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top", type=int, default=15, help="variables to show")
    args = parser.parse_args()

    per_var = pd.concat(
        [
            df
            for d in sorted(RESULTS_DIR.iterdir())
            if d.is_dir() and (df := screen_study(d)) is not None
        ],
        ignore_index=True,
    )
    per_study = (
        per_var.groupby("study")
        .agg(
            n_vars=("variable", "count"),
            r_empty=("r_empty", "mean"),
            r_demo=("r_demo", "mean"),
            r_summary=("r_summary", "mean"),
            gain_vs_empty=("gain_vs_empty", "mean"),
            gain_vs_demo=("gain_vs_demo", "mean"),
            share_vars_gain_gt_0_10=("gain_vs_empty", lambda g: (g > 0.10).mean()),
            sd_ratio_summary=("sd_ratio_summary", "mean"),
        )
        .sort_values("gain_vs_empty", ascending=False)
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_var.to_csv(OUT_DIR / "variables.csv", index=False)
    per_study.to_csv(OUT_DIR / "studies.csv")

    pd.set_option("display.width", 220)
    print("STUDIES, ranked by mean gain of summary persona over empty persona (r)\n")
    print(per_study.round(3).to_string())
    print(f"\nTOP {args.top} VARIABLES by gain over empty\n")
    top = per_var.sort_values("gain_vs_empty", ascending=False).head(args.top)
    print(top.round(3).to_string(index=False))
    print(f"\nSaved {OUT_DIR / 'studies.csv'} and {OUT_DIR / 'variables.csv'}")


if __name__ == "__main__":
    main()
