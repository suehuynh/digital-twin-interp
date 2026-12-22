"""Score a simulation run with the authors' evaluation code and compare to references.

Usage (from the repo root):
    python scripts/score_run.py <run_folder> [--refs persona_summary_2025-08-01 ...]

<run_folder> is a study-level run folder, e.g.
    results/llama8b_summary_persona_t07/privacy/llama8b_summary_persona_t07_ab12cd34_2026-12-21
The study name is taken from the folder above it. The authors' script writes
"meta analysis.csv" (plus tables and figures) into the run folder.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
import gzip
import shutil

import pandas as pd

EVAL_DIR = Path("external/twin-mega-study/mega_study_evaluation")
RESULTS_DIR = Path("external/twin-mega-study/results")
DEFAULT_REFS = [
    "persona_summary_2025-08-01",
    "llama_persona_summary_2025-09-29",
    "empty_persona_2025-07-22",
]

COLUMNS = {
    "correlation between the responses from humans vs. their twins": "r",
    "accuracy between humans vs. their twins": "acc",
    "mean_human": "mean_h",
    "mean_twin": "mean_t",
    "std_human": "sd_h",
    "std_twin": "sd_t",
    "sample size": "n",
}


def run_authors_scoring(study: str, run_dir: Path) -> None:
    """Run the authors' study script on run_dir; it writes 'meta analysis.csv' there."""
    script = Path(study) / "mega_study_evaluation.py"
    if not (EVAL_DIR / script).exists():
        sys.exit(f"No evaluation script for study '{study}' at {EVAL_DIR / script}")
    subprocess.run(
        [sys.executable, str(script), "--results-dir", str(run_dir.resolve())],
        cwd=EVAL_DIR,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def headline(table_path: Path, label: str) -> pd.DataFrame:
    """Read a 'meta analysis' table and keep the headline columns, one row per variable."""
    table = pd.read_csv(table_path)
    out = table[["variable name", *COLUMNS]].rename(columns=COLUMNS)
    out.insert(0, "spec", label)
    return out


def stage_study_level_files(study: str, run_dir: Path) -> None:
    """Copy the authors' study-level human files (unzipped) next to our run folders.

    Some studies' scorers read '<study> human data ... .csv' from the study folder,
    one level above the run folder.
    """
    for gz in (RESULTS_DIR / study).glob("*human data*.csv.gz"):
        target = run_dir.parent / gz.name.removesuffix(".gz")
        if not target.exists():
            with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--refs", nargs="*", default=DEFAULT_REFS)
    args = parser.parse_args()

    run_dir = args.run_dir
    study = run_dir.parent.name
    stage_study_level_files(study, run_dir)
    run_authors_scoring(study, run_dir)

    rows = [headline(run_dir / "meta analysis.csv", f"OURS: {run_dir.name}")]
    for ref in args.refs:
        ref_table = RESULTS_DIR / study / ref / "meta analysis.csv.gz"
        if ref_table.exists():
            rows.append(headline(ref_table, ref))
        else:
            print(f"(reference not found, skipped: {ref_table})")

    summary = pd.concat(rows, ignore_index=True)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    summary.to_csv(run_dir / "score_summary.csv", index=False)
    print(f"\nSaved {run_dir / 'score_summary.csv'}")


if __name__ == "__main__":
    main()
