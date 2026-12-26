"""Bootstrap confidence intervals for the persona gains in results_table.py.

Resamples participants with replacement (paired: the same people in every
condition) and recomputes, for each study:
    demo_gain     = r(demographics) - r(empty)
    behavior_gain = r(summary)      - r(demographics)
    total_gain    = r(summary)      - r(empty)
averaged over the study's outcome variables, as in results_table.py.

Reads each run's "meta analysis individual level.csv" (written by the authors'
scorer; long format: TWIN_ID, variable_name, value, respondent_type).

Usage (repo root, after scripts/evaluate.sh):
    python scripts/bootstrap_gains.py
    python scripts/bootstrap_gains.py --n-boot 5000 --seed 0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

INDIVIDUAL = "meta analysis individual level.csv"
VARIANTS = ("empty", "demographics", "summary")
GAINS = {
    "demo_gain": ("demographics", "empty"),
    "behavior_gain": ("summary", "demographics"),
    "total_gain": ("summary", "empty"),
}
OUT = Path("results/tables/bootstrap_gains.csv")


def variant_of(run: Path) -> str:
    """results/llama8b_<variant>_persona_t07/<study>/<run> -> <variant>."""
    return run.parents[1].name.split("_")[1]


def discover_runs() -> dict[str, dict[str, Path]]:
    """{study: {variant: run_folder}} for every full run (via full_runs.py)."""
    out = subprocess.run(
        [sys.executable, "scripts/full_runs.py"], capture_output=True, text=True, check=True
    ).stdout.split()
    runs: dict[str, dict[str, Path]] = {}
    for line in out:
        run = Path(line)
        study, variant = run.parent.name, variant_of(run)
        if variant in runs.setdefault(study, {}):
            raise SystemExit(f"two full runs for {study}/{variant}: keep one ({run})")
        runs[study][variant] = run
    return runs


@dataclass
class StudyData:
    """Paired values for one study: human and each twin variant, per variable."""

    study: str
    variables: dict[str, dict[str, np.ndarray]]   # var -> {"human"|variant: values}

    @classmethod
    def load(cls, study: str, runs: dict[str, Path]) -> StudyData:
        missing = [v for v in VARIANTS if v not in runs]
        if missing:
            raise SystemExit(f"{study}: no full run for {missing}")
        frames = {v: cls._read(runs[v]) for v in VARIANTS}

        variables = {}
        for var in sorted(set.intersection(*(set(f["variable_name"]) for f in frames.values()))):
            cols = {"human": cls._series(frames["summary"], var, "human")}
            cols |= {v: cls._series(frames[v], var, "twin") for v in VARIANTS}
            paired = pd.concat(cols, axis=1, join="inner").dropna()   # same people everywhere
            if len(paired) >= 30:
                variables[var] = {k: paired[k].to_numpy(float) for k in paired.columns}
        return cls(study, variables)

    @staticmethod
    def _read(run: Path) -> pd.DataFrame:
        path = run / INDIVIDUAL
        if not path.exists():
            raise SystemExit(f"{path} missing (run scripts/evaluate.sh first)")
        df = pd.read_csv(path)
        need = {"TWIN_ID", "variable_name", "value", "respondent_type"}
        if not need <= set(df.columns):
            raise SystemExit(f"{path}: expected columns {sorted(need)}, got {list(df.columns)}")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df

    @staticmethod
    def _series(df: pd.DataFrame, var: str, who: str) -> pd.Series:
        rows = df[(df["variable_name"] == var) & (df["respondent_type"] == who)]
        return rows.drop_duplicates("TWIN_ID").set_index("TWIN_ID")["value"]


class GainBootstrap:
    """Paired participant bootstrap of mean gains in r over a study's variables."""

    def __init__(self, n_boot: int = 2000, seed: int = 0) -> None:
        self.n_boot = n_boot
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Row-wise Pearson r for [B, n] arrays; NaN where either side has no spread."""
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
        denom = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(denom > 0, (x * y).sum(axis=1) / denom, np.nan)

    def correlations(self, cols: dict[str, np.ndarray]) -> tuple[dict, dict]:
        """Point estimate and bootstrap replicates of r for each variant."""
        n = len(cols["human"])
        idx = self.rng.integers(0, n, size=(self.n_boot, n))
        point = {v: self._corr(cols["human"][None], cols[v][None])[0] for v in VARIANTS}
        boot = {v: self._corr(cols["human"][idx], cols[v][idx]) for v in VARIANTS}
        return point, boot

    def run(self, data: StudyData) -> list[dict]:
        per_var = {var: self.correlations(cols) for var, cols in data.variables.items()}
        rows = []
        for gain, (hi, lo) in GAINS.items():
            # Same rule as results_table: only variables where both r's are defined.
            used = [v for v, (p, _) in per_var.items() if np.isfinite(p[hi]) and np.isfinite(p[lo])]
            if not used:
                continue
            point = np.mean([per_var[v][0][hi] - per_var[v][0][lo] for v in used])
            boot = np.nanmean(
                np.stack([per_var[v][1][hi] - per_var[v][1][lo] for v in used]), axis=0)
            lo_ci, hi_ci = np.nanpercentile(boot, [2.5, 97.5])
            rows.append({
                "study": data.study, "gain": gain, "estimate": point,
                "ci_low": lo_ci, "ci_high": hi_ci,
                "p_le_0": float(np.mean(boot <= 0)),       # one-sided: share of replicates <= 0
                "n_variables": len(used),
                "n_people": int(np.median([len(data.variables[v]["human"]) for v in used])),
            })
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    boot = GainBootstrap(args.n_boot, args.seed)
    rows = []
    for study, runs in sorted(discover_runs().items()):
        rows += boot.run(StudyData.load(study, runs))
    if not rows:
        raise SystemExit("no gains computed")

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(f"MEAN GAINS IN r, 95% bootstrap CI ({args.n_boot} resamples, paired)\n")
        print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()