"""Do twins' answers follow people's measured traits the way real answers do?

For each trait score (from the Twin-2K-500 wave score files) and each outcome
of one study, compares three correlations across participants:
    human: corr(trait, the person's real answer)
    twin:  corr(trait, the twin's answer), for each twin run given
A trait that predicts real answers (human far from 0) but not twin answers
(twin near 0) is information the twin did not use.

Usage (from the repo root):
    python scripts/trait_use.py <study> <run_folder> [<run_folder> ...] [--gpt]
--gpt adds the authors' GPT-4.1 summary-persona run as a comparison.
Each run folder needs "meta analysis individual level.csv" (written by score_run.py).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

SCORES_DIR = Path("data/mega_persona_summary_csv")
AUTHORS_DIR = Path("external/twin-mega-study/results")
INDIVIDUAL = "meta analysis individual level.csv"


def load_traits() -> pd.DataFrame:
    """All trait scores, one row per TWIN_ID (wave files merged; duplicate names get a wave suffix)."""
    merged = None
    for wave in (1, 2, 3):
        df = pd.read_csv(SCORES_DIR / f"wave {wave} scores.csv", low_memory=False)
        df = df.select_dtypes("number").set_index("TWIN_ID")
        if merged is not None:
            df = df.rename(columns={c: f"{c}_w{wave}" for c in df.columns if c in merged.columns})
        merged = df if merged is None else merged.join(df, how="outer")
    return merged


def load_individual(path: Path) -> pd.DataFrame:
    """Long table: TWIN_ID, variable_name, value, respondent_type."""
    for candidate in (path, path.with_suffix(path.suffix + ".gz")):
        if candidate.exists():
            return pd.read_csv(candidate)
    raise FileNotFoundError(f"{path} (run score_run.py on this folder first)")


def answers(individual: pd.DataFrame, respondent: str) -> pd.DataFrame:
    """Wide table: TWIN_ID x outcome, for 'human' or 'twin'."""
    rows = individual[individual["respondent_type"] == respondent]
    return rows.pivot_table(index="TWIN_ID", columns="variable_name", values="value")


def trait_correlations(traits: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Correlation of every trait with every outcome (Pearson, pairwise complete)."""
    joined = traits.join(wide, how="inner")
    return joined.corr().loc[traits.columns, wide.columns]


def gpt_folder(study: str) -> Path:
    pattern = re.compile(r"persona_summary_\d{4}-\d{2}-\d{2}")
    return sorted(p for p in (AUTHORS_DIR / study).iterdir() if pattern.fullmatch(p.name))[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study")
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--gpt", action="store_true")
    parser.add_argument("--top", type=int, default=12, help="traits shown per outcome")
    args = parser.parse_args()

    traits = load_traits()
    sources = {
        run.parents[1].name.removeprefix("llama8b_").removesuffix("_persona_t07"): run
        for run in args.runs
    }
    if args.gpt:
        sources["gpt4.1_summary"] = gpt_folder(args.study)

    first = load_individual(next(iter(sources.values())) / INDIVIDUAL)
    columns = {"human": trait_correlations(traits, answers(first, "human"))}
    for name, folder in sources.items():
        columns[name] = trait_correlations(
            traits, answers(load_individual(folder / INDIVIDUAL), "twin")
        )

    long = pd.concat({name: c.stack() for name, c in columns.items()}, axis=1)
    long.index.names = ["trait", "outcome"]
    long = long.reset_index()

    out = Path("results/tables") / f"trait_use_{args.study}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    for outcome, group in long.groupby("outcome"):
        if group["human"].isna().all():
            continue
        top = group.reindex(group["human"].abs().sort_values(ascending=False).index).head(args.top)
        print(f"\n=== {outcome}: traits most related to REAL answers")
        print(top.drop(columns="outcome").round(2).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
