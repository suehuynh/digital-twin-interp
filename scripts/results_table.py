"""Build the main results table: our Llama runs next to the authors' GPT-4.1 runs.

For every study and outcome variable, collects the human-twin correlation (r)
and the twin/human spread ratio (sd_t / sd_h) for three persona conditions:
empty, demographics only, and summary. Also reports the two gains that answer
the research question:
    demo_gain     = r_demo - r_empty      (what demographics add)
    behavior_gain = r_summary - r_demo    (what behavioral data adds beyond demographics)
    total_gain    = r_summary - r_empty   (everything the persona adds)

Ours: newest full run (n > 5) of results/llama8b_<variant>_persona_t07/<study>/.
Authors (GPT-4.1): external/twin-mega-study/results/<study>/<spec>_<date>/meta analysis.csv.gz

Usage (from the repo root):
    python scripts/results_table.py
Writes results/tables/main_results.csv and main_results.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

OURS_DIR = Path("results")
AUTHORS_DIR = Path("external/twin-mega-study/results")
OUT_DIR = Path("results/tables")

VARIANTS = {"empty": "empty", "demo": "demographics", "summary": "summary"}
AUTHOR_SPECS = {"empty": "empty_persona", "demo": "demographics_only", "summary": "persona_summary"}
R_COL = "correlation between the responses from humans vs. their twins"


def newest_full_run(variant: str, study: str) -> Path | None:
    """Return the newest run folder with more than 5 participants, or None."""
    candidates = []
    for summary in (OURS_DIR / f"llama8b_{variant}_persona_t07" / study).glob("*/run_summary.json"):
        if json.loads(summary.read_text())["n_participants"] > 5:
            candidates.append(summary.parent)
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)


def ours(variant: str, study: str) -> pd.DataFrame | None:
    """Our scored metrics per variable: r, sd ratio, n (None if not run or not scored)."""
    run = newest_full_run(variant, study)
    if run is None or not (run / "score_summary.csv").exists():
        return None
    table = pd.read_csv(run / "score_summary.csv")
    table = table[table["spec"].str.startswith("OURS")].set_index("variable name")
    return pd.DataFrame(
        {"r": table["r"], "sd_ratio": table["sd_t"] / table["sd_h"], "n": table["n"]}
    )


def authors(spec_type: str, study: str) -> pd.DataFrame | None:
    """The authors' metrics per variable for one spec type (any date)."""
    pattern = re.compile(rf"{spec_type}_\d{{4}}-\d{{2}}-\d{{2}}")
    folders = sorted(p for p in (AUTHORS_DIR / study).iterdir() if pattern.fullmatch(p.name))
    if not folders or not (folders[-1] / "meta analysis.csv.gz").exists():
        return None
    table = pd.read_csv(folders[-1] / "meta analysis.csv.gz").set_index("variable name")
    return pd.DataFrame({"r": table[R_COL], "sd_ratio": table["std_twin"] / table["std_human"]})


def study_table(study: str) -> pd.DataFrame:
    """One row per outcome variable of a study."""
    cols = {}
    for key, variant in VARIANTS.items():
        t = ours(variant, study)
        if t is not None:
            cols[f"llama_r_{key}"] = t["r"]
            cols[f"llama_sd_{key}"] = t["sd_ratio"]
            cols.setdefault("n", t["n"])
    for key, spec in AUTHOR_SPECS.items():
        t = authors(spec, study)
        if t is not None:
            cols[f"gpt_r_{key}"] = t["r"]
            cols[f"gpt_sd_{key}"] = t["sd_ratio"]
    table = pd.DataFrame(cols)

    for model in ("llama", "gpt"):
        r = {k: table.get(f"{model}_r_{k}") for k in VARIANTS}
        if r["demo"] is not None and r["empty"] is not None:
            table[f"{model}_demo_gain"] = r["demo"] - r["empty"]
        if r["summary"] is not None and r["demo"] is not None:
            table[f"{model}_behavior_gain"] = r["summary"] - r["demo"]
        if r["summary"] is not None and r["empty"] is not None:
            table[f"{model}_total_gain"] = r["summary"] - r["empty"]

    table.insert(0, "study", study)
    return table.reset_index().rename(columns={"index": "variable", "variable name": "variable"})


def main() -> None:
    studies = sorted(
        {p.parent.parent.name for p in OURS_DIR.glob("llama8b_*_persona_t07/*/*/run_summary.json")}
    )
    table = pd.concat([study_table(s) for s in studies], ignore_index=True)

    order = [
        "study",
        "variable",
        "n",
        "llama_r_empty",
        "llama_r_demo",
        "llama_r_summary",
        "llama_demo_gain",
        "llama_behavior_gain",
        "llama_total_gain",
        "gpt_r_empty",
        "gpt_r_demo",
        "gpt_r_summary",
        "gpt_demo_gain",
        "gpt_behavior_gain",
        "gpt_total_gain",
        "llama_sd_empty",
        "llama_sd_demo",
        "llama_sd_summary",
        "gpt_sd_empty",
        "gpt_sd_demo",
        "gpt_sd_summary",
    ]
    table = table[[c for c in order if c in table.columns]
                + [c for c in table.columns if c not in order]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "main_results.csv", index=False)
    (OUT_DIR / "main_results.md").write_text(
        table.round(3).to_markdown(index=False), encoding="utf-8"
    )

    gains = [c for c in table.columns if c.endswith("_gain")]
    print("MEAN GAINS BY STUDY (r)\n")
    print(table.groupby("study")[gains].mean().round(3).to_string())
    print("\nPER VARIABLE: correlations\n")
    show = ["study", "variable"] + [c for c in table.columns if "_r_" in c or c.endswith("_gain")]
    pd.set_option("display.width", 250)
    print(table[show].round(3).to_string(index=False))
    print(f"\nSaved {OUT_DIR / 'main_results.csv'} and {OUT_DIR / 'main_results.md'}")


if __name__ == "__main__":
    main()
