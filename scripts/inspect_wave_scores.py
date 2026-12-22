"""Show what trait scores exist per participant, as candidate probe targets."""

from pathlib import Path

import pandas as pd

for path in sorted(Path("data/mega_persona_summary_csv").glob("wave * scores.csv")):
    df = pd.read_csv(path, low_memory=False)
    print(f"\n=== {path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
    print("first columns:", list(df.columns[:5]))
    numeric = df.select_dtypes("number")
    print(f"numeric columns ({numeric.shape[1]}):")
    summary = numeric.describe().T[["count", "mean", "std", "min", "max"]]
    print(summary.round(2).to_string())
