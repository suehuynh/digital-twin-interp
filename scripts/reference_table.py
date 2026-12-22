"""Print the authors' scored results for one study, one line per specification."""

import glob
import sys

import pandas as pd

study = sys.argv[1] if len(sys.argv) > 1 else "privacy"
pattern = f"external/twin-mega-study/results/{study}/*/meta analysis.csv.gz"

for path in sorted(glob.glob(pattern)):
    row = pd.read_csv(path).iloc[0]
    spec = row["specification_name_full"]
    r = row["correlation between the responses from humans vs. their twins"]
    acc = row["accuracy between humans vs. their twins"]
    sd_h = row["std_human"]
    sd_t = row["std_twin"]
    print(f"{spec:<55} r={r:.3f}  acc={acc:.3f}  sd_human={sd_h:.3f}  sd_twin={sd_t:.3f}")
