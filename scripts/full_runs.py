"""Print the newest full run folder (more than 5 participants) per variant and study."""

import json
from pathlib import Path

best = {}
for summary in Path("results").glob("llama8b_*_persona_t07/*/*/run_summary.json"):
    s = json.loads(summary.read_text())
    if s["n_participants"] <= 5:
        continue
    key = (summary.parents[2].name, s["study"])
    if key not in best or summary.stat().st_mtime > best[key].stat().st_mtime:
        best[key] = summary
for summary in sorted(best.values()):
    print(summary.parent)
