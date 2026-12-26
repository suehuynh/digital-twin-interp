#!/bin/bash
# Score every full run (n > 5) with the authors' code, then rebuild the results table.
# Usage (from the repo root): bash scripts/score_all.sh
set -uo pipefail

LOG=results/score_all.log
: > "$LOG"
for RUN in $(python scripts/full_runs.py); do
    echo "=================== $RUN" | tee -a "$LOG"
    if ! python scripts/score_run.py "$RUN" >> "$LOG" 2>&1; then
        echo "!!! scoring failed for $RUN" | tee -a "$LOG"
    fi
done
python scripts/results_table.py