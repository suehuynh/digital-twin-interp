"""Explain why participants were dropped from a run."""

import json
import sys
from collections import Counter
from pathlib import Path

from twin_interp.data.response_parser import AnswerExtractor, QuestionMapper
from twin_interp.data.loaders import SurveyLoader

run_dir = Path(sys.argv[1])
summary = json.loads((run_dir / "run_summary.json").read_text())
dropped = set(summary["dropped_pids"])
print({k: summary[k] for k in ["n_written", "n_dropped", "first_try_success_rate", "n_truncated"]})

rows = {
    r["PID"]: r
    for r in SurveyLoader(summary["config"]["run"]["dataset_id"]).load(summary["study"], -1)
}
reasons, examples = Counter(), {}

for line in open(run_dir / "raw_outputs.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    if rec["pid"] not in dropped:
        continue
    answers = AnswerExtractor().extract(rec["text"])
    if rec["finish_reason"] == "length":
        reason = "truncated (hit max_tokens)"
    elif answers is None:
        reason = "no valid JSON"
    else:
        mapper = QuestionMapper.from_row(rows[rec["pid"]])
        mapper.to_import_ids(answers)
        expected = {f"Q{i}" for i in range(1, len(mapper.question_ids) + 1)}
        if not expected <= set(answers):
            reason = f"missing keys {sorted(expected - set(answers))}"
        elif mapper.n_skipped:
            reason = "malformed answer entry"
        else:
            reason = "writer rejected an import ID"
    reasons[reason] += 1
    examples.setdefault(reason, (rec["pid"], rec["text"][:400]))

for reason, count in reasons.most_common():
    pid, text = examples[reason]
    print(f"\n{count:4d}  {reason}\n      e.g. {pid}: {text!r}")
