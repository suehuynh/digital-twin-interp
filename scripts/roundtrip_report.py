"""Report every column where human answers do not survive mapper + writer, for one study."""

import json
import sys
from collections import Counter

import pandas as pd

from twin_interp.data.loaders import SurveyLoader
from twin_interp.data.response_parser import QualtricsWriter, QuestionMapper

study = sys.argv[1]
csv_path = (
    f"external/twin-mega-study/results/{study}/persona_summary_2025-08-01/"
    "consolidated_original_answers_values.csv.gz"
)
writer = QualtricsWriter(csv_path)
codes = writer.raw.iloc[0].tolist()
labels = writer.raw.iloc[1].tolist()
human = writer.raw.iloc[3:].set_axis(codes, axis=1).set_index("TWIN_ID")
rows = SurveyLoader("LLM-Digital-Twin/Twin-2K-500-Mega-Study").load(study, -1)

unknown_ids, mismatches, examples = Counter(), Counter(), {}
for row in rows:
    survey = json.loads(row["survey_json_with_human_response"])
    answerable = [q for q in QuestionMapper._find_questions(survey) if not q.get("is_descriptive")]
    mapped = QuestionMapper(survey).to_import_ids(
        {f"Q{i}": {"Answers": q["Answers"]} for i, q in enumerate(answerable, 1)}
    )
    twin_id = row["PID"].removeprefix("pid_")
    for iid, value in mapped.items():
        if iid not in writer.col_for:
            unknown_ids[iid] += 1
            continue
        col = codes[writer.col_for[iid]]
        expected = str(human.loc[twin_id, col]).strip().removesuffix(".0")
        if str(value).strip().removesuffix(".0") != expected:
            mismatches[col] += 1
            examples.setdefault(col, (row["PID"], value, expected))

print(f"== {study}: {len(rows)} participants")
print("\nIMPORT IDS WITH NO COLUMN (count):", dict(unknown_ids.most_common(10)))
print("\nMISMATCHED COLUMNS: column -> count, (pid, our value, CSV value), label")
for col, n in mismatches.most_common():
    pid, ours, theirs = examples[col]
    print(f"  {col:14} {n:5}  ({pid}, {ours!r}, {theirs!r})  {labels[codes.index(col)][:60]!r}")

# Show one matrix: JSON row texts next to CSV column labels
first = json.loads(rows[0]["survey_json_with_human_response"])
for q in QuestionMapper._find_questions(first):
    if q.get("QuestionType") == "Matrix":
        print(
            f"\nMATRIX {q['QuestionID']} rows in JSON (first 3):",
            [r[:50] for r in q.get("Rows", [])[:3]],
        )
        cols = [
            (c, l[:90])
            for c, l, i in zip(codes, labels, [writer._import_id(x) for x in writer.raw.iloc[2]])
            if i and i.startswith(q["QuestionID"] + "_") and "_DO" not in i
        ][:3]
        print("  CSV columns (first 3):", cols)
        break
