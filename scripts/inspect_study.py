"""Show a study's answer formats: what the model is asked for and what humans answered."""

import json
import sys
from collections import Counter

from twin_interp.data.loaders import SurveyLoader
from twin_interp.data.response_parser import QuestionMapper

DATASET = "LLM-Digital-Twin/Twin-2K-500-Mega-Study"
study = sys.argv[1]
rows = SurveyLoader(DATASET).load(study, -1)
print(f"=== {study}: {len(rows)} participants ===\n")

# 1. What format the prompt asks for (end of one participant's survey text)
print("--- END OF survey_text (pid", rows[0]["PID"], ") ---")
print(rows[0]["survey_text"][-1500:], "\n")

# 2. Question types and answer shapes across ALL participants
types, answer_shapes, examples = Counter(), Counter(), {}
n_questions = Counter()
for row in rows:
    survey = json.loads(row["survey_json_with_human_response"])
    answerable = [q for q in QuestionMapper._find_questions(survey) if not q.get("is_descriptive")]
    n_questions[len(answerable)] += 1
    for q in answerable:
        qtype = q.get("QuestionType")
        selector = q.get("Settings", {}).get("Selector")
        answers = q.get("Answers", {})
        shape = (qtype, selector, tuple(sorted(answers)))
        types[qtype] += 1
        answer_shapes[shape] += 1
        examples.setdefault(shape, (q["QuestionID"], answers))

print("--- answerable questions per participant ---")
print(dict(n_questions), "\n")
print("--- question types ---")
print(dict(types), "\n")
print("--- answer shapes: (type, selector, answer keys) -> count, example ---")
for shape, count in answer_shapes.most_common():
    qid, ans = examples[shape]
    print(f"{count:6d}  {shape}\n        e.g. {qid}: {json.dumps(ans)[:200]}")
