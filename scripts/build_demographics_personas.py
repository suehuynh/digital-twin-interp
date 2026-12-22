"""Build demographics-only persona texts from each participant's Demographics block.

Writes data/personas_demographics_only_text/pid_<n>_demographics.txt, rendered in the
same layout as the full persona text, and checks that each full persona text starts
with exactly this rendering.
"""

import json
from pathlib import Path

JSON_DIR = Path("data/mega_persona_json/mega_persona")
FULL_DIR = Path("data/full_persona_text")
OUT_DIR = Path("data/personas_demographics_only_text")
N_DEMOGRAPHIC_QUESTIONS = 14


def render_question(q: dict) -> str:
    """Render one multiple-choice question in the full persona text's layout."""
    answers = q["Answers"]
    lines = [q["QuestionText"], "Question Type: Single Choice", "Options:"]
    lines += [f"  {i} - {option}" for i, option in enumerate(q["Options"], start=1)]
    lines.append(f"Answer: {answers['SelectedByPosition']} - {answers['SelectedText']}")
    return "\n".join(lines) + "\n"


def demographics_text(blocks: list[dict]) -> str:
    """Return the rendered Demographics block, questions separated by blank lines."""
    demo = next(b for b in blocks if b.get("BlockName") == "Demographics")
    questions = demo["Questions"]
    if len(questions) != N_DEMOGRAPHIC_QUESTIONS:
        raise ValueError(f"expected {N_DEMOGRAPHIC_QUESTIONS} questions, found {len(questions)}")
    return "\n".join(render_question(q) for q in questions)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written, mismatched = 0, []

    for json_path in sorted(JSON_DIR.glob("pid_*_mega_persona.json")):
        pid = json_path.name.removesuffix("_mega_persona.json")          # "pid_1"
        text = demographics_text(json.loads(json_path.read_text(encoding="utf-8")))

        full = (FULL_DIR / f"{pid}_full_persona.txt").read_text(encoding="utf-8")
        if not full.startswith(text.rstrip()):
            mismatched.append(pid)

        (OUT_DIR / f"{pid}_demographics.txt").write_text(text, encoding="utf-8")
        written += 1

    print(f"wrote {written} files to {OUT_DIR}")
    print(f"full persona does NOT start with our rendering for {len(mismatched)} participants")
    if mismatched:
        print("first few:", mismatched[:5])


if __name__ == "__main__":
    main()