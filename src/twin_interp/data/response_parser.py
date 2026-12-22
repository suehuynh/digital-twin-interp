"""Turn raw model replies into the authors' Qualtrics CSV format.

Pipeline per participant:
    raw text --AnswerExtractor--> {"Q1": {...}, ...}
             --QuestionMapper---> {import_id: value, ...}
             --QualtricsWriter--> one row in consolidated_llm_values.csv
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


class AnswerExtractor:
    """Pull the JSON answer object out of a model reply.

    Handles clean JSON, JSON wrapped in extra text, and JSON inside a
    ```json code fence. Returns None on failure instead of raising, so one
    bad reply does not stop a full run. Counts successes and failures.
    """

    def __init__(self) -> None:
        self.n_success = 0
        self.n_failure = 0

    def extract(self, raw_text: str) -> dict | None:
        """Return the parsed answer dict, or None if no valid JSON is found."""
        block = self._find_json_block(raw_text)
        if block is None:
            self.n_failure += 1
            return None
        try:
            answer = json.loads(block)
        except json.JSONDecodeError:
            self.n_failure += 1
            return None
        if not isinstance(answer, dict):
            self.n_failure += 1
            return None
        self.n_success += 1
        return answer

    @staticmethod
    def _find_json_block(text: str) -> str | None:
        """Return the substring from the first "{" to the last "}", or None."""
        left_bracket = text.find("{")
        right_bracket = text.rfind("}")
        if left_bracket == -1 or right_bracket == -1 or right_bracket < left_bracket:
            return None
        return text[left_bracket : right_bracket + 1]

    @property
    def failure_rate(self) -> float:
        """Share of replies that failed to parse (0.0 when nothing processed)."""
        n_processed = self.n_failure + self.n_success
        return self.n_failure / n_processed if n_processed else 0.0


class QuestionMapper:
    """Map one participant's prompt-local keys (Q1, Q2, ...) to Qualtrics IDs.

    Built from that participant's survey JSON, because question order is
    randomized per person. Q1 is the first answerable question in document
    order; descriptive text (is_descriptive is True) is skipped.
    Malformed or out-of-range answers are skipped and counted in n_skipped.
    """

    def __init__(self, survey_json: dict) -> None:
        self.n_skipped = 0
        questions = [q for q in self._find_questions(survey_json) if not q.get("is_descriptive")]
        self.question_ids = [q["QuestionID"] for q in questions]
        self.question_rows = [q.get("Rows") or [] for q in questions]
        self.question_types = [q.get("QuestionType") for q in questions]
        self.question_options = [q.get("Options") or q.get("Columns") or [] for q in questions]

    @classmethod
    def from_row(cls, row: dict) -> QuestionMapper:
        """Build a mapper from one SurveyLoader row."""
        survey_json = json.loads(row["survey_json_with_human_response"])
        return cls(survey_json)

    @staticmethod
    def _find_questions(node) -> list[dict]:
        """Return every dict with a QuestionID, anywhere in the JSON, in document order."""
        found = []
        if isinstance(node, dict):
            if "QuestionID" in node:
                found.append(node)
            for value in node.values():
                found.extend(QuestionMapper._find_questions(value))
        elif isinstance(node, list):
            for item in node:
                found.extend(QuestionMapper._find_questions(item))
        return found

    @staticmethod
    def _answerable_question_ids(survey_json: dict) -> list[str]:
        """Return QuestionIDs in display order, skipping text-only elements."""
        questions = QuestionMapper._find_questions(survey_json)
        return [q["QuestionID"] for q in questions if not q.get("is_descriptive")]

    def qid_for(self, local_key: str) -> str:
        """Return the QuestionID for a key like "Q3". Raise KeyError if out of range."""
        try:
            index = int(local_key.removeprefix("Q")) - 1
        except ValueError:
            raise KeyError(
                f"Bad question key '{local_key}'; expected Q1..Q{len(self.question_ids)}"
            )
        if not 0 <= index < len(self.question_ids):
            raise KeyError(
                f"Question key '{local_key}' out of range; this survey has "
                f"{len(self.question_ids)} answerable questions"
            )
        return self.question_ids[index]

    def to_import_ids(self, answers: dict, as_labels: bool = False) -> dict[str, int | str]:
        """Convert {"Q1": {...}, ...} to {import_id: value, ...}.

        Single choice: "QID151" -> position.
        Matrix: "QID|row text" per row when the survey lists Rows (else "QID_i").
            A matrix answer with the wrong number of rows is skipped as malformed.
        Text Entry: "QID34_TEXT" -> the answer text.
        Unknown keys and malformed answers are skipped and counted in n_skipped;
        the other answers are kept.
        """
        result = {}

        for local_key, answer in answers.items():
            try:
                qid = self.qid_for(local_key)
                index = int(local_key.removeprefix("Q")) - 1
                if self.question_types[index] == "TE":
                    text = answer["Answers"]["Text"]
                    if not isinstance(text, (str, int, float)):
                        raise TypeError("text answer is not a string or number")
                    result[f"{qid}_TEXT"] = str(text).strip()
                    continue
                position = answer["Answers"]["SelectedByPosition"]
            except (KeyError, TypeError):
                self.n_skipped += 1
                continue

            is_matrix = self.question_types[index] == "Matrix"

            # 1. Fix the shape: the question type decides, not Llama's formatting
            if is_matrix and not isinstance(position, list):
                position = [position]  # Llama drops the list for one-row matrices
            elif not is_matrix and isinstance(position, list):
                if len(position) != 1:  # a single choice can't have 2+ answers
                    self.n_skipped += 1
                    continue
                position = position[0]  # Llama wraps single choices as [2]

            if as_labels:
                options = self.question_options[index]
                positions = position if is_matrix else [position]
                if not options or any(
                    not (isinstance(p, int) and 1 <= p <= len(options)) for p in positions
                ):
                    self.n_skipped += 1  # position outside the option list
                    continue
                labels = [options[p - 1] for p in positions]
                position = labels if is_matrix else labels[0]
            # 2. Save the answer
            if is_matrix:
                rows = self.question_rows[index]
                if rows and len(rows) != len(position):
                    self.n_skipped += 1  # wrong number of row answers: unusable
                    continue
                for i, value in enumerate(position, start=1):
                    key = f"{qid}|{rows[i - 1]}" if rows else f"{qid}_{i}"
                    result[key] = value
            else:
                result[qid] = position  # single choice

        return result


class QualtricsWriter:
    """Write twin answers in the authors' Qualtrics CSV layout.

    Starts from the human CSV so the three header rows and all metadata
    columns match exactly. For each participant, every answer cell in the
    twin row is cleared before the model's answers are filled in, so a
    question the model skipped can never keep the human's answer.
    Only participants added with add_participant() are written.
    """

    N_HEADER_ROWS = 3
    ANSWER_ID = re.compile(r"QID\d+(_\d+)?(_TEXT)?")

    def __init__(self, human_csv_path: str | Path) -> None:
        self.raw = pd.read_csv(human_csv_path, header=None, dtype=str, keep_default_na=False)
        codes = self.raw.iloc[0].tolist()
        import_ids = [self._import_id(cell) for cell in self.raw.iloc[2]]

        # import ID -> column position, e.g. "QID151" -> position of column "Q125"
        self.col_for = {iid: pos for pos, iid in enumerate(import_ids) if iid}
        labels = self.raw.iloc[1].tolist()
        # (question ID, normalized label) for every matrix-row column, e.g. QID21_117
        self.matrix_cols = [
            (iid.rsplit("_", 1)[0], self._normalize(label), pos)
            for pos, (iid, label) in enumerate(zip(import_ids, labels))
            if iid and re.fullmatch(r"QID\d+_\d+", iid)
        ]
        # positions of answer columns, cleared for every participant.
        # Matches QID151 and QID11_1; skips browser metadata such as QID1_BROWSER.
        self.answer_cols = [
            pos for pos, iid in enumerate(import_ids) if iid and self.ANSWER_ID.fullmatch(iid)
        ]
        # TWIN_ID -> row position
        twin_col = codes.index("TWIN_ID")
        twin_ids = self.raw.iloc[self.N_HEADER_ROWS :, twin_col]
        self.row_for = {tid: pos for pos, tid in twin_ids.items()}

        self.added: list[int] = []

    @staticmethod
    def _normalize(text: str) -> str:
        """Collapse whitespace so labels and row texts compare reliably."""
        return " ".join(str(text).split())

    def _column_for(self, key: str) -> int:
        """Return the column position for an import ID or a 'QID|row text' key."""
        if "|" not in key:
            return self.col_for[key]
        qid, row_text = key.split("|", 1)
        suffix = " - " + self._normalize(row_text)
        matches = [pos for q, label, pos in self.matrix_cols if q == qid and label.endswith(suffix)]
        if len(matches) != 1:
            raise KeyError(f"{key!r} matched {len(matches)} columns")
        return matches[0]

    @staticmethod
    def _import_id(cell: str) -> str | None:
        """Return the ImportId from a third-header-row cell, or None if it has none."""
        if not cell.startswith("{"):
            return None
        return json.loads(cell).get("ImportId")

    @staticmethod
    def twin_id_from_pid(pid: str) -> str:
        """Convert "pid_1" to "1", the TWIN_ID used in the CSV (kept as a string)."""
        return pid.removeprefix("pid_")

    def add_participant(self, pid: str, answers_by_import_id: dict[str, int | str]) -> None:
        """Clear this participant's answer cells, then fill in the model's answers."""
        twin_id = self.twin_id_from_pid(pid)
        if twin_id not in self.row_for:
            raise KeyError(f"{pid}: TWIN_ID {twin_id} not found in the human CSV")
        row = self.row_for[twin_id]

        self.raw.iloc[row, self.answer_cols] = ""

        for key, value in answers_by_import_id.items():
            try:
                col = self._column_for(key)
            except KeyError as err:
                raise KeyError(f"{pid}: {key!r} has no column in the CSV ({err})") from err
            self.raw.iloc[row, col] = str(value)

        self.added.append(row)

    def write(self, output_path: str | Path) -> None:
        """Save header rows plus added participants as a Qualtrics-style CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(range(self.N_HEADER_ROWS)) + self.added
        self.raw.iloc[rows].to_csv(output_path, header=False, index=False)
