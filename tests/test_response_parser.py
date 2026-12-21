"""Tests for twin_interp.data.response_parser.

AnswerExtractor: finds JSON in model replies and fails safely.
QuestionMapper: maps prompt-local keys (Q1..Qn) to Qualtrics IDs.
QualtricsWriter: writes the authors' CSV layout without leaking human answers.
End to end: human answers pushed through mapper + writer reproduce the human CSV.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from twin_interp.data.response_parser import AnswerExtractor, QualtricsWriter, QuestionMapper

HUMAN_CSV = Path(
    "external/twin-mega-study/results/privacy/persona_summary_2025-08-01/"
    "consolidated_original_answers_values.csv.gz"
)

ANSWER = {"Q1": {"Question Type": "Single Choice", "Answers": {"SelectedByPosition": 3}}}
ANSWER_JSON = json.dumps(ANSWER)

# A small survey shaped like the real privacy JSON: two top-level elements,
# questions nested at different depths, descriptive text mixed in.
SURVEY = {
    "Metadata": {},
    "Elements": [
        {"Questions": [{"QuestionID": "QID2", "QuestionType": "DB", "is_descriptive": True}]},
        {
            "Elements": [
                {
                    "Questions": [
                        {"QuestionID": "QID9", "QuestionType": "DB", "is_descriptive": True},
                        {"QuestionID": "QID1217928562", "QuestionType": "Matrix"},
                        {"QuestionID": "QID151", "QuestionType": "MC"},
                        {"QuestionID": "QID37", "QuestionType": "MC", "is_descriptive": None},
                    ]
                }
            ]
        },
    ],
}


def answer(position):
    """Build one model-style answer entry."""
    return {"Answers": {"SelectedByPosition": position}}


# =====================================================================
# AnswerExtractor
# =====================================================================


@pytest.mark.parametrize(
    "raw_text",
    [
        ANSWER_JSON,
        f"Sure! Here is my answer: {ANSWER_JSON} Hope this helps.",
        f"```json\n{ANSWER_JSON}\n```",
    ],
    ids=["clean", "extra_text", "code_fence"],
)
def test_extract_valid(raw_text):
    extractor = AnswerExtractor()
    assert extractor.extract(raw_text) == ANSWER
    assert (extractor.n_success, extractor.n_failure) == (1, 0)


@pytest.mark.parametrize(
    "raw_text",
    ['{"Q1": {"Answers": ', "", "I would rather not answer.", "} backwards {", "[1, 2, 3]"],
    ids=["truncated", "empty", "no_json", "reversed_braces", "list_not_dict"],
)
def test_extract_invalid_returns_none(raw_text):
    extractor = AnswerExtractor()
    assert extractor.extract(raw_text) is None
    assert (extractor.n_success, extractor.n_failure) == (0, 1)


def test_failure_rate():
    extractor = AnswerExtractor()
    assert extractor.failure_rate == 0.0
    for text in [ANSWER_JSON] * 3 + [""] * 2:
        extractor.extract(text)
    assert extractor.failure_rate == pytest.approx(0.4)


# =====================================================================
# QuestionMapper
# =====================================================================


@pytest.fixture
def mapper() -> QuestionMapper:
    return QuestionMapper(SURVEY)


def test_mapper_finds_nested_answerable_questions_in_order(mapper):
    assert mapper.question_ids == ["QID1217928562", "QID151", "QID37"]


def test_mapper_from_row():
    row = {"survey_json_with_human_response": json.dumps(SURVEY)}
    assert QuestionMapper.from_row(row).question_ids == ["QID1217928562", "QID151", "QID37"]


@pytest.mark.parametrize("key, qid", [("Q1", "QID1217928562"), ("Q3", "QID37")])
def test_qid_for_valid(mapper, key, qid):
    assert mapper.qid_for(key) == qid


@pytest.mark.parametrize("key", ["Q0", "Q4", "X", "Qabc"])
def test_qid_for_invalid_raises(mapper, key):
    with pytest.raises(KeyError, match=key):
        mapper.qid_for(key)


def test_to_import_ids_matrix_and_single(mapper):
    answers = {"Q1": answer([6]), "Q2": answer(2)}
    assert mapper.to_import_ids(answers) == {"QID1217928562_1": 6, "QID151": 2}


def test_to_import_ids_matrix_with_several_rows(mapper):
    assert mapper.to_import_ids({"Q1": answer([1, 4, 7])}) == {
        "QID1217928562_1": 1,
        "QID1217928562_2": 4,
        "QID1217928562_3": 7,
    }


def test_to_import_ids_skips_bad_entries_and_keeps_good_ones(mapper):
    answers = {
        "Q1": answer([6]),  # good
        "Q9": answer(1),  # out of range
        "Q2": {"Answers": {}},  # missing SelectedByPosition
        "Q3": "oops",  # not a dict
    }
    assert mapper.to_import_ids(answers) == {"QID1217928562_1": 6}
    assert mapper.n_skipped == 3


def test_to_import_ids_matrix_given_as_plain_number(mapper):
    """Llama sometimes answers a one-row matrix with 6 instead of [6]."""
    assert mapper.to_import_ids({"Q1": answer(6)}) == {"QID1217928562_1": 6}

def test_to_import_ids_single_choice_given_as_list(mapper):
    """Llama sometimes answers a single choice with [2] instead of 2."""
    assert mapper.to_import_ids({"Q2": answer([2])}) == {"QID151": 2}


def test_to_import_ids_single_choice_with_two_answers_is_skipped(mapper):
    assert mapper.to_import_ids({"Q2": answer([2, 3])}) == {}
    assert mapper.n_skipped == 1

# =====================================================================
# QualtricsWriter (on a tiny hand-made CSV)
# =====================================================================


def make_csv(folder: Path) -> Path:
    """Write a 3-header-row Qualtrics-style CSV with two participants."""
    rows = [
        ["Q1_Browser", "Q2_1", "Q125", "Group", "TWIN_ID"],
        ["Browser", "Privacy scale", "Time online", "Group", "TWIN_ID"],
        [
            '{"ImportId":"QID1_BROWSER"}',
            '{"ImportId":"QID1217928562_1"}',
            '{"ImportId":"QID151"}',
            '{"ImportId":"Group"}',
            "TWIN_ID",
        ],
        ["Edge", "5", "3", "NANT", "1"],
        ["Chrome", "2", "1", "PSB", "2"],
    ]
    path = folder / "human.csv"
    pd.DataFrame(rows).to_csv(path, header=False, index=False)
    return path


def read_written(path: Path) -> pd.DataFrame:
    """Read a written file back the way the authors' scoring does."""
    return pd.read_csv(path, skiprows=[1, 2], dtype=str, keep_default_na=False)


def test_twin_id_from_pid():
    assert QualtricsWriter.twin_id_from_pid("pid_17") == "17"


def test_writer_maps_import_ids_to_columns(tmp_path):
    writer = QualtricsWriter(make_csv(tmp_path))
    codes = writer.raw.iloc[0].tolist()
    assert codes[writer.col_for["QID151"]] == "Q125"
    assert [codes[c] for c in writer.answer_cols] == ["Q2_1", "Q125"]  # browser column excluded


def test_writer_fills_answers_and_clears_the_rest(tmp_path):
    writer = QualtricsWriter(make_csv(tmp_path))
    writer.add_participant("pid_1", {"QID151": 4})  # privacy scale not answered
    out = tmp_path / "consolidated_llm_values.csv"
    writer.write(out)

    row = read_written(out).iloc[0]
    assert row["Q125"] == "4"
    assert row["Q2_1"] == ""  # human's "5" must not leak into the twin row
    assert row["Group"] == "NANT"  # metadata kept
    assert row["Q1_Browser"] == "Edge"


def test_writer_outputs_only_added_participants(tmp_path):
    writer = QualtricsWriter(make_csv(tmp_path))
    writer.add_participant("pid_2", {"QID151": 1})
    out = tmp_path / "consolidated_llm_values.csv"
    writer.write(out)
    assert read_written(out)["TWIN_ID"].tolist() == ["2"]


def test_writer_keeps_header_rows_identical(tmp_path):
    source = make_csv(tmp_path)
    writer = QualtricsWriter(source)
    writer.add_participant("pid_1", {})
    out = tmp_path / "consolidated_llm_values.csv"
    writer.write(out)
    assert out.read_text().splitlines()[:3] == source.read_text().splitlines()[:3]


def test_writer_unknown_pid_raises(tmp_path):
    writer = QualtricsWriter(make_csv(tmp_path))
    with pytest.raises(KeyError, match="pid_99"):
        writer.add_participant("pid_99", {})


def test_writer_unknown_import_id_raises(tmp_path):
    writer = QualtricsWriter(make_csv(tmp_path))
    with pytest.raises(KeyError, match="QID404"):
        writer.add_participant("pid_1", {"QID404": 1})


# =====================================================================
# End to end on real data: human answers -> mapper -> writer == human CSV
# =====================================================================


@pytest.mark.skipif(not HUMAN_CSV.exists(), reason="authors' results not available")
def test_real_human_csv_round_trip(tmp_path):
    """Feed every privacy participant's HUMAN answers through the pipeline.

    If the mapper, the position assumption and the writer are all correct,
    the written file reproduces the human answer columns exactly.
    """
    from twin_interp.data.loaders import SurveyLoader

    rows = SurveyLoader("LLM-Digital-Twin/Twin-2K-500-Mega-Study").load("privacy", -1)
    writer = QualtricsWriter(HUMAN_CSV)

    for row in rows:
        mapper = QuestionMapper.from_row(row)
        survey = json.loads(row["survey_json_with_human_response"])
        answerable = [
            q for q in QuestionMapper._find_questions(survey) if not q.get("is_descriptive")
        ]
        as_model_output = {f"Q{i}": {"Answers": q["Answers"]} for i, q in enumerate(answerable, 1)}
        writer.add_participant(row["PID"], mapper.to_import_ids(as_model_output))

    out = tmp_path / "consolidated_llm_values.csv"
    writer.write(out)

    written = read_written(out).set_index("TWIN_ID")
    human = pd.read_csv(HUMAN_CSV, skiprows=[1, 2], dtype=str, keep_default_na=False).set_index(
        "TWIN_ID"
    )
    codes = writer.raw.iloc[0].tolist()
    answer_columns = [codes[c] for c in writer.answer_cols]

    assert len(written) == len(rows)

    def as_numbers(df: pd.DataFrame) -> pd.DataFrame:
        return df[answer_columns].replace("", "nan").astype(float)

    pd.testing.assert_frame_equal(as_numbers(written.loc[human.index]), as_numbers(human))
