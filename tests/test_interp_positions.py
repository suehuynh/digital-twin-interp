"""Position finding on the real Llama tokenizer (no model, CPU only)."""

import pytest
from transformers import AutoTokenizer

from twin_interp.interp.positions import PromptTokenizer

SEPARATOR = (
    "## New Survey Question & Instructions (Please respond as the persona described above):\n"
)
HEADER = "## Persona Profile (This individual's past survey responses):\n"


@pytest.fixture(scope="module")
def ptok():
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    return PromptTokenizer(tokenizer, SEPARATOR)


def messages(persona: str) -> list[dict]:
    user = (HEADER + persona + "\n" if persona else "") + SEPARATOR + "Q1: How are you?"
    return [
        {"role": "system", "content": "Answer as the persona."},
        {"role": "user", "content": user},
    ]


def test_pre_question_is_end_of_persona(ptok):
    prompt = ptok.tokenize("pid_test", messages("I enjoy solving puzzles."))
    pos = prompt.positions["pre_question"]
    before = ptok.tokenizer.decode(prompt.input_ids[: pos + 1])
    after = ptok.tokenizer.decode(prompt.input_ids[pos + 1 :])
    assert before.rstrip().endswith("puzzles.")
    assert after.lstrip().startswith("## New Survey Question")


def test_final_is_last_token(ptok):
    prompt = ptok.tokenize("pid_test", messages("I enjoy solving puzzles."))
    assert prompt.positions["final"] == len(prompt.input_ids) - 1


def test_empty_persona_still_has_pre_question(ptok):
    prompt = ptok.tokenize("pid_test", messages(""))
    after = ptok.tokenizer.decode(prompt.input_ids[prompt.positions["pre_question"] + 1 :])
    assert after.lstrip().startswith("## New Survey Question")
