"""AnswerSlotLocator on the real Llama tokenizer (CPU, no model)."""

import json

import pytest
from transformers import AutoTokenizer

from twin_interp.interp.answers import AnswerSlotLocator

REPLY = json.dumps(
    {
        "Q1": {"Question Type": "Matrix",
               "Answers": {"SelectedByPosition": [4, 2, 7], "SelectedText": ["4", "2", "7"]}},
        "Q2": {"Question Type": "Single Choice",
               "Answers": {"SelectedByPosition": 3, "SelectedText": "Somewhat agree"}},
    },
    indent=4,
)


@pytest.fixture(scope="module")
def locator():
    return AnswerSlotLocator(AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"))


def test_finds_every_slot_in_order(locator):
    slots = locator.find(REPLY)
    assert [(s.key, s.row, s.value) for s in slots] == [
        ("Q1", 0, 4), ("Q1", 1, 2), ("Q1", 2, 7), ("Q2", None, 3)]


def test_slot_token_is_the_digit(locator):
    ids, _ = locator.tokenize_reply(REPLY)
    for slot in locator.find(REPLY):
        assert locator.tokenizer.decode([ids[slot.token_index]]).strip() == str(slot.value)


def test_candidates_cover_each_rating(locator):
    ids, _ = locator.tokenize_reply(REPLY)
    slot = locator.find(REPLY)[0]
    candidates = locator.candidate_ids(ids, slot, n_options=7)
    decoded = [locator.tokenizer.decode([c]).strip() for c in candidates]
    assert decoded == [str(k) for k in range(1, 8)]
    assert ids[slot.token_index] == candidates[slot.value - 1]   # the original token is among them


def test_ignores_selected_text_numbers(locator):
    """Digits inside SelectedText ("4") must not be counted as slots."""
    assert len(locator.find(REPLY)) == 4