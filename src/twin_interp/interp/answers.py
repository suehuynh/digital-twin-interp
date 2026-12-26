"""Locate the rating slots in a twin's JSON reply and map them to token positions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

# "Q3": { ... "SelectedByPosition": 4   or   "SelectedByPosition": [4, 2, 5]
SLOT_BLOCK = re.compile(
    r'"(?P<key>Q\d+)"\s*:\s*\{.*?"SelectedByPosition"\s*:\s*(?P<value>\[[^\]]*\]|\d+)',
    re.DOTALL,
)
NUMBER = re.compile(r"\d+")


@dataclass(frozen=True)
class AnswerSlot:
    """One rating in a reply: which question, which matrix row, and where it is."""

    key: str              # "Q3"
    row: int | None       # 0-based matrix row, or None for a single choice
    value: int            # the rating written in the reply
    char_start: int       # position of the digit in the reply text
    token_index: int      # index of the digit's token within the reply's tokens


class AnswerSlotLocator:
    """Find rating slots in a reply, and the token IDs that would write each rating.

    Token positions are found through the tokenizer's offset mapping, like
    PromptTokenizer, so tokens that merge characters are handled correctly.
    The logits that PREDICT a slot's token sit at the position just before it.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def tokenize_reply(self, reply: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Token IDs and character offsets of the reply text alone."""
        enc = self.tokenizer(reply, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def find(self, reply: str) -> list[AnswerSlot]:
        """Every rating slot in the reply, in order of appearance."""
        ids, offsets = self.tokenize_reply(reply)
        slots = []
        for block in SLOT_BLOCK.finditer(reply):
            value_text, value_start = block.group("value"), block.start("value")
            is_list = value_text.startswith("[")
            for row, number in enumerate(NUMBER.finditer(value_text)):
                start = value_start + number.start()
                slots.append(AnswerSlot(
                    key=block.group("key"),
                    row=row if is_list else None,
                    value=int(number.group()),
                    char_start=start,
                    token_index=self._token_at(offsets, start),
                ))
        return slots

    def candidate_ids(self, reply_ids: list[int], slot: AnswerSlot, n_options: int) -> list[int]:
        """Token IDs for writing ratings 1..n_options in this slot's exact surface form.

        The slot's token may carry a leading space (" 4"); each candidate keeps the
        same form (" 1" ... " 7"), so probabilities compare like with like.
        """
        original = self.tokenizer.convert_ids_to_tokens(reply_ids[slot.token_index])
        digit = str(slot.value)
        if digit not in original:
            raise ValueError(f"{slot.key}: token {original!r} does not contain {digit!r}")
        candidates = []
        for k in range(1, n_options + 1):
            token = original.replace(digit, str(k), 1)
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id == self.tokenizer.unk_token_id:
                raise ValueError(f"{slot.key}: no single token for rating {k} ({token!r})")
            candidates.append(token_id)
        return candidates

    @staticmethod
    def _token_at(offsets: list[tuple[int, int]], char: int) -> int:
        for i, (start, end) in enumerate(offsets):
            if start <= char < end:
                return i
        raise ValueError(f"no token covers character {char}")