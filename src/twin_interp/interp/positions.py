"""Tokenize chat prompts and locate named token positions inside them."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class TokenizedPrompt:
    """Token IDs of one chat prompt plus named positions (token indices)."""

    pid: str
    input_ids: list[int]
    positions: dict[str, int]


class PromptTokenizer:
    """Turn chat messages into token IDs, and find named positions by character offsets.

    Positions (the same definition for every persona variant):
        pre_question: last token before the separator ("## New Survey Question ...").
                      For a summary persona this is the end of the persona text.
        final:        last prompt token (after the assistant header), where the answer starts.
    Character offsets are mapped to tokens with the tokenizer's offset mapping, so
    tokens that merge characters across the boundary are handled correctly.
    """

    POSITIONS = ("pre_question", "final")

    def __init__(self, tokenizer: PreTrainedTokenizerBase, separator: str) -> None:
        self.tokenizer = tokenizer
        self.separator = separator

    def render(self, messages: list[dict]) -> str:
        """The exact prompt text the model sees, special tokens included."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def tokenize(self, pid: str, messages: list[dict]) -> TokenizedPrompt:
        """Return token IDs and named positions for one participant's prompt."""
        text = self.render(messages)
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        self._check_matches_chat_template(messages, ids)

        separator_start = text.rfind(self.separator)
        if separator_start == -1:
            raise ValueError(f"{pid}: separator not found in the rendered prompt")

        before = [i for i, (start, _end) in enumerate(offsets) if start < separator_start]
        positions = {"pre_question": before[-1], "final": len(ids) - 1}
        return TokenizedPrompt(pid=pid, input_ids=ids, positions=positions)

    def _check_matches_chat_template(self, messages: list[dict], ids: list[int]) -> None:
        """Guard: tokenizing the rendered text must give the same IDs as the chat template."""
        expected = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True
        )["input_ids"]
        if list(expected) != list(ids):
            raise ValueError("rendered-text tokenization differs from apply_chat_template")

    def describe(self, prompt: TokenizedPrompt, window: int = 6) -> dict[str, str]:
        """Text around each position, for eyeballing: '... [TOKEN] ...'."""
        out = {}
        for name, pos in prompt.positions.items():
            left = self.tokenizer.decode(prompt.input_ids[max(0, pos - window) : pos])
            here = self.tokenizer.decode(prompt.input_ids[pos : pos + 1])
            right = self.tokenizer.decode(prompt.input_ids[pos + 1 : pos + 1 + window])
            out[name] = f"...{left}[{here}]{right}..."
        return out
