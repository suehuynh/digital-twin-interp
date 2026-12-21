from __future__ import annotations

from transformers import PreTrainedTokenizerBase

from twin_interp.config import PersonaConfig


class PromptBuilder:
    """Build the chat prompt for one participant and one survey.

    Format: a system message with the system instruction, then a user message
    of header + persona text + separator + survey text. The header, separator
    and system instruction match the authors' configs; the exact joining is a
    reconstruction, since their prompt-building script is not public.
    Validation: prompts longer than max_prompt_tokens raise ValueError.
    """

    def __init__(
        self,
        system_instruction: str,
        persona: PersonaConfig,
        tokenizer: PreTrainedTokenizerBase,
        max_prompt_tokens: int,
    ) -> None:
        self.system_instruction = system_instruction
        self.persona = persona
        self.tokenizer = tokenizer
        self.max_prompt_tokens = max_prompt_tokens

    def build_messages(self, persona_text: str, survey_text: str) -> list[dict]:
        """Return chat messages: system instruction, then persona + question.

        With an empty persona (variant "empty"), the persona block is left out
        and the user message is separator + survey text (see DECISIONS D24).
        """
        if persona_text.strip():
            user_content = (
                self.persona.header + persona_text + "\n" + self.persona.separator + survey_text
            )
        else:
            user_content = self.persona.separator + survey_text
        return [
            {"role": "system", "content": self.system_instruction},
            {"role": "user", "content": user_content},
        ]

    def count_tokens(self, messages) -> int:
        """Return the prompt length in tokens, as the model will see it.

        Applies the model's chat template and adds the assistant turn marker,
        matching what vLLM sends at generation time.
        """
        prompt_tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        return len(prompt_tokens)

    def build(self, pid: str, persona_text: str, survey_text: str) -> list[dict]:
        """Return chat messages for one participant, checked against the token limit.

        Raises ValueError naming the pid if the prompt exceeds max_prompt_tokens.
        """
        messages = self.build_messages(persona_text, survey_text)
        n_tokens = self.count_tokens(messages)
        if n_tokens > self.max_prompt_tokens:
            raise ValueError(
                f"{pid}: prompt has {n_tokens} tokens, limit is {self.max_prompt_tokens}"
            )
        return messages
