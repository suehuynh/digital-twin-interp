"""Tests for twin_interp.data.prompt_builder: message shape, order, length limit."""

from pathlib import Path

import pytest
from transformers import AutoTokenizer

from twin_interp.config import ExperimentConfig
from twin_interp.data.loaders import PersonaLoader, SurveyLoader
from twin_interp.data.prompt_builder import PromptBuilder

MODEL_YAML = Path("configs/models/llama-3.1-8b.yaml")
# RUN_YAML = Path("configs/replication.yaml")
RUN_YAML = Path("configs/replication_summary.yaml")

PERSONA = "Q: Age? A: 34"
QUESTION = "How much do you value privacy online?"


# ---------- fixtures ----------


@pytest.fixture(scope="module")
def cfg() -> ExperimentConfig:
    return ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)


@pytest.fixture(scope="module")
def tokenizer(cfg):
    """The real Llama tokenizer (small download, cached after the first run)."""
    return AutoTokenizer.from_pretrained(cfg.model.hf_id)


def make_builder(cfg, tokenizer, max_prompt_tokens: int) -> PromptBuilder:
    """Build a PromptBuilder with a chosen token limit."""
    return PromptBuilder(
        system_instruction=cfg.run.system_instruction,
        persona=cfg.run.persona,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )


@pytest.fixture
def builder(cfg, tokenizer) -> PromptBuilder:
    return make_builder(cfg, tokenizer, cfg.max_prompt_tokens)


# ---------- 1. message shape ----------


def test_two_messages_system_then_user(builder):
    messages = builder.build_messages(PERSONA, QUESTION)
    assert [m["role"] for m in messages] == ["system", "user"]


# ---------- 2. order inside the user message ----------


def test_user_content_order(builder, cfg):
    content = builder.build_messages(PERSONA, QUESTION)[1]["content"]
    positions = [
        content.index(cfg.run.persona.header),
        content.index(PERSONA),
        content.index(cfg.run.persona.separator),
        content.index(QUESTION),
    ]
    assert positions == sorted(positions)


# ---------- 3. length limit ----------


def test_too_long_raises(cfg, tokenizer):
    tiny = make_builder(cfg, tokenizer, max_prompt_tokens=10)
    with pytest.raises(ValueError, match="pid_test"):
        tiny.build("pid_test", PERSONA, QUESTION)


def test_within_limit_returns_messages(builder):
    messages = builder.build("pid_test", PERSONA, QUESTION)
    assert len(messages) == 2


# ---------- 4. real persona ----------


def test_real_persona_fits(cfg, tokenizer, builder):
    persona_text = PersonaLoader(cfg.run.persona).load("pid_1")
    survey_text = SurveyLoader(cfg.run.dataset_id).load("privacy", 1)[0]["survey_text"]

    n_tokens = builder.count_tokens(builder.build_messages(persona_text, survey_text))
    print(f"\npid_1 privacy prompt: {n_tokens} tokens (limit {cfg.max_prompt_tokens})")

    assert n_tokens <= cfg.max_prompt_tokens


# ---------- 5. empty persona ----------
def test_empty_persona_has_no_header(builder, cfg):
    content = builder.build_messages("", QUESTION)[1]["content"]
    assert cfg.run.persona.header not in content
    assert content == cfg.run.persona.separator + QUESTION


def test_empty_persona_keeps_system_instruction(builder, cfg):
    messages = builder.build_messages("", QUESTION)
    assert messages[0]["content"] == cfg.run.system_instruction
