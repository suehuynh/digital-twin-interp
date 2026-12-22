"""Tests for twin_interp.data.loaders: personas and surveys load and line up."""

from pathlib import Path

import pytest

from twin_interp.config import PersonaConfig, RunConfig
from twin_interp.data.loaders import PersonaLoader, SurveyLoader

# RUN_YAML = Path("configs/replication.yaml")
RUN_YAML = Path("configs/replication_summary.yaml")

STUDY = "privacy"
STUDY_SIZE = 1200


# ---------- fixtures ----------


@pytest.fixture(scope="module")
def run_config() -> RunConfig:
    """The real run config, loaded once for this file."""
    return RunConfig.from_yaml(RUN_YAML)


@pytest.fixture
def persona_loader(run_config) -> PersonaLoader:
    return PersonaLoader(run_config.persona)


@pytest.fixture(scope="module")
def survey_loader(run_config) -> SurveyLoader:
    return SurveyLoader(run_config.dataset_id)


@pytest.fixture(scope="module")
def all_rows(survey_loader) -> list[dict]:
    """Every row of the study, loaded once and shared by several tests."""
    return survey_loader.load(STUDY, -1)


# ---------- PersonaLoader ----------


def test_persona_loads_text(persona_loader):
    text = persona_loader.load("pid_1")
    assert isinstance(text, str)
    assert len(text) > 0


def test_persona_missing_pid_raises(persona_loader):
    with pytest.raises(FileNotFoundError, match="pid_999999"):
        persona_loader.load("pid_999999")


# def test_persona_unbuilt_variant_raises(run_config):
#     data = run_config.persona.model_dump()
#     data["variant"] = "demographics"
#     loader = PersonaLoader(PersonaConfig(**data))
#     with pytest.raises(NotImplementedError):
#         loader.load("pid_1")


def test_persona_empty_variant_returns_empty_text(run_config):
    data = run_config.persona.model_dump()
    data["variant"] = "empty"
    assert PersonaLoader(PersonaConfig(**data)).load("pid_1") == ""


def test_persona_empty_variant_returns_empty_text(run_config):
    data = run_config.persona.model_dump()
    data.update(variant="empty", text_dir=None, file_pattern=None)
    assert PersonaLoader(PersonaConfig(**data)).load("pid_1") == ""


def test_persona_demographics_variant_loads_demographics_text(run_config):
    data = run_config.persona.model_dump()
    data.update(
        variant="demographics",
        text_dir="data/personas_demographics_only_text",
        file_pattern="{pid}_demographics.txt",
    )
    text = PersonaLoader(PersonaConfig(**data)).load("pid_1")
    assert "How old are you?" in text
    assert "Answer:" in text


# ---------- SurveyLoader ----------


def test_survey_returns_n_rows(survey_loader):
    rows = survey_loader.load(STUDY, 5)
    assert len(rows) == 5
    for row in rows:
        assert set(row) == {"PID", "survey_text", "survey_json_with_human_response"}


def test_survey_all_rows(all_rows):
    assert len(all_rows) == STUDY_SIZE


def test_survey_too_many_warns(survey_loader):
    with pytest.warns(UserWarning, match="using all"):
        rows = survey_loader.load(STUDY, STUDY_SIZE + 100)
    assert len(rows) == STUDY_SIZE


def test_survey_unknown_study_raises(survey_loader):
    with pytest.raises(ValueError, match="privacyy"):
        survey_loader.load("privacyy", 5)


# ---------- alignment ----------


def test_every_survey_pid_has_a_persona(all_rows, persona_loader):
    missing = [row["PID"] for row in all_rows if not persona_loader.path_for(row["PID"]).exists()]
    assert missing == [], f"{len(missing)} PIDs have no persona file, e.g. {missing[:5]}"
