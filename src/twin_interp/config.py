"""Typed, validated configs loaded from YAML.

Every run is defined by two files: a model spec (configs/models/<name>.yaml)
and a run config (configs/<run>.yaml). Invalid or unknown keys fail at load
time, before any GPU time is spent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import json
import hashlib

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Shared base: reject unknown keys, forbid mutation after loading."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(StrictModel):
    """Settings for one LLM, loaded from configs/models/<name>.yaml.

    Validation: max_context > 0, tensor_parallel >= 1, dtype is one of the
    supported precisions. Unknown keys raise an error.
    """

    hf_id: str
    tl_name: str
    max_context: int = Field(gt=0)
    dtype: Literal["bfloat16", "float16"]
    tensor_parallel: int = Field(default=1, ge=1)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelSpec:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)


PersonaVariant = Literal["full", "summary", "demographics", "empty"]


class PersonaConfig(StrictModel):
    """How the persona block of the prompt is built, read from `persona:`.

    Validation: variant is one of full, summary, demographics, empty.
    text_dir holds one persona text file per participant, written by the
    authors' download_dataset.py.
    """

    variant: PersonaVariant
    header: str
    separator: str
    text_dir: Path | None = None
    file_pattern: str | None = None

    @model_validator(mode="after")
    def check_files_given(self) -> PersonaConfig:
        """Every variant except 'empty' must say where its persona files are."""
        if self.variant != "empty" and (self.text_dir is None or self.file_pattern is None):
            raise ValueError(f"persona variant '{self.variant}' needs text_dir and file_pattern")
        return self


class GenerationConfig(StrictModel):
    """Sampling settings, read from the `generation:` block of the run config.

    Seed lives here because it controls sampling; a different seed is a
    different draw from the same experiment. Set seed to null for no seed.
    """

    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(gt=0)
    seed: int | None


class RunConfig(StrictModel):
    """One simulation run, loaded from configs/<run>.yaml.

    Holds run-level settings plus the nested persona and generation blocks.
    Validation: n_participants is -1 (all) or a positive count; at least
    one study is listed.
    """

    run_name: str
    studies: list[str] = Field(min_length=1)
    n_participants: int
    system_instruction: str
    reference_spec: str
    output_dir: Path
    persona: PersonaConfig
    generation: GenerationConfig
    dataset_id: str
    reference_dir: Path

    @field_validator("n_participants")
    @classmethod
    def check_n_participants(cls, value: int) -> int:
        if value == -1 or value > 0:
            return value
        raise ValueError("n_participants must be -1 (all) or a positive integer")

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)


class ExperimentConfig(StrictModel):
    """One full experiment: a model spec plus a run config.

    Built from two YAML files via from_yaml(). This is the single object
    passed to the simulator. Validation: generation.max_tokens must be
    smaller than the model's max_context, so the prompt has room to fit.
    """

    model: ModelSpec
    run: RunConfig

    @property
    def max_prompt_tokens(self) -> int:
        """Tokens left for the prompt after reserving room for the output."""
        return self.model.max_context - self.run.generation.max_tokens

    @model_validator(mode="after")
    def check_output_fits_context(self) -> ExperimentConfig:
        """Reject runs whose output budget leaves no room for the prompt."""
        max_tokens = self.run.generation.max_tokens
        max_context = self.model.max_context
        if max_tokens >= max_context:
            raise ValueError(
                f"generation.max_tokens ({max_tokens}) must be smaller than "
                f"max_context ({max_context}) for {self.model.hf_id}. "
                f"Lower max_tokens in the run config or use a longer-context model."
            )
        return self

    @classmethod
    def from_yaml(cls, model_path: str | Path, run_path: str | Path) -> ExperimentConfig:
        """Load and validate a model YAML and a run YAML as one experiment."""
        model = ModelSpec.from_yaml(model_path)
        run = RunConfig.from_yaml(run_path)
        return cls(model=model, run=run)

    def config_hash(self) -> str:
        """Return an 8-character fingerprint of the full config.

        Identical settings give the same hash; any change gives a new one.
        Used in output folder names and W&B tags to trace results to settings.
        """
        config_dict = self.model_dump(mode="json")
        text = json.dumps(config_dict, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:8][:8]


class InterpConfig(StrictModel):
    """One activation-extraction job, loaded from configs/interp/<name>.yaml.

    Reuses a simulation run config (persona variant, system prompt, dataset) so the
    prompts are exactly the ones the twins saw. Validation: positions are known names.
    """

    run_config: Path
    model_config_path: Path
    study: str
    n_participants: int
    positions: list[Literal["pre_question", "final"]] = Field(min_length=1)
    output_dir: Path
    chunk_size: int = Field(default=200, gt=0)

    @classmethod
    def from_yaml(cls, path: str | Path) -> InterpConfig:
        with open(path) as f:
            return cls(**yaml.safe_load(f))

    def experiment(self) -> ExperimentConfig:
        """The simulation config these prompts come from."""
        return ExperimentConfig.from_yaml(self.model_config_path, self.run_config)
