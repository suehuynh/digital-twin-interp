"""Tests for twin_interp.config: valid configs load, invalid ones fail loudly."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from twin_interp.config import ExperimentConfig, ModelSpec, RunConfig

MODEL_YAML = Path("configs/models/llama-3.1-8b.yaml")
# RUN_YAML = Path("configs/replication.yaml")
RUN_YAML = Path("configs/replication_summary.yaml")


# ---------- helpers & fixtures ----------

def write_yaml(folder: Path, name: str, data: dict) -> Path:
    """Write a dict to a YAML file inside folder and return its path."""
    path = folder / name                      
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True)
    return path



@pytest.fixture
def model_dict() -> dict:
    """A valid model config as a plain dict (fresh copy for every test)."""
    with open(MODEL_YAML) as f:
        return yaml.safe_load(f)


@pytest.fixture
def run_dict() -> dict:
    """A valid run config as a plain dict (fresh copy for every test)."""
    with open(RUN_YAML) as f:
        return yaml.safe_load(f)
    

# ---------- 1. real files load ----------

def test_real_configs_load():
    cfg = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)
    assert cfg.run.generation.max_tokens == 2048, "Incorrect values for max tokens."
    assert cfg.model.hf_id == "meta-llama/Llama-3.1-8B-Instruct", "Incorrect model name."


# ---------- 2. unknown key is rejected ----------

def test_unknown_key_rejected(tmp_path, model_dict):
    model_dict["temprature"] = 0.7          # typo'd key
    path = write_yaml(tmp_path, "model.yaml", model_dict)
    with pytest.raises(ValidationError):
        ModelSpec.from_yaml(path)


# ---------- 3. invalid persona variant ----------

def test_invalid_persona_variant(tmp_path, run_dict):
    run_dict["persona"]["variant"] = "full_persona"
    path = write_yaml(tmp_path, "run.yaml", run_dict)
    with pytest.raises(ValidationError):
        RunConfig.from_yaml(path)


# ---------- 4. n_participants rule ----------

@pytest.mark.parametrize("value", [-1, 5])
def test_n_participants_valid(tmp_path, run_dict, value):
    run_dict["n_participants"] = value
    path = write_yaml(tmp_path, "run.yaml", run_dict)
    cfg = RunConfig.from_yaml(path)
    assert cfg.n_participants == value        


@pytest.mark.parametrize("value", [0, -2])
def test_n_participants_invalid(tmp_path, run_dict, value):
    run_dict["n_participants"] = value
    path = write_yaml(tmp_path, "run.yaml", run_dict)
    with pytest.raises(ValidationError):
        RunConfig.from_yaml(path)


# ---------- 5. max_tokens must fit the context ----------

def test_max_tokens_exceeds_context(tmp_path, model_dict, run_dict):
    run_dict["generation"]["max_tokens"] = model_dict["max_context"]
    model_path = write_yaml(tmp_path, "model.yaml", model_dict)
    run_path = write_yaml(tmp_path, "run.yaml", run_dict)
    with pytest.raises(ValidationError):
        ExperimentConfig.from_yaml(model_path, run_path)


# ---------- 6. hash is stable and sensitive ----------

def test_hash_stable():
    cfg_1 = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)
    cfg_2 = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)    
    assert cfg_1.config_hash() == cfg_2.config_hash()

def test_hash_changes_with_settings(tmp_path, model_dict, run_dict):
    model_path = write_yaml(tmp_path, "model.yaml", model_dict)

    # Original settings (hash 1)
    run_path = write_yaml(tmp_path, "run.yaml", run_dict)
    hash_1 = ExperimentConfig.from_yaml(model_path, run_path).config_hash()

    # Modified settings (hash 2)
    run_dict["generation"]["temperature"] = 0.0
    run_path = write_yaml(tmp_path, "run.yaml", run_dict)
    hash_2 = ExperimentConfig.from_yaml(model_path, run_path).config_hash()

    assert hash_1 != hash_2