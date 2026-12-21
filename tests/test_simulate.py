"""End-to-end test of TwinSimulator with a fake model (no GPU, no vLLM)."""

import json

from twin_interp.config import ExperimentConfig
from twin_interp.simulate import TwinSimulator

MODEL_YAML = "configs/models/llama-3.1-8b.yaml"
RUN_YAML = "configs/replication_summary.yaml"


def fake_generate(prompts, attempt=0):
    """Pretend model: a valid reply for every prompt, with Q1 as a bare number."""
    reply = {f"Q{i}": {"Answers": {"SelectedByPosition": 1}} for i in range(1, 6)}
    return [{"text": json.dumps(reply), "finish_reason": "stop"} for _ in prompts]


def test_simulator_end_to_end_with_fake_model(tmp_path, monkeypatch):
    cfg = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)
    run = cfg.run.model_copy(update={"n_participants": 3, "output_dir": tmp_path})
    cfg = cfg.model_copy(update={"run": run})

    sim = TwinSimulator(cfg)
    monkeypatch.setattr(sim, "generate", fake_generate)
    summary = sim.run()[0]

    assert summary["n_written"] == 3
    assert summary["n_dropped"] == 0
    assert (sim.study_dir("privacy") / "consolidated_llm_values.csv").exists()
