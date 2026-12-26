"""End-to-end test of TwinSimulator with a fake model (no GPU, no vLLM).

The fake model echoes each participant's real human answers in the format the
survey asks for, so it gives a valid reply for any study and question type.
The test runs every study listed in the run config, so it grows with the config.
"""

import json

import pytest

from twin_interp.config import ExperimentConfig
from twin_interp.data.response_parser import QuestionMapper
from twin_interp.simulate import TwinSimulator

MODEL_YAML = "configs/models/llama-3.1-8b.yaml"
RUN_YAML = "configs/replication_summary.yaml"
N = 3

STUDIES = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML).run.studies


def human_echo_reply(row: dict) -> str:
    """The participant's own answers, as a twin reply (Q1..Qn in display order)."""
    survey = json.loads(row["survey_json_with_human_response"])
    answerable = [q for q in QuestionMapper._find_questions(survey) if not q.get("is_descriptive")]
    return json.dumps({f"Q{i}": {"Answers": q["Answers"]} for i, q in enumerate(answerable, 1)})


@pytest.mark.parametrize("study", STUDIES)
def test_simulator_end_to_end_with_echo_model(tmp_path, monkeypatch, study):
    cfg = ExperimentConfig.from_yaml(MODEL_YAML, RUN_YAML)
    run = cfg.run.model_copy(update={"n_participants": N, "output_dir": tmp_path, "studies": [study]})
    cfg = cfg.model_copy(update={"run": run})
    sim = TwinSimulator(cfg)

    # Remember which participant each prompt belongs to, so the fake model can echo them.
    replies: list[str] = []
    build_prompts = sim.build_prompts

    def build_and_remember(name):
        rows, prompts = build_prompts(name)
        replies[:] = [human_echo_reply(row) for row in rows]
        return rows, prompts

    def echo_generate(prompts, attempt=0):
        return [{"text": text, "finish_reason": "stop"} for text in replies[: len(prompts)]]

    monkeypatch.setattr(sim, "build_prompts", build_and_remember)
    monkeypatch.setattr(sim, "generate", echo_generate)
    summary = sim.run()[0]

    assert summary["n_written"] == N
    assert summary["n_dropped"] == 0
    assert summary["first_try_success_rate"] == 1.0
    out = sim.study_dir(study)
    for name in ("consolidated_llm_values.csv", "consolidated_llm_labels.csv", "raw_outputs.jsonl"):
        assert (out / name).exists(), name