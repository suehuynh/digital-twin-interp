"""ActivationDatasetBuilder / ActivationDataset with stand-in parts (no model, no GPU)."""

import json

import pytest
import torch

from twin_interp.interp.dataset import ActivationDataset, ActivationDatasetBuilder

N_LAYERS, N_POS, D = 3, 2, 4
SETTINGS = {"positions": ["pre_question", "final"], "study": "test"}


def make_rows(n: int) -> list[dict]:
    return [{"PID": f"pid_{i}", "survey_text": "Q"} for i in range(1, n + 1)]


def fake_extract(prompt) -> torch.Tensor:
    """Activations filled with the participant number, so we can check order."""
    number = int(prompt.removeprefix("pid_"))
    return torch.full((N_LAYERS, N_POS, D), float(number))


def builder(tmp_path, rows, settings=SETTINGS, extract=fake_extract):
    return ActivationDatasetBuilder(
        tmp_path, rows, build_prompt=lambda row: row["PID"], extract=extract,
        settings=settings, chunk_size=2,
    )


def test_builds_chunks_and_complete_manifest(tmp_path):
    builder(tmp_path, make_rows(5)).build()
    assert sorted(p.name for p in tmp_path.glob("chunk_*.pt")) == [
        "chunk_0000.pt", "chunk_0001.pt", "chunk_0002.pt"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["shape_per_participant"] == [N_LAYERS, N_POS, D]


def test_load_keeps_order_and_selects_positions(tmp_path):
    builder(tmp_path, make_rows(5)).build()
    data = ActivationDataset.load(tmp_path)
    assert data.pids == [f"pid_{i}" for i in range(1, 6)]
    assert data.acts.shape == (5, N_LAYERS, N_POS, D)
    assert data.acts[3, 0, 0, 0].item() == 4.0            # pid_4 in row 3
    assert data.position("final").shape == (5, N_LAYERS, D)


def test_load_selected_layers(tmp_path):
    builder(tmp_path, make_rows(3)).build()
    assert ActivationDataset.load(tmp_path, layers=[0, 2]).acts.shape == (3, 2, N_POS, D)


def test_resume_skips_existing_chunks(tmp_path):
    builder(tmp_path, make_rows(5)).build()
    calls = []

    def counting_extract(prompt):
        calls.append(prompt)
        return fake_extract(prompt)

    (tmp_path / "chunk_0001.pt").unlink()                  # pretend one chunk was lost
    builder(tmp_path, make_rows(5), extract=counting_extract).build()
    assert calls == ["pid_3", "pid_4"]                     # only the missing chunk re-extracted


def test_refuses_to_mix_datasets(tmp_path):
    builder(tmp_path, make_rows(3)).build()
    with pytest.raises(ValueError, match="holds dataset"):
        builder(tmp_path, make_rows(3), settings={**SETTINGS, "study": "other"}).build()


def test_load_refuses_incomplete(tmp_path):
    builder(tmp_path, make_rows(3)).build()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["status"] = "in_progress"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="not complete"):
        ActivationDataset.load(tmp_path)