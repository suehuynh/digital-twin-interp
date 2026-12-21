"""Load raw inputs: persona text per participant, survey rows per study."""

from __future__ import annotations

from pathlib import Path
import warnings
from datasets import load_dataset

from twin_interp.config import PersonaConfig


class PersonaLoader:
    """Return persona text for a participant, for the configured variant.

    Reads one text file per participant from persona.text_dir, named by
    persona.file_pattern. Missing files raise an error; they never return "".
    """

    def __init__(self, config: PersonaConfig) -> None:
        self.text_dir = config.text_dir
        self.variant = config.variant
        self.file_pattern = config.file_pattern

    def path_for(self, pid: str) -> Path:
        """Return the expected file path for one participant."""
        filename = self.file_pattern.format(
            pid=pid
        )  # "pid_{pid}_full_persona.txt" -> "pid_1_full_persona.txt"
        return self.text_dir / filename  # Path / str -> Path

    def load(self, pid: str) -> str:
        """Return the persona text for one participant ("" for the empty variant)."""
        if self.variant == "empty":
            return ""
        if self.variant == "demographics":
            raise NotImplementedError("variant 'demographics' not built yet")

        path = self.path_for(pid)
        
        if self.variant == "demographics":
            raise NotImplementedError(f"variant '{self.variant}' not built yet")
        elif self.variant == "empty":
            return ""
        else:
            if not path.exists():
                raise FileNotFoundError(f"No persona for {pid} at {path}")
            else:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
        return text


class SurveyLoader:
    """Return survey rows (questions + human answers) for one study.

    Source: the Twin-2K-500 Mega-Study dataset on Hugging Face, one split
    per study. Each row has PID, survey_text, survey_json_with_human_response.
    If n_participants exceeds the split size, all rows are returned with a
    warning. An unknown study name raises ValueError.
    """

    def __init__(self, dataset_id: str) -> None:
        self.dataset_id = dataset_id

    def load(self, study: str, n_participants: int) -> list[dict]:
        """Return rows for one study; n_participants = -1 means all rows."""
        try:
            dataset = load_dataset(self.dataset_id, split=study)
        except ValueError as err:
            raise ValueError(
                f"Study '{study}' not found in {self.dataset_id}. "
                f"Check the `studies` list in your run config."
            ) from err

        total = len(dataset)
        if n_participants == -1:
            n_rows = total
        else:
            if n_participants > total:
                warnings.warn(
                    f"Requested {n_participants} participants but '{study}' has {total}; "
                    f"using all {total}.",
                    stacklevel=2,
                )
            n_rows = min(total, n_participants)

        return dataset.select(range(n_rows)).to_list()
