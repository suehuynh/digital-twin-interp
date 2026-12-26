"""Run digital-twin simulations and write results in the authors' scoring format.

Usage:
    python -m twin_interp.simulate \
        --model configs/models/llama-3.1-8b.yaml \
        --run configs/replication_summary.yaml

Per study, writes to <output_dir>/<study>/<run_name>_<hash>_<date>/:
    raw_outputs.jsonl                     final reply per participant, saved before parsing
    consolidated_llm_values.csv           twin answers (Qualtrics layout)
    consolidated_original_answers_values.csv   human answers, copied for the scoring script
    run_summary.json                      config, hash, retry and drop counts
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from datetime import date
from pathlib import Path

from twin_interp.config import ExperimentConfig
from twin_interp.data.loaders import PersonaLoader, SurveyLoader
from twin_interp.data.prompt_builder import PromptBuilder
from twin_interp.data.response_parser import AnswerExtractor, QualtricsWriter, QuestionMapper

HUMAN_FILENAME = "consolidated_original_answers_values.csv"
TWIN_FILENAME = "consolidated_llm_values.csv"
GPU_MEMORY_UTILIZATION = 0.90
MAX_RETRIES = 10


class TwinSimulator:
    """Simulate one experiment: every configured study, every configured participant.

    Only generate() touches vLLM, and the model loads on first use, so the
    simulator can be built and tested on a machine without a GPU. Raw model
    outputs are saved before parsing, so the parser can be rerun without
    new GPU time.

    A reply counts as usable only if it parses and answers every question.
    Unusable replies are regenerated with a new seed, up to MAX_RETRIES times
    (the authors' pipeline also retried). Participants still unusable after
    that are left out of the twin CSV and counted as dropped, because the
    authors' scoring requires a complete answer row.
    """

    def __init__(self, cfg: ExperimentConfig, tokenizer=None) -> None:
        self.cfg = cfg
        self.run_id = f"{cfg.run.run_name}_{cfg.config_hash()}_{date.today().isoformat()}"

        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(cfg.model.hf_id)

        self.persona_loader = PersonaLoader(cfg.run.persona)
        self.survey_loader = SurveyLoader(cfg.run.dataset_id)
        self.prompt_builder = PromptBuilder(
            system_instruction=cfg.run.system_instruction,
            persona=cfg.run.persona,
            tokenizer=tokenizer,
            max_prompt_tokens=cfg.max_prompt_tokens,
        )
        self._llm = None

    # ---------- paths ----------

    def study_dir(self, study: str) -> Path:
        """Return the output folder for one study (name ends in a date for their scoring)."""
        return Path(self.cfg.run.output_dir) / study / self.run_id

    def human_csv_source(self, study: str) -> Path:
        """Return the authors' human CSV for this study (inside the submodule)."""
        return (
            Path(self.cfg.run.reference_dir)
            / study
            / self.cfg.run.reference_spec
            / f"{HUMAN_FILENAME}.gz"
        )

    # ---------- steps ----------

    def build_prompts(self, study: str) -> tuple[list[dict], list[list[dict]]]:
        """Return (rows, chat messages) for the configured participants of one study."""
        rows = self.survey_loader.load(study, self.cfg.run.n_participants)
        prompts = [
            self.prompt_builder.build(
                row["PID"], self.persona_loader.load(row["PID"]), row["survey_text"]
            )
            for row in rows
        ]
        return rows, prompts

    def generate(self, prompts: list[list[dict]], attempt: int = 0) -> list[dict]:
        """Run the model on all prompts; return [{"text": ..., "finish_reason": ...}, ...].

        attempt shifts the sampling seed, so a retry draws a new reply.
        """
        from vllm import LLM, SamplingParams

        model, gen = self.cfg.model, self.cfg.run.generation
        if self._llm is None:
            self._llm = LLM(
                model=model.hf_id,
                dtype=model.dtype,
                tensor_parallel_size=model.tensor_parallel,
                max_model_len=model.max_context,
                enable_prefix_caching=True,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                seed=gen.seed if gen.seed is not None else 0,
            )
        params = SamplingParams(
            temperature=gen.temperature,
            max_tokens=gen.max_tokens,
            seed=None if gen.seed is None else gen.seed + attempt,
        )
        outputs = self._llm.chat(prompts, params, use_tqdm=True)
        return [
            {"text": out.outputs[0].text, "finish_reason": out.outputs[0].finish_reason}
            for out in outputs
        ]

    def parse_one(self, row: dict, text: str, extractor: AnswerExtractor) -> dict | None:
        """Return {import_id: value} if the reply answers every question, else None."""
        answers = extractor.extract(text)
        if answers is None:
            return None
        mapper = QuestionMapper.from_row(row)
        by_import_id = mapper.to_import_ids(answers)
        answered = {key for key in answers if key in self._expected_keys(mapper)}
        if mapper.n_skipped or len(answered) < len(mapper.question_ids):
            return None
        return by_import_id

    @staticmethod
    def _expected_keys(mapper: QuestionMapper) -> set[str]:
        """Return {"Q1", ..., "Qn"} for this participant."""
        return {f"Q{i}" for i in range(1, len(mapper.question_ids) + 1)}

    def generate_with_retries(
        self, rows: list[dict], prompts: list[list[dict]]
    ) -> tuple[list[dict], list[int]]:
        """Generate, then regenerate unusable replies; return (outputs, attempts per row)."""
        outputs = self.generate(prompts, attempt=0)
        attempts = [1] * len(rows)
        for attempt in range(1, MAX_RETRIES + 1):
            probe = AnswerExtractor()
            bad = [
                i
                for i, (row, out) in enumerate(zip(rows, outputs, strict=True))
                if self.parse_one(row, out["text"], probe) is None
            ]
            if not bad:
                break
            print(f"  retry {attempt}/{MAX_RETRIES}: regenerating {len(bad)} replies")
            retried = self.generate([prompts[i] for i in bad], attempt=attempt)
            for i, out in zip(bad, retried, strict=True):
                outputs[i] = out
                attempts[i] += 1
        return outputs, attempts

    def save_raw(
        self, study: str, rows: list[dict], outputs: list[dict], attempts: list[int]
    ) -> Path:
        """Save one JSON line per participant (final reply and attempt count) before parsing."""
        path = self.study_dir(study) / "raw_outputs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row, out, n in zip(rows, outputs, attempts, strict=True):
                f.write(
                    json.dumps({"pid": row["PID"], "study": study, "attempts": n, **out}) + "\n"
                )
        return path

    def parse_and_write(
        self, study: str, rows: list[dict], outputs: list[dict], out_dir: Path | None = None
    ) -> dict:
        """Write usable twin answers, copy the human CSV, and return counts."""
        # 1. Set up
        out_dir = out_dir or self.study_dir(study)
        out_dir.mkdir(parents=True, exist_ok=True)
        extractor = AnswerExtractor()
        writer = QualtricsWriter(self.human_csv_source(study))
        labels_writer = QualtricsWriter(
            self.human_csv_source(study).with_name("consolidated_llm_labels.csv.gz")
        )
        label_extractor = AnswerExtractor()
        dropped = []

        # 2. Parse each participant
        for row, out in zip(rows, outputs, strict=True):
            by_import_id = self.parse_one(row, out["text"], extractor)
            if by_import_id is None:
                dropped.append(row["PID"])
                continue
            try:
                writer.add_participant(row["PID"], by_import_id)
                answers = label_extractor.extract(out["text"])
                labels = QuestionMapper.from_row(row).to_import_ids(answers, as_labels=True)
                labels_writer.add_participant(row["PID"], labels)
            except KeyError as err:
                print(f"  dropping {row['PID']}: {err}")
                dropped.append(row["PID"])

        # 3. Save files
        writer.write(out_dir / TWIN_FILENAME)
        labels_writer.write(out_dir / "consolidated_llm_labels.csv")
        with (
            gzip.open(self.human_csv_source(study), "rb") as src,
            open(out_dir / HUMAN_FILENAME, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)

        # 4. Report
        return {
            "n_participants": len(rows),
            "n_written": len(rows) - len(dropped),
            "n_dropped": len(dropped),
            "dropped_pids": dropped,
            "n_truncated": sum(out["finish_reason"] == "length" for out in outputs),
        }

    def reparse(self, run_dir: Path) -> dict:
        """Re-parse a finished run's raw outputs in place, with no model calls."""
        run_dir = Path(run_dir)
        study = run_dir.parent.name
        records = [
            json.loads(line) for line in open(run_dir / "raw_outputs.jsonl", encoding="utf-8")
        ]
        by_pid = {r["PID"]: r for r in self.survey_loader.load(study, -1)}
        rows = [by_pid[rec["pid"]] for rec in records]

        counts = self.parse_and_write(study, rows, records, out_dir=run_dir)

        summary_path = run_dir / "run_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update(counts)
        summary["reparsed"] = True
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run_study(self, study: str) -> dict:
        """Simulate one study end to end and write its summary."""
        rows, prompts = self.build_prompts(study)
        outputs, attempts = self.generate_with_retries(rows, prompts)
        self.save_raw(study, rows, outputs, attempts)
        counts = self.parse_and_write(study, rows, outputs)

        summary = {
            "study": study,
            "run_id": self.run_id,
            "config_hash": self.cfg.config_hash(),
            **counts,
            "first_try_success_rate": sum(n == 1 for n in attempts) / len(attempts),
            "max_retries": MAX_RETRIES,
            "config": self.cfg.model_dump(mode="json"),
        }
        path = self.study_dir(study) / "run_summary.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run(self) -> list[dict]:
        """Simulate every configured study; return one summary per study."""
        summaries = []
        for study in self.cfg.run.studies:
            summary = self.run_study(study)
            print(
                f"[{study}] written {summary['n_written']}/{summary['n_participants']} "
                f"(dropped {summary['n_dropped']}, "
                f"first-try success {summary['first_try_success_rate']:.1%}, "
                f"truncated {summary['n_truncated']}) -> {self.study_dir(study)}"
            )
            summaries.append(summary)
        return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Run digital-twin simulations.")
    parser.add_argument("--model", required=True, help="Path to configs/models/<model>.yaml")
    parser.add_argument("--run", required=True, help="Path to configs/<run>.yaml")
    parser.add_argument("--reparse", type=Path, help="Re-parse an existing run folder (no GPU)")
    parser.add_argument("--study", help="Run only this study (overrides `studies` in the run config)")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.model, args.run)

    if args.study:
        run = cfg.run.model_copy(update={"studies": [args.study]})
        cfg = cfg.model_copy(update={"run": run})
        
    sim = TwinSimulator(cfg)
    if args.reparse:
        s = sim.reparse(args.reparse)
        print(f"reparsed: written {s['n_written']}/{s['n_participants']}, dropped {s['n_dropped']}")
    else:
        sim.run()


if __name__ == "__main__":
    main()
