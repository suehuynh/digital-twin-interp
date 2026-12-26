"""Build an activation dataset for one InterpConfig (resumable).

Usage (from the repo root, on a GPU node):
    python scripts/extract_activations.py configs/interp/qi_summary.yaml
Rerun the same command after a timeout: finished chunks are skipped.
"""

from dotenv import load_dotenv

load_dotenv()  # before Hugging Face imports

import sys  # noqa: E402

from twin_interp.config import InterpConfig  # noqa: E402
from twin_interp.data.loaders import PersonaLoader, SurveyLoader  # noqa: E402
from twin_interp.data.prompt_builder import PromptBuilder  # noqa: E402
from twin_interp.interp.dataset import ActivationDatasetBuilder  # noqa: E402
from twin_interp.interp.extractor import ActivationExtractor, load_hooked_model  # noqa: E402
from twin_interp.interp.positions import PromptTokenizer  # noqa: E402


def main() -> None:
    icfg = InterpConfig.from_yaml(sys.argv[1])
    cfg = icfg.experiment()

    model = load_hooked_model(cfg.model)
    persona_loader = PersonaLoader(cfg.run.persona)
    builder = PromptBuilder(
        cfg.run.system_instruction, cfg.run.persona, model.tokenizer, cfg.max_prompt_tokens
    )
    tokenizer = PromptTokenizer(model.tokenizer, cfg.run.persona.separator)
    extractor = ActivationExtractor(model, tuple(icfg.positions))

    def build_prompt(row: dict):
        messages = builder.build(row["PID"], persona_loader.load(row["PID"]), row["survey_text"])
        return tokenizer.tokenize(row["PID"], messages)

    rows = SurveyLoader(cfg.run.dataset_id).load(icfg.study, icfg.n_participants)
    settings = {
        "interp_config": icfg.model_dump(mode="json"),
        "experiment_config_hash": cfg.config_hash(),
        "model": cfg.model.tl_name,
        "persona_variant": cfg.run.persona.variant,
        "study": icfg.study,
        "positions": list(icfg.positions),
        "hook": "hook_resid_post",
        "n_layers": model.cfg.n_layers,
        "n_ctx": model.cfg.n_ctx,
    }
    out = ActivationDatasetBuilder(
        icfg.output_dir, rows, build_prompt, extractor.extract, settings, icfg.chunk_size
    ).build()
    print(f"done: {out}")


if __name__ == "__main__":
    main()