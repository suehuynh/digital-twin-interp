"""Extract activations for one participant and report positions, memory and time."""

from dotenv import load_dotenv

load_dotenv()  # before Hugging Face imports

import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from twin_interp.config import InterpConfig  # noqa: E402
from twin_interp.data.loaders import PersonaLoader, SurveyLoader  # noqa: E402
from twin_interp.data.prompt_builder import PromptBuilder  # noqa: E402
from twin_interp.interp.extractor import ActivationExtractor, load_hooked_model  # noqa: E402
from twin_interp.interp.positions import PromptTokenizer  # noqa: E402

icfg = InterpConfig.from_yaml(sys.argv[1])
cfg = icfg.experiment()
model = load_hooked_model(cfg.model)

builder = PromptBuilder(
    cfg.run.system_instruction, cfg.run.persona, model.tokenizer, cfg.max_prompt_tokens
)
row = SurveyLoader(cfg.run.dataset_id).load(icfg.study, 1)[0]
messages = builder.build(
    row["PID"], PersonaLoader(cfg.run.persona).load(row["PID"]), row["survey_text"]
)

prompt = PromptTokenizer(model.tokenizer, cfg.run.persona.separator).tokenize(row["PID"], messages)
print(f"{row['PID']}: {len(prompt.input_ids)} tokens, positions {prompt.positions}")
for name, context in (
    PromptTokenizer(model.tokenizer, cfg.run.persona.separator).describe(prompt).items()
):
    print(f"  {name:13} {context!r}")

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
acts = ActivationExtractor(model, tuple(icfg.positions)).extract(prompt)
print(
    f"activations {tuple(acts.shape)}  time {time.perf_counter() - start:.2f}s  "
    f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB"
)
