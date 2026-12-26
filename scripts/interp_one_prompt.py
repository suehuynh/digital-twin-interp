"""Extract activations for one participant and report positions, memory and time."""

from dotenv import load_dotenv

load_dotenv()  # before Hugging Face imports

import sys  
import time  

import torch  

from twin_interp.config import InterpConfig  
from twin_interp.data.loaders import PersonaLoader, SurveyLoader  
from twin_interp.data.prompt_builder import PromptBuilder  
from twin_interp.interp.extractor import ActivationExtractor, load_hooked_model  
from twin_interp.interp.positions import PromptTokenizer  
import gc  

from transformers import AutoModelForCausalLM  


icfg = InterpConfig.from_yaml(sys.argv[1])
cfg = icfg.experiment()
model = load_hooked_model(cfg.model)
print("context length:", model.cfg.n_ctx)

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

tokens = torch.tensor([prompt.input_ids], device="cuda")
tl_last = model(tokens)[0, -1].float().cpu()
del model
gc.collect()
torch.cuda.empty_cache()

hf = AutoModelForCausalLM.from_pretrained(cfg.model.hf_id, torch_dtype=torch.bfloat16).to("cuda")
hf_last = hf(tokens).logits[0, -1].float().cpu()
print(f"long prompt: max |TL - HF| logit diff {(tl_last - hf_last).abs().max().item():.3f}, "
      f"same top token {tl_last.argmax().item() == hf_last.argmax().item()}")