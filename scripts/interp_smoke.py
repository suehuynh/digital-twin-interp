"""Load Llama-3.1-8B-Instruct in TransformerLens and cache residual activations for one prompt."""

import torch
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained_no_processing(
    "meta-llama/Llama-3.1-8B-Instruct", dtype=torch.bfloat16, device="cuda"
)
print(model.cfg.n_layers, model.cfg.d_model)

prompt = "The capital of France is"
logits, cache = model.run_with_cache(
    prompt, names_filter=lambda name: name.endswith("hook_resid_post")
)
print(model.to_string(logits[0, -1].argmax()))           # expect " Paris"
print(cache["blocks.15.hook_resid_post"].shape)          # [1, n_tokens, 4096]