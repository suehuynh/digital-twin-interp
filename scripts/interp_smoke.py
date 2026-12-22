"""Smoke test for interp: load Llama-3.1-8B-Instruct in TransformerLens and check it is faithful.

Checks, in order:
1. The model loads and caches residual-stream activations with the expected shape.
2. Top next-token predictions for a bare-text prompt.
3. A chat-formatted prompt (how the twins are prompted) gives a sensible answer.
4. TransformerLens logits match the original Hugging Face model on the same tokens.
"""

from dotenv import load_dotenv

load_dotenv()

import gc
import torch
from transformer_lens import HookedTransformer
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)  # inference only: no gradient graphs holding memory

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
PROMPT = "The capital of France is"

# ---------- 1. Load and cache ----------
model = HookedTransformer.from_pretrained_no_processing(MODEL, dtype=torch.bfloat16, device="cuda")
print("layers, width:", model.cfg.n_layers, model.cfg.d_model)

tokens = model.to_tokens(PROMPT)
logits, cache = model.run_with_cache(
    tokens, names_filter=lambda name: name.endswith("hook_resid_post")
)
print("cache shape, layer 15:", tuple(cache["blocks.15.hook_resid_post"].shape))

# ---------- 2. Top predictions ----------
probs = logits[0, -1].float().softmax(-1)
top = probs.topk(5)
print("top-5:", [(model.to_string(i), round(p.item(), 3)) for p, i in zip(top.values, top.indices)])
print("P(' Paris') =", round(probs[model.to_single_token(" Paris")].item(), 3))

# ---------- 3. Chat-formatted prompt ----------
encoded = model.tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
chat_tokens = encoded["input_ids"].to("cuda")
out_tokens = model.generate(chat_tokens, max_new_tokens=5, do_sample=False, verbose=False)
new_tokens = out_tokens[0, chat_tokens.shape[1] :]
print("chat answer:", repr(model.tokenizer.decode(new_tokens, skip_special_tokens=True)))


tl_logits = logits.float().cpu()
tokens_cpu = tokens.cpu()
del model, cache, logits, probs, top
gc.collect()
torch.cuda.empty_cache()

# ---------- 4. Compare against Hugging Face ----------
hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
with torch.no_grad():
    hf_logits = hf(tokens_cpu.to("cuda")).logits.float().cpu()

diff = (tl_logits - hf_logits).abs().max().item()
same_top = tl_logits[0, -1].argmax().item() == hf_logits[0, -1].argmax().item()
print(f"max |TL - HF| logit difference: {diff:.3f}")
print("same top token:", same_top)
