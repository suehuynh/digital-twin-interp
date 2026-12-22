"""Load the model in TransformerLens and extract residual-stream activations at named positions."""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from twin_interp.config import ModelSpec
from twin_interp.interp.positions import TokenizedPrompt

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def load_hooked_model(spec: ModelSpec, device: str = "cuda") -> HookedTransformer:
    """Load the model with unmodified weights (matches vLLM / Hugging Face; checked in D33)."""
    torch.set_grad_enabled(False)
    return HookedTransformer.from_pretrained_no_processing(
        spec.tl_name, dtype=DTYPES[spec.dtype], device=device
    )


class ActivationExtractor:
    """Run one prompt and keep the residual stream after every layer, at named positions only.

    Returns a tensor of shape [n_layers, n_positions, d_model] on the CPU, in the
    order of `position_names`. Only `hook_resid_post` is cached, so long prompts fit.
    """

    def __init__(self, model: HookedTransformer, position_names: tuple[str, ...]) -> None:
        self.model = model
        self.position_names = position_names
        self.hook_names = [f"blocks.{i}.hook_resid_post" for i in range(model.cfg.n_layers)]

    def extract(self, prompt: TokenizedPrompt) -> torch.Tensor:
        tokens = torch.tensor([prompt.input_ids], device=self.model.cfg.device)
        _, cache = self.model.run_with_cache(tokens, names_filter=lambda n: n in self.hook_names)
        index = [prompt.positions[name] for name in self.position_names]
        layers = [cache[name][0, index, :] for name in self.hook_names]  # each [n_pos, d]
        return torch.stack(layers).to("cpu")  # [layers, n_pos, d]

    def load_hooked_model(spec: ModelSpec, device: str = "cuda") -> HookedTransformer:
        """Load the model with unmodified weights and the same context length as the simulator."""
        torch.set_grad_enabled(False)
        return HookedTransformer.from_pretrained_no_processing(
            spec.tl_name, dtype=DTYPES[spec.dtype], device=device, n_ctx=spec.max_context
        )
