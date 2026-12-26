"""Load the model in TransformerLens and extract residual-stream activations at named positions."""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

from twin_interp.config import ModelSpec
from twin_interp.interp.positions import TokenizedPrompt

from transformer_lens.loading_from_pretrained import (
    get_pretrained_model_config,
    get_pretrained_state_dict,
)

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
        """Load the model with unmodified weights and the simulator's context length.

        Built in explicit steps because from_pretrained_no_processing ignored n_ctx
        (D33). All weight processing is off, matching vLLM / Hugging Face.
        """
        torch.set_grad_enabled(False)
        dtype = DTYPES[spec.dtype]
        cfg = get_pretrained_model_config(
            spec.tl_name, n_ctx=spec.max_context, dtype=dtype, device=device, fold_ln=False
        )
        model = HookedTransformer(cfg)
        state_dict = get_pretrained_state_dict(spec.tl_name, cfg, dtype=dtype)
        model.load_and_process_state_dict(
            state_dict,
            fold_ln=False,
            center_writing_weights=False,
            center_unembed=False,
            fold_value_biases=False,
            refactor_factored_attn_matrices=False,
        )
        if model.cfg.n_ctx != spec.max_context:
            raise RuntimeError(f"loaded n_ctx={model.cfg.n_ctx}, expected {spec.max_context}")
        return model
