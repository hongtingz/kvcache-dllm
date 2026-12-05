"""
Model utilities for LLaDA-8B-Instruct loading and compatibility patches.
"""

from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))


def patch_llada_model_lm_for_transformers():
    """
    Patch LLaDAModelLM class to maintain compatibility with transformers >= 4.49/5.0.
    In recent transformers versions, PreTrainedModel accesses `all_tied_weights_keys`
    and calls `tie_weights(missing_keys=...)`, which are missing in legacy LLaDAModelLM.
    """
    from model.modeling_llada import LLaDAModelLM

    if not hasattr(LLaDAModelLM, "_tied_weights_keys"):
        LLaDAModelLM._tied_weights_keys = []

    orig_init = LLaDAModelLM.__init__

    def new_init(self, config, model=None, init_params=False):
        orig_init(self, config, model=model, init_params=init_params)
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}

    LLaDAModelLM.__init__ = new_init

    def new_tie_weights(self, *args, **kwargs):
        if hasattr(self.config, "weight_tying") and self.config.weight_tying:
            self.model.transformer.ff_out = self.model.transformer.wte

    LLaDAModelLM.tie_weights = new_tie_weights


def load_llada_model_and_tokenizer(
    model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
    device: str = "cuda",
    torch_dtype=torch.bfloat16,
):
    """
    Load LLaDA-8B-Instruct model and tokenizer safely on target device.
    """
    patch_llada_model_lm_for_transformers()
    from model.modeling_llada import LLaDAModelLM

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = (
        LLaDAModelLM.from_pretrained(
            model_id, trust_remote_code=False, torch_dtype=torch_dtype
        )
        .to(device)
        .eval()
    )
    return model, tokenizer
