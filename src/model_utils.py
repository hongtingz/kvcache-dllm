"""
Model utilities for LLaDA-8B-Instruct loading.
"""

from pathlib import Path
import sys
import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
LLADA_PATH = REPO_ROOT / "third_party" / "Fast-dLLM" / "v1" / "llada"
if str(LLADA_PATH) not in sys.path:
    sys.path.insert(0, str(LLADA_PATH))


def load_llada_model_and_tokenizer(
    model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
    device: str = "cuda",
    torch_dtype=torch.bfloat16,
):
    """
    Load LLaDA-8B-Instruct model and tokenizer on target device using
    Fast-dLLM's native LLaDAModelLM under transformers==4.49.0.
    """
    from model.modeling_llada import LLaDAModelLM

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = (
        LLaDAModelLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch_dtype
        )
        .to(device)
        .eval()
    )
    return model, tokenizer
