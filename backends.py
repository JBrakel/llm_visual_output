"""Model backends for the side-by-side viewer.

Each loader returns a ready-to-use Hugging Face causal LM.
To plug in your own kernels, edit `load_flashvq` (and later `load_baseline`).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "meta-llama/Llama-2-7b-hf"


def load_tokenizer(model_id=MODEL_ID):
    return AutoTokenizer.from_pretrained(model_id)


def _load_hf(model_id, use_4bit):
    kwargs = dict(dtype=torch.float16, device_map="cuda")
    if use_4bit:
        # fp16 Llama-2-7B needs ~13.5 GB; NF4 needs ~3.9 GB, so two copies fit in 12 GB.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs).eval()


def load_baseline(model_id=MODEL_ID, use_4bit=True):
    return _load_hf(model_id, use_4bit)


def load_flashvq(model_id=MODEL_ID, use_4bit=True):
    model = _load_hf(model_id, use_4bit)
    # TODO: swap in FlashVQ kernels here, e.g. replace every nn.Linear in
    # model.model.layers with a module that calls your TileLang VQ-GEMM/GEMV.
    return model
