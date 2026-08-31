import torch

MODELS = {
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen32b": "Qwen/Qwen2.5-32B-Instruct",
}

METHODS = ["fp16", "bnb_nf4", "awq", "gptq", "gguf_q4_k_m"]

ON_THE_FLY_METHODS = {"fp16", "bnb_nf4"}

BNB_NF4_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": torch.float16,
}

GGUF_N_CTX = 2048

N_WARMUP = 5
N_REPS = 30
MAX_NEW_TOKENS = 100
N_EXECUTIONS = 3


def resolve_model_path(model_key, method):
    if method in ON_THE_FLY_METHODS:
        return MODELS[model_key]
    if method == "gguf_q4_k_m":
        return f"models/{model_key}-q4_k_m.gguf"
    return f"models/{model_key}-{method}"
