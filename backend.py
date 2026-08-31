import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AwqConfig, BitsAndBytesConfig, GPTQConfig

from config import BNB_NF4_CONFIG, GGUF_N_CTX


def load_model_and_tokenizer(model_path, method):
    if method == "gguf_q4_k_m":
        return _load_gguf(model_path)

    if method == "fp16":
        quantization_config = None
    elif method == "bnb_nf4":
        quantization_config = BitsAndBytesConfig(**BNB_NF4_CONFIG)
    elif method == "awq":
        quantization_config = AwqConfig(backend="torch_awq")
    elif method == "gptq":
        quantization_config = GPTQConfig(bits=4, backend="gptq_torch")
    else:
        raise ValueError(f"Unknown method: {method}")

    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="cuda", quantization_config=quantization_config
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return model, tokenizer


def _load_gguf(model_path):
    from llama_cpp import Llama

    llama = Llama(
        model_path,
        n_gpu_layers=-1,
        n_ctx=GGUF_N_CTX,
        logits_all=True,
        verbose=False,
    )
    return _GGUFModelAdapter(llama), _GGUFTokenizerAdapter(llama)


class _GGUFBatchEncoding(dict):
    def __init__(self, ids):
        input_ids = torch.tensor([ids])
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids

    def to(self, device):
        return self


class _GGUFTokenizerAdapter:
    def __init__(self, llama):
        self._llama = llama

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = self._llama.tokenize(text.encode("utf-8"), add_bos=add_special_tokens)
        return _GGUFBatchEncoding(ids)

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return self._llama.detokenize(ids, special=not skip_special_tokens).decode(
            "utf-8", errors="ignore"
        )


class _GGUFOutput:
    def __init__(self, logits, loss=None):
        self.logits = logits
        self.loss = loss


class _GGUFModelAdapter:
    def __init__(self, llama):
        self._llama = llama
        self.device = "cpu"

    def generate(self, input_ids, max_new_tokens=100, streamer=None, **kwargs):
        prompt_tokens = input_ids[0].tolist()

        if streamer is not None:
            streamer.put(torch.tensor([prompt_tokens]))

        generated = []
        for token_id in self._llama.generate(prompt_tokens, top_k=1, temp=0.0):
            generated.append(token_id)
            if streamer is not None:
                streamer.put(torch.tensor([[token_id]]))
            if len(generated) >= max_new_tokens or token_id == self._llama.token_eos():
                break

        if streamer is not None:
            streamer.end()

        return torch.tensor([prompt_tokens + generated])

    def __call__(self, input_ids, labels=None):
        tokens = input_ids[0].tolist()
        self._llama.reset()
        self._llama.eval(tokens)
        logits = torch.from_numpy(self._llama._scores.copy()).unsqueeze(0)

        loss = None
        if labels is not None:
            shift_logits = logits[0, :-1, :]
            shift_labels = labels[0, 1:]
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        return _GGUFOutput(logits=logits, loss=loss)
