import argparse
from threading import Thread

import torch
from transformers import TextIteratorStreamer

from backend import load_model_and_tokenizer
from config import METHODS, MODELS, resolve_model_path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
parser.add_argument("--method", default="fp16", choices=METHODS)
parser.add_argument("--max-vram-gb", type=float, default=None)
parser.add_argument("--max-new-tokens", type=int, default=300)
args = parser.parse_args()

if args.max_vram_gb is not None:
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    fraction = args.max_vram_gb / total_gb
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    print(f"Limitando VRAM visível a {args.max_vram_gb}GB (fração {fraction:.3f} de {total_gb:.1f}GB totais)")

model_path = resolve_model_path(args.model, args.method)
print(f"Loading {model_path} ({args.method})...")
model, tokenizer = load_model_and_tokenizer(model_path, args.method)
print(f"Pronto. Método: {args.method}. Digite 'sair' para encerrar.\n")

history = ""
while True:
    user_msg = input("Você: ")
    if user_msg.strip().lower() in ("sair", "exit", "quit"):
        break

    history += f"<|im_start|>user\n{user_msg}<|im_end|>\n"
    prompt = (
        "<|im_start|>system\nVocê é um assistente útil.<|im_end|>\n"
        f"{history}<|im_start|>assistant\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(**inputs, max_new_tokens=args.max_new_tokens, streamer=streamer)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    print("Modelo: ", end="", flush=True)
    response = ""
    for chunk in streamer:
        print(chunk, end="", flush=True)
        response += chunk
    print("\n")
    thread.join()

    history += f"{response}<|im_end|>\n"
