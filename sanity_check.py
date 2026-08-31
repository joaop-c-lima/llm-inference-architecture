import argparse

from backend import load_model_and_tokenizer
from config import METHODS, MODELS, resolve_model_path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
parser.add_argument("--method", default="fp16", choices=METHODS)
args = parser.parse_args()

model_path = resolve_model_path(args.model, args.method)
print(f"Loading {model_path} ({args.method})...")
model, tokenizer = load_model_and_tokenizer(model_path, args.method)

with open("data/latency_prompts.txt") as f:
    prompts = [line.strip() for line in f if line.strip()][:4]

for i, prompt in enumerate(prompts):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(**inputs, max_new_tokens=100)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    print(f"\n=== Prompt {i} ===")
    print(f"Input: {prompt}")
    print(f"Output: {text}")
