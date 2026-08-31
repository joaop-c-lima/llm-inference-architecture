import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gptqmodel import GPTQModel, QuantizeConfig
from transformers import AutoTokenizer

from config import MODELS, resolve_model_path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
args = parser.parse_args()

model_id = MODELS[args.model]
output_path = resolve_model_path(args.model, "gptq")

quantize_config = QuantizeConfig(bits=4, group_size=128)

with open("data/calibration_prompts.txt") as f:
    calib_data = [line.strip() for line in f if line.strip()]

print(f"Loading {model_id}...")
model = GPTQModel.load(model_id, quantize_config)
tokenizer = AutoTokenizer.from_pretrained(model_id)

print(f"Quantizing with {len(calib_data)} calibration prompts...")
model.quantize(calib_data, tokenizer=tokenizer)

model.save(output_path)
tokenizer.save_pretrained(output_path)
print(f"Saved GPTQ checkpoint to {output_path}")
