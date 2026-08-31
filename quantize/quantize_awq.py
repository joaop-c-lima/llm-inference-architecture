import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

from config import MODELS, resolve_model_path

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
args = parser.parse_args()

model_id = MODELS[args.model]
output_path = resolve_model_path(args.model, "awq")

quant_config = {
    "zero_point": True,
    "q_group_size": 128,
    "w_bit": 4,
    "version": "GEMM",
}

with open("data/calibration_prompts.txt") as f:
    calib_data = [line.strip() for line in f if line.strip()]

print(f"Loading {model_id}...")
model = AutoAWQForCausalLM.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)

print(f"Quantizing with {len(calib_data)} calibration prompts...")
model.quantize(
    tokenizer,
    quant_config=quant_config,
    calib_data=calib_data,
    max_calib_seq_len=128,
)

model.save_quantized(output_path)
tokenizer.save_pretrained(output_path)
print(f"Saved AWQ checkpoint to {output_path}")
