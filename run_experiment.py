import argparse
import json
import logging
import os
import subprocess
import time
from threading import Thread

import torch
from transformers import TextIteratorStreamer

from backend import load_model_and_tokenizer
from config import MAX_NEW_TOKENS, METHODS, MODELS, N_REPS, N_WARMUP, resolve_model_path
from manifest import write_manifest
from results import ExperimentResult, ResultStore

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
parser.add_argument("--method", default="fp16", choices=METHODS)
parser.add_argument("--run", type=int, default=1)
args = parser.parse_args()

MODEL_KEY = args.model
METHOD = args.method
RUN = args.run
MODEL_ID = resolve_model_path(MODEL_KEY, METHOD)

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/run.log"),
    ],
)
logger = logging.getLogger(__name__)

logger.info("Config: model=%s, method=%s, run=%d, n_warmup=%d, n_reps=%d, max_new_tokens=%d",
            MODEL_ID, METHOD, RUN, N_WARMUP, N_REPS, MAX_NEW_TOKENS)

manifest_path = f"manifests/{METHOD}_{MODEL_KEY}_run{RUN}.json"
write_manifest(
    manifest_path,
    model_key=MODEL_KEY,
    method=METHOD,
    run=RUN,
    hyperparameters={
        "n_warmup": N_WARMUP,
        "n_reps": N_REPS,
        "max_new_tokens": MAX_NEW_TOKENS,
    },
)
logger.info("Wrote manifest to %s", manifest_path)


def get_gpu_memory_used_gb():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    )
    return int(output.decode().strip().split("\n")[0]) / 1000


store = ResultStore()

logger.info("Loading model...")
model, tokenizer = load_model_and_tokenizer(MODEL_ID, METHOD)

peak_vram_load_gb = get_gpu_memory_used_gb()
logger.info("Peak VRAM (load): %.2f GB", peak_vram_load_gb)

with open("data/latency_prompts.txt") as f:
    prompts = [line.strip() for line in f if line.strip()]
logger.info("Loaded %d prompts from data/latency_prompts.txt", len(prompts))


def generate_with_timing(inputs):
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(**inputs, max_new_tokens=MAX_NEW_TOKENS, streamer=streamer)
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    t0 = time.time()
    ttft = None
    n_chunks = 0
    for _ in streamer:
        if ttft is None:
            ttft = time.time() - t0
        n_chunks += 1
    total_time = time.time() - t0
    thread.join()

    steady_state_time = total_time - ttft if ttft else total_time
    tokens_per_second = (
        (n_chunks - 1) / steady_state_time if n_chunks > 1 and steady_state_time > 0 else None
    )
    return total_time, ttft, tokens_per_second


for i, prompt in enumerate(prompts):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n_prompt_tokens = inputs["input_ids"].shape[1]
    logger.info("Prompt %d (%d input tokens): warm-up...", i, n_prompt_tokens)

    for _ in range(N_WARMUP):
        model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

    logger.info("Prompt %d: measuring %d repetitions...", i, N_REPS)
    for rep in range(N_REPS):
        latency_s, ttft_s, tokens_per_second = generate_with_timing(inputs)
        logger.info(
            "Prompt %d, rep %d: latency=%.1f ms, ttft=%.1f ms, tokens/s=%s",
            i, rep, latency_s * 1000, ttft_s * 1000 if ttft_s else 0,
            f"{tokens_per_second:.1f}" if tokens_per_second else "n/a",
        )
        store.add(ExperimentResult(
            model_id=MODEL_ID,
            method=METHOD,
            run=RUN,
            peak_vram_load_gb=peak_vram_load_gb,
            prompt_id=i,
            n_prompt_tokens=n_prompt_tokens,
            max_new_tokens=MAX_NEW_TOKENS,
            repetition=rep,
            latency_ms=latency_s * 1000,
            ttft_ms=ttft_s * 1000 if ttft_s else None,
            tokens_per_second=tokens_per_second,
        ))

    peak_vram_gen_gb = get_gpu_memory_used_gb()
    logger.info("Prompt %d: peak VRAM (generation)=%.2f GB", i, peak_vram_gen_gb)

    for r in store.results[-N_REPS:]:
        r.peak_vram_gen_gb = peak_vram_gen_gb


def compute_perplexity(text, window_size=1024, stride=512):
    encodings = tokenizer(text, return_tensors="pt")
    seq_len = encodings.input_ids.size(1)

    nlls = []
    prev_end_loc = 0
    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + window_size, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            loss = model(input_ids, labels=target_ids).loss
        nlls.append(loss)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return torch.exp(torch.stack(nlls).mean()).item()


with open("data/eval_corpus.txt") as f:
    eval_text = f.read()

logger.info("Computing perplexity over eval corpus (%d chars)...", len(eval_text))
perplexity = compute_perplexity(eval_text)
logger.info("Perplexity: %.2f", perplexity)

store.add(ExperimentResult(
    model_id=MODEL_ID,
    method=METHOD,
    run=RUN,
    peak_vram_load_gb=peak_vram_load_gb,
    perplexity=perplexity,
))

LETTERS = ["A", "B", "C", "D"]
LETTER_IDS = [tokenizer(" " + letter, add_special_tokens=False).input_ids[0] for letter in LETTERS]


def format_mmlu_question(item, include_answer):
    prompt = item["question"] + "\n"
    for letter, choice in zip(LETTERS, item["choices"]):
        prompt += f"{letter}. {choice}\n"
    prompt += "Answer:"
    if include_answer:
        prompt += f" {LETTERS[item['answer']]}\n\n"
    return prompt


def build_mmlu_context(item):
    header = (
        f"The following are multiple choice questions (with answers) about "
        f"{item['subject'].replace('_', ' ')}.\n\n"
    )
    shots = "".join(format_mmlu_question(ex, include_answer=True) for ex in item["few_shot"])
    question = format_mmlu_question(item, include_answer=False)
    return header + shots + question


def score_mmlu_letters(context_ids):
    with torch.no_grad():
        logits = model(context_ids).logits
    log_probs = torch.log_softmax(logits[0, -1], dim=-1)
    return [log_probs[letter_id].item() for letter_id in LETTER_IDS]


with open("data/mmlu_subset.jsonl") as f:
    mmlu_items = [json.loads(line) for line in f]
logger.info("Loaded %d MMLU questions from data/mmlu_subset.jsonl", len(mmlu_items))

correct = 0
for item in mmlu_items:
    context = build_mmlu_context(item)
    context_ids = tokenizer(context, return_tensors="pt").input_ids.to(model.device)
    scores = score_mmlu_letters(context_ids)
    predicted_idx = scores.index(max(scores))
    correct += int(predicted_idx == item["answer"])

downstream_accuracy = correct / len(mmlu_items)
logger.info("MMLU accuracy: %.1f%% (%d/%d)", downstream_accuracy * 100, correct, len(mmlu_items))

store.add(ExperimentResult(
    model_id=MODEL_ID,
    method=METHOD,
    run=RUN,
    peak_vram_load_gb=peak_vram_load_gb,
    downstream_accuracy=downstream_accuracy,
))

csv_path = f"results/{METHOD}_{MODEL_KEY}_run{RUN}.csv"
store.to_csv(csv_path)
logger.info("Saved %d results to %s", len(store.results), csv_path)
