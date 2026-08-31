from datasets import load_dataset

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
lines = [line for line in dataset["text"] if line.strip()]

with open("data/eval_corpus.txt", "w") as f:
    f.write("\n".join(lines))

print(f"Saved {len(lines)} non-empty lines to data/eval_corpus.txt")
