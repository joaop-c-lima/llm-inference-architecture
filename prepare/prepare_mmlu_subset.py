import json

from datasets import load_dataset

SUBJECTS = [
    "abstract_algebra",
    "anatomy",
    "astronomy",
    "computer_security",
    "high_school_mathematics",
]
N_TEST_PER_SUBJECT = 20

rows = []
for subject in SUBJECTS:
    dev = load_dataset("cais/mmlu", subject, split="dev")
    test = load_dataset("cais/mmlu", subject, split="test")

    few_shot = [dev[i] for i in range(len(dev))]
    for i in range(min(N_TEST_PER_SUBJECT, len(test))):
        item = test[i]
        rows.append({
            "subject": subject,
            "question": item["question"],
            "choices": item["choices"],
            "answer": item["answer"],
            "few_shot": few_shot,
        })

with open("data/mmlu_subset.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")

print(f"Saved {len(rows)} questions ({len(SUBJECTS)} subjects x {N_TEST_PER_SUBJECT}) to data/mmlu_subset.jsonl")
