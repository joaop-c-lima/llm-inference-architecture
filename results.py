import csv
import os
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Optional


@dataclass
class ExperimentResult:
    model_id: str
    method: str
    run: Optional[int] = None
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    peak_vram_load_gb: Optional[float] = None
    peak_vram_gen_gb: Optional[float] = None

    prompt_id: Optional[int] = None
    n_prompt_tokens: Optional[int] = None
    max_new_tokens: Optional[int] = None
    repetition: Optional[int] = None
    latency_ms: Optional[float] = None
    ttft_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None

    perplexity: Optional[float] = None
    downstream_accuracy: Optional[float] = None


class ResultStore:
    def __init__(self):
        self.results: list[ExperimentResult] = []

    def add(self, result: ExperimentResult) -> None:
        self.results.append(result)

    def to_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fieldnames = [f.name for f in fields(ExperimentResult)]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self.results:
                writer.writerow(asdict(r))
