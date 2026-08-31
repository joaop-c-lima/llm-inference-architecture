import argparse
import subprocess

from config import METHODS, MODELS, N_EXECUTIONS

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(MODELS))
args = parser.parse_args()

for method in METHODS:
    for run in range(1, N_EXECUTIONS + 1):
        print(f"=== Running model={args.model} method={method} run={run} ===")
        subprocess.run(
            ["python3", "run_experiment.py", "--model", args.model, "--method", method, "--run", str(run)],
            check=True,
        )
