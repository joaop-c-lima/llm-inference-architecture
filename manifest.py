import json
import os
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

LIBRARIES = [
    "torch",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "autoawq",
    "gptqmodel",
    "llama_cpp_python",
    "datasets",
]


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except subprocess.CalledProcessError:
        return None


def _gpu_info():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
        ).decode().strip()
        name, driver, memory = [p.strip() for p in output.split(",")]
        return {"name": name, "driver_version": driver, "memory_total": memory}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _library_versions():
    versions = {}
    for lib in LIBRARIES:
        try:
            versions[lib] = version(lib)
        except PackageNotFoundError:
            pass
    return versions


def write_manifest(path, model_key, method, run, hyperparameters):
    manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model_key": model_key,
        "method": method,
        "run": run,
        "hyperparameters": hyperparameters,
        "gpu": _gpu_info(),
        "library_versions": _library_versions(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
