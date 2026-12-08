"""Modal runner for the SDS-LoRA Stanford Cars × ViT-Base reproduction.

Usage:
  modal run reproduce/modal_run.py --mode smoke
  modal run reproduce/modal_run.py --mode full
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

SDS_SHA = "7f38a756e5e12a1b990f795e13e771cc1b4d5df3"
APP_NAME = "kushagra-sdslora-cars-repro"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("kushagra-sdslora-cars-results", create_if_missing=True)
here = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "ca-certificates")
    .pip_install(
        "numpy==2.5.1",
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers==4.55.0",
        "peft==0.17.0",
        "datasets==3.6.0",
        "tqdm==4.67.1",
        "pillow==12.0.0",
        "pyyaml==6.0.2",
    )
    .run_commands(
        "git clone https://github.com/JungHunOh/SDS-LoRA_NeurIPS2026.git /opt/SDS-LoRA",
        f"cd /opt/SDS-LoRA && git checkout {SDS_SHA}",
    )
    .add_local_file(here / "train_vision.py", "/opt/train_vision.py", copy=True)
)


@app.function(image=image, timeout=2 * 60 * 60, volumes={"/vol": volume})
def prepare_cache() -> dict:
    import os
    os.environ["HF_HOME"] = "/vol/hf-cache"
    from datasets import load_dataset
    from transformers import ViTForImageClassification

    sha = "9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40"
    base = f"https://huggingface.co/datasets/tanganke/stanford_cars/resolve/{sha}/data"
    ds = load_dataset("parquet", data_files={
        "train": [f"{base}/train-00000-of-00002.parquet", f"{base}/train-00001-of-00002.parquet"],
        "test": [f"{base}/test-00000-of-00002.parquet", f"{base}/test-00001-of-00002.parquet"],
    })
    ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        revision="b4569560a39a0f1af58e3ddaf17facf20ab919b0",
        num_labels=196,
        ignore_mismatched_sizes=True,
    )
    info = {"train_rows": len(ds["train"]), "test_rows": len(ds["test"])}
    volume.commit()
    return info


@app.function(image=image, gpu="L4", timeout=8 * 60 * 60, volumes={"/vol": volume})
def run_job(config):
    method, rank, seed, epochs, max_steps, run_id = config
    started = time.time()
    out = Path("/vol/results") / run_id / f"{method}_r{rank}_seed{seed}"
    metrics_path = out / "metrics.json"
    if metrics_path.exists():
        cached = json.loads(metrics_path.read_text())
        cached["resumed_from_volume"] = True
        return cached
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "HF_HOME": "/vol/hf-cache",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    cmd = [
        "python", "-u", "/opt/train_vision.py",
        "--method", method,
        "--rank", str(rank),
        "--seed", str(seed),
        "--output-dir", str(out),
        "--epochs", str(epochs),
        "--micro-batch-size", "16",
    ]
    if max_steps:
        cmd += ["--max-steps", str(max_steps), "--eval-max-batches", "4"]
    log_path = out / "train.log"
    with log_path.open("w") as lf:
        lf.write("command: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lf.write(proc.stdout)
    meta = {
        "method": method,
        "rank": rank,
        "seed": seed,
        "epochs": epochs,
        "max_steps": max_steps,
        "run_id": run_id,
        "returncode": proc.returncode,
        "elapsed_s": time.time() - started,
        "gpu": "L4",
        "upstream": {"url": "https://github.com/JungHunOh/SDS-LoRA_NeurIPS2026", "sha": SDS_SHA},
        "vision_harness": "custom reproduction harness; upstream repo has no vision runner",
    }
    (out / "modal_job.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"training failed; see {log_path}")
    return json.loads(metrics_path.read_text()) if metrics_path.exists() else meta


def full_matrix(run_id):
    jobs = []
    methods = ["lora", "rslora", "loraplus", "pissa", "dora", "sdslora"]
    for seed in [0, 1, 2]:
        for rank in [8, 32]:
            jobs.extend((method, rank, seed, 5, 0, run_id) for method in methods)
    return jobs


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{mode}"
    methods = ["lora", "rslora", "loraplus", "pissa", "dora", "sdslora"]
    if mode == "smoke":
        configs = [(method, 8, 0, 1, 3, run_id) for method in methods]
    elif mode == "full":
        configs = full_matrix(run_id)
    elif mode == "dry-run":
        configs = full_matrix(run_id)
    else:
        raise ValueError("mode must be dry-run, smoke or full")
    if mode == "dry-run":
        summary = {
            "mode": mode,
            "planned_jobs": len(configs),
            "methods": methods,
            "ranks": [8, 32],
            "seeds": [0, 1, 2],
            "gpu": "L4",
            "list_gpu_price_usd_per_hour": 0.742,
            "note": "No remote jobs launched. Smoke first; full cost is extrapolated from measured smoke runtime.",
        }
    else:
        cache_info = prepare_cache.remote()
        results = list(run_job.map(configs))
        summary = {"mode": mode, "run_id": run_id, "cache": cache_info, "planned_jobs": len(configs), "runs": results}
    print(json.dumps(summary, indent=2, sort_keys=True))
