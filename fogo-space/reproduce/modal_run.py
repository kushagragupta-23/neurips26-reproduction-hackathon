"""Modal runner for the FOGO PACS domain-incremental reproduction.

Usage:
  modal run reproduce/modal_run.py --mode dataprep
  modal run reproduce/modal_run.py --mode smoke
  modal run reproduce/modal_run.py --mode full
"""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "kushagra-fogo-pacs-repro"
FOGO_SHA = "59a769f53c781c7ce5351551b1a4e948f6ca1619"
PACS_DATASET = "flwrlabs/pacs"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("kushagra-fogo-pacs-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ca-certificates")
    .pip_install(
        "numpy==1.26.4",
        "torch==2.9.1",
        "torchvision==0.24.1",
        "einops==0.8.1",
        "tqdm==4.67.1",
        "requests==2.32.5",
        "wandb==0.23.1",
        "torchinfo==1.8.0",
        "datasets==2.21.0",
        "pyarrow==17.0.0",
        "pillow==12.0.0",
    )
    .run_commands(
        "git clone https://github.com/cruiseresearchgroup/FOGO.git /opt/FOGO",
        f"cd /opt/FOGO && git checkout {FOGO_SHA}",
    )
)


def prepare_pacs(root: Path) -> dict:
    from datasets import load_dataset

    root.mkdir(parents=True, exist_ok=True)
    marker = root / "PREPARED.json"
    if marker.exists():
        return json.loads(marker.read_text())

    ds = load_dataset(PACS_DATASET, split="train", revision="394113073258ead631f617d2e13bb377c0715c4b")
    label_names = ds.features["label"].names if hasattr(ds.features["label"], "names") else [
        "dog", "elephant", "giraffe", "guitar", "horse", "house", "person"
    ]
    counts = {}
    for i, row in enumerate(ds):
        domain = str(row["domain"])
        label = row["label"]
        class_name = label_names[int(label)] if isinstance(label, int) else str(label)
        out_dir = root / domain / class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        img = row["image"].convert("RGB")
        img.save(out_dir / f"{i:05d}.jpg", quality=95)
        key = f"{domain}/{class_name}"
        counts[key] = counts.get(key, 0) + 1

    info = {
        "dataset": PACS_DATASET,
        "rows": len(ds),
        "files_written": sum(counts.values()),
        "label_names": label_names,
        "counts": counts,
    }
    marker.write_text(json.dumps(info, indent=2, sort_keys=True))
    return info


@app.function(image=image, timeout=60 * 60, volumes={"/results": volume})
def prepare_data() -> dict:
    started = time.time()
    info = prepare_pacs(Path("/results/pacs-data/PACS"))
    info["elapsed_s"] = time.time() - started
    volume.commit()
    return info


@app.function(image=image, gpu="T4", timeout=12 * 60 * 60, volumes={"/results": volume})
def run_fogo(mode: str = "smoke") -> dict:
    started = time.time()
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{mode}"
    results_root = Path("/results") / run_id
    logdir = results_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    data_info = prepare_pacs(Path("/results/pacs-data/PACS"))

    if mode == "dataprep":
        meta = {"mode": mode, "data": data_info, "elapsed_s": time.time() - started}
        (results_root / "modal_job.json").write_text(json.dumps(meta, indent=2))
        volume.commit()
        return meta

    extra_args = ""
    if mode == "smoke":
        methods, orders, seeds = "muon fogo", "0", "0"
        extra_args = "--n-epochs 1"
    elif mode == "full":
        methods, orders, seeds = "muon fogo", "0 1 2", "0 1"
    elif mode == "full-with-adam":
        methods, orders, seeds = "adam muon fogo", "0 1 2", "0 1"
    else:
        raise ValueError("mode must be dataprep, smoke, full, or full-with-adam")

    env = os.environ.copy()
    env.update({
        "PACS_ROOT": "/results/pacs-data/PACS",
        "CL": "er",
        "METHODS": methods,
        "ORDERS": orders,
        "SEEDS": seeds,
        "LOGDIR": str(logdir),
        "DEVICE": "cuda:0",
        "WANDB": "0",
        "PYTHONUNBUFFERED": "1",
        "EXTRA_ARGS": extra_args,
    })
    cmd = ["bash", "scripts/run_pacs.sh"]
    shell_log = results_root / "modal_driver.log"
    with shell_log.open("w") as lf:
        lf.write("command: " + " ".join(cmd) + "\n")
        lf.write("env: " + json.dumps({k: env[k] for k in ["PACS_ROOT", "CL", "METHODS", "ORDERS", "SEEDS", "LOGDIR", "DEVICE"]}) + "\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd="/opt/FOGO/continual_learning/domain_il_pacs",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lf.write(proc.stdout)
    elapsed = time.time() - started
    meta = {
        "mode": mode,
        "run_id": run_id,
        "upstream": {"url": "https://github.com/cruiseresearchgroup/FOGO", "sha": FOGO_SHA},
        "dataset": data_info,
        "command": " ".join(cmd),
        "env": {k: env[k] for k in ["PACS_ROOT", "CL", "METHODS", "ORDERS", "SEEDS", "DEVICE", "EXTRA_ARGS"]},
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "elapsed_gpu_hours_estimate": elapsed / 3600,
        "gpu": "T4",
    }
    (results_root / "modal_job.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"FOGO run failed; see {shell_log}")
    return meta


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    if mode == "dry-run":
        result = {
            "mode": mode,
            "smoke": {"methods": ["muon", "fogo"], "orders": [0], "seeds": [0], "epochs_per_domain": 1, "gpu": "T4"},
            "full": {"methods": ["muon", "fogo"], "orders": [0, 1, 2], "seeds": [0, 1], "epochs_per_domain": 15, "runs": 12, "gpu": "T4"},
            "list_gpu_price_usd_per_hour": {"T4": 0.54},
            "note": "No remote jobs launched. Smoke measures per-epoch time before any full run.",
        }
    elif mode == "dataprep":
        result = prepare_data.remote()
    else:
        result = run_fogo.remote(mode)
    print(json.dumps(result, indent=2, sort_keys=True))
