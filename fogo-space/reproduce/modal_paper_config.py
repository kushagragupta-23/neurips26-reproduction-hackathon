"""Diagnostic Modal runner using the paper-appendix FOGO configuration override.

One Modal container runs one official method/order/seed cell. This preserves the
upstream training script with a clearly disclosed, opt-in patch selected by FOGO_PAPER_CONFIG=1. Results and complete logs are written to the same public
persistent Volume used by the sequential runner.
"""

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "kushagra-fogo-pacs-paper-config-check"
here = Path(__file__).parent
FOGO_SHA = "59a769f53c781c7ce5351551b1a4e948f6ca1619"
PACS_DATASET = "flwrlabs/pacs"
PACS_REVISION = "394113073258ead631f617d2e13bb377c0715c4b"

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
    .add_local_file(here / "paper_config_patch.py", "/opt/paper_config_patch.py", copy=True)
    .run_commands("python /opt/paper_config_patch.py /opt/FOGO/continual_learning/domain_il_pacs/train.py")
)


def prepare_pacs(root: Path) -> dict:
    from datasets import load_dataset

    root.mkdir(parents=True, exist_ok=True)
    marker = root / "PREPARED.json"
    if marker.exists():
        return json.loads(marker.read_text())

    ds = load_dataset(PACS_DATASET, split="train", revision=PACS_REVISION)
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
        row["image"].convert("RGB").save(out_dir / f"{i:05d}.jpg", quality=95)
        key = f"{domain}/{class_name}"
        counts[key] = counts.get(key, 0) + 1

    info = {
        "dataset": PACS_DATASET,
        "revision": PACS_REVISION,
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


def parse_final_metrics(text: str) -> dict:
    vals = re.findall(r"avg_acc=([\d.]+)\s+forgetting=([\d.]+)(?:\s+BWT=([-\d.]+))?", text)
    if not vals:
        return {}
    ap, af, bwt = vals[-1]
    out = {"average_performance": 100 * float(ap), "average_forgetting": 100 * float(af)}
    if bwt:
        out["backward_transfer"] = 100 * float(bwt)
    return out


def memory_poller(stop_event, samples):
    while not stop_event.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                samples.append(float(r.stdout.strip().splitlines()[0]))
        except Exception:
            pass
        stop_event.wait(5)


@app.function(image=image, gpu="T4", timeout=6 * 60 * 60, volumes={"/results": volume})
def run_one(config) -> dict:
    method, order, seed, epochs, run_id = config
    started = time.time()
    cell = f"{method}_order{order}_seed{seed}"
    results_root = Path("/results") / run_id / cell
    logdir = results_root / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_root / "run_metrics.json"
    if metrics_path.exists():
        cached = json.loads(metrics_path.read_text())
        cached["resumed_from_volume"] = True
        return cached

    env = os.environ.copy()
    extra_args = "" if epochs == 15 else f"--n-epochs {epochs}"
    env.update({
        "PACS_ROOT": "/results/pacs-data/PACS",
        "CL": "er",
        "METHODS": method,
        "ORDERS": str(order),
        "SEEDS": str(seed),
        "LOGDIR": str(logdir),
        "DEVICE": "cuda:0",
        "WANDB": "0",
        "PYTHONUNBUFFERED": "1",
        "EXTRA_ARGS": extra_args,
        "FOGO_PAPER_CONFIG": "1",
    })
    cmd = ["bash", "scripts/run_pacs.sh"]
    driver_log = results_root / "modal_driver.log"
    mem_samples = []
    stop_event = threading.Event()
    poller = threading.Thread(target=memory_poller, args=(stop_event, mem_samples), daemon=True)
    poller.start()
    with driver_log.open("w") as lf:
        lf.write("command: " + " ".join(cmd) + "\n")
        lf.write("env: " + json.dumps({k: env[k] for k in ["PACS_ROOT", "CL", "METHODS", "ORDERS", "SEEDS", "LOGDIR", "DEVICE", "EXTRA_ARGS"]}) + "\n")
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
    stop_event.set()
    poller.join(timeout=2)

    train_log = logdir / f"{cell}.log"
    train_text = train_log.read_text(errors="ignore") if train_log.exists() else ""
    metrics = parse_final_metrics(train_text)
    elapsed = time.time() - started
    meta = {
        "method": method,
        "order": order,
        "seed": seed,
        "epochs_per_domain": epochs,
        "run_id": run_id,
        "cell": cell,
        "upstream": {"url": "https://github.com/cruiseresearchgroup/FOGO", "sha": FOGO_SHA},
        "dataset": {"repo": PACS_DATASET, "revision": PACS_REVISION},
        "command": " ".join(cmd),
        "env": {k: env[k] for k in ["PACS_ROOT", "CL", "METHODS", "ORDERS", "SEEDS", "DEVICE", "EXTRA_ARGS"]},
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "gpu_hours": elapsed / 3600,
        "gpu": "T4",
        "gpu_memory_mb_peak_observed": max(mem_samples) if mem_samples else None,
        **metrics,
    }
    metrics_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"FOGO cell failed; see {driver_log}")
    if not metrics:
        raise RuntimeError(f"FOGO cell missing final metrics; see {train_log}")
    return meta


def matrix(run_id, methods, epochs=15):
    return [(m, order, seed, epochs, run_id) for m in methods for seed in [0, 1] for order in [0, 1, 2]]


@app.local_entrypoint()
def main(mode: str = "dry-run") -> None:
    import os as _os
    run_id = _os.environ.get("FOGO_RUN_ID") or (time.strftime("%Y%m%d-%H%M%S") + f"-paperconfig-{mode}")
    methods = ["fogo"]
    if mode == "smoke":
        configs = [("fogo", 0, 0, 1, run_id)]
    elif mode in {"full", "full-with-adam"}:
        configs = matrix(run_id, methods)
    elif mode == "dry-run":
        configs = matrix(run_id, methods)
    else:
        raise ValueError("mode must be dry-run, smoke, full, or full-with-adam")

    if mode == "dry-run":
        result = {
            "mode": mode,
            "planned_jobs": len(configs),
            "methods": methods,
            "orders": [0, 1, 2],
            "seeds": [0, 1],
            "epochs_per_domain": 15,
            "gpu": "T4",
            "gpu_price_usd_per_hour_list": 0.54,
            "note": "No remote jobs launched. One container per method/order/seed cell; results are resume-safe by run_metrics.json.",
        }
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    data = prepare_data.remote()
    results = list(run_one.map(configs))
    summary = {"mode": mode, "run_id": run_id, "planned_jobs": len(configs), "data": data, "runs": results}
    print(json.dumps(summary, indent=2, sort_keys=True))
