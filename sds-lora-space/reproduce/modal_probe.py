"""One-shot Modal launcher for the SDS-LoRA mechanism probe."""
import modal
from pathlib import Path

SDS_SHA = "7f38a756e5e12a1b990f795e13e771cc1b4d5df3"
app = modal.App("kushagra-sdslora-mechanism-probe")
volume = modal.Volume.from_name("kushagra-sdslora-cars-results", create_if_missing=True)
here = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "ca-certificates")
    .pip_install("numpy==2.5.1","torch==2.6.0","torchvision==0.21.0","transformers==4.55.0","peft==0.17.0","datasets==3.6.0","tqdm==4.67.1","pillow==12.0.0","pyyaml==6.0.2")
    .run_commands("git clone https://github.com/JungHunOh/SDS-LoRA_NeurIPS2026.git /opt/SDS-LoRA", f"cd /opt/SDS-LoRA && git checkout {SDS_SHA}", "cp -r /opt/SDS-LoRA/sdslora /opt/sdslora 2>/dev/null || true")
    .add_local_file(here / "train_vision.py", "/opt/train_vision.py", copy=True)
    .add_local_file(here / "mechanism_probe.py", "/opt/mechanism_probe.py", copy=True)
)

@app.function(image=image, gpu="L4", timeout=3600, volumes={"/vol": volume})
def run_probe():
    import os, subprocess
    os.makedirs("/vol/probe", exist_ok=True)
    env = os.environ.copy(); env["HF_HOME"] = "/vol/hf-cache"; env["PYTHONUNBUFFERED"] = "1"; env["PYTHONPATH"] = "/opt:/opt/SDS-LoRA"
    r = subprocess.run(["python", "-u", "/opt/mechanism_probe.py"], capture_output=True, text=True, env=env, timeout=3300)
    open("/vol/probe/probe.log", "w").write(r.stdout + "\n---STDERR---\n" + r.stderr[-4000:])
    volume.commit()
    return {"rc": r.returncode, "tail": r.stdout[-500:]}

@app.local_entrypoint()
def main():
    fc = run_probe.spawn();print("spawned", fc.object_id)
