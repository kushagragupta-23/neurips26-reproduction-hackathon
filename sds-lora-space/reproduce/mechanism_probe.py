"""Mechanism probe: does SDS-LoRA actually produce higher-effective-rank gradients?

The paper's core mechanistic claim (not just accuracy) is that orthonormalized
gradient paths give LoRA matrices less anisotropic — higher effective rank — gradients.
This probe trains LoRA vs SDS-LoRA for a short window on real Stanford Cars batches
and measures the effective rank of every LoRA-matrix gradient at every optimizer step.
"""
import sys, math, json, time
sys.path.insert(0, "/opt")
import torch
from torch.utils.data import DataLoader
import transformers
from peft import LoraConfig, get_peft_model
import train_vision as tv

def erank(g):
    s = torch.linalg.svdvals(g.float())
    if s.sum() <= 0: return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))

def probe(method, rank=8, seed=0, steps=60, warmup=10):
    tv.set_all_seeds(seed)
    device = torch.device("cuda")
    ds = tv.load_cars() if hasattr(tv, "load_cars") else None
    # replicate train_main data loading minimally
    from datasets import load_dataset
    sha = "9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40"
    base = f"https://huggingface.co/datasets/tanganke/stanford_cars/resolve/{sha}/data"
    dsr = load_dataset("parquet", data_files={"train": [f"{base}/train-00000-of-00002.parquet", f"{base}/train-00001-of-00002.parquet"]})
    train_data = tv.HFCars(dsr["train"], train=True)
    loader = DataLoader(train_data, batch_size=16, shuffle=True, num_workers=2, pin_memory=True, generator=torch.Generator().manual_seed(seed))
    model = transformers.ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k", revision="b4569560a39a0f1af58e3ddaf17facf20ab919b0",
        num_labels=196, ignore_mismatched_sizes=True)
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=(2 * rank if method == "lora" else 4), target_modules=["query", "value"],
        lora_dropout=0.05, bias="none", use_rslora=(method != "lora"), init_lora_weights=True,
        use_dora=False, modules_to_save=["classifier"]))
    model.to(device)
    class A: pass
    args = A(); args.batch_size = 64; args.micro_batch_size = 16; args.lr = 5e-3
    args.log_every = 999999; args.sds_k = 5
    if method == "sdslora":
        wopt = tv.make_optimizer(model, "lora", args.lr)
        tv.train_steps(model, loader, wopt, device, args, warmup, warmup, True, constant_lr=True)
        from sdslora.core import init_sdslora
        tv_init = getattr(tv, "init_sdslora", None) or init_sdslora
        tv_init(model)
        del wopt
    optimizer = tv.make_optimizer(model, method, args.lr)
    model.train()
    accum = args.batch_size // args.micro_batch_size
    traj = []
    step = 0; micro = 0
    t0 = time.time()
    done = False
    while not done:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, labels=y).loss / accum
            loss.backward()
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                vals = []
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None and ("lora_A" in n or "lora_B" in n) and p.grad.ndim == 2:
                        vals.append(erank(p.grad))
                traj.append({"step": step, "erank_mean": sum(vals) / max(1, len(vals)), "erank_max": max(vals) if vals else 0, "n_matrices": len(vals)})
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step >= steps:
                    done = True; break
        if not done: break
    return {"method": method, "rank": rank, "steps": step, "trajectory": traj,
            "erank_overall_mean": sum(t["erank_mean"] for t in traj) / max(1, len(traj)),
            "elapsed_s": time.time() - t0}

if __name__ == "__main__":
    out = {}
    for m in ["lora", "sdslora"]:
        print("probing", m, "rank8", flush=True)
        out[m] = probe(m, rank=8)
    for m in ["lora", "sdslora"]:
        print("probing", m, "rank32", flush=True)
        out[m + "_rank32"] = probe(m, rank=32)
    with open("/vol/probe/mechanism_probe_results_ranks.json", "w") as f:
        json.dump(out, f)
    print("PROBE_COMPLETE", json.dumps({m: out[m]["erank_overall_mean"] for m in out}), flush=True)
