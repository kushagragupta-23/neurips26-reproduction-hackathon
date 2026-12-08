"""Stanford Cars ViT-Base LoRA/SDS-LoRA reproduction harness.

This implements the missing vision-side runner for arXiv:2606.16454 using the
authors' pinned SDS-LoRA core when available at /opt/SDS-LoRA.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from peft.optimizers import create_loraplus_optimizer
from torch.utils.data import DataLoader, Dataset

SDS_REPO = "/opt/SDS-LoRA"
if os.path.isdir(SDS_REPO) and SDS_REPO not in sys.path:
    sys.path.insert(0, SDS_REPO)
from sdslora.core import init_sdslora, update_bases  # noqa: E402

VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


class HFCars(Dataset):
    def __init__(self, rows, train):
        self.rows = rows
        if train:
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(VIT_MEAN, VIT_STD),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(VIT_MEAN, VIT_STD),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return self.tf(row["image"].convert("RGB")), int(row["label"])


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def accuracy(model, loader, device, bf16, max_batches=0):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(x).logits
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    model.train()
    return correct / total


def make_optimizer(model, method, lr):
    if method == "loraplus":
        return create_loraplus_optimizer(
            model,
            torch.optim.AdamW,
            lr=lr,
            loraplus_lr_ratio=4.0,
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )


def cosine_lr(step, total_steps, base_lr):
    if total_steps <= 1:
        return base_lr
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))


def set_lr(optimizer, lr):
    ratios = [pg.get("lr", lr) / pg.get("base_lr", pg.get("lr", lr)) for pg in optimizer.param_groups]
    for pg, ratio in zip(optimizer.param_groups, ratios):
        if "base_lr" not in pg:
            pg["base_lr"] = pg["lr"]
        pg["lr"] = pg["base_lr"] * (lr / max(pg["base_lr"], 1e-30)) if False else lr * ratio


def train_steps(model, loader, optimizer, device, args, max_steps, scheduler_steps, bf16, offset=0, constant_lr=False, sds_updates=False):
    model.train()
    step = 0
    micro_step = 0
    running = 0.0
    accum = args.batch_size // args.micro_batch_size
    history = []
    done = False
    while not done:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            incomplete = len(loader) % accum
            in_final_group = bool(incomplete) and micro_step >= len(loader) - incomplete
            denom = incomplete if in_final_group else accum
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model(x, labels=y).loss / denom
            loss.backward()
            running += loss.item()
            micro_step += 1
            if micro_step % accum == 0 or micro_step == len(loader):
                for pg in optimizer.param_groups:
                    if "base_lr" not in pg:
                        pg["base_lr"] = pg["lr"]
                    ratio = pg["base_lr"] / args.lr if args.lr else 1.0
                    lr_now = args.lr if constant_lr else cosine_lr(offset + step, scheduler_steps, args.lr)
                    pg["lr"] = lr_now * ratio
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if sds_updates:
                    global_t = offset + step
                    interval = math.ceil(args.sds_k * global_t / scheduler_steps)
                    if interval and global_t % interval == 0:
                        skip_ratio = update_bases(model)
                        print(f"sds_update step={global_t} skip_ratio={skip_ratio:.4f}", flush=True)
                if step % args.log_every == 0:
                    print(f"step={step} loss={running / max(1, args.log_every * accum):.5f}", flush=True)
                    running = 0.0
                if step >= max_steps:
                    done = True
                    break
        if not done:
            break
    return step, history


def train_main(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    if args.dataset == "tanganke/stanford_cars":
        base = f"https://huggingface.co/datasets/{args.dataset}/resolve/{args.dataset_revision}/data"
        data_files = {
            "train": [f"{base}/train-00000-of-00002.parquet", f"{base}/train-00001-of-00002.parquet"],
            "test": [f"{base}/test-00000-of-00002.parquet", f"{base}/test-00001-of-00002.parquet"],
        }
        ds = load_dataset("parquet", data_files=data_files)
    else:
        ds = load_dataset(args.dataset, revision=args.dataset_revision)
    train_data = HFCars(ds["train"], train=True)
    test_data = HFCars(ds["test"], train=False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.micro_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=generator,
    )
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = transformers.ViTForImageClassification.from_pretrained(
        args.model,
        revision=args.model_revision,
        num_labels=args.num_labels,
        ignore_mismatched_sizes=True,
    )
    if method_is_plain_lora(args.method):
        lora_alpha, use_rslora = 2 * args.rank, False
    else:
        lora_alpha, use_rslora = 4, True
    init_lora_weights = "pissa" if args.method == "pissa" else True
    use_dora = args.method == "dora"
    model = get_peft_model(model, LoraConfig(
        r=args.rank,
        lora_alpha=lora_alpha,
        target_modules=["query", "value"],
        lora_dropout=0.05,
        bias="none",
        use_rslora=use_rslora,
        init_lora_weights=init_lora_weights,
        use_dora=use_dora,
        modules_to_save=["classifier"],
    ))
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable={trainable}/{total} ({100 * trainable / total:.3f}%) bf16={bf16}", flush=True)

    micro_per_epoch = len(train_loader)
    opt_steps_per_epoch = math.ceil(micro_per_epoch * args.micro_batch_size / args.batch_size)
    max_steps = opt_steps_per_epoch * args.epochs
    if args.max_steps:
        max_steps = min(max_steps, args.max_steps)

    started = time.time()
    warmup_s = 0.0
    if args.method == "sdslora":
        warm_start = time.time()
        warm_optimizer = make_optimizer(model, "lora", args.lr)
        train_steps(model, train_loader, warm_optimizer, device, args, args.sds_warmup_steps, args.sds_warmup_steps, bf16, constant_lr=True)
        init_sdslora(model)
        del warm_optimizer
        warmup_s = time.time() - warm_start
        print("sdslora_warmup_complete", flush=True)

    optimizer = make_optimizer(model, args.method, args.lr)
    step_count = 0
    epoch_metrics = []
    for epoch in range(args.epochs):
        remaining = max_steps - step_count
        if remaining <= 0:
            break
        steps, _ = train_steps(
            model,
            train_loader,
            optimizer,
            device,
            args,
            remaining,
            max_steps,
            bf16,
            offset=step_count,
            sds_updates=(args.method == "sdslora"),
        )
        step_count += steps
        if args.eval_each_epoch:
            acc = accuracy(model, test_loader, device, bf16)
            row = {"epoch": epoch + 1, "steps": step_count, "test_accuracy": acc}
            epoch_metrics.append(row)
            print(f"epoch={epoch + 1} steps={step_count} test_accuracy={acc:.6f}", flush=True)

    final_acc = accuracy(model, test_loader, device, bf16, max_batches=args.eval_max_batches)
    elapsed = time.time() - started
    result = {
        "method": args.method,
        "rank": args.rank,
        "seed": args.seed,
        "dataset": args.dataset,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "micro_batch_size": args.micro_batch_size,
        "learning_rate": args.lr,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "init_lora_weights": init_lora_weights,
        "use_dora": use_dora,
        "target_modules": ["query", "value"],
        "num_labels": args.num_labels,
        "final_accuracy": final_acc,
        "final_accuracy_percent": 100 * final_acc,
        "epoch_metrics": epoch_metrics,
        "optimizer_steps": step_count,
        "warmup_seconds": warmup_s,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "bf16": bf16,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "scope": "full" if not args.max_steps else "reduced-smoke",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(f"final_accuracy={final_acc:.6f}", flush=True)
    return result


def method_is_plain_lora(method):
    return method == "lora"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["lora", "rslora", "loraplus", "pissa", "dora", "sdslora"], required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dataset", default="tanganke/stanford_cars")
    p.add_argument("--dataset-revision", default="9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40")
    p.add_argument("--model", default="google/vit-base-patch16-224-in21k")
    p.add_argument("--model-revision", default="b4569560a39a0f1af58e3ddaf17facf20ab919b0")
    p.add_argument("--num-labels", type=int, default=196)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--sds-warmup-steps", type=int, default=10)
    p.add_argument("--sds-k", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-max-batches", type=int, default=0)
    p.add_argument("--eval-each-epoch", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.batch_size % args.micro_batch_size != 0:
        raise ValueError("batch-size must be divisible by micro-batch-size")
    train_main(args)
