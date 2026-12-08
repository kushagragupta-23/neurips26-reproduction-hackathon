# SDS-LoRA Stanford Cars × ViT-Base reproduction runner

Pinned upstream: `JungHunOh/SDS-LoRA_NeurIPS2026` at `7f38a756e5e12a1b990f795e13e771cc1b4d5df3`.

Important disclosure: the pinned upstream repository does **not** contain the paper's vision experiment runner. `train_vision.py` is a newly written reproduction harness that uses the authors' pinned `sdslora/core.py` around stock PEFT LoRA. Details not specified in the paper/repo are inference decisions and are disclosed here:

- checkpoint: `google/vit-base-patch16-224-in21k` revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0`;
- dataset: `tanganke/stanford_cars` revision `9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40` (8,144 train / 8,041 test / 196 labels), clean train/test parquet shards only;
- preprocessing: resize to 224×224, random horizontal flip on train, checkpoint-specified mean/std `(0.5, 0.5, 0.5)`;
- classifier head is trainable through PEFT `modules_to_save=["classifier"]`;
- bf16 autocast when supported;
- micro-batch 16 with gradient accumulation to the paper batch size 64;
- cosine decay over the post-warmup schedule; SDS uses 10 constant-LR warm-up optimizer steps and `k=5` basis-update scheduling.

Paper-stated settings implemented: 5 epochs, LR 5e-3, AdamW betas `(0.9, 0.999)`, zero weight decay, target modules `query,value`, LoRA dropout 0.05. Plain LoRA uses scaling 2; all other methods use alpha 4 with rank-square-root scaling, following the paper text. LoRA+ uses B/A learning-rate ratio 4. PiSSA and DoRA use stock PEFT implementations because the upstream repository does not provide their vision baselines.

Modes:

- `dry-run`: print the plan and launch no remote jobs.
- `smoke`: six reduced rank-8 runs, one per method, 3 optimizer steps plus truncated evaluation.
- `full`: 36 full runs = 6 methods × 2 ranks × 3 seeds, 5 epochs/640 optimizer steps per run.

Commands:

```bash
cd reproduce
modal run modal_run.py --mode dry-run
modal run modal_run.py --mode smoke
modal run --detach modal_run.py --mode full
```

The full artifacts are in the companion results dataset: <https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.16454-results>
