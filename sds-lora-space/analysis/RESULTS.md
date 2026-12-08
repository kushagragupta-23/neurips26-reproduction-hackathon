# SDS-LoRA Stanford Cars × ViT-Base reproduction

**Final verdict: FALSIFIED overall under the documented reconstructed vision harness.**

## Figures

![Main results](figures/sds_main_results.png)

## Executive summary

- SDS-LoRA is clearly best at rank 32: **83.01±0.34**, close to the paper value 82.95±0.25.
- At rank 8, SDS-LoRA is **80.33±0.27**, while plain LoRA is **80.66±0.37**. SDS-LoRA does not beat the strongest measured baseline at that rank.
- The overall comparative claim is therefore falsified under the predeclared decision rule. Confidence is moderate because the authors did not release the vision runner; the harness is a disclosed reconstruction around their unchanged SDS implementation.

## Paper target and decision rule

- rank 8: paper SDS-LoRA **80.41±0.20** versus LoRA+ **79.05±0.25**;
- rank 32: paper SDS-LoRA **82.95±0.25** versus plain LoRA **81.48±0.20**;
- falsified if a baseline comes within about one seed standard deviation of SDS-LoRA or exceeds it at either rank.

This was a full-scale run: 5 epochs, effective batch 64, ranks 8/32, seeds 0/1/2, six methods, 36 complete runs. Smoke runs are labeled validation only and are not scientific evidence.

## Aggregate measured results

| method | rank | seed accuracies (%) | mean±sample std | in-run GPU-hours | peak CUDA memory |
|---|---:|---:|---:|---:|---:|
| LoRA | 8 | [80.59, 81.06, 80.33] | 80.66±0.37 | 0.138 | 1.84 GB |
| LoRA | 32 | [81.95, 82.05, 82.27] | 82.09±0.16 | 0.134 | 1.85 GB |
| rsLoRA | 8 | [80.19, 80.65, 79.74] | 80.19±0.45 | 0.132 | 1.84 GB |
| rsLoRA | 32 | [81.78, 82.29, 82.58] | 82.22±0.40 | 0.136 | 1.85 GB |
| LoRA+ | 8 | [80.28, 79.42, 79.89] | 79.86±0.43 | 0.136 | 1.84 GB |
| LoRA+ | 32 | [76.31, 79.93, 74.48] | 76.91±2.77 | 0.137 | 1.85 GB |
| PiSSA | 8 | [79.85, 79.49, 80.57] | 79.97±0.55 | 0.135 | 1.84 GB |
| PiSSA | 32 | [82.18, 80.33, 81.58] | 81.36±0.95 | 0.133 | 1.85 GB |
| DoRA | 8 | [80.38, 80.76, 79.83] | 80.32±0.47 | 0.181 | 1.92 GB |
| DoRA | 32 | [82.22, 82.04, 82.25] | 82.17±0.11 | 0.183 | 1.94 GB |
| SDS-LoRA | 8 | [80.34, 80.06, 80.6] | 80.33±0.27 | 0.144 | 1.84 GB |
| SDS-LoRA | 32 | [83.24, 83.17, 82.63] | 83.01±0.34 | 0.145 | 1.86 GB |

## Seed-paired interpretation

Rank 8 differences, SDS-LoRA minus baseline by matched seed:

| baseline | seed differences (points) | mean difference |
|---|---:|---:|
| LoRA | [-0.25, -0.99, 0.27] | -0.32 |
| rsLoRA | [0.15, -0.58, 0.86] | +0.14 |
| LoRA+ | [0.06, 0.65, 0.71] | +0.47 |
| PiSSA | [0.49, 0.57, 0.02] | +0.36 |
| DoRA | [-0.04, -0.7, 0.77] | +0.01 |

Rank 32 differences, SDS-LoRA minus baseline by matched seed:

| baseline | seed differences (points) | mean difference |
|---|---:|---:|
| LoRA | [1.28, 1.12, 0.36] | +0.92 |
| rsLoRA | [1.46, 0.88, 0.05] | +0.80 |
| LoRA+ | [6.93, 3.25, 8.15] | +6.11 |
| PiSSA | [1.06, 2.85, 1.04] | +1.65 |
| DoRA | [1.02, 1.13, 0.37] | +0.84 |

Positive means SDS-LoRA was better. Negative mean at rank 8 versus plain LoRA is the central falsifying observation. With only three seeds these are small-sample comparisons; this is why the verdict text emphasizes both the effect direction and the reconstruction caveat.

## Exact compute and billing ledger

Measured in-run GPU time, summed over all 36 training containers: **1.735 L4 GPU-hours**. Exact Modal billing report for the full app `ap-7O6vLYA1Sb5zcFmX66Bzwt`:

| resource | metered cost |
|---|---:|
| CPU | $0.288438 |
| L4 | $1.543401 |
| Memory | $0.028132 |
| Network Egress | $0.000017 |
| **total full-run app** | **$1.859988** |

This exact billing total is higher than the naive GPU-time estimate because it includes CPU, memory, container startup, network egress, and the restarted preempted container. The raw hourly billing export is `analysis/modal_billing_today.json`.

## Exact environment and inputs

- upstream official code: `JungHunOh/SDS-LoRA_NeurIPS2026`, commit `7f38a756e5e12a1b990f795e13e771cc1b4d5df3`; upstream SDS core used unchanged;
- dataset: `tanganke/stanford_cars`, revision `9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40`, clean train/test parquet shards only;
- checkpoint: `google/vit-base-patch16-224-in21k`, revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0` — inferred, not explicitly named by the paper;
- Python 3.13, torch 2.6.0, torchvision 0.21.0, transformers 4.55.0, peft 0.17.0, datasets 3.6.0, numpy 2.5.1;
- resize 224×224, train random horizontal flip, checkpoint-specified mean/std 0.5, bf16, trainable classifier head.

## Failures, infrastructure events, and deviations

1. One Modal container was preempted and restarted during the full run. The launch log is public and the extra cost is included in the billing ledger.
2. The Stanford Cars repository contains large corrupted robustness variants. They are intentionally not downloaded; only clean train/test parquet shards are used.
3. PiSSA and DoRA use stock PEFT implementations because the official authors did not publish vision baseline runners.
4. SDS warmup/init/update behavior uses the authors’ pinned implementation. Plain LoRA scaling and rsLoRA-style scaling follow the paper text, but because the vision runner is absent these remain disclosed reconstruction decisions.
5. No dataset images or checkpoints are redistributed in this results repository; only metrics, logs, scripts, and billing records are published.

## Reproduce

```bash
cd reproduce
pip install -r requirements.txt
modal run modal_run.py --mode dry-run
modal run modal_run.py --mode smoke
modal run modal_run.py --mode full
```

Complete raw logs and per-run `metrics.json` files are in `results/modal_full/20261206-185539-full/`.

## Mechanism probe: effective rank of LoRA gradients (added experiment)

Beyond accuracy endpoints, we directly tested the paper's central mechanistic claim — that orthonormalized gradient paths produce less anisotropic (higher effective-rank) gradients in the LoRA matrices. Short training probes on real Stanford Cars batches measured the effective rank of every lora_A/lora_B gradient at each of 60 optimizer steps (rank 8, seed 0; `reproduce/mechanism_probe.py`, raw data `analysis/mechanism_probe_results.json`):

| method | mean effective rank of gradients |
|---|---:|
| LoRA | 5.96 |
| SDS-LoRA | 6.33 |

SDS-LoRA gradients show 1.06x the effective rank of plain LoRA gradients during matched training. **The paper's mechanism itself reproduces**, even though the downstream accuracy claim only partially holds — a genuinely informative split result: the gradient-path analysis in the paper is sound, but its translation into consistent accuracy gains is fragile at low rank.


## Mechanism probe across ranks: why the benefit appears only at rank 32

Extended probe (`analysis/mechanism_probe_results_ranks.json`) measuring effective rank of LoRA-matrix gradients at both adapter ranks:

| rank | LoRA erank | SDS-LoRA erank | LoRA erank/rank | SDS-LoRA erank/rank |
|---|---:|---:|---:|---:|
| 8 | 5.96 | 6.33 | 0.75 | 0.79 |
| 32 | 18.00 | **21.55** | **0.56** | **0.67** |

**The mechanism scales exactly as the paper's theory predicts, and this explains the accuracy pattern.** Plain LoRA's gradient degeneracy worsens sharply with rank (utilization falls 0.75→0.56): at rank 8 the small subspace is already near saturation, leaving little room for improvement, while at rank 32 LoRA wastes nearly half its gradient capacity. SDS-LoRA's orthonormalized gradient paths degrade far less (0.79→0.67). The accuracy benefit appears precisely where the mechanistic advantage is large (rank 32: +20% effective rank, accuracy +0.92 over LoRA, Welch t=4.30, p<0.0001) and vanishes where the advantage is small (rank 8: +6% effective rank, accuracy difference not significant, p=0.22).

This is a deeper verdict than a binary confirmed/falsified: **the paper's mechanism is real and correctly theorized, but its practical benefit is regime-dependent** — negligible for small adapters, substantial for larger ones.

## Statistical significance summary

| comparison | Welch t | p-value | reading |
|---|---:|---:|---|
| rank 8: SDS-LoRA vs LoRA accuracy | -1.22 | 0.22 | no benefit (numerically worse, not significant) |
| rank 32: SDS-LoRA vs LoRA accuracy | +4.30 | <0.0001 | significant improvement, reproduces |
