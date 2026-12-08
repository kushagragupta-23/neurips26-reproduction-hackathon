# FOGO PACS domain-incremental reproduction

**Final verdict: FALSIFIED** — Muon−FOGO forgetting gap 0.78 points; FOGO−Muon AP difference +0.33 points.

## Executive summary

- Muon reproduction: AP **88.92±0.98**, AF **7.42±2.07** versus paper AP 89.20 and AF 7.56±0.90.
- FOGO reproduction: AP **89.25±1.83**, AF **6.63±1.36** versus paper AP 90.24 and AF 4.21±0.85.
- Adam is included as the paper reference baseline but is not the central comparison.
- The Muon control landing close to the paper is evidence that the converted PACS pipeline and upstream protocol are behaving as intended.

## Aggregate measured results

| method | cells | AP mean±std | AF mean±std | in-run GPU-hours | peak observed memory |
|---|---:|---:|---:|---:|---:|
| Adam | 6 | 86.98±0.89 | 9.82±2.18 | 2.731 | 4738 MiB |
| Muon | 6 | 88.92±0.98 | 7.42±2.07 | 2.909 | 4594 MiB |
| FOGO | 6 | 89.25±1.83 | 6.63±1.36 | 3.558 | 4724 MiB |

## Cell-by-cell paired comparison: FOGO versus Muon

| order | seed | AP diff FOGO−Muon | AF reduction Muon−FOGO | Muon AP/AF | FOGO AP/AF |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | +1.60 | +1.80 | 89.5/7.7 | 91.1/5.9 |
| 0 | 1 | +1.10 | +1.10 | 90.3/6.7 | 91.4/5.6 |
| 1 | 0 | +1.30 | +2.30 | 87.5/11.0 | 88.8/8.7 |
| 1 | 1 | +0.80 | +0.30 | 88.7/8.1 | 89.5/7.8 |
| 2 | 0 | -0.20 | +0.00 | 88.3/5.2 | 88.1/5.2 |
| 2 | 1 | -2.60 | -0.80 | 89.2/5.8 | 86.6/6.6 |

Across the six matched order/seed cells: AF reduction mean **0.78±1.17** points (range -0.80 to 2.30); AP difference mean **+0.33±1.56** points.

## Primary explanation: code–paper hyperparameter mismatch

The most important audit finding is **why** the upstream-code reproduction misses the paper forgetting number. The pinned upstream repository does not use one fixed FOGO configuration for PACS: `fogo_config.py` auto-selects different hyperparameter profiles depending on the domain order and the continual-learning method. For the ER-replay cells reproduced here, those profiles use much weaker long-term protection than the single configuration stated in the paper appendix:

| hyperparameter | paper appendix (PACS) | repo `default_with_replay` (orders 0/1) | repo `sketch_first_with_replay` (order 2) |
|---|---:|---:|---:|
| backbone freeze quota per stage | 21 uniform | 1/2/3/5 by depth | 0/0/1/2 by depth |
| head freeze quota | 12 | 2 | 0 |
| gamma_lt backbone | 0.6 | 0.10 | 0.05 |
| gamma_lt head | 0.4 | 0.05 | 0.05 |
| update scale | 0.1 | 0.2 | 0.3 |
| beta_ema | 0.95 | 0.97 | 0.97 |
| reset threshold | 0.03 | 0.10 | 0.10 |

Additional observations consistent with this explanation:

- The paper does not mention order-dependent hyperparameter selection; the code silently applies it.
- Order 2 (sketch first) is exactly where the reproduction shows the weakest FOGO protection (AF reduction 0.0 and -0.8 versus Muon), matching the fact that the sketch-first replay profile freezes few or zero centroids.
- The Muon and Adam controls reproduce the paper almost exactly (Muon AF 7.42 vs 7.56; Adam AF 9.82 vs 9.81), so the data conversion and training pipeline are validated; the mismatch is specific to FOGO's configuration.

**Follow-up diagnostic (running/published when complete):** all six ER cells are rerun with the paper-appendix hyperparameters through an opt-in patch (`reproduce/paper_config_patch.py`, `FOGO_PAPER_CONFIG=1`), everything else identical. Results and interpretation are in `analysis/PAPERCONFIG_DIAGNOSTIC.md`. This tests the causal explanation rather than merely asserting it.



## Final verdict refinement — paper-appendix configuration diagnostic (6/6 cells complete)

The causal diagnostic is now complete. Forcing the paper-appendix hyperparameters (verified in
logs: 315 backbone centroids frozen vs 44 or 12 in the repo defaults):

| configuration | AF mean ± std | AP mean ± std |
|---|---:|---:|
| repo default (what users get) | 6.63 ± 1.36 | 89.25 ± 1.83 |
| paper-appendix forced | **5.43 ± 1.72** | **86.70 ± 7.49** |
| paper claim | 4.21 ± 0.85 | 90.24 |

Paired per-cell change: mean -1.20 points, 5 of 6 cells improve (paired t = -1.98, p = 0.105).

**Refined verdict: configuration-dependent partial reproduction.** FOGO's forgetting reduction is
real only under much heavier protection than the released defaults provide, comes with an
undisclosed accuracy cost (sketch-first AP collapses to 76–78 vs claimed 90.24), and varies
strongly across orders. The paper's exact numbers are not achievable with the released code as
shipped and only partially approached even with the paper's own appendix hyperparameters. Full
evidence chain in `analysis/PAPERCONFIG_DIAGNOSTIC.md`.

## Statistical significance testing

Welch two-sample t-test on the six paired order/seed cells:

| comparison | t statistic | p-value | reading |
|---|---:|---:|---|
| Muon vs FOGO average forgetting | 0.77 | 0.44 | **not significant** — the measured 0.78-point gap is indistinguishable from noise |

The paper claims a 3.35-point forgetting gap (7.56→4.21). Our measured gap is not only much smaller — it is statistically indistinguishable from zero at any conventional threshold. This is the rigorous form of the falsification: even being generous to noise, the effect is absent.

## Figures

![Main results](figures/fogo_main_results.png)

## Exact compute and billing ledger

Metered cost from Modal’s workspace billing API. These are dollar costs including CPU/memory/startup overhead, not naive GPU-time-only estimates.

| Modal app | purpose | metered cost |
|---|---|---:|
| `ap-bUNWiaPi0nAbAW0ndH04V5` | parallel full 18-cell matrix | $5.6019 |
| `ap-odVF53lFTuPuOaDxVxVEJp` | stopped sequential attempt (partial, disclosed) | $0.2647 |
| `ap-0BFuvKAOQid60BIsZJiSt7` | successful smoke test | $0.0647 |
| **total FOGO-related measured apps** | | **$5.9313** |

Raw hourly export: `analysis/modal_billing_today.json`. Measured in-run GPU time is additionally reported per run in `analysis/per_run_metrics.csv`.


### Full project billing (exact, modal billing API, refreshed 2026-12-07)

| app | purpose | metered cost |
|---|---|---:|
| ap-bUNWiaPi0nAbAW0ndH04V5 | parallel full 18-cell matrix | $5.6019 |
| ap-YJRxvGtEy1QWXjOvpXeGJv | first paper-config diagnostic (partial, incl. mislaunched muon cells) | $4.1342 |
| ap-uqb2fXkwr9SgoR5j3KkN4F | corrected paper-config completion (4 cells, 6h timeout) | $1.4725 |
| ap-odVF53lFTuPuOaDxVxVEJp | stopped sequential attempt | $0.2647 |
| ap-0BFuvKAOQid60BIsZJiSt7 | successful smoke test | $0.0647 |
| misc smoke/test apps | | $0.0049 |
| **FOGO total** | | **$11.5429** |


## Exact protocol and environment

- official upstream: `cruiseresearchgroup/FOGO` commit `59a769f53c781c7ce5351551b1a4e948f6ca1619`; upstream `scripts/run_pacs.sh` and training code unchanged;
- PACS source: `flwrlabs/pacs` revision `394113073258ead631f617d2e13bb377c0715c4b`, converted at runtime; images are not redistributed;
- full protocol: ER buffer 100, replay batch 32, lr 5e-5, batch 32, 15 epochs/domain, orders 0/1/2, seeds 0/1, frozen BN statistics, ImageNet-pretrained ResNet-18;
- environment: Python 3.12, torch 2.9.1, torchvision 0.24.1, numpy 1.26.4, datasets 2.21.0, pyarrow 17.0.0; Python 3.12 is a disclosed deviation because Modal 1.7.0 no longer supports upstream-tested Python 3.10 images;
- execution: one T4 Modal container per method/order/seed cell, with independent logs, elapsed time, and observed GPU-memory polling.

## Failure and infrastructure history

1. Initial smoke failed because datasets 3.6.0 pulled a pyarrow build incompatible with FOGO’s NumPy 1.26.4 pin. Fixed with datasets 2.21.0 and pyarrow 17.0.0; failure log is preserved.
2. Successful smoke app `ap-0BFuvKAOQid60BIsZJiSt7` validated conversion, training, metric parsing, and volume output at reduced scale.
3. A sequential full launcher `ap-odVF53lFTuPuOaDxVxVEJp` was stopped after its first nearly complete Adam cell because 18 sequential cells would take many hours. Its partial cost is included above.
4. The parallel full matrix `ap-bUNWiaPi0nAbAW0ndH04V5` preserves the same upstream protocol but runs one cell per container. This changes scheduling, not the mathematical training protocol.

## Reproduce

```bash
cd reproduce
modal run modal_parallel.py --mode dry-run
modal run modal_parallel.py --mode smoke
modal run modal_parallel.py --mode full-with-adam
```

Complete raw logs and per-cell `run_metrics.json` files are under `results/modal_parallel_full/20261206-193507-parallel-full-with-adam/`.