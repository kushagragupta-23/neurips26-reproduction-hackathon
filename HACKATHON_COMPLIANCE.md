# Kushagra — NeurIPS 2026 ML Intern Reproduction Hackathon compliance baseline

Verified against the live hackathon org page and live paper cards on 2026-12-06.

## Hard requirements

- One public Hugging Face Space per paper.
- Paper must come from the official claim list; reproduce the assigned central claim, not a different claim from the same paper.
- Up to 5 papers per person; solo or teams up to 5.
- Everything public on the Hub: code, exact environment, results, full logs including failures, and agent trace.
- Scrub PII, tokens, API keys, emails, home paths, and private data before publishing.
- Be explicit when scale is reduced: fewer seeds, examples, epochs, tasks, or released checkpoints instead of retraining.
- Verdict per paper: verified / falsified / inconclusive, with a short reason.
- At least one build entry is mandatory for any award: RL environment, workflow app, explainer, falsification, or open artifact.
- The main takeaway in the submission form must be written by the human participant, not by an agent.
- Deadline: 2026-12-13 23:59 Anywhere on Earth; edits/resubmissions allowed until then.
- Best Reproduction on Modal requires the experiments to have run on Modal and still requires a build entry.

## Practical requirements from the live submission guidance and draft validator

Treat these as the strict target even where the public form is still evolving:

- Pin upstream code by commit SHA and datasets/models by revision where possible.
- Keep one end-to-end entrypoint per paper.
- Keep exact dependency pins (`requirements.txt`/`uv.lock`/Dockerfile).
- Record hardware, GPU-hours, job IDs, commands, seeds, deviations, and runtime.
- Keep per-run measured values, not only aggregates; use at least 3 runs when the protocol is stochastic.
- Put every raw log in the Space, including failed attempts.
- Save a public Hub dataset as the agent trace and link it from the Space.
- Tag Spaces for discoverability: `neurips2026-repro` and `paper-<arxiv-id>`.
- Do not copy secrets into the Space or logs.

## Official live claim cards for Kushagra

### FOGO — arXiv 2606.10406

Assigned task: reproduce PACS ER optimizer comparison over three domain orders and two seeds, reporting AF/AP with order-level results and separately measured compute/memory.

Target: ER+FOGO lowers Average Forgetting from 7.56 ± 0.90% (ER+Muon) to 4.21 ± 0.85%, without lowering Average Performance (90.24 vs 89.20%). Falsified if FOGO AF is not clearly below Muon AF, or only wins by dropping AP.

Important correction: the live claim card says no official code was found, but the paper now links official code. Use and disclose upstream `cruiseresearchgroup/FOGO` pinned at `59a769f53c781c7ce5351551b1a4e948f6ca1619`.

### SDS-LoRA — arXiv 2606.16454

Assigned task: repeat the Stanford Cars rank-8/rank-32 comparison with rank-specific baselines and three trials, reporting accuracy and resources.

Target: ViT-Base SDS-LoRA 80.41 ± 0.20 at rank 8 vs LoRA+ 79.05 ± 0.25; 82.95 ± 0.25 at rank 32 vs plain LoRA 81.48 ± 0.20. Falsified if a baseline comes within about one seed standard deviation or exceeds SDS-LoRA at either rank.

Important limitation: upstream pinned repo `7f38a756e5e12a1b990f795e13e771cc1b4d5df3` contains language-task code but not the vision experiment. The reproduction must build a vision harness around the authors' SDS-LoRA implementation and disclose that clearly.

## Build-entry plan

- FOGO: workflow app or explainer comparing Muon vs FOGO forgetting curves from real logs.
- SDS-LoRA: workflow app comparing paper vs reproduced per-seed accuracy, plus an open artifact containing the vision reproduction harness.

## Human-only item

Kushagra must write the final takeaway himself in the submission form. Do not let an agent write it.

## Consolidated verification update — 2026-12-06 second pass

### Verified against live primary sources

- Official live claim-list size: **2,075 papers**. The 1,046 count is only the row count of the current `Neurips-2026-MLIntern-Repro/papers` dataset export; it is not the live advertised claim-list size.
- Duplicate reproductions are allowed and expected. The official page says one shared list lets organizers compare your result with other people who reproduced the same paper. There is no paper-claiming/reservation step.
- Public evidence scan on 2026-12-06 found no obvious existing public reproduction Space/README for either `2606.10406` or `2606.16454`. This is not proof nobody is working on them; it only means no easily discoverable public finished submission was found.
- Official judging text says numeric claims are re-run and compared with the paper. Figures/plots use a rubric with AI judges then people; full criteria and leaderboard are still TBD.
- Official credit maximum is up to $370 ($100 Modal + up to $200 Lor + $50 Maritime + $20 HF). Kushagra's screenshots show $270 because his Lor allocation is $100 rather than the maximum $200.
- Modal credit requires a Modal account with card verification. HF credit does not require a card. Lor does not require a card. Maritime renews unless cancelled and is not needed for either current project.
- ZeroGPU is not required. It is designed for short inference-style Space calls, with daily quotas (about 5 min free / 40 min PRO), not multi-hour training. Static/client-side explainers avoid needing it.
- HF Jobs, Buckets and Trackio are recommended infrastructure, not mandatory substitutes for Modal. Whatever compute is used, artifacts must be public on the Hub. Using Modal is necessary for the Best Reproduction on Modal award.
- `hf` CLI v2.5.0 is installed and the global `hf-cli` agent skill is installed at `C:\Users\Eldoria\.agents\skills\hf-cli`.

### Corrections to informal prompts/notes

- FOGO dependency target is torch **2.9.1** from the pinned upstream requirements, not torch 2.1.x.
- The SDS-LoRA vision harness must use checkpoint preprocessing. `google/vit-base-patch16-224-in21k` specifies mean/std 0.5/0.5, not ImageNet mean/std.
- `tanganke/stanford_cars` contains extra corrupted robustness splits totaling several GB. Only the pinned clean train/test parquet shards must be downloaded.
- The `ysharma/neurips26-repro-submit` form is by HF staff and implements a detailed validator, but its own README still says draft spec. Treat it as a strict provisional target, not as final gospel until linked from the official org page.

### Dataset/checkpoint verification so far

- `flwrlabs/pacs` pinned revision `394113073258ead631f617d2e13bb377c0715c4b`: one train split, 9,991 rows, image/domain/label fields, seven labels matching FOGO, public and ungated. License field is unknown, so do not redistribute the dataset in the Space; convert at runtime from the pinned public source.
- `tanganke/stanford_cars` pinned revision `9abf6cf7d6dfa7b95152a0d6e791ea9435b47a40`: 8,144 train and 8,041 test rows, 196 labels, public and ungated. Only clean train/test parquet shards are used.
- `google/vit-base-patch16-224-in21k` pinned revision `b4569560a39a0f1af58e3ddaf17facf20ab919b0`: public checkpoint; image size 224, patch 16, preprocessing mean/std 0.5. This checkpoint choice is still an inference because the paper does not name the exact checkpoint.

### Security/privacy note

The screenshots included a personal Lor invite link/code. It must be redacted from any public agent trace, logs, screenshots, or Spaces. Do not republish it. If it has not been used yet, treat it as sensitive.

- FOGO upstream says it was tested with Python 3.10, but Modal client 1.7.0 no longer supports Python 3.10 images. The reproduction image therefore uses Python 3.12; this is an explicit environment deviation to disclose and validate numerically.

## No-GPU Modal validation — 2026-12-06

- Local Modal client upgraded to 1.7.0 because Modal server image builder 2026.10 rejected client 1.3.2.
- FOGO dry-run completed without launching remote functions/GPU jobs. It validated image construction and created no training run. Modal app run: `ap-SfZV53IPunvzENiWXN2Rsx`.
- SDS-LoRA dry-run completed without launching remote functions/GPU jobs. It validated image construction and printed the 36-job full matrix. Modal app run: `ap-C8boYmQuAc1stLm2iUt7Ve`.
- Image builds are platform build steps, not experiment runs; no training/data-preparation function was executed during dry-run mode.
- FOGO full dry-run plan currently: Muon+FOGO, 3 orders × 2 seeds, 12 runs. Optional stronger mode `full-with-adam` adds the Adam reference, 18 runs.
- SDS full dry-run plan: six methods (LoRA, rsLoRA, LoRA+, PiSSA, DoRA, SDS-LoRA) × ranks {8,32} × seeds {0,1,2} = 36 runs.

- First FOGO smoke exposed a real environment bug: `datasets==3.6.0` pulled a pyarrow requiring NumPy 2 while FOGO pins NumPy 1.26.4. Fixed the reproduction image to `datasets==2.21.0` + `pyarrow==17.0.0`; the failed log is preserved locally and must be included in final failure logs.

- FOGO smoke retry succeeded: Muon and FOGO both completed one epoch/domain, returncode 0, elapsed 365.4 s including one-time conversion, estimated 0.1015 T4 GPU-h. Smoke is reduced-scale and not evidence for the final verdict. Extrapolation supports running the full matrix within the $25 budget. Full mode timeout raised to 12 h because sequential official-scale runs are long.

## Full runs launched — 2026-12-06

- SDS-LoRA smoke succeeded for all six method wirings (LoRA, rsLoRA, LoRA+, PiSSA, DoRA, SDS-LoRA), rank 8, 3 optimizer steps, truncated eval. Modal app `ap-EtbQfbT39qGQGH0jU8rxEm`; smoke is reduced-scale only.
- SDS-LoRA full matrix launched on Modal: app `ap-7O6vLYA1Sb5zcFmX66Bzwt`, run id `20261206-185539-full`, 36 jobs. One container preemption was observed and Modal restarted it; preserve this in infra/failure logs.
- FOGO full-with-adam launched on Modal after successful smoke: app `ap-odVF53lFTuPuOaDxVxVEJp`; methods Adam/Muon/FOGO, 3 orders × 2 seeds = 18 official-scale runs. Muon/FOGO are required central comparison; Adam is included as the paper's reference baseline.
- Hugging Face write permission verified by creating public repos under `kushagragupta1998`: two Spaces, two results datasets, one agent-traces dataset.

## SDS-LoRA full result — completed 2026-12-06

36/36 jobs completed. Total measured in-function training time 1.735 L4 GPU-h. Rank 8: SDS-LoRA 80.33±0.27, LoRA 80.66±0.37, rsLoRA 80.19±0.45, LoRA+ 79.86±0.43, PiSSA 79.97±0.55, DoRA 80.32±0.47. Paper claimed SDS 80.41±0.20 vs best baseline LoRA+ 79.05±0.25. In this reproduction plain LoRA exceeds SDS at rank 8, so the rank-8 comparative claim is falsified under the documented harness. Rank 32: SDS 83.01±0.34, LoRA 82.09±0.16, rsLoRA 82.22±0.40, LoRA+ 76.91±2.77, PiSSA 81.36±0.95, DoRA 82.17±0.11. SDS is best at rank 32 and close to paper 82.95±0.25, but the official falsification criterion is triggered because at least one rank fails. Caveat: vision harness/checkpoint/augmentation are inferred because upstream authors omitted the vision code.
