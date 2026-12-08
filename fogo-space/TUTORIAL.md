# FOGO reproduction — the complete tutorial, from zero to expert

*Read only as far as you need. Each level assumes nothing from the level above it.*

---

## Level 0 — The nursery version (a story)

Imagine you learn to draw **cats** on Monday. You get really good at cats. On Tuesday you learn to draw **dogs** — but now something sad happens: you forget how to draw cats! On Wednesday it's birds, Thursday it's fish, and by Friday your cats look like potatoes.

This happens to neural networks too. It's called **catastrophic forgetting**, and it's one of the biggest unsolved problems in AI: how do you keep learning new things without erasing the old ones?

A paper called **FOGO** claims it found a clever trick: while the network learns, it remembers *the directions in which it was learning* (not the pictures themselves — just a small mathematical sketch of the learning directions). Later, it avoids overwriting those directions. It's like keeping a tiny bookmark that says "this part of your brain is busy remembering cats — learn dogs somewhere else."

The paper says this trick cuts forgetting almost in half. **Our job: check if that's actually true.**

## Level 1 — The school version

**What is continual learning?** Training one model on a sequence of tasks, one after another, instead of all at once. Real AI systems need this — a robot in your home can't retrain from scratch every time you buy a new appliance.

**The benchmark:** PACS — 9,991 images of 7 things (dog, elephant, giraffe, guitar, horse, house, person) drawn in 4 styles: photos, art paintings, cartoons, sketches. The model learns one style at a time. Then we measure: does it still recognize the old styles?

**Two key numbers:**
- **AP (Average Performance)** — how good the model is overall at the end. Higher is better.
- **AF (Average Forgetting)** — how much accuracy was lost on old domains. Lower is better. This is the star of our story.

**The paper's claim (Table 1):** with a standard safety net called ER replay (the model keeps just 100 old images in a tiny memory), the FOGO optimizer forgets only **4.21%** while the strong baseline Muon forgets **7.56%** — and final performance stays the same or better. A huge, almost-too-good improvement.

**What we did:** we ran the paper's exact experiment — same official code, same dataset, same 3 orderings × 2 seeds — on rented cloud GPUs. Then we compared numbers. Think of it as re-baking someone's cake from their exact recipe and tasting whether it's really as sweet as they say.

## Level 2 — The undergraduate version

**The machinery, properly.** A ResNet-18 pretrained on ImageNet is fine-tuned sequentially on the four PACS domains (15 epochs each, batch 32, lr 5e-5, 80/20 per-domain split, frozen batchnorm statistics — all straight from the paper's appendix). Experience Replay keeps 100 past samples in a reservoir buffer and mixes them into new batches. Three domain orders × two random seeds = six cells per optimizer; we also ran plain Adam as a control. That's 18 full training runs, each a bit over half a GPU-hour on a T4.

**How FOGO works, mechanistically.** Muon orthogonalizes momentum updates via Newton–Schulz iteration. FOGO goes further: it maintains per-stage *codebooks* — sets of unit vectors summarizing the gradient subspace each network stage actually uses. At each task boundary, the most heavily used, unique, drifted directions are "frozen" into a protected set Q. In later tasks, updates are projected away from span(Q) — the weights literally cannot move far in directions that encoded previous domains. Crucially this stores only directions (~57 MB of centroids), not data.

**What a reproduction audit requires.** Not just rerunning: verifying the dataset conversion (we rebuilt the exact folder layout from `flwrlabs/pacs`), the protocol (flags in `run_pacs.sh`), pinned commit `59a769f`, and — critically — *which hyperparameters actually execute*, because code and papers often disagree.

## Level 3 — The professor version: what we found

**Controls validated.** Adam AF 9.82 vs paper 9.81; Muon AF 7.42 vs 7.56; Muon AP 88.92 vs 89.20. Data conversion and pipeline are correct — this is what makes the next part meaningful.

**The central claim does not reproduce.** FOGO: AF 6.63±1.36 (paper: 4.21±0.85). The Muon→FOGO forgetting reduction is 0.78±1.17 points, not ~3.35. Worse, it is inconsistent: in the sketch-first order, FOGO is indistinguishable from or worse than Muon (0.0 and −0.8 point deltas). AP differences are noise-level (+0.33±1.56).

**Root cause — a code–paper mismatch.** The upstream `fogo_config.py` silently selects *order-dependent* hyperparameter profiles. With ER replay, the code freezes 1/2/3/5 centroids per stage (orders 0–1) or nearly **zero** (order 2), uses γ_lt = 0.05–0.10, update scale 0.2–0.3, β_ema 0.97, reset threshold 0.10. The paper's appendix states a single uniform configuration: 21 per stage + 12 head, γ_lt 0.6/0.4, scale 0.1, β_ema 0.95, threshold 0.03 — and never mentions order-dependence. The order where protection is weakest in code is exactly where the claim collapses in our data.

**The causal experiment.** We re-ran all six ER cells with the paper-appendix hyperparameters injected (everything else bit-identical). See `analysis/PAPERCONFIG_DIAGNOSTIC.md` for whether the paper's own numbers recover under its own written configuration — the distinction matters: if yes, this is a documentation failure; if no, the claim itself fails.

**Cost of knowing.** The full 18-cell matrix: $5.60 metered on Modal. Total project spend under $8. Exact per-app billing exports are published.

## Level 4 — Meta: how to read everything in this repo

| Artifact | What it is |
|---|---|
| `index.html` (the Space front page) | Interactive explainer — play with this first |
| `analysis/RESULTS.md` | The full audit report — start here for science |
| `analysis/PAPERCONFIG_DIAGNOSTIC.md` | The decisive follow-up experiment |
| `results/modal_parallel_full/...` | Raw per-cell logs and metrics, all 18 runs |
| `reproduce/modal_parallel.py` | Exact runner — one command reproduces everything |
| `submission.yaml` | Machine-readable manifest for judges |
| failure logs | The NumPy/pyarrow crash, the preemption, the stopped sequential run — all disclosed |

**Glossary:** AF = average forgetting; AP = average performance; ER = experience replay; centroid = a unit vector summarizing a gradient direction; codebook = the collection of centroids per network stage; order = which sequence the four domains are learned in.
