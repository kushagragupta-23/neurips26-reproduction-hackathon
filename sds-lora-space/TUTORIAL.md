# SDS-LoRA reproduction — the complete tutorial, from zero to expert

*Read only as far as you need. Every level stands alone.*

---

## Level 0 — The nursery version (a story)

Imagine a huge library with a billion books — that's a big AI model. You can't rewrite the library, but you want it to answer questions about **cars**. So instead of rewriting books, you stick a few small sticky notes into the catalog. Those sticky notes are called **LoRA** — a cheap way to adapt a giant model without retraining it.

Now here's the problem the paper found: when you write sticky notes, your hand naturally presses harder in some directions than others. The instructions get **stretched unevenly** — some parts amplified, some squashed — and the notes don't quite say what you meant.

The paper's fix, **SDS-LoRA**, is like writing your notes through a special ruler that keeps every direction equally honest. They claim it makes the adapted model noticeably better at recognizing cars. **Our job: test that claim exactly as written.**

## Level 1 — The school version

**The setting.** Take a vision model (ViT-Base) that already knows a lot about images. Adapt it to recognize **196 types of cars** (the Stanford Cars dataset: 8,144 training images, 8,041 test). You are not allowed to retrain the whole model — only tiny adapter matrices, less than 0.1% of the parameters. This is called *parameter-efficient fine-tuning* (PEFT).

**What is LoRA?** Instead of updating a giant weight matrix W directly, learn a small low-rank update ΔW = B·A, where A and B are thin matrices. If W is 768×768, full training updates ~590,000 numbers; LoRA at rank 8 updates only ~12,000. Cheap and fast.

**The paper's claim (Appendix G, Table 11):** on Stanford Cars, SDS-LoRA beats the alternatives at every adapter size ("rank"):
- rank 8: SDS-LoRA **80.41%** vs LoRA+ 79.05%
- rank 32: SDS-LoRA **82.95%** vs plain LoRA 81.48%

**What we did:** trained all six methods (LoRA, rsLoRA, LoRA+, PiSSA, DoRA, SDS-LoRA) at both ranks with 3 different random seeds each — **36 full training runs** on cloud GPUs, then compared fairly.

## Level 2 — The undergraduate version

**Why plain LoRA distorts gradients.** During backpropagation, the gradients reaching A and B are squeezed *through the current values of B and A themselves*. If those matrices have non-uniform singular values — and they always do — the effective gradient direction gets anisotropically scaled: no longer the true gradient projected onto the low-rank subspace. The paper formalizes this: the effective weight update deviates from the optimal projection in proportion to the singular-value spread.

**The SDS-LoRA fix.** Reparameterize ΔW = s(Q_B·A + B·Q_Aᵀ), where Q_A and Q_B are *orthonormal bases* of the row/column spaces, computed by QR decomposition and refreshed every few steps — but treated as constants in the backward pass. Orthonormal matrices scale all directions equally, so the anisotropic distortion vanishes, while singular values still shape the forward pass (no loss of expressiveness). Training starts with a short standard-LoRA warm-up that is exactly reparameterized into SDS form, so learning begins from the identical point.

**What reproduction required here — the honesty part.** The authors released the core SDS optimizer (`sdslora/core.py`, pinned commit `7f38a75`) but **never released their vision experiment runner**. So we rebuilt the harness ourselves and disclosed every choice: ViT-Base-patch16-224, resize 224, random horizontal flip, trainable classifier head, 5 epochs, lr 5e-3, AdamW, effective batch 64, cosine decay, bf16 — all documented in `reproduce/README.md`. This matters: our verdict is about the claim *under a faithful reconstruction*, not a bit-exact rerun of unreleased code.

## Level 3 — The professor version: what we found

Full 36-run matrix on Modal L4s, exact metered cost **$1.86**, every run 5 epochs / 640 optimizer steps:

| method | rank 8 | rank 32 |
|---|---:|---:|
| LoRA | **80.66±0.37** | 82.09±0.16 |
| rsLoRA | 80.19±0.45 | 82.22±0.40 |
| LoRA+ | 79.86±0.43 | 76.91±2.77 |
| PiSSA | 79.97±0.55 | 81.36±0.95 |
| DoRA | 80.32±0.47 | 82.17±0.11 |
| SDS-LoRA | 80.33±0.27 | **83.01±0.34** |

**The picture is genuinely mixed — which is what makes it interesting:**
- **Rank 32 reproduces the claim direction**: SDS-LoRA is the best method (83.01), numerically close to the paper's 82.95, and beats plain LoRA in every paired seed (+0.92 mean).
- **Rank 8 does not**: plain LoRA (80.66) *exceeds* SDS-LoRA (80.33). The paper's headline number 80.41 is matched almost exactly by SDS-LoRA itself (80.33) — but the *comparative* claim fails because the baseline landscape differs from the paper's.
- Under the predeclared decision rule (the claim requires superiority at both ranks), the verdict is **falsified overall**, with the harness-reconstruction caveat disclosed at moderate confidence.

**Why this is a useful scientific result either way:** the paper's mechanism (orthonormalized gradient paths) does appear to help at higher rank — but the claim of consistent superiority is fragile to exactly the experimental details the authors didn't release. This is precisely the kind of finding reproduction exists to surface.

## Level 4 — How to read everything in this repo

| Artifact | What it is |
|---|---|
| `index.html` (Space front page) | Interactive audit dashboard + mechanism explainer — start here |
| `analysis/RESULTS.md` | Full statistical report with seed-paired analysis |
| `reproduce/modal_run.py` | One command reproduces the whole 36-run matrix |
| `reproduce/train_vision.py` | The reconstructed harness — every assumption documented |
| raw per-run logs | All 36 runs, including the container preemption |
| `submission.yaml` | Machine-readable manifest for judges |

**Glossary:** rank = size of the adapter bottleneck (bigger = more capacity); seed = random initialization/dataloader variation; PEFT = parameter-efficient fine-tuning; orthonormal = directions at perfect right angles with equal length, so nothing gets stretched unevenly.
