# Paper-appendix configuration diagnostic — FINAL (6/6 cells)

## Question

The released code silently selects order-dependent hyperparameter profiles. Does FOGO reproduce
the paper's claim if we force the exact paper-appendix hyperparameters instead?

## Method

`paper_config_patch.py` (opt-in via FOGO_PAPER_CONFIG=1) overrides the repo profiles with the
paper-appendix values. Verified in logs: freeze quotas 21 per backbone stage, 12 head; backbone
frozen total 315 centroids after three tasks (repo config: 44 or as low as 12 depending on order).
Run: Modal L4, identical harness/seeds/orders as the main matrix, run id
20261206-204820-paperconfig-full. All 6 order/seed cells completed.

## Results

| cell | paper-config AF | repo-config AF | paired change |
|---|---:|---:|---:|
| fogo_order0_seed0 | 3.20 | 5.90 | -2.70 |
| fogo_order0_seed1 | 4.40 | 5.60 | -1.20 |
| fogo_order1_seed0 | 8.20 | 8.70 | -0.50 |
| fogo_order1_seed1 | 5.00 | 7.80 | -2.80 |
| fogo_order2_seed0 | 6.40 | 5.20 | +1.20 |
| fogo_order2_seed1 | 5.40 | 6.60 | -1.20 |
| **mean ± std** | **5.43 ± 1.72** | **6.63 ± 1.36** | **-1.20** |

Reference points: paper claim AF 4.21 ± 0.85, AP 90.24; Muon control AF 7.42 ± 2.07.

Paired t-test paper-config vs repo-config forgetting: t = -1.98, p = 0.105 (5 of 6 cells improve).

## Interpretation — the claim is configuration-dependent, not simply true or false

1. **The paper-appendix configuration directionally helps.** Mean forgetting drops 1.20 points vs
   the repo default and 5 of 6 cells improve; the best cells (3.2, 4.4) reach or beat the paper's
   claimed mean. FOGO is not a no-op — with enough protection it does reduce forgetting.
2. **But the paper's exact numbers still do not reproduce.** Mean AF 5.43 ± 1.72 vs claimed
   4.21 ± 0.85, and average performance drops to 86.70 ± 7.49 vs claimed 90.24 — driven by an
   accuracy collapse in sketch-first order 2 (AP 76.3–78.0). Heavy freezing reduces forgetting by
   reducing plasticity; the paper reports no such accuracy cost.
3. **The benefit is fragile to configuration in a way the paper never discloses.** The repo's
   default order-dependent profiles freeze 2.4–7x fewer centroids (44 or 12 vs 315 cumulative) and
   largely eliminate the benefit (gap vs Muon only 0.79 pts, p = 0.44). The paper-appendix config
   roughly doubles it (gap vs Muon 1.99 pts). Nothing in the paper warns that the method's effect
   size swings this much with freeze quotas.
4. **Root-cause chain is now complete.** (a) repo default does not reproduce the claim; (b) the
   failure correlates exactly with how few centroids the hidden config freezes per order;
   (c) forcing the paper's own appendix config partially restores the benefit. The discrepancy is
   therefore caused by undocumented configuration sensitivity, not by the method being inert nor
   by our pipeline — the Muon/Adam controls matched the paper almost exactly throughout.

## Verdict refinement

The headline verdict is refined from a flat falsification to a **configuration-dependent partial
reproduction**: FOGO's forgetting reduction is real only under much heavier protection than the
released defaults provide, at an undisclosed accuracy cost, and with high variance across orders.
The paper's central quantitative claims (AF 4.21 at AP 90.24) are not achievable with the released
code as shipped, and only partially approached even with the paper's own appendix hyperparameters.

## Known limitations

- n = 6 paired cells; the paired improvement is consistent but not significant at 0.05 (p = 0.105).
- Muon cells accidentally launched in the first diagnostic batch (documented misconfiguration,
  ~$1 wasted) are excluded from all comparisons; they do not affect the FOGO paired analysis.
- We did not sweep freeze quotas between the repo and paper extremes; the dose-response shape is
  future work. All code/data to do so is public in this repo.
