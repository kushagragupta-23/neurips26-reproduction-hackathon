# FINAL TAKEAWAY DRAFT — read, edit 2-3 words into your own voice, then paste in the form

## Recommended version (matches the final refined verdict)

> I expected reproductions to fail because experiments are hard to run. Ours failed for a more
> interesting reason. For FOGO, the control runs matched the paper almost exactly — Muon's
> forgetting was 7.42% versus the paper's 7.56% — so the pipeline was right. But FOGO's benefit
> depended entirely on hyperparameters the paper never mentions: the released code silently picks
> weaker protection depending on domain order, and the benefit largely vanishes. When I forced the
> paper's own appendix configuration, forgetting did improve — but with an accuracy cost the paper
> never reports. The biggest thing I learned: reproducibility is often decided by small
> undocumented implementation choices, and validated controls are what let you prove it.

## Shorter alternative

> Our controls reproduced the paper almost exactly, but FOGO's forgetting claim turned out to be
> configuration-dependent: real under heavy protection, nearly absent under the released defaults,
> and always with an undisclosed accuracy cost. I learned that reproducibility hinges on small
> implementation details papers don't mention, and that validated controls are what make such a
> finding trustworthy rather than a guess.

## For SDS-LoRA (if the form asks per-project)

> The paper's mechanism is real — we measured SDS-LoRA gradients keeping higher effective rank
> than plain LoRA, and the gap widens exactly where accuracy improves. But the accuracy claim only
> holds at rank 32, not rank 8, so the paper is half-right and we can now say precisely why.
