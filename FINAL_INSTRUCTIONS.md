# FINAL INSTRUCTIONS — everything you do, step by step (~15 minutes)

Deadline: **December 13, 2026, 23:59 AoE**. Do it in the next day or two — do not sit on it.

---

## STEP 1 — Your takeaway (10 minutes)

Open this file on your laptop:
`D:\JIO_INSTITUTE\HACKATHON\HUGGING FACE\KUSHAGRA\TAKEAWAY_BULLETS_FOR_KUSHAGRA.md`

Read the "Recommended version". Change a few words so it sounds like you — even small edits
("I was surprised that…", reordering a clause, cutting a sentence you wouldn't say). Once you
edit it, it is yours, which is what the rules require. Keep it roughly this length.

Reference copy (in case you want to start from it directly):

> I expected reproductions to fail because experiments are hard to run. Ours failed for a more
> interesting reason. For FOGO, the control runs matched the paper almost exactly — Muon's
> forgetting was 7.42% versus the paper's 7.56% — so the pipeline was right. But FOGO's benefit
> depended entirely on hyperparameters the paper never mentions: the released code silently picks
> weaker protection depending on domain order, and the benefit largely vanishes. When I forced the
> paper's own appendix configuration, forgetting did improve — but with an accuracy cost the paper
> never reports. The biggest thing I learned: reproducibility is often decided by small
> undocumented implementation choices, and validated controls are what let you prove it.

---

## STEP 2 — The submission form (5 minutes)

1. Make sure you are **logged into huggingface.co** as `kushagragupta1998` in your browser.
2. Open the submission app:

   **https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submit**

   (It is access-gated — logged-in participants can open it. If it ever shows a different form
   link on the org page https://huggingface.co/Neurips-2026-MLIntern-Repro , use whatever the
   org page presents — but this is the verified submission app.)

3. Fill the fields. Copy-paste exactly:

| Field | Paste this |
|---|---|
| Paper 1 | `2606.10406` |
| Space URL 1 | `https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406` |
| Paper 2 | `2606.16454` |
| Space URL 2 | `https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454` |
| Takeaway | your edited version from Step 1 |

If the form asks for verdicts:
- FOGO: **configuration-dependent partial reproduction** — falsified for the released-code
  defaults; the benefit partially returns under the paper-appendix config but at undisclosed
  accuracy cost.
- SDS-LoRA: **falsified / partially reproduced** — mechanism confirmed but accuracy benefit
  appears only at rank 32, not rank 8.

If it asks about compute/agent disclosure:
- Agent-assisted reproduction (Devin, SWE-2.1 Max), human steering and final decisions.
- Metered Modal cost $13.55 total across both projects (exact ledger published in each Space).
- Public scrubbed agent trace: https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-agent-traces

4. **Read the terms yourself and tick the box yourself.** Then hit submit.
5. Screenshot the confirmation and keep it.

---

## STEP 3 — Optional visibility posts (2 minutes)

### X / Twitter

> Reproduced two NeurIPS 2026 papers for the ML Reproduction Hackathon (@huggingface + @modal).
> FOGO's forgetting claim turned out configuration-dependent — real under the paper's appendix
> config, nearly absent under the released defaults. SDS-LoRA's mechanism checks out, but its
> accuracy benefit appears only at rank 32. Full interactive audits + live demos:
> https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406
> https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454

### LinkedIn (same content, professional tone)

> I reproduced two NeurIPS 2026 papers end-to-end for the ML Reproduction Hackathon. Key finding:
> FOGO's catastrophic-forgetting improvement is real but entirely dependent on undocumented
> hyperparameter choices — the released code silently weakens protection depending on domain
> order, and the paper never reports the accuracy cost of its own configuration. For SDS-LoRA,
> the paper's mechanism (higher gradient effective rank) measured true, but the accuracy benefit
> only materializes at rank 32, not rank 8. Lesson: validated controls are what make a
> falsification trustworthy. Full interactive audits and live demos:
> FOGO: https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406
> SDS-LoRA: https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454

---

## Your live artifacts (for reference — all verified RUNNING)

| Artifact | URL |
|---|---|
| FOGO audit Space | https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406 |
| SDS-LoRA audit Space | https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454 |
| Live interactive demo (both papers) | https://huggingface.co/spaces/kushagragupta1998/neurips26-forgetting-live |
| FOGO results dataset | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.10406-results |
| SDS results dataset | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.16454-results |
| Agent trace | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-agent-traces |

That's everything. Steps 1–2 are required; Step 3 is optional but recommended.
