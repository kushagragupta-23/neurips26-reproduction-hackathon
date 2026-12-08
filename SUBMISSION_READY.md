# SUBMISSION CHEAT SHEET — copy-paste ready. Deadline: Dec 13, 23:59 AoE.

## Form fields

**Paper 1 arXiv ID:** 2606.10406
**Paper 1 Space URL:** https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406

**Paper 2 arXiv ID:** 2606.16454
**Paper 2 Space URL:** https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454

## Your takeaway — READ IT, edit 2-3 words so it sounds like you, then paste:

Going into this, I assumed reproductions fail because experiments are hard to run. Ours failed for a more interesting reason. For FOGO, our control runs matched the paper almost exactly — Muon's forgetting was 7.42% versus the paper's 7.56% — so I know the pipeline was right. But FOGO itself reduced forgetting far less than claimed, and the cause turned out to be hidden in the official code: it silently picks weaker hyperparameters depending on the domain order, a configuration that doesn't match what the paper's appendix describes. For SDS-LoRA the split was different: the paper's mechanism itself checks out — we measured higher effective-rank gradients — but the accuracy advantage only holds at high rank. The biggest thing I'm taking away is that reproducibility is decided by small undocumented details, and that validating controls is what lets you trust a falsification.

## If the form asks for verdicts:
- 2606.10406 (FOGO): FALSIFIED
- 2606.16454 (SDS-LoRA): FALSIFIED (partial — holds at rank 32, fails at rank 8)

## If the form asks about compute/agent:
- Agent: Devin (SWE-2.1-Max), human involvement: steering
- Compute: Modal, ~$12 total metered (billing exports inside both Spaces)
- Trace: https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-agent-traces

## Bonus build artifact (live demo, if the form allows extra links):
https://huggingface.co/spaces/kushagragupta1998/neurips26-forgetting-live

## Terms checkbox: read, then tick yourself. Done.
