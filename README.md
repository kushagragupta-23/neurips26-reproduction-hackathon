# NeurIPS 2026 ML Reproduction Hackathon — Kushagra Gupta

End-to-end reproductions of two NeurIPS 2026 papers, executed on Modal with full audit trails,
interactive explainers, and exact billing. Agent-assisted (Devin, human-steered); total metered
cost **$13.55**.

## Live artifacts

Org-namespace mirrors (official hackathon presence): [FOGO](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2606.10406) · [SDS-LoRA](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2606.16454)


| Artifact | Link |
|---|---|
| FOGO audit Space | https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406 |
| SDS-LoRA audit Space | https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454 |
| Live interactive demo (both papers) | https://huggingface.co/spaces/kushagragupta1998/neurips26-forgetting-live |
| FOGO results dataset (logs, metrics, billing) | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.10406-results |
| SDS-LoRA results dataset | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-2606.16454-results |
| Public agent trace | https://huggingface.co/datasets/kushagragupta1998/neurips26-repro-agent-traces |

## Findings

**FOGO (arXiv 2606.10406, PACS domain-incremental continual learning) — configuration-dependent
partial reproduction.** Control runs matched the paper almost exactly (Muon forgetting 7.42 vs
paper 7.56), validating the pipeline. But FOGO's forgetting reduction depends on undocumented
order-dependent hyperparameter profiles in the released code: under the shipped defaults the
benefit over Muon is statistically indistinguishable from zero (0.79 pts, p=0.44). Forcing the
paper-appendix configuration (315 frozen centroids vs 44/12) partially restores the benefit
(5/6 cells improve, best cells reach the paper range) — but at an undisclosed accuracy cost
(sketch-first AP collapses to 76–78 vs claimed 90.24). See `fogo-space/analysis/PAPERCONFIG_DIAGNOSTIC.md`.

**SDS-LoRA (arXiv 2606.16454, Stanford Cars x ViT-Base PEFT) — mechanism confirmed, accuracy
claim only partially reproduced.** Direct measurement shows SDS-LoRA gradients maintain higher
effective rank than plain LoRA, and the utilization gap widens exactly at rank 32 — where the
accuracy benefit appears (p<0.0001) — while at rank 8 there is no benefit (p=0.22). The paper's
mechanism is real; its accuracy claim is rank-dependent in a way the paper does not disclose.
See `sds-lora-space/analysis/RESULTS.md`.

## Repo layout

- `fogo-space/` — everything for the FOGO entry: reproduction runners (`reproduce/`), analysis,
  dashboard source, tutorial, ZeroGPU live demo, submission manifest
- `sds-lora-space/` — same for SDS-LoRA, including the gradient effective-rank mechanism probe
- upstream clones (`FOGO/`, `SDS-LoRA/`) and paper PDFs are gitignored; reproduction patches
  and runners are self-contained in the space folders

## Reproduce

Each entry is one command on Modal (requires a Modal account; ~$5-12 metered depending on scope):
see `fogo-space/reproduce/README.md` and the tutorial inside each Space.
