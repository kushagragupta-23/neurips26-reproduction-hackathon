# Public agent trace � NeurIPS 2026 reproduction projects

This is a structured, privacy-scrubbed trace of the agentic reproduction work. It preserves decisions, commands, failures, app IDs, and artifact locations while removing tokens, personal paths, private links, and invite codes.

## Major chronology

1. Verified hackathon rules, paper list, duplicate policy, compute constraints, and artifact requirements.
2. Selected FOGO (2606.10406) and SDS-LoRA Stanford Cars (2606.16454); rejected switching both projects after comparing effect sizes, official code availability, dataset risk, and compute cost.
3. Built and dry-run-validated Modal harnesses; no GPU spend before smoke tests.
4. SDS-LoRA smoke passed all six method wirings; full 36-run matrix completed under Modal app ap-7O6vLYA1Sb5zcFmX66Bzwt.
5. FOGO smoke initially failed because datasets 3.6.0/pyarrow conflicted with NumPy 1.26.4; fixed with datasets 2.21.0 and pyarrow 17.0.0. Failure evidence preserved.
6. FOGO smoke passed under app ap-0BFuvKAOQid60BIsZJiSt7.
7. FOGO full sequential run launched under ap-odVF53lFTuPuOaDxVxVEJp, then was stopped after the first cell because sequential execution would take many hours. A parallel one-cell-per-container replacement was launched under ap-bUNWiaPi0nAbAW0ndH04V5; the duplicate/partial compute is disclosed in the ledger.
8. Public result datasets and static audit/explainer Spaces were generated and uploaded. Final numerical verdicts are in each Space rather than this trace.

## Privacy scrub

No HF/Modal tokens, personal invite links, e-mail addresses, or local user paths are intentionally included. Local machine paths are represented only as `<LOCAL_PATH>` when unavoidable.


## Final experiment chronology (2026-12-06)

9. SDS-LoRA full matrix completed 36/36; verdict falsified overall (rank-8 plain LoRA exceeds SDS-LoRA; rank-32 SDS best). Exact metered cost $1.86 (app ap-7O6vLYA1Sb5zcFmX66Bzwt). Detailed report, seed-paired analysis, billing ledger, mechanism explainer, and structured submission manifest published.
10. FOGO full matrix completed 18/18 under parallel app ap-bUNWiaPi0nAbAW0ndH04V5 ($5.60 metered). Verdict falsified: AF gap 0.78 vs paper ~3.35; Muon/Adam controls matched paper almost exactly.
11. Root-cause analysis found the upstream repo's order-dependent FOGO hyperparameter profiles conflict with the single paper-appendix configuration. A confirmatory diagnostic rerunning all six ER cells with paper-appendix hyperparameters was launched (app ap-YJRxvGtEy1QWXjOvpXeGJv); results in analysis/PAPERCONFIG_DIAGNOSTIC.md.
12. Dashboards, interactive explainers, exact billing exports, structured manifests, and failure logs were published to the two Spaces and results datasets.

Decision log highlights: projects kept after verification (FOGO+SDS-LoRA over ComCLIP); sequential FOGO run stopped deliberately to save wall-time with cost disclosed; Modal volume download bug (--force) found and fixed; no tokens/PII published.
