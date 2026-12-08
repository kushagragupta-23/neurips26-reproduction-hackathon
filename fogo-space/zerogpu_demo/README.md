---
title: Watch Forgetting Live — FOGO explainer demo
emoji: 🧠
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
---

# Watch catastrophic forgetting happen — live

Interactive companion demo for the FOGO reproduction (arXiv 2606.10406).
A tiny CNN learns four synthetic visual domains sequentially; visitors watch
per-domain accuracy collapse in real time, then compare with ER-style replay —
the exact continual-learning mechanism the FOGO paper studies.

Full reproduction audit: https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406
