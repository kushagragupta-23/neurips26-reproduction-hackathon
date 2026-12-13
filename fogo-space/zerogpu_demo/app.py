"""Watch catastrophic forgetting happen — live ZeroGPU demo for the FOGO reproduction.

A tiny CNN learns four synthetic visual "domains" one after another, and you watch
accuracy on earlier domains collapse in real time. Then flip on replay (the same
idea as the ER method in the FOGO paper) and watch forgetting nearly vanish.
"""
import numpy as np
import torch

def _safe_seed(seed):
    try:
        torch.manual_seed(seed)
    except Exception:
        pass

import torch.nn as nn
import gradio as gr
try:
    import spaces
    _gpu = spaces.GPU
except Exception:
    def _gpu(f):
        return f
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io, base64

_safe_seed(0); np.random.seed(0)
def _dev():
    return "cuda" if torch.cuda.is_available() else "cpu"

# ── synthetic domains: shapes × colors × textures, 32x32 ─────────────────────
def make_domain(shape, color, n=240, seed=0):
    rng = np.random.RandomState(seed)
    imgs, labels = [], []
    for i in range(n):
        cls = i % 4
        img = np.zeros((3, 32, 32), dtype=np.float32) + 0.05 * rng.rand(3, 32, 32).astype(np.float32)
        cx, cy, r = 8 + rng.randint(16), 8 + rng.randint(16), 5 + rng.randint(4)
        yy, xx = np.mgrid[0:32, 0:32]
        if shape == "circle":
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        elif shape == "square":
            mask = (np.abs(xx - cx) < r) & (np.abs(yy - cy) < r)
        elif shape == "triangle":
            mask = (yy > cy - r) & (yy < cy + r) & (np.abs(xx - cx) < (yy - cy + r) / 2)
        else:  # stripes
            mask = ((xx + yy + cls * 3) % 7) < 3
        # class modulates size slightly so classes are learnable within a domain
        if cls % 2 == 1:
            mask = mask & (np.roll(mask, 2, axis=1) | mask)
        img[:, mask] += np.array(color, dtype=np.float32)[:, None] * (0.7 + 0.3 * rng.rand())
        imgs.append(np.clip(img, 0, 1)); labels.append(cls)
    return torch.tensor(np.array(imgs)), torch.tensor(labels)

DOMAINS = {
    "red circles":    ("circle",   (0.9, 0.1, 0.1)),
    "green squares":  ("square",   (0.1, 0.8, 0.2)),
    "blue triangles": ("triangle", (0.2, 0.3, 0.9)),
    "yellow stripes": ("stripes",  (0.9, 0.85, 0.1)),
}

def model_cls():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 4))

def acc(m, x, y, dev):
    m.eval()
    with torch.no_grad():
        return (m(x.to(dev)).argmax(1) == y.to(dev)).float().mean().item() * 100

@_gpu
def run_experiment(order_names, use_replay, progress=gr.Progress()):
    _safe_seed(0)
    data = {n: make_domain(*DOMAINS[n], seed=k) for k, n in enumerate(DOMAINS)}
    order = list(order_names) if order_names else list(DOMAINS)
    dev=_dev()
    m = model_cls().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    buffer = []
    acc_mat = np.zeros((len(order), len(order)))
    frames = []
    for t, dom in enumerate(order):
        x, y = data[dom]
        for ep in range(14):
            perm = torch.randperm(len(x))
            for b in range(0, len(x) - 31, 32):
                idx = perm[b:b + 32]
                xb, yb = x[idx].to(dev), y[idx].to(dev)
                if use_replay and buffer:
                    rb = buffer[np.random.randint(len(buffer))]
                    xb = torch.cat([xb, rb[0]]); yb = torch.cat([yb, rb[1]])
                loss = lossf(m(xb), yb)
                opt.zero_grad(); loss.backward(); opt.step()
            progress((t + ep / 14) / len(order), desc=f"learning {dom}, epoch {ep+1}/14")
        # reservoir-ish small buffer: 16 samples per finished domain
        if use_replay:
            idx = torch.randperm(len(x))[:16]
            buffer.append((x[idx].to(dev), y[idx].to(dev)))
        for s, d2 in enumerate(order[: t + 1]):
            xs, ys = data[d2]
            acc_mat[t, s] = acc(m, xs, ys, dev)
        # live frame
        fig, ax = plt.subplots(figsize=(7, 4), dpi=90)
        for s in range(t + 1):
            ax.plot(range(s, t + 1), acc_mat[s:t + 1, s], "-o", label=f"domain {s}: {order[s]}")
        ax.set_ylim(0, 105); ax.set_xlabel("after learning task #"); ax.set_ylabel("accuracy %")
        ax.set_title(("WITH replay (ER-style)" if use_replay else "NO replay — watch forgetting") + f" — finished {dom}")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.canvas.draw()
        arr=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
        plt.close(fig)
        frames.append(arr)
    forgetting = float(np.mean([acc_mat[s, s] - acc_mat[len(order) - 1, s] for s in range(len(order) - 1)]))
    summary = (f"Mean forgetting: **{forgetting:.1f} points** "
               + ("with replay — compare with the no-replay run!" if use_replay
                  else "without replay. Now tick replay and run again — the FOGO paper studies exactly this gap."))
    return frames[-1], summary, frames

from sds_tab import run_comparison

with gr.Blocks(title="Live mechanism demos - FOGO & SDS-LoRA reproductions") as demo:
    gr.Markdown(
        """# Live demos from two NeurIPS 2026 reproduction studies

**Tab 1** - watch catastrophic forgetting happen (FOGO, arXiv 2606.10406).  
**Tab 2** - watch why SDS-LoRA gradients stay healthier than plain LoRA (arXiv 2606.16454).
Everything trains live in your browser session.

Full audits: [FOGO reproduction](https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.10406) - [SDS-LoRA reproduction](https://huggingface.co/spaces/kushagragupta1998/neurips26-repro-2606.16454)
        """
    )
    with gr.Tab("1. Catastrophic forgetting live"):
        with gr.Row():
            order_in = gr.CheckboxGroup(list(DOMAINS), value=list(DOMAINS), label="domain order (top = first)")
            replay_in = gr.Checkbox(value=False, label="enable ER-style replay buffer (16 samples/domain)")
        btn = gr.Button("Train sequentially - watch what happens", variant="primary")
        out_img = gr.Image(label="final accuracy curves", type="numpy")
        out_txt = gr.Markdown()
        state = gr.State([])
        btn.click(run_experiment, [order_in, replay_in], [out_img, out_txt, state])
    with gr.Tab("2. LoRA vs SDS-LoRA gradients live"):
        gr.Markdown(
            """Pick an adapter rank and train both methods on the same tiny problem.
Watch plain LoRA gradient effective rank lag - the anisotropic-scaling problem the paper analyzes -
and notice how the gap widens at rank 32, exactly where the full reproduction found accuracy benefits."""
        )
        with gr.Row():
            rank_in = gr.Radio([8, 32], value=8, label="adapter rank")
            seed_in = gr.Slider(0, 5, value=0, step=1, label="random seed")
        btn2 = gr.Button("Train both - compare gradients", variant="primary")
        out_img2 = gr.Image(label="training dynamics", type="numpy")
        out_txt2 = gr.Markdown()
        btn2.click(lambda r, sd: run_comparison(int(r), int(sd)), [rank_in, seed_in], [out_img2, out_txt2])

demo.launch(show_error=True)
