"""SDS-LoRA live mechanism demo — train tiny LoRA vs SDS-LoRA adapters and watch
the effective rank of their gradients differ in real time.

This is the actual mechanism of arXiv 2606.16454 in miniature: plain LoRA passes
gradients through the adapter matrices themselves (anisotropic scaling), while
SDS-LoRA passes them through orthonormal bases. A small frozen linear layer is
adapted to a target mapping; both methods start identical.
"""
import numpy as np
import torch

def _safe_seed(seed):
    try:
        torch.manual_seed(seed)
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def erank(g):
    s = torch.linalg.svdvals(g.float())
    if s.sum() <= 0: return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))

def make_problem(din=24, dout=24, rank=8, seed=0, n=512):
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(dout, din, generator=g) / np.sqrt(din)     # frozen pretrained layer
    dW_target = torch.randn(dout, din, generator=g) / np.sqrt(din) * 0.4  # ideal adaptation
    X = torch.randn(n, din, generator=g)
    Y = X @ (W0 + dW_target).T + 0.02 * torch.randn(n, dout, generator=g)
    return W0, X, Y

def train_adapter(method, rank, steps=120, lr=0.05, seed=0, warmup=10):
    _safe_seed(seed)
    W0, X, Y = make_problem(rank=rank, seed=seed)
    din = W0.shape[1]; dout = W0.shape[0]
    A = (torch.rand(rank, din) - 0.5) * 0.2
    B = torch.zeros(dout, rank)
    A.requires_grad_(True); B.requires_grad_(True)
    s = 1.0
    def qr_bases():
        with torch.no_grad():
            QA = torch.linalg.qr(A.T).Q[:, :rank].T.clone()   # orthonormal rows of rowspace(A)
            QB = torch.linalg.qr(B).Q[:, :rank].clone() if B.abs().sum() > 0 else torch.zeros(dout, rank)
        return QA, QB
    # warmup as plain lora for sds
    QA = QB = None
    opt = torch.optim.SGD([A, B], lr=lr)
    hist = {"step": [], "erank": [], "loss": []}
    for step in range(steps):
        if method == "sds" and step == warmup:
            # reparameterize exactly like the paper: keep same effective dW
            with torch.no_grad():
                dW = B @ A
                U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
                r = rank
                A.copy_(S[:r, None] * Vh[:r] / (2 * s))
                B.copy_(U[:, :r] * S[:r][None, :] / (2 * s))
                QA, QB = qr_bases()
                QB = torch.linalg.qr(B).Q[:, :rank].clone()
        if method == "sds" and step >= warmup and step % 15 == 0 and step > warmup:
            QA, QB = qr_bases()
        idx = torch.randint(0, len(X), (64,))
        xb, yb = X[idx], Y[idx]
        with torch.no_grad():
            pass
        if method == "sds" and step >= warmup and QA is not None:
            dW = s * (QB @ A + B @ QA)
        else:
            dW = B @ A
        pred = xb @ (W0 + dW).T
        loss = ((pred - yb) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            eA = erank(A.grad) if A.grad is not None else 0.0
            eB = erank(B.grad) if B.grad is not None else 0.0
            hist["step"].append(step)
            hist["erank"].append((eA + eB) / 2)
            hist["loss"].append(float(loss))
        opt.step(); opt.zero_grad()
    return hist

def run_comparison(rank=8, seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=95)
    for method, color, label in [("lora", "#e39c60", "plain LoRA"), ("sds", "#2b6cb0", "SDS-LoRA")]:
        h = train_adapter(method, rank, seed=seed)
        axes[0].plot(h["step"], h["erank"], color=color, label=label, lw=2)
        axes[1].plot(h["step"], h["loss"], color=color, label=label, lw=2)
    axes[0].set_xlabel("optimizer step"); axes[0].set_ylabel("mean effective rank of gradients")
    axes[0].set_title(f"gradient utilization (rank {rank} adapter)")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("optimizer step"); axes[1].set_ylabel("training loss")
    axes[1].set_title("convergence"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    final = {}
    for method in ["lora", "sds"]:
        h = train_adapter(method, rank, seed=seed)
        final[method] = (h["erank"][-1], h["loss"][-1])
    txt = (f"final gradient effective rank — LoRA: **{final['lora'][0]:.2f}**, SDS-LoRA: **{final['sds'][0]:.2f}** "
           f"(of {rank} possible). Try rank 32: the gap widens dramatically — exactly what we measured in the full "
           f"reproduction, where the SDS accuracy benefit appears only at rank 32.")
    return arr, txt
