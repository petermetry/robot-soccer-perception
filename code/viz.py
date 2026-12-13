"""Plotting helpers (sample mosaics, learning curves, confusion matrices)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from common import CLASS_NAMES, PREP_DIR, ensure_dir


def mosaic_cls(split="train", n_per_class=6, out=None, prep_dir=PREP_DIR, seed=0):
    d = os.path.join(prep_dir, split)
    Xs = np.load(os.path.join(d, "cls_X_sq.npy"), mmap_mode="r")
    Xw = np.load(os.path.join(d, "cls_X_wp.npy"), mmap_mode="r")
    y = np.load(os.path.join(d, "cls_y.npy"))
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASS_NAMES), 2 * n_per_class, figsize=(2 * n_per_class * 0.9, len(CLASS_NAMES) * 1.0))
    for c, name in enumerate(CLASS_NAMES):
        idx = np.flatnonzero(y == c)
        pick = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(n_per_class):
            for k, X in enumerate([Xs, Xw]):
                ax = axes[c, 2 * j + k]
                ax.axis("off")
                if j < len(pick):
                    ax.imshow(X[pick[j]])
        axes[c, 0].set_title(name, fontsize=8, loc="left")
    plt.suptitle("Classification crops: (square context | warped) pairs", fontsize=9)
    plt.tight_layout()
    if out:
        plt.savefig(out, dpi=130)
    plt.close(fig)


def mosaic_reg(split="train", n=24, out=None, prep_dir=PREP_DIR, pred=None, idx=None, seed=0, title=None):
    d = os.path.join(prep_dir, split)
    X = np.load(os.path.join(d, "reg_X.npy"), mmap_mode="r")
    t = np.load(os.path.join(d, "reg_t.npy"))
    y = np.load(os.path.join(d, "reg_y.npy"))
    S = X.shape[1]
    rng = np.random.default_rng(seed)
    if idx is None:
        idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    cols = 8
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.55))
    for a, i in zip(axes.ravel(), list(idx) + [None] * (rows * cols - len(idx))):
        a.axis("off")
        if i is None:
            continue
        a.imshow(X[i])
        x0, y0, w, h = t[i] * S
        a.add_patch(patches.Rectangle((x0, y0), w, h, fill=False, ec="lime", lw=1.2))
        if pred is not None:
            px, py, pw, ph = pred[i] * S
            a.add_patch(patches.Rectangle((px, py), pw, ph, fill=False, ec="red", lw=1.2, ls="--"))
        a.set_title(CLASS_NAMES[y[i]], fontsize=7)
    if title:
        plt.suptitle(title, fontsize=9)
    plt.tight_layout()
    if out:
        plt.savefig(out, dpi=130)
    plt.close(fig)


def plot_histories(hists, labels, key, out, title=None, ylabel=None):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for h, lab in zip(hists, labels):
        ax.plot(np.arange(1, len(h[key]) + 1), h[key], label=lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel or key)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(cm, out, names=CLASS_NAMES, title=None, normalize=True):
    cm = np.asarray(cm, dtype=float)
    M = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}" if normalize else int(v), ha="center", va="center",
                    fontsize=6.5, color="white" if v > 0.6 * M.max() else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if title:
        ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
