"""Dataset statistics (objects per class and split, box sizes) + sample figures."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import viz
from common import CLASS_NAMES, OUT_DIR, PREP_DIR, ensure_dir, load_annotations, load_json, save_json

if __name__ == "__main__":
    out = ensure_dir(OUT_DIR, "stats")
    stats = {}
    sizes = {}
    for sp in ["train", "valid", "test"]:
        ann = load_annotations(sp)
        y = np.load(os.path.join(PREP_DIR, sp, "cls_y.npy"))
        box = np.load(os.path.join(PREP_DIR, sp, "cls_box_orig.npy"))
        res = {(r["width"], r["height"]) for r in ann}
        stats[sp] = {"images": len(ann), "objects": int(len(y)),
                     "per_class": np.bincount(y, minlength=7).tolist(),
                     "objects_per_image": float(len(y) / len(ann)),
                     "resolutions": sorted([f"{w}x{h}" for w, h in res]),
                     "median_box_px_per_class": [float(np.median(np.maximum(box[y == c, 2], box[y == c, 3])))
                                                 if (y == c).any() else None for c in range(7)]}
        sizes[sp] = (y, np.maximum(box[:, 2], box[:, 3]))
    stats["prep_info"] = load_json(os.path.join(PREP_DIR, "prep_info.json"))
    save_json(stats, os.path.join(out, "dataset_stats.json"))
    # class distribution plot
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    w = 0.27
    for k, sp in enumerate(["train", "valid", "test"]):
        ax[0].bar(np.arange(7) + (k - 1) * w, stats[sp]["per_class"], width=w, label=sp)
    ax[0].set_xticks(range(7))
    ax[0].set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax[0].set_ylabel("# objects")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Objects per class", fontsize=10)
    y, s = sizes["train"]
    ax[1].boxplot([s[y == c] for c in range(7)], showfliers=False)
    ax[1].set_yscale("log")
    ax[1].set_xticks(range(1, 8))
    ax[1].set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("max(w, h) [px, original]")
    ax[1].set_title("Object size (train)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "class_distribution.png"), dpi=160)
    plt.close(fig)
    viz.mosaic_cls("train", 6, os.path.join(out, "cls_samples.png"))
    viz.mosaic_reg("train", 24, os.path.join(out, "reg_samples.png"),
                   title="Regression patches (random size/position) with target box")
    print(stats)
