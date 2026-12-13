"""
Analysis of the auto-labels of a batch of Booster T2 images.

  * statistics of the predicted labels on the batch (objects per image and class, scores);
  * comparison with the T2 tasks that have reference annotations in Label Studio (pre-annotated tasks
    and, if available, corrected tasks downloaded again after the manual update):
    precision / recall / F1 at IoU 0.5 and per-class counts;
  * figures: predictions on 6 batch images, predictions vs manual labels.

Usage: python eval_t2.py --batch_dir ../data/t2_batch --pred_dir ../out/t2 --assets ../out/figures
"""
import argparse
import json
import os
import re

import numpy as np
from PIL import Image

from common import CLASS_NAMES, iou_xywh, save_json
from predict_t2 import draw

LS2CAT = [(r"ball", 0), (r"goal", 1), (r"robot|k1|t2|booster|player", 2), (r"^l\b|^l[- ]", 3), (r"penalty", 4),
          (r"^t\b|^t[- ]", 5), (r"^x\b|^x[- ]", 6)]


def ls_to_idx(label):
    for pat, k in LS2CAT:
        if re.search(pat, label.strip(), re.I):
            return k
    return None


def manual_boxes(task):
    """Most complete non-cancelled human annotation of a task -> (boxes [N,4] px, classes [N])."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    # ignore the annotations created by our own upload (identical to the predictions)
    anns = [a for a in anns if not all(r.get("origin") == "prediction" for r in a.get("result", []))
            or task.get("_use_pred_origin")]
    if not anns:
        return None
    a = sorted(anns, key=lambda x: (len(x.get("result", [])), x.get("updated_at", "")))[-1]
    W, H = task["_size"]
    b, c = [], []
    for r in a["result"]:
        if r.get("type") != "rectanglelabels":
            continue
        k = ls_to_idx(r["value"]["rectanglelabels"][0])
        if k is None:
            continue
        v = r["value"]
        b.append([v["x"] * W / 100, v["y"] * H / 100, v["width"] * W / 100, v["height"] * H / 100])
        c.append(k)
    return np.array(b).reshape(-1, 4), np.array(c, int)


def match(pb, pc, sc, gb, gc, thr=0.5):
    """Greedy matching by decreasing score, same class, IoU >= thr."""
    tp = np.zeros(len(pb), bool)
    used = np.zeros(len(gb), bool)
    for i in np.argsort(-sc):
        cand = np.flatnonzero((gc == pc[i]) & ~used)
        if len(cand) == 0:
            continue
        ious = iou_xywh(np.repeat(pb[i:i + 1], len(cand), 0), gb[cand])
        j = int(np.argmax(ious))
        if ious[j] >= thr:
            tp[i], used[cand[j]] = True, True
    return tp, used


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_dir", required=True)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--assets", required=True)
    a = ap.parse_args()
    tasks = json.load(open(os.path.join(a.batch_dir, "tasks.json")))
    preds = {os.path.basename(r["filename"]): r for r in json.load(open(os.path.join(a.pred_dir, "t2_labels_with_scores.json")))}
    batch = [t for t in tasks if t.get("_in_batch", True)]
    # ---- statistics on the batch
    counts, n_obj, scores = np.zeros(7, int), [], []
    for t in batch:
        r = preds.get(t["_local_file"])
        if r is None:
            continue
        cats = [c - 1 for c in r["objects"]["category"]]
        counts += np.bincount(cats, minlength=7) if cats else 0
        n_obj.append(len(cats))
        scores += r["objects"].get("score", [])
    stats = {"batch_images": len(batch), "labelled_images": len(n_obj), "objects": int(counts.sum()),
             "objects_per_image": float(np.mean(n_obj)) if n_obj else 0, "images_without_objects": int(sum(n == 0 for n in n_obj)),
             "per_class": {CLASS_NAMES[k]: int(counts[k]) for k in range(7)},
             "score_mean": float(np.mean(scores)) if scores else None}
    # ---- comparison with manual annotations
    tot = {"tp": 0, "n_pred": 0, "n_gt": 0}
    per = {n: {"tp": 0, "n_pred": 0, "n_gt": 0} for n in CLASS_NAMES}
    used_tasks, figs = [], []
    for t in tasks:
        gt = manual_boxes(t)
        r = preds.get(t["_local_file"])
        if gt is None or r is None or len(gt[0]) == 0:
            continue
        W0, H0 = t["_size"]
        sx, sy = W0 / r["width"], H0 / r["height"]
        pb = np.array([[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in r["objects"]["bbox"]]).reshape(-1, 4)
        pc = np.array([c - 1 for c in r["objects"]["category"]], int)
        sc = np.array(r["objects"].get("score", [1.0] * len(pb)), float)
        tp, used = match(pb, pc, sc, *gt)
        tot["tp"] += int(tp.sum()); tot["n_pred"] += len(pb); tot["n_gt"] += len(gt[0])
        for k, n in enumerate(CLASS_NAMES):
            per[n]["tp"] += int(tp[pc == k].sum()); per[n]["n_pred"] += int((pc == k).sum())
            per[n]["n_gt"] += int((gt[1] == k).sum())
        used_tasks.append(t["id"])
        figs.append((t, pb, pc, sc, gt[0]))
    P = tot["tp"] / max(tot["n_pred"], 1)
    R = tot["tp"] / max(tot["n_gt"], 1)
    cmp = {"tasks": used_tasks, **tot, "precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-9), "per_class": per}
    save_json({"batch_stats": stats, "manual_comparison": cmp}, os.path.join(a.assets, "t2_summary.json"))
    print(json.dumps({"batch_stats": stats, "manual_comparison": {k: v for k, v in cmp.items() if k != "per_class"}}, indent=1))
    # ---- figures
    tmp = os.path.join(a.pred_dir, "fig_tmp")
    os.makedirs(tmp, exist_ok=True)

    def grid(items, out, cols=3, gt=False):
        paths = []
        for i, (t, pb, pc, sc, gb) in enumerate(items):
            img = np.asarray(Image.open(os.path.join(a.batch_dir, "images", t["_local_file"])).convert("RGB"))
            big = np.asarray(Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.BICUBIC))
            p = os.path.join(tmp, f"{t['id']}.png")
            draw(big, pb * 2, pc, sc, p, gt=gb * 2 if gt else None)
            paths.append(p)
        ims = [Image.open(p).convert("RGB") for p in paths]
        w, h = ims[0].size
        rows = int(np.ceil(len(ims) / cols))
        canvas = Image.new("RGB", (cols * w, rows * h), "white")
        for i, im in enumerate(ims):
            canvas.paste(im.resize((w, h)), ((i % cols) * w, (i // cols) * h))
        canvas.save(out)

    rng = np.random.default_rng(0)
    pick = [batch[i] for i in sorted(rng.choice(len(batch), size=min(6, len(batch)), replace=False))]
    items = []
    for t in pick:
        r = preds.get(t["_local_file"])
        W0, H0 = t["_size"]
        sx, sy = W0 / r["width"], H0 / r["height"]
        pb = np.array([[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in r["objects"]["bbox"]]).reshape(-1, 4)
        items.append((t, pb, np.array([c - 1 for c in r["objects"]["category"]], int),
                      np.array(r["objects"].get("score", [1] * len(pb))), None))
    grid(items, os.path.join(a.assets, "t2_examples.png"))
    if figs:
        grid(figs[:6], os.path.join(a.assets, "t2_vs_manual.png"), cols=min(3, len(figs)), gt=True)
    print("figures written to", a.assets)
