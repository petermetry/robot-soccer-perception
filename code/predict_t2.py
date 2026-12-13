"""
Auto-labelling of new images (Booster T2) with the classification and regression models.

The Part-1 models are not detectors (the classifier needs a box, the regressor needs
a class), so they are combined into a simple sliding-window detector:

  1. multi-scale square windows over the image (same 640-px resolution as training);
  2. 8-class classifier (7 object classes + background) scores every window;
  3. for windows whose best object class has probability >= --win_thr, a context patch
     (1.75x the window, i.e. inside the regressor's training range) is fed to the
     class-conditioned regressor, which refines the bounding box;
  4. the refined box is re-classified (verification) -> final class and score;
  5. class-wise non-maximum suppression.

Output: annotations in the HSLVision format (one record per image with image_id,
filename, width, height and objects{id, area, bbox[x,y,w,h], category}).

Usage examples
  python predict_t2.py --images DIR_WITH_T2_IMAGES --out out/t2 --max_images 50
  python predict_t2.py --parquet t2-00000.parquet --out out/t2
  python predict_t2.py --eval_hsl 100 --eval_split valid --final_thr 0.3   # tune score threshold
  python predict_t2.py --eval_hsl 150 --eval_split test --final_thr 0.3    # quantitative check
"""
import argparse
import glob
import io
import os
import time

import numpy as np
import tensorflow as tf
from PIL import Image

from common import (CLASS_NAMES, IDX2CAT, NUM_CLASSES, OUT_DIR, ImageStore, clip_box, crop_resize,
                    ensure_dir, iou_xywh, load_annotations, load_json, save_json)

MAX_SIDE = 640


def nms(boxes, scores, thr, iomin_thr=None):
    """Greedy non-maximum suppression. A box is suppressed if its IoU with a better box
    exceeds `thr` or (optionally) if it is mostly contained in it / contains it
    (intersection over the smaller area > iomin_thr)."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        a = np.repeat(boxes[i:i + 1], len(order) - 1, 0)
        b = boxes[order[1:]]
        ious = iou_xywh(a, b)
        drop = ious >= thr
        if iomin_thr is not None:
            iw = np.clip(np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
            ih = np.clip(np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
            iomin = iw * ih / np.maximum(np.minimum(a[:, 2] * a[:, 3], b[:, 2] * b[:, 3]), 1e-9)
            drop |= iomin >= iomin_thr
        order = order[1:][~drop]
    return np.array(keep, dtype=int)


class SlidingWindowDetector:
    def __init__(self, cls_model, reg_model, cls_size, reg_size, reg_fusion="late", min_side=12.0,
                 scale_step=1.41, stride_frac=0.4, win_thr=0.5, final_thr=0.5, nms_iou=0.4, reg_ctx=1.75,
                 margin=0.15, max_det=50, batch=1024):
        self.cls, self.reg = cls_model, reg_model
        self.cs, self.rs, self.fusion = cls_size, reg_size, reg_fusion
        self.min_side, self.step, self.stride = min_side, scale_step, stride_frac
        self.win_thr, self.final_thr, self.nms_iou = win_thr, final_thr, nms_iou
        self.reg_ctx, self.margin, self.max_det, self.batch = reg_ctx, margin, max_det, batch

    def windows(self, W, H):
        out, L = [], self.min_side
        while L <= max(W, H):
            s = L * self.stride
            xs = np.arange(-0.15 * L, W - 0.85 * L + 1e-6, s)
            ys = np.arange(-0.15 * L, H - 0.85 * L + 1e-6, s)
            gx, gy = np.meshgrid(xs, ys)
            out.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, L)], 1))
            L *= self.step
        return np.concatenate(out)

    def _classify(self, pil, img, wins):
        crops = np.stack([crop_resize(img, x, y, L, self.cs, pil=pil) for x, y, L in wins])
        return self.cls.predict(crops, batch_size=self.batch, verbose=0)

    def detect(self, img):
        H, W = img.shape[:2]
        pil = Image.fromarray(img)
        wins = self.windows(W, H)
        P = self._classify(pil, img, wins)
        c = P[:, :NUM_CLASSES].argmax(1)
        p = P[np.arange(len(P)), c]
        sel = p >= self.win_thr
        info = {"windows": int(len(wins)), "candidates": int(sel.sum())}
        if sel.sum() == 0:
            return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), info
        wins, c, p = wins[sel], c[sel], p[sel]
        # --- box refinement with the class-conditioned regressor ---
        Lr = wins[:, 2] * self.reg_ctx
        cx, cy = wins[:, 0] + wins[:, 2] / 2, wins[:, 1] + wins[:, 2] / 2
        rx0, ry0 = cx - Lr / 2, cy - Lr / 2
        patches = np.stack([crop_resize(img, x, y, L, self.rs, pil=pil) for x, y, L in zip(rx0, ry0, Lr)])
        oh = tf.one_hot(c, NUM_CLASSES).numpy()
        inp = patches if self.fusion == "none" else {"image": patches, "cls": oh}
        R = self.reg.predict(inp, batch_size=self.batch, verbose=0)
        boxes = np.stack([rx0 + (R[:, 0] - R[:, 2] / 2) * Lr, ry0 + (R[:, 1] - R[:, 3] / 2) * Lr,
                          R[:, 2] * Lr, R[:, 3] * Lr], 1)
        boxes = np.array([clip_box(b, W, H) for b in boxes])
        ok = (boxes[:, 2] >= 2) & (boxes[:, 3] >= 2)
        boxes, c, p = boxes[ok], c[ok], p[ok]
        if len(boxes) == 0:
            return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), info
        # --- verification: classify the refined box with the usual square context crop ---
        side = np.maximum(boxes[:, 2], boxes[:, 3]) * (1 + 2 * self.margin)
        side = np.maximum(side, 8.0)
        vw = np.stack([boxes[:, 0] + boxes[:, 2] / 2 - side / 2, boxes[:, 1] + boxes[:, 3] / 2 - side / 2, side], 1)
        V = self._classify(pil, img, vw)
        c2 = V[:, :NUM_CLASSES].argmax(1)
        s2 = V[np.arange(len(V)), c2]
        score = np.sqrt(s2 * np.where(c2 == c, p, p * 0.5))
        keep = score >= self.final_thr
        boxes, c2, score = boxes[keep], c2[keep], score[keep]
        # --- class-wise NMS ---
        fb, fc, fs = [], [], []
        for k in range(NUM_CLASSES):
            m = c2 == k
            if m.sum() == 0:
                continue
            ki = nms(boxes[m], score[m], self.nms_iou, iomin_thr=0.7)
            fb.append(boxes[m][ki]), fc.append(np.full(len(ki), k)), fs.append(score[m][ki])
        if not fb:
            return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), info
        fb, fc, fs = np.concatenate(fb), np.concatenate(fc), np.concatenate(fs)
        # class-agnostic NMS: one object should not receive two different labels
        ki = nms(fb, fs, 0.6)
        fb, fc, fs = fb[ki], fc[ki], fs[ki]
        o = np.argsort(-fs)[: self.max_det]
        return fb[o], fc[o], fs[o], info


def to_hsl_record(image_id, filename, W0, H0, boxes640, cls_idx, scores, scale, with_scores=False):
    b = boxes640 / scale
    rec = {"image_id": int(image_id), "filename": filename, "width": int(W0), "height": int(H0),
           "objects": {"id": list(range(1, len(b) + 1)),
                       "area": [float(w * h) for _, _, w, h in b],
                       "bbox": [[round(float(v), 2) for v in bb] for bb in b],
                       "category": [int(IDX2CAT[int(k)]) for k in cls_idx]}}
    if with_scores:
        rec["objects"]["score"] = [round(float(s), 4) for s in scores]
    return rec


def prep_image(pil, upscale=True):
    """Same pre-processing as for HSLVision: longer side brought to 640 px. Smaller images
    (the T2 images are 300x247) are up-scaled so that objects have the pixel size seen in training."""
    pil = pil.convert("RGB")
    W0, H0 = pil.size
    s = MAX_SIDE / max(W0, H0)
    if not upscale:
        s = min(1.0, s)
    if s != 1:
        pil = pil.resize((round(W0 * s), round(H0 * s)), Image.BICUBIC if s > 1 else Image.BILINEAR)
    return np.asarray(pil), s, W0, H0


def iter_inputs(args):
    if args.images:
        files = sorted(f for f in glob.glob(os.path.join(args.images, "**", "*"), recursive=True)
                       if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        for i, f in enumerate(files):
            yield i, os.path.relpath(f, args.images).replace("\\", "/"), Image.open(f)
    if args.parquet:
        import pyarrow.parquet as pq
        k = 0
        for pf in args.parquet:
            t = pq.read_table(pf).to_pylist()
            for r in t:
                im = r["image"]
                data = im["bytes"] if isinstance(im, dict) else im
                yield r.get("image_id", k), r.get("filename", f"{k}"), Image.open(io.BytesIO(data))
                k += 1


def draw(img, boxes, cls_idx, scores, out, gt=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    colors = plt.cm.tab10(np.arange(10))
    fig, ax = plt.subplots(figsize=(img.shape[1] / 100, img.shape[0] / 100), dpi=100)
    ax.imshow(img)
    ax.axis("off")
    if gt is not None:
        for b in gt:
            ax.add_patch(patches.Rectangle(b[:2], b[2], b[3], fill=False, ec="white", lw=1, ls=":"))
    for b, k, s in zip(boxes, cls_idx, scores):
        ax.add_patch(patches.Rectangle(b[:2], b[2], b[3], fill=False, ec=colors[k], lw=1.6))
        ax.text(b[0], b[1] - 2, f"{CLASS_NAMES[k]} {s:.2f}", color="white", fontsize=6,
                bbox=dict(facecolor=colors[k], alpha=0.8, pad=0.5, lw=0))
    plt.subplots_adjust(0, 0, 1, 1)
    plt.savefig(out, dpi=100)
    plt.close(fig)


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-np.asarray(scores))
    tp = np.asarray(tp, dtype=float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


FIELD_CLASSES = {0, 3, 4, 5, 6}        # ball, penalty mark and line intersections lie ON the field


def field_mask(img):
    """Rough segmentation of the (green) playing field: green pixels in HSV, morphological closing to
    include the white lines, largest connected component, holes filled. Returns None when the image
    has too little green (e.g. a grey carpet), in which case no filtering is applied."""
    from scipy import ndimage as ndi
    hsv = np.asarray(Image.fromarray(img).convert("HSV")).astype(np.int16)
    g = (hsv[..., 0] >= 25) & (hsv[..., 0] <= 110) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40)
    if g.mean() < 0.08:
        return None
    g = ndi.binary_closing(g, structure=np.ones((9, 9)), iterations=1)
    lab, n = ndi.label(g)
    if n == 0:
        return None
    sizes = ndi.sum(g, lab, range(1, n + 1))
    return ndi.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))


def field_filter(boxes, cls_idx, F, min_frac=0.3, classes=None):
    """Field prior: field markings/ball must lie on the field; robots/goalposts must touch it
    with their lower part. Only the classes in `classes` (indices, default all) are filtered.
    Returns a boolean keep-mask."""
    if F is None or len(boxes) == 0:
        return np.ones(len(boxes), bool)
    H, W = F.shape
    keep = np.ones(len(boxes), bool)
    for i, (b, k) in enumerate(zip(boxes, cls_idx)):
        if classes is not None and k not in classes:
            continue
        x, y, w, h = b
        if k in FIELD_CLASSES:            # box enlarged by 50 %
            x0, x1 = int(max(0, x - w / 4)), int(min(W, x + 1.25 * w + 1))
            y0, y1 = int(max(0, y - h / 4)), int(min(H, y + 1.25 * h + 1))
        else:                             # band around the bottom edge
            x0, x1 = int(max(0, x)), int(min(W, x + w + 1))
            y0, y1 = int(max(0, y + 0.75 * h)), int(min(H, y + 1.25 * h + 2))
        region = F[y0:y1, x0:x1]
        keep[i] = region.size > 0 and region.mean() >= (min_frac if k in FIELD_CLASSES else 0.15)
    return keep


def _match(boxes, cls_idx, scores, gt_b, gt_c, iou_thr):
    out = []
    for k in range(NUM_CLASSES):
        g = gt_b[gt_c == k]
        used = np.zeros(len(g), bool)
        m = cls_idx == k
        for b, s in sorted(zip(boxes[m], scores[m]), key=lambda z: -z[1]):
            tp = 0
            if len(g):
                ious = iou_xywh(np.repeat(b[None], len(g), 0), g)
                ious[used] = -1
                jbest = int(ious.argmax())
                if ious[jbest] >= iou_thr:
                    used[jbest], tp = True, 1
            out.append((k, float(s), tp))
    return out


def _summary(dets, n_gt, thr0):
    dets = np.array(dets).reshape(-1, 3)
    ap = {CLASS_NAMES[k]: average_precision(dets[dets[:, 0] == k, 1], dets[dets[:, 0] == k, 2], n_gt[k])
          for k in range(NUM_CLASSES)}
    grid = []
    thrs = np.concatenate([np.arange(thr0, 0.9, 0.05), np.arange(0.9, 0.995, 0.01)])
    for thr in np.round(thrs, 2):
        d = dets[dets[:, 1] >= thr]
        tp = d[:, 2].sum()
        p, r = tp / max(len(d), 1), tp / max(n_gt.sum(), 1)
        pc = {}
        for k in range(NUM_CLASSES):
            dk = d[d[:, 0] == k]
            pc[CLASS_NAMES[k]] = {"precision": float(dk[:, 2].sum() / max(len(dk), 1)),
                                  "recall": float(dk[:, 2].sum() / max(n_gt[k], 1)), "n_det": int(len(dk))}
        grid.append({"thr": float(thr), "precision": float(p), "recall": float(r),
                     "f1": float(2 * p * r / max(p + r, 1e-9)), "n_det": int(len(d)), "per_class": pc})
    vals = [v for v in ap.values() if not np.isnan(v)]
    return {"AP": ap, "mAP": float(np.mean(vals)), "threshold_grid": grid,
            "best_threshold": max(grid, key=lambda g: g["f1"])}, dets


def evaluate_on_hsl(det, n_images, out_dir, split="test", iou_thr=0.5, seed=0, n_vis=8):
    """Detection quality of the auto-labeller on HSLVision images (ground truth known), with and
    without the field prior. Detections are collected down to det.final_thr; precision / recall / F1
    are computed for a grid of score thresholds (threshold tuned on VALID, reported on TEST)."""
    ann = load_annotations(split)
    store = ImageStore(split)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ann), size=min(n_images, len(ann)), replace=False)
    dets_raw, dets_ff = [], []                  # (class, score, tp)
    n_gt = np.zeros(NUM_CLASSES, int)
    t_tot = 0.0
    vis = ensure_dir(out_dir, f"vis_hsl_{split}")
    for j, i in enumerate(pick):
        rec = ann[i]
        img = store.load(rec["file"])
        H, W = img.shape[:2]
        gt_b, gt_c = [], []
        for cat, box in zip(rec["objects"]["category"], rec["objects"]["bbox"]):
            b = clip_box([v * rec["scale"] for v in box], W, H)
            if b[2] >= 2 and b[3] >= 2 and cat in IDX2CAT.values():
                gt_b.append(b), gt_c.append(cat - 1)
        gt_b, gt_c = np.array(gt_b).reshape(-1, 4), np.array(gt_c, int)
        for k in gt_c:
            n_gt[k] += 1
        t0 = time.time()
        boxes, cls_idx, scores, _ = det.detect(img)
        t_tot += time.time() - t0
        keep = field_filter(boxes, cls_idx, field_mask(img))
        dets_raw += _match(boxes, cls_idx, scores, gt_b, gt_c, iou_thr)
        dets_ff += _match(boxes[keep], cls_idx[keep], scores[keep], gt_b, gt_c, iou_thr)
        if j < n_vis:
            sel = scores >= 0.9
            draw(img, boxes[sel & keep], cls_idx[sel & keep], scores[sel & keep],
                 os.path.join(vis, f"hsl_{split}_{rec['image_id']}.png"), gt=gt_b)
        if (j + 1) % 10 == 0:
            print(f"  {j + 1}/{len(pick)} images", flush=True)
    raw, dr = _summary(dets_raw, n_gt, det.final_thr)
    ff, df = _summary(dets_ff, n_gt, det.final_thr)
    np.savez(os.path.join(out_dir, f"hsl_{split}_detections.npz"), raw=dr, field=df, n_gt=n_gt)
    res = {"split": split, "n_images": int(len(pick)), "iou_thr": iou_thr,
           "n_gt": {CLASS_NAMES[k]: int(n_gt[k]) for k in range(NUM_CLASSES)},
           "sec_per_image": t_tot / len(pick), "raw": raw, "field_filter": ff}
    save_json(res, os.path.join(out_dir, f"hsl_{split}_detection_eval.json"))
    for name, r in [("raw", raw), ("field_filter", ff)]:
        print(name, "mAP", round(r["mAP"], 4), {k: round(v, 3) for k, v in r["AP"].items()},
              "best", {k: v for k, v in r["best_threshold"].items() if k != "per_class"}, flush=True)
    return res


def load_detector(args):
    cls_dir = args.cls_model or os.path.join(OUT_DIR, "cls", "detector", "detector8")
    reg_dir = args.reg_model or os.path.join(OUT_DIR, "reg", "final", "best_box")
    cls_m = tf.keras.models.load_model(os.path.join(cls_dir, "model.keras"), compile=False)
    reg_m = tf.keras.models.load_model(os.path.join(reg_dir, "model.keras"), compile=False)
    ccfg = load_json(os.path.join(cls_dir, "result.json"))["cfg"]
    rcfg = load_json(os.path.join(reg_dir, "result.json"))["cfg"]
    return SlidingWindowDetector(cls_m, reg_m, ccfg["size"], rcfg["size"], rcfg["fusion"],
                                 win_thr=args.win_thr, final_thr=args.final_thr, nms_iou=args.nms_iou,
                                 stride_frac=args.stride, min_side=args.min_side)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=None, help="folder with T2 images")
    ap.add_argument("--parquet", nargs="*", default=None, help="T2 parquet file(s) in HSLVision layout")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "t2"))
    ap.add_argument("--max_images", type=int, default=50)
    ap.add_argument("--n_vis", type=int, default=10)
    ap.add_argument("--cls_model", default=None)
    ap.add_argument("--reg_model", default=None)
    ap.add_argument("--win_thr", type=float, default=0.6)
    ap.add_argument("--final_thr", type=float, default=0.5)
    ap.add_argument("--nms_iou", type=float, default=0.4)
    ap.add_argument("--stride", type=float, default=0.4)
    ap.add_argument("--min_side", type=float, default=12.0)
    ap.add_argument("--eval_hsl", type=int, default=0, help="evaluate on N HSLVision images of --eval_split")
    ap.add_argument("--eval_split", default="test")
    ap.add_argument("--no_upscale", action="store_true", help="do not up-scale images smaller than 640 px")
    ap.add_argument("--field_classes", default="Ball,Penalty-Mark",
                    help="classes to which the field prior is applied (selected on the validation split)")
    ap.add_argument("--out_thr", type=float, default=0.93,
                    help="score threshold for the written labels (best F1 on the validation split)")
    args = ap.parse_args()
    field_classes = {CLASS_NAMES.index(c) for c in args.field_classes.split(",") if c}
    det = load_detector(args)
    out = ensure_dir(args.out)
    if args.eval_hsl:
        evaluate_on_hsl(det, args.eval_hsl, out, split=args.eval_split)
    if args.images or args.parquet:
        recs, recs_s, times = [], [], []
        vis = ensure_dir(out, "vis")
        for n, (iid, fname, pil) in enumerate(iter_inputs(args)):
            if n >= args.max_images:
                break
            img, s, W0, H0 = prep_image(pil, upscale=not args.no_upscale)
            t0 = time.time()
            boxes, cls_idx, scores, info = det.detect(img)
            if field_classes:
                keep = field_filter(boxes, cls_idx, field_mask(img), classes=field_classes)
                boxes, cls_idx, scores = boxes[keep], cls_idx[keep], scores[keep]
            keep = scores >= args.out_thr
            boxes, cls_idx, scores = boxes[keep], cls_idx[keep], scores[keep]
            times.append(time.time() - t0)
            recs.append(to_hsl_record(iid, fname, W0, H0, boxes, cls_idx, scores, s))
            recs_s.append(to_hsl_record(iid, fname, W0, H0, boxes, cls_idx, scores, s, with_scores=True))
            print(f"{fname}: {len(boxes)} objects ({info['windows']} windows, {times[-1]:.1f}s)", flush=True)
            if n < args.n_vis:
                draw(img, boxes, cls_idx, scores, os.path.join(vis, f"{n:03d}.png"))
        save_json(recs, os.path.join(out, "t2_labels.json"))
        save_json(recs_s, os.path.join(out, "t2_labels_with_scores.json"))
        print(f"wrote {len(recs)} records, mean {np.mean(times):.1f}s/image")
