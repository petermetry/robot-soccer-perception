"""
Data pre-processing for both problems.

For every annotated object of every split it produces

  Classification              input = image + bounding box
    * cls_sq : square context crop centred on the box, side = (1 + 2m) * max(w, h)
               (aspect ratio of the object preserved, m = margin), resized to S x S
    * cls_wp : "warped" crop of the box enlarged by m on every side, resized to
               S x S (aspect ratio NOT preserved)
    * geom   : box geometry features (relative size, aspect ratio, position)

  Regression                  input = image patch + object class
    * K random square patches per object: side L = s * max(w, h), s ~ U(smin, smax),
      position drawn uniformly among all placements that keep the box inside the
      patch -> object position and relative size vary randomly (no tight crop).
    * target = box in patch-normalised coordinates [x/L, y/L, w/L, h/L]

  Background windows (used only by the T2 auto-labelling detector)
    * random square windows whose IoU with every object's square crop is < 0.2

All crops are taken from the 640-px images; original-resolution boxes are kept in
the meta data so that every metric can be reported in original pixels.

Usage:  python prepare_data.py [--size 64] [--K 2]
"""
import argparse
import os

import numpy as np
from PIL import Image

from common import (CAT2IDX, PREP_DIR, ImageStore, clip_box, crop_resize, ensure_dir,
                    iou_xywh, load_annotations, set_seed, Timer, save_json)


def square_of(b, margin):
    """Square window (x0, y0, L) centred on box b=[x,y,w,h] with side (1+2m)*max(w,h)."""
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
    L = max(b[2], b[3]) * (1 + 2 * margin)
    return cx - L / 2, cy - L / 2, L


def process_split(split, args, rng):
    ann = load_annotations(split)
    store = ImageStore(split)
    S, Sr = args.size, args.reg_size
    K = args.K if split == "train" else 1
    cls = {k: [] for k in ["X_sq", "X_wp", "y", "geom", "img_id", "obj_id", "box640", "box_orig", "scale"]}
    reg = {k: [] for k in ["X", "y", "t", "win", "obj_idx", "scale"]}
    bg = []
    skipped = {"too_small": 0, "unknown_cat": 0}
    for rec in ann:
        if rec["file"] not in store:
            continue
        img = store.load(rec["file"])
        H, W = img.shape[:2]
        pil = Image.fromarray(img)
        s = rec["scale"]
        obj = rec["objects"]
        squares = []
        for oid, cat, box in zip(obj["id"], obj["category"], obj["bbox"]):
            if cat not in CAT2IDX:
                skipped["unknown_cat"] += 1
                continue
            b = clip_box([v * s for v in box], W, H)
            if b[2] < args.min_px or b[3] < args.min_px:
                skipped["too_small"] += 1
                continue
            c = CAT2IDX[cat]
            # ---------------- classification crops ----------------
            x0, y0, L = square_of(b, args.margin)
            L = max(L, args.min_side)
            x0, y0 = b[0] + b[2] / 2 - L / 2, b[1] + b[3] / 2 - L / 2
            squares.append([x0, y0, L, L])
            cls["X_sq"].append(crop_resize(img, x0, y0, L, S, pil=pil))
            mw, mh = max(b[2] * args.margin, 1.0), max(b[3] * args.margin, 1.0)
            cls["X_wp"].append(crop_resize(img, b[0] - mw, b[1] - mh, b[2] + 2 * mw, S,
                                           Lh=b[3] + 2 * mh, pil=pil))
            cls["y"].append(c)
            cls["geom"].append([b[2] / W, b[3] / H, np.log(b[2] / b[3]),
                                (b[0] + b[2] / 2) / W, (b[1] + b[3] / 2) / H,
                                np.log(max(b[2], b[3]))])
            cls["img_id"].append(rec["image_id"])
            cls["obj_id"].append(oid)
            cls["box640"].append(b)
            cls["box_orig"].append([v / s for v in b])
            cls["scale"].append(s)
            obj_idx = len(cls["y"]) - 1
            # ---------------- regression patches ----------------
            for _ in range(K):
                f = rng.uniform(args.smin, args.smax)
                L = max(f * max(b[2], b[3]), args.min_side)
                x0 = rng.uniform(b[0] + b[2] - L, b[0]) if L > b[2] else b[0]
                y0 = rng.uniform(b[1] + b[3] - L, b[1]) if L > b[3] else b[1]
                reg["X"].append(crop_resize(img, x0, y0, L, Sr, pil=pil))
                reg["y"].append(c)
                t = np.array([(b[0] - x0) / L, (b[1] - y0) / L, b[2] / L, b[3] / L])
                reg["t"].append(np.clip(t, 0.0, 1.0))
                reg["win"].append([x0, y0, L])
                reg["obj_idx"].append(obj_idx)
                reg["scale"].append(s)
        # ---------------- background windows ----------------
        if args.bg_per_img > 0 and squares:
            sq = np.array(squares)
            sides = sq[:, 2]
            n_ok, tries = 0, 0
            while n_ok < args.bg_per_img and tries < 50 * args.bg_per_img:
                tries += 1
                j = rng.integers(len(sq))
                u = rng.random()
                if u < 0.25:
                    # "part" negative: a small window inside an object (teaches the right scale)
                    L = float(max(sides[j] * rng.uniform(0.2, 0.45), args.min_side))
                    if L > 0.45 * sides[j]:
                        continue
                    x0 = rng.uniform(sq[j, 0], sq[j, 0] + sides[j] - L)
                    y0 = rng.uniform(sq[j, 1], sq[j, 1] + sides[j] - L)
                elif u < 0.6:
                    # random window anywhere, with a size typical of the objects in the image
                    L = float(np.clip(sides[j] * rng.uniform(0.6, 2.5), args.min_side, min(W, H)))
                    x0, y0 = rng.uniform(0, W - L), rng.uniform(0, H - L)
                else:
                    # "hard negative" next to an object (shifted and/or wrongly scaled window)
                    L = float(np.clip(sides[j] * np.exp(rng.uniform(-1.0, 1.2)), args.min_side, min(W, H)))
                    ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.4, 1.2) * max(L, sides[j])
                    cx = sq[j, 0] + sides[j] / 2 + r * np.cos(ang)
                    cy = sq[j, 1] + sides[j] / 2 + r * np.sin(ang)
                    x0, y0 = cx - L / 2, cy - L / 2
                    if x0 < -0.25 * L or y0 < -0.25 * L or x0 + L > W + 0.25 * L or y0 + L > H + 0.25 * L:
                        continue
                if iou_xywh(np.array([[x0, y0, L, L]]).repeat(len(sq), 0), sq).max() < 0.2:
                    bg.append(crop_resize(img, x0, y0, L, S, pil=pil))
                    n_ok += 1
    out = ensure_dir(PREP_DIR, split)
    for k, v in cls.items():
        np.save(os.path.join(out, f"cls_{k}.npy"), np.asarray(v, dtype=np.uint8 if k.startswith("X") else None))
    for k, v in reg.items():
        np.save(os.path.join(out, f"reg_{k}.npy"), np.asarray(v, dtype=np.uint8 if k == "X" else None))
    np.save(os.path.join(out, "bg_X.npy"), np.asarray(bg, dtype=np.uint8).reshape(-1, S, S, 3))
    counts = np.bincount(np.asarray(cls["y"], dtype=int), minlength=7).tolist()
    info = {"images": len(ann), "objects": len(cls["y"]), "reg_patches": len(reg["y"]),
            "background": len(bg), "class_counts": counts, "skipped": skipped}
    print(split, info, flush=True)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64, help="classification crop size")
    ap.add_argument("--reg_size", type=int, default=64, help="regression patch size")
    ap.add_argument("--margin", type=float, default=0.15, help="relative context margin")
    ap.add_argument("--min_px", type=float, default=2.0, help="discard boxes smaller than this (640-px image)")
    ap.add_argument("--min_side", type=float, default=8.0, help="minimum crop side in pixels")
    ap.add_argument("--smin", type=float, default=1.5, help="min patch side / max(w,h)")
    ap.add_argument("--smax", type=float, default=3.0, help="max patch side / max(w,h)")
    ap.add_argument("--K", type=int, default=2, help="random regression patches per training object")
    ap.add_argument("--bg_per_img", type=int, default=8)
    ap.add_argument("--splits", default="train,valid,test")
    args = ap.parse_args()
    set_seed(0)
    rng = np.random.default_rng(2026)
    infos = {}
    for sp in args.splits.split(","):
        with Timer() as t:
            infos[sp] = process_split(sp, args, rng)
        infos[sp]["time_s"] = t.dt
    infos["args"] = vars(args)
    save_json(infos, os.path.join(PREP_DIR, "prep_info.json"))
