"""
Shared utilities for robot soccer perception on HSLVision.

Coordinates convention (same as HSLVision / COCO): bbox = [x, y, w, h] in pixels,
(x, y) = top-left corner.
"""
import glob
import io
import json
import os
import random
import time
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.environ.get("HSL_RAW", os.path.join(ROOT, "data", "raw"))
PREP_DIR = os.environ.get("HSL_PREP", os.path.join(ROOT, "data", "prep"))
OUT_DIR = os.environ.get("HSL_OUT", os.path.join(ROOT, "out"))
WEIGHTS_DIR = os.path.join(RAW_DIR, "weights")

# HSLVision category ids (0 = background is unused in the annotations)
CLASS_IDS = [1, 2, 3, 4, 5, 6, 7]
CLASS_NAMES = ["Ball", "Goalpost", "Robot", "L-Intersection",
               "Penalty-Mark", "T-Intersection", "X-Intersection"]
NUM_CLASSES = len(CLASS_IDS)
CAT2IDX = {c: i for i, c in enumerate(CLASS_IDS)}          # HSL id -> 0..6
IDX2CAT = {i: c for i, c in enumerate(CLASS_IDS)}          # 0..6 -> HSL id


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def ensure_dir(*parts):
    d = os.path.join(*parts)
    os.makedirs(d, exist_ok=True)
    return d


# --------------------------------------------------------------------------
# Raw data access (compact export produced by export_hslvision.py)
# --------------------------------------------------------------------------
def load_annotations(split, raw_dir=RAW_DIR):
    with open(os.path.join(raw_dir, f"hslvision640_{split}.json")) as f:
        return json.load(f)


class ImageStore:
    """Random access to the JPEG images stored in the exported zip shards."""

    def __init__(self, split, raw_dir=RAW_DIR):
        self.index = {}
        self.zips = []
        for zp in sorted(glob.glob(os.path.join(raw_dir, f"hslvision640_{split}_*.zip"))):
            zf = zipfile.ZipFile(zp)
            self.zips.append(zf)
            for n in zf.namelist():
                self.index[n] = zf

    def load(self, name):
        data = self.index[name].read(name)
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))

    def __contains__(self, name):
        return name in self.index


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def clip_box(b, W, H):
    """Clip [x,y,w,h] to the image; returns clipped box (may have w/h <= 0)."""
    x1, y1 = max(0.0, b[0]), max(0.0, b[1])
    x2, y2 = min(float(W), b[0] + b[2]), min(float(H), b[1] + b[3])
    return [x1, y1, x2 - x1, y2 - y1]


def crop_resize(img, x0, y0, L, out_size, Lh=None, pil=None):
    """Crop the (sub-pixel) window [x0, x0+L] x [y0, y0+Lh] from img and resize it to
    out_size x out_size (bilinear). Regions outside the image are filled with zeros.
    The mapping is exact: patch pixel u corresponds to image x = x0 + u * L / out_size."""
    Lh = L if Lh is None else Lh
    pil = Image.fromarray(img) if pil is None else pil
    W, H = pil.size
    S = out_size
    sx, sy = S / L, S / Lh
    out = np.zeros((S, S, 3), dtype=np.uint8)
    ix0, iy0 = max(0.0, x0), max(0.0, y0)
    ix1, iy1 = min(float(W), x0 + L), min(float(H), y0 + Lh)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    # integer destination region inside the output patch
    u0, u1 = int(round((ix0 - x0) * sx)), int(round((ix1 - x0) * sx))
    v0, v1 = int(round((iy0 - y0) * sy)), int(round((iy1 - y0) * sy))
    u1, v1 = min(u1, S), min(v1, S)
    if u1 <= u0 or v1 <= v0:
        return out
    # source box that maps exactly onto [u0,u1) x [v0,v1)
    bx0 = min(max(x0 + u0 / sx, 0.0), W)
    bx1 = min(max(x0 + u1 / sx, 0.0), W)
    by0 = min(max(y0 + v0 / sy, 0.0), H)
    by1 = min(max(y0 + v1 / sy, 0.0), H)
    if bx1 - bx0 < 1e-3 or by1 - by0 < 1e-3:
        return out
    # PIL resize with a box is anti-aliased when down-sampling
    part = pil.resize((u1 - u0, v1 - v0), Image.BILINEAR, box=(bx0, by0, bx1, by1))
    out[v0:v1, u0:u1] = np.asarray(part, dtype=np.uint8)
    return out


def iou_xywh(a, b):
    """IoU between arrays of boxes [N,4] in (x,y,w,h)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return inter / np.maximum(union, 1e-12)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path) as f:
        return json.load(f)
