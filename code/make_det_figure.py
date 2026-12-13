"""Figure for the report: final auto-labeller (field prior on Ball/Penalty-Mark, score >= 0.93)
on random HSLVision test images, with the ground truth (white dotted)."""
import argparse
import os

import numpy as np
from PIL import Image

import predict_t2 as P
from common import IDX2CAT, OUT_DIR, ImageStore, clip_box, ensure_dir, load_annotations

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--thr", type=float, default=0.93)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(OUT_DIR), "report", "assets", "det_examples.png"))
    a = ap.parse_args()
    args = argparse.Namespace(cls_model=None, reg_model=None, win_thr=0.6, final_thr=0.5, nms_iou=0.4, stride=0.4,
                              min_side=12.0)
    det = P.load_detector(args)
    ann, store = load_annotations("test"), ImageStore("test")
    rng = np.random.default_rng(a.seed)
    tmp = ensure_dir(OUT_DIR, "t2", "fig_tmp")
    paths = []
    for i in rng.choice(len(ann), a.n, replace=False):
        rec = ann[i]
        img = store.load(rec["file"])
        H, W = img.shape[:2]
        gt = [clip_box([v * rec["scale"] for v in b], W, H) for b, c in zip(rec["objects"]["bbox"], rec["objects"]["category"])
              if c in IDX2CAT.values()]
        boxes, cls_idx, scores, _ = det.detect(img)
        keep = P.field_filter(boxes, cls_idx, P.field_mask(img), classes={0, 4}) & (scores >= a.thr)
        p = os.path.join(tmp, f"{rec['image_id']}.png")
        P.draw(img, boxes[keep], cls_idx[keep], scores[keep], p, gt=np.array(gt).reshape(-1, 4))
        paths.append(p)
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((640, int(640 * im.height / im.width))) for im in ims]
    cols = 2
    rows = int(np.ceil(len(ims) / cols))
    hs = [max(ims[r * cols + c].height for c in range(cols) if r * cols + c < len(ims)) for r in range(rows)]
    canvas = Image.new("RGB", (640 * cols, sum(hs)), "white")
    y = 0
    for r in range(rows):
        for c in range(cols):
            if r * cols + c < len(ims):
                canvas.paste(ims[r * cols + c], (640 * c, y))
        y += hs[r]
    canvas.save(a.out)
    print("saved", a.out)
