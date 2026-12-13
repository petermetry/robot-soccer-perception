"""
REGRESSION: (image patch, object class) -> bounding box of that object.

Patches are random square windows around the true box (side 1.5-3x the object size,
random position, see prepare_data.py), so the object is never tightly cropped.
Targets are in patch-normalised coordinates; the network predicts (cx, cy, w, h)
(box model) or only (cx, cy) (centre model) through a sigmoid output layer.

Evaluation: IoU (2a) and centre MAE / MSE in ORIGINAL image pixels (2a and 2b).

Usage:  python train_reg.py --group search|final|baseline [--only NAME]
"""
import argparse
import os
import time

import numpy as np
import tensorflow as tf

import models
from common import CLASS_NAMES, NUM_CLASSES, OUT_DIR, ensure_dir, iou_xywh, load_json, save_json, set_seed
from data import cxcywh_to_xywh, load_reg, make_ds, reg_flip_aug, stratified_subset, xywh_to_cxcywh

BASE = dict(size=64, width=16, blocks=4, head="flatten", dense=128, dropout=0.2, l2=1e-5, bn=True,
            fusion="late", loss="mse", optimizer="adam", lr=1e-3, batch=128, aug=True, target="box",
            epochs=10, patience=3, n_train=15000, seed=1)

SEARCH = {
    "base": {},
    "fusion_none": dict(fusion="none"),
    "fusion_early": dict(fusion="early"),
    "head_gap": dict(head="gap"),
    "loss_huber": dict(loss="huber"),
    "loss_giou": dict(loss="giou"),
    "loss_mse_giou": dict(loss="mse_giou"),
    "size48": dict(size=48, blocks=3),
    "blocks3": dict(blocks=3),
    "adam_lr3e-4": dict(lr=3e-4),
    "sgd_lr1e-2": dict(optimizer="sgd", lr=1e-2),
    "no_aug": dict(aug=False),
    "center_only": dict(target="center"),
}


# stage 2: combinations of the changes that helped in stage 1 (filled in after the OFAT search)
_R = dict(epochs=15, patience=4)
REFINE = {
    "mse_giou": dict(_R, loss="mse_giou"),                           # stage-1 best change (control)
    "early_mse_giou": dict(_R, loss="mse_giou", fusion="early"),     # the two best changes combined
}


def build(cfg):
    n_out = 4 if cfg["target"] == "box" else 2
    m = models.soccer_regressor((cfg["size"], cfg["size"], 3), NUM_CLASSES, width=cfg["width"], blocks=cfg["blocks"],
                                dense=cfg["dense"], dropout=cfg["dropout"], l2=cfg["l2"], bn=cfg["bn"],
                                fusion=cfg["fusion"], head=cfg["head"], n_out=n_out,
                                bn_momentum=cfg.get("bn_momentum", 0.99))
    loss = models.make_box_loss(cfg["loss"] if n_out == 4 else "mse")
    metrics = ["mae"] + ([models.iou_metric] if n_out == 4 else [])
    m.compile(optimizer=models.make_optimizer(cfg["optimizer"], cfg["lr"]), loss=loss, metrics=metrics)
    return m


def make_inputs(cfg, X, y):
    if cfg["fusion"] == "none":
        return X
    return {"image": X, "cls": tf.one_hot(y, NUM_CLASSES).numpy()}


def make_train_ds(cfg, X, y, T):
    oh = tf.one_hot(y, NUM_CLASSES).numpy()
    ds = tf.data.Dataset.from_tensor_slices((X, oh, T)).shuffle(min(len(y), 20000), seed=cfg["seed"])
    if cfg["aug"]:
        if cfg["target"] == "center":
            def aug(img, c, t):
                img, c, b = reg_flip_aug(img, c, tf.concat([t, [0.0, 0.0]], 0))
                return img, c, b[:2]
            ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(reg_flip_aug, num_parallel_calls=tf.data.AUTOTUNE)
    if cfg["fusion"] == "none":
        ds = ds.map(lambda i, c, t: (i, t))
    else:
        ds = ds.map(lambda i, c, t: ({"image": i, "cls": c}, t))
    return ds.batch(cfg["batch"]).prefetch(tf.data.AUTOTUNE)


def box_metrics(pred, true_xywh, y, win, scale):
    """pred: [N,4] (cx,cy,w,h) or [N,2] (cx,cy) normalised to the patch.
    Pixel errors are converted to the ORIGINAL image resolution (/ scale)."""
    k = (win[:, 2] / scale)[:, None]                     # patch side in original pixels
    tc = xywh_to_cxcywh(true_xywh)
    dc = (pred[:, :2] - tc[:, :2]) * k                   # centre error in original pixels
    dist = np.sqrt((dc ** 2).sum(1))
    m = {"center_mae_px": float(np.abs(dc).mean()), "center_mse_px2": float((dc ** 2).mean()),
         "center_dist_mean_px": float(dist.mean()), "center_dist_median_px": float(np.median(dist)),
         "center_mae_norm": float(np.abs(pred[:, :2] - tc[:, :2]).mean())}
    per_class = {}
    if pred.shape[1] == 4:
        pb = cxcywh_to_xywh(pred)
        iou = iou_xywh(pb, true_xywh)
        m.update({"iou_mean": float(iou.mean()), "iou_median": float(np.median(iou)),
                  "iou_gt_0.5": float((iou > 0.5).mean()), "iou_gt_0.75": float((iou > 0.75).mean()),
                  "box_mae_px": float((np.abs(pb - true_xywh) * k).mean()),
                  "box_mse_px2": float((((pb - true_xywh) * k) ** 2).mean())})
    for c in range(NUM_CLASSES):
        s = y == c
        if s.sum() == 0:
            continue
        per_class[CLASS_NAMES[c]] = {"n": int(s.sum()), "center_mae_px": float(np.abs(dc[s]).mean()),
                                     "center_dist_mean_px": float(dist[s].mean())}
        if pred.shape[1] == 4:
            per_class[CLASS_NAMES[c]]["iou_mean"] = float(iou[s].mean())
            per_class[CLASS_NAMES[c]]["iou_gt_0.5"] = float((iou[s] > 0.5).mean())
    m["per_class"] = per_class
    return m


class EpochTimer(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.time() - self.t0)


def run(name, cfg, group, test=False):
    set_seed(cfg["seed"])
    out = ensure_dir(OUT_DIR, "reg", group, name)
    if os.environ.get("RESUME") and os.path.exists(os.path.join(out, "result.json")):
        print("already done:", name, flush=True)   # resume after an interruption
        return load_json(os.path.join(out, "result.json"))
    Xtr, ytr, Ttr, _, _ = load_reg("train", cfg["size"])
    Xva, yva, Tva, Wva, Sva = load_reg("valid", cfg["size"])
    idx = stratified_subset(ytr, cfg["n_train"], seed=cfg["seed"])
    Xtr, ytr, Ttr = Xtr[idx], ytr[idx], Ttr[idx]
    tgt_tr, tgt_va = xywh_to_cxcywh(Ttr), xywh_to_cxcywh(Tva)
    if cfg["target"] == "center":
        tgt_tr, tgt_va = tgt_tr[:, :2], tgt_va[:, :2]
    model = build(cfg)
    tr = make_train_ds(cfg, Xtr, ytr, tgt_tr)
    va = make_ds(make_inputs(cfg, Xva, yva), tgt_va, 512, False)
    timer = EpochTimer()
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(1, cfg["patience"] - 1)),
           timer]
    print(f"\n=== [{group}] {name}: {cfg} (train={len(ytr)}, valid={len(yva)}) params={model.count_params()}",
          flush=True)
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=cfg["epochs"], callbacks=cbs, verbose=2)
    train_time = time.time() - t0
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    res = {"name": name, "group": group, "cfg": cfg, "params": int(model.count_params()), "n_train": int(len(ytr)),
           "epochs_run": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"]) + 1),
           "train_time_s": train_time, "epoch_times_s": timer.times, "history": hist}
    pv = model.predict(make_inputs(cfg, Xva, yva), batch_size=512, verbose=0)
    res["valid"] = box_metrics(pv, Tva, yva, Wva, Sva)
    if test:
        Xte, yte, Tte, Wte, Ste = load_reg("test", cfg["size"])
        t1 = time.time()
        pt = model.predict(make_inputs(cfg, Xte, yte), batch_size=512, verbose=0)
        res["infer_ms_per_sample"] = 1000 * (time.time() - t1) / len(yte)
        res["test"] = box_metrics(pt, Tte, yte, Wte, Ste)
        np.save(os.path.join(out, "test_pred.npy"), pt)
        print({k: v for k, v in res["test"].items() if k != "per_class"}, flush=True)
    model.save(os.path.join(out, "model.keras"))
    save_json(res, os.path.join(out, "result.json"))
    v = res["valid"]
    print(f"--> {name}: valid IoU={v.get('iou_mean', float('nan')):.4f} centreMAE={v['center_mae_px']:.2f}px "
          f"time={train_time:.0f}s epochs={res['epochs_run']}", flush=True)
    tf.keras.backend.clear_session()
    return res


def run_baselines():
    """Non-learned reference: predict the per-class mean box (from training data).
    It tells how much information the CNN actually extracts from the image."""
    out = ensure_dir(OUT_DIR, "reg", "baseline")
    _, ytr, Ttr, _, _ = load_reg("train", 64)
    ctr = xywh_to_cxcywh(Ttr)
    mean_c = np.stack([ctr[ytr == c].mean(0) if (ytr == c).any() else ctr.mean(0) for c in range(NUM_CLASSES)])
    res = {}
    for sp in ["valid", "test"]:
        _, y, T, W, S = load_reg(sp, 64)
        res[sp] = {"class_mean_box": box_metrics(mean_c[y], T, y, W, S),
                   "patch_centre_mean_size": box_metrics(
                       np.concatenate([np.full((len(y), 2), 0.5), mean_c[y][:, 2:]], 1), T, y, W, S)}
    res["mean_box_per_class"] = mean_c.tolist()
    save_json(res, os.path.join(out, "result.json"))
    for sp in ["valid", "test"]:
        for k, v in res[sp].items():
            print(sp, k, {a: round(b, 4) for a, b in v.items() if a != "per_class"})


def best_search_cfg(metric="iou_mean", group=None):
    best, best_v = None, -1
    if group is None:
        group = "refine" if os.path.isdir(os.path.join(OUT_DIR, "reg", "refine")) else "search"
    root = os.path.join(OUT_DIR, "reg", group)
    for n in sorted(os.listdir(root)):
        p = os.path.join(root, n, "result.json")
        if os.path.exists(p):
            r = load_json(p)
            if metric in r["valid"] and r["valid"][metric] > best_v:
                best, best_v = r, r["valid"][metric]
    print("best search config:", best["name"], best_v)
    return best["cfg"], best["name"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    over = {k: v for k, v in [("n_train", args.n_train), ("epochs", args.epochs)] if v is not None}
    if args.group == "baseline":
        run_baselines()
    elif args.group in ("search", "refine"):
        for name, var in (SEARCH if args.group == "search" else REFINE).items():
            if args.only and name not in args.only.split(","):
                continue
            run(name, {**BASE, **var, **over}, args.group)
    elif args.group == "final":
        cfg_best, best_name = best_search_cfg()
        # full budget: 45 505 patches (one random patch per training object on average), up to 20 epochs
        finals = {
            "best_box": {**cfg_best, "n_train": 45505, "epochs": 20, "patience": 4},
            "best_center": {**cfg_best, "target": "center", "n_train": 45505, "epochs": 20, "patience": 4},
        }
        for name, cfg in finals.items():
            if args.only and name not in args.only.split(","):
                continue
            cfg = {**cfg, **over, "selected_from": best_name}
            run(name, cfg, "final", test=True)
    else:
        raise ValueError(args.group)
